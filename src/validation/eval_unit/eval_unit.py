# -*- coding: utf-8 -*-
"""validation.eval_unit：**评估单元**与**评估单元册**（一次训练的全部单元）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: validation/eval_unit/eval_unit.py

## 一个评估单元是什么

训练流程的第二段 `DataSplitter` 先把「这次要跑哪些评估单元」编成一册，再逐个执行。
一个 `EvalUnit` 就是**一个评估单元**，自带两段**显式**区间（交易日闭区间 `YYYYMMDD`）+ 评估角色：

    EvalUnit(id="fold202012", kind="fold", train=("20170103","20191231"),
             eval=("20200102","20201231"), role="valid", months=(36,12))
    EvalUnit(id="fold202512", kind="fold", train=("20220104","20241231"),
             eval=("20250102","20251231"), role="test",  months=(36,12))

* `kind="fold"` —— 滚动验证的一折（`meta["month"]` = 评估窗最后一月 = 折 id）；
  2026-11-15 起只有这一种。
* `role` —— 评估段角色（2026-11-23 起，代替旧的三段）：`valid` 参与选参，
  `test` 只评估。**必填**，代码里没有缺省分支。

**为什么显式存区间**：循环侧（`DataSplitter`）不再自己重推年份，`EvalUnit` 拿去做
`validation.tuning.split_plan.fold_plan` 就能算出带预热归属的 `SegmentPlan`；
几何只在 `validation.wfo.windows` 里算一次，本模块只承载结果。

## 不做什么

* 不做切片、不读盘、不认策略——两段 `Segment` 的切片与预热归属仍由
  `validation.tuning.split_plan`（唯一实现）负责；
* 不管产物落盘（那是 `DataSplitter` + `validation.wfo.protocol` 的事）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Sequence, Tuple

Span = Tuple[str, str]

FOLD = "fold"
KINDS: Tuple[str, ...] = (FOLD,)

#: 评估段角色（与 `validation.wfo.window_spec.EVAL_ROLES` 同源语义）。
ROLES: Tuple[str, ...] = ("valid", "test")

#: 缺省两段月数（train_months, eval_months）
DEFAULT_MONTHS: Tuple[int, int] = (36, 12)


@dataclass(frozen=True)
class EvalUnit:
    """一个评估单元（一折）：两段显式区间 + 角色 + 月数 + 溯源信息。

    `meta` 只放**溯源与路由**信息（`month` 折月、`source` 来源说明），不放数据本身。
    """

    id: str
    kind: str = FOLD
    train: Span = ("", "")
    eval: Span = ("", "")
    role: str = ""
    months: Tuple[int, int] = DEFAULT_MONTHS
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sid = str(self.id or "").strip()
        if not sid:
            raise SystemExit("[eval_unit] EvalUnit 缺 id")
        object.__setattr__(self, "id", sid)

        kind = str(self.kind or FOLD).strip().lower()
        if kind not in KINDS:
            raise SystemExit(f"[eval_unit] {sid}: 未知 kind={self.kind!r}（可选 {list(KINDS)}）")
        object.__setattr__(self, "kind", kind)

        role = str(self.role or "").strip().lower()
        if role not in ROLES:
            raise SystemExit(
                f"[eval_unit] {sid}: role 必须是 {list(ROLES)} 之一且**必填**，得到 {self.role!r}")
        object.__setattr__(self, "role", role)

        object.__setattr__(self, "train", _span_of(self.train, f"{sid}.train"))
        object.__setattr__(self, "eval", _span_of(self.eval, f"{sid}.eval"))

        mons = tuple(int(month_val) for month_val in (self.months or DEFAULT_MONTHS))
        if len(mons) != 2:
            raise SystemExit(
                f"[eval_unit] {sid}: months 必须是 (train, eval) 两个整数，得到 {mons}")
        if mons[0] < 1 or mons[1] < 1:
            raise SystemExit(f"[eval_unit] {sid}: months={mons} 非法（两段都必须 ≥1）")
        object.__setattr__(self, "months", mons)

        _check_order(sid, self.train, self.eval)
        object.__setattr__(self, "meta", dict(self.meta or {}))

    # ------------------------------------------------------------------ #
    # 派生
    # ------------------------------------------------------------------ #
    @property
    def month(self) -> int:
        """折月（= 折 id 的最后一月 = 评估窗结束月，`YYYYMM`）；未知 = 0。"""
        try:
            return int(self.meta.get("month") or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def label(self) -> str:
        """日志与产物目录用的短名（`fold<YYYYMM>`）。"""
        return self.id

    def to_fold_window(self) -> Any:
        """→ `validation.wfo.protocol.FoldWindow`（复用既有折产物落盘契约）。"""
        from validation.wfo.protocol import FoldWindow

        if not self.month:
            raise SystemExit(
                f"[eval_unit] {self.id}: 缺 meta['month']，无法转成 FoldWindow"
                "（折产物目录按折月命名 fold<YYYYMM>）")
        return FoldWindow(
            month=int(self.month),
            train=(str(self.train[0]), str(self.train[1])),
            eval=(str(self.eval[0]), str(self.eval[1])),
            role=str(self.role),
            months=tuple(int(month_val) for month_val in self.months),
        )

    def describe(self) -> str:
        seg = [f"train {self.train[0]}~{self.train[1]}",
               f"{self.role} {self.eval[0]}~{self.eval[1]}"]
        return f"{self.id}（{self.kind}/{self.role}）：" + " / ".join(seg)

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "kind": self.kind,
                "train": list(self.train), "eval": list(self.eval),
                "role": self.role,
                "months": list(self.months),
                "meta": dict(self.meta)}


@dataclass
class EvalUnitSet:
    """一次切分的全部评估单元（有序、id 唯一）；开跑前可打印、可单独核对几何。"""

    samples: List[EvalUnit] = field(default_factory=list)
    label: str = ""

    def __post_init__(self) -> None:
        self.samples = list(self.samples or [])
        ids = [sample_item.id for sample_item in self.samples]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise SystemExit(f"[eval_unit] 评估单元 id 重复：{dup}（id 是产物目录名，必须唯一）")

    # ---- 容器协议 ----
    def __iter__(self) -> Iterator[EvalUnit]:
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item_index: int) -> EvalUnit:
        return self.samples[item_index]

    def __bool__(self) -> bool:
        return bool(self.samples)

    # ---- 取用 ----
    def by_id(self, unit_id: str) -> EvalUnit:
        for sample_item in self.samples:
            if sample_item.id == str(unit_id):
                return sample_item
        raise SystemExit(f"[eval_unit] 没有评估单元 {unit_id!r}；现有 {self.ids()}")

    def ids(self) -> List[str]:
        return [sample_item.id for sample_item in self.samples]

    def months(self) -> List[int]:
        return [sample_item.month for sample_item in self.samples if sample_item.month]

    def describe(self) -> str:
        head = f"{self.label}｜" if self.label else ""
        if not self.samples:
            return f"{head}评估单元册为空"
        return f"{head}{len(self.samples)} 个评估单元：" + "、".join(self.ids())

    def describe_lines(self) -> List[str]:
        """逐单元一行（开跑前打印 / 日志落盘用）。"""
        return [sample_item.describe() for sample_item in self.samples]

    def to_list(self) -> List[Dict[str, Any]]:
        return [sample_item.to_dict() for sample_item in self.samples]


# --------------------------------------------------------------------------- #
# 内部校验
# --------------------------------------------------------------------------- #
def _span_of(value: Any, where: str) -> Span:
    """`(起, 止)` → 两个非空 `YYYYMMDD` 字符串（允许 `YYYY-MM-DD` 归一为无横线）。"""
    span = tuple(str(month_val).strip().replace("-", "") for month_val in (value or ("", "")))
    if len(span) != 2 or not all(span):
        raise SystemExit(f"[eval_unit] {where} 必须是 (起, 止) 两个交易日，得到 {value!r}")
    if span[0] > span[1]:
        raise SystemExit(f"[eval_unit] {where} 起 {span[0]} 晚于止 {span[1]}")
    return (span[0], span[1])


def _check_order(sid: str, train: Span, eval_span: Span) -> None:
    """断言 train < eval（互不重叠；相邻由 `windows` 保证）。"""
    if not train[1] < eval_span[0]:
        raise SystemExit(
            f"[eval_unit] {sid}: train 段 {list(train)} 与 eval 段 {list(eval_span)} 重叠/未相邻")


__all__ = ["Span", "FOLD", "KINDS", "ROLES", "DEFAULT_MONTHS", "EvalUnit", "EvalUnitSet"]
