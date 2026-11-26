# -*- coding: utf-8 -*-
"""validation.tuning.split_plan：**数据集划分的唯一对外入口**（纯日期 + 段长计算，不读盘、不认策略）。

## 为什么有它

划分逻辑此前散在三处、能被三种方式调用。本模块把它们收口成**一个返回值** `SegmentPlan`：

| 构造器 | 段数 | 用途 |
|---|---|---|
| `by_ratio(days, ratio)` | 2（`train` + `eval`） | 定权/筛选内部切分（`s3.single_filter.split_ratio` / `s5.composite.split_ratio`）；`"6:2:2"` 的中间段并入 eval |
| `by_months(days, train_months, eval_months, role)` | 2 | **滚动折与终测的唯一口径**（与 `wfo.windows.month_spans` 同构） |
| `by_years(days, train_years, eval_years, role)` | 2 | 训练段内按年的 CV 诊断 / 折外确认 |
| `confirm(days, eval_years)` | 2 | 训练段尾部留一段折外确认（原 `three_way_plan`） |
| `fold_plan(fold, calendar)` | 2 | 一折的两段 + 预热归属（折窗口唯一算法在 `wfo.windows`） |

**两段（2026-11-23 起的唯一折范式）**：`train` + `eval`；`eval` 的角色由 `role`
（`valid` / `test`）承载，本模块只把角色原样记录到 `SegmentPlan.role`，不解释语义。

| 段 | 预热来源 | 有效评估区间 |
|---|---|---|
| train | 段内前 W 天（`WARMUP_IN_BLOCK`） | `train.days[W:]` |
| eval  | 训练段尾部 W 天（`WARMUP_PREV_TAIL`） | 整个 eval 段 |

W（预热交易日数）**不由本模块推导**——它依赖具体策略（因子域 = 入选因子的最大 lookback，
择时域 = 0），由调用方算好传入。

## 迁移口径

除本模块外，**任何地方都不许再直接调用 `validation.split.*` / `validation.wfo.windows.window`**
来「自己切一刀」。旧调用点应改为：

    from validation.tuning import split_plan as split_plan_mod
    plan = split_plan_mod.by_ratio(days, ratio, warmup, who="screen")
    train_eff = plan.eff_days("train")

**依赖红线**：本模块不得 import `equity_selection.multifactor.*` / `data.*` / `timings.*` /
`equity_selection.earnings_event.*` / `index.*`，也不得 import `validation.backtest.portfolio` / `facade`。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from validation import split as _split
from validation.wfo import windows as _windows
from validation.wfo.protocol import FoldWindow

Span = Tuple[str, str]

TRAIN = "train"
EVAL = "eval"
SEGMENT_NAMES = (TRAIN, EVAL)
ROLES = ("valid", "test")


# --------------------------------------------------------------------------- #
# 一、段
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Segment:
    """一个数据集段（交易日闭区间，升序）。

    `days`       该段交易日（原始窗口，含头部预热日）
    `warmup`     预热窗口（落在本段之前；训练段则是段内头部）
    `eff`        有效评估区间（训练段 = `days[W:]`，评估段 = `days`）
    """

    name: str
    days: List[str] = field(default_factory=list)
    warmup: List[str] = field(default_factory=list)
    eff: List[str] = field(default_factory=list)

    @property
    def present(self) -> bool:
        return bool(self.days)

    @property
    def n(self) -> int:
        return len(self.days)

    @property
    def range(self) -> Span:
        return (self.days[0], self.days[-1]) if self.days else ("", "")

    @property
    def eff_range(self) -> Span:
        return (self.eff[0], self.eff[-1]) if self.eff else ("", "")

    @property
    def warmup_range(self) -> Span:
        return (self.warmup[0], self.warmup[-1]) if self.warmup else ("", "")

    @property
    def years(self) -> List[str]:
        return sorted({str(day_text)[:4] for day_text in self.days})

    def effective(self, warm: int = 0) -> List[str]:
        """本段在「预热 W 天」下的有效评估区间（训练段扣头部，其余段整段）。"""
        w = max(int(warm or 0), 0)
        if self.name != TRAIN or w <= 0:
            return list(self.days)
        return list(self.days[w:])

    def available_warmup(self, warm: int = 0) -> List[str]:
        """本段能提供的预热天数（训练段 = 段内头部；其余段由 `SegmentPlan` 负责跨段取）。"""
        w = max(int(warm or 0), 0)
        return list(self.days[:w]) if w else []

    def describe(self) -> str:
        if not self.days:
            return f"{self.name}（无）"
        txt = f"{self.name} {self.days[0]}~{self.days[-1]}（{len(self.days)} 天）"
        if self.eff and len(self.eff) != len(self.days):
            txt += f"｜有效 {self.eff[0]}~{self.eff[-1]}（{len(self.eff)} 天）"
        return txt

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "days": list(self.days), "warmup": list(self.warmup),
                "eff": list(self.eff), "range": list(self.range),
                "years": self.years, "n": self.n}


# --------------------------------------------------------------------------- #
# 二、段计划（对外唯一返回值）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SegmentPlan:
    """一次划分的完整结果：两段（train + eval）+ 角色 + 预热归属 + 两段并集。

    也支持按 dict 取值（`plan["train_range"]` 等）：`as_dict()` 返回被委托函数原本的 dict。
    """

    role: str = ""
    warmup: int = 0
    train: Segment = field(default_factory=lambda: Segment(TRAIN))
    eval: Segment = field(default_factory=lambda: Segment(EVAL))
    panel_days: List[str] = field(default_factory=list)
    source: str = ""                      # by_ratio | by_years | confirm | fold
    ratio: Any = ""
    _raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    # ---- 取段 ----
    def segment(self, name: str) -> Optional[Segment]:
        key = str(name or "").strip().lower()
        if key == TRAIN:
            return self.train
        if key == EVAL:
            return self.eval
        raise SystemExit(
            f"[validation.tuning.split_plan] 未知段名 {name!r}（只有 {list(SEGMENT_NAMES)}；"
            f"旧三段名 valid/test 已随两段范式删除）")

    def days(self, name: str) -> List[str]:
        seg = self.segment(name)
        return list(seg.days) if seg is not None else []

    def eff_days(self, name: str) -> List[str]:
        seg = self.segment(name)
        return list(seg.eff) if seg is not None else []

    def range(self, name: str) -> Span:
        seg = self.segment(name)
        return seg.range if seg is not None else ("", "")

    def eff_range(self, name: str) -> Span:
        seg = self.segment(name)
        return seg.eff_range if seg is not None else ("", "")

    def warmup_range(self, name: str) -> Span:
        seg = self.segment(name)
        return seg.warmup_range if seg is not None else ("", "")

    # ---- 结构 ----
    @property
    def segments(self) -> List[Segment]:
        return [segment_item for segment_item in (self.train, self.eval)
                if segment_item is not None and segment_item.present]

    @property
    def names(self) -> Tuple[str, ...]:
        return SEGMENT_NAMES

    def describe(self) -> str:
        """一行可读摘要（日志 / 报告用）：段几何 + 预热来源。"""
        parts = [segment_item.describe() for segment_item in self.segments]
        if self.warmup:
            warm = [f"训练段内前 {self.warmup} 天"]
            if self.eval.warmup:
                warm.append(f"评估段预热取训练段尾部 "
                            f"{self.eval.warmup[0]}~{self.eval.warmup[-1]}")
            warm_txt = "预热 " + str(self.warmup) + " 天：" + "；".join(warm)
        else:
            warm_txt = "无预热"
        role_txt = f"｜role={self.role}" if self.role else ""
        return " / ".join(parts) + f"；{warm_txt}{role_txt}"

    def as_dict(self) -> Dict[str, Any]:
        """被委托函数原本返回的 dict（逐键一致，供 `plan_summary` 使用）。"""
        return dict(self._raw)

    def overridden(self, **kw: Any) -> "SegmentPlan":
        """覆盖若干原始键后返回新计划（例：折内把 `ratio` 换成折几何标签）。"""
        raw = self.as_dict()
        raw.update(kw)
        return _from_raw(raw, source=self.source, role=self.role)

    def summary(self) -> Dict[str, Any]:
        """JSON 友好的计划摘要（= `validation.split.plan_summary` 的等价物）。"""
        if self._raw:
            return _split.plan_summary(self._raw)
        return {"role": self.role, "split_ratio": str(self.ratio),
                "warmup_days": int(self.warmup),
                "train_range": list(self.train.range), "eval_range": list(self.eval.range)}

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]

    def __contains__(self, key: object) -> bool:
        return key in self.as_dict()

    def get(self, key: str, default: Any = None) -> Any:
        return self.as_dict().get(key, default)

    def __iter__(self) -> Iterator[str]:
        return iter(self.as_dict())


# --------------------------------------------------------------------------- #
# 三、构造：把 split.py 的切分形态包成同一个对象
# --------------------------------------------------------------------------- #
def _segment(name: str, days: Sequence[str], warm: Sequence[str], eff: Sequence[str]) -> Segment:
    return Segment(name=name, days=[str(day_text) for day_text in days],
                   warmup=[str(day_text) for day_text in (warm or ())],
                   eff=[str(day_text) for day_text in (eff or ())])


def _from_raw(raw: Dict[str, Any], *, source: str, role: str = "") -> SegmentPlan:
    """被委托函数的 dict → `SegmentPlan`（两段视图 + 保留原 dict）。

    比例切分（`split_plan`）返回 `train/valid/test` 三段时：`valid + test` 合并为 `eval`
    （连续、时间顺序），保证「定权内部的检验段」不丢数据。
    """
    raw = dict(raw or {})
    train_days = [str(day_text) for day_text in (raw.get("train_days") or ())]
    if "eval_days" in raw:
        eval_days = [str(day_text) for day_text in (raw.get("eval_days") or ())]
    else:
        eval_days = ([str(day_text) for day_text in (raw.get("valid_days") or ())]
                     + [str(day_text) for day_text in (raw.get("test_days") or ())])
    eval_warm_key = "eval_warmup_days" if "eval_warmup_days" in raw else "test_warmup_days"
    train_eff = [str(day_text) for day_text in (raw.get("train_eff_days") or train_days)]
    train = _segment(TRAIN, train_days, raw.get("train_warmup_days") or (), train_eff)
    eval_seg = _segment(EVAL, eval_days, raw.get(eval_warm_key) or (), eval_days)
    return SegmentPlan(role=str(role or raw.get("role") or ""),
                       warmup=int(raw.get("warmup") or 0),
                       train=train, eval=eval_seg,
                       panel_days=[str(day_text) for day_text in (raw.get("panel_days") or ())],
                       source=source, ratio=raw.get("ratio", ""), _raw=raw)


def by_ratio(trade_days: Sequence[str], split_ratio: Any, warmup: int = 0,
             who: str = "") -> SegmentPlan:
    """按自然年**比例**切（委托 `validation.split.split_plan`）。

    `split_ratio` 支持 `"7:3"` / 数字 `0.7`（两段）与 `"6:2:2"`（三段：`valid + test`
    合并为 `eval`）。它是**定权/筛选内部切分**，不是滚动折。
    """
    raw = _split.split_plan(trade_days, split_ratio, warmup, who=who)
    return _from_raw(raw, source="by_ratio")


def by_months(trade_days: Sequence[str], train_months: Optional[int], eval_months: int,
              warmup: int = 0, who: str = "", role: str = "test") -> SegmentPlan:
    """按**月数**、轴末端锚定切两段（委托 `validation.split.split_plan_by_months`）。

    这是滚动折与终测的口径（与 `wfo.windows.month_spans` 同构）。
    `train_months=None` = 扩窗（轴起点到 eval 之前全部月份）。
    """
    raw = _split.split_plan_by_months(trade_days, train_months, eval_months,
                                      warmup, who=who, role=role)
    return _from_raw(raw, source="by_months", role=role)


def by_years(trade_days: Sequence[str], train_years: Optional[int], eval_years: int = 1,
             warmup: int = 0, who: str = "", role: str = "test") -> SegmentPlan:
    """按**年数**、轴末端锚定切两段（委托 `validation.split.split_plan_by_years`）。

    **不是**滚动折的口径（那是 `by_months`）：本函数服务训练段内的按年折外确认 /
    滚动 CV 诊断。`train_years=None` = 扩窗。
    """
    raw = _split.split_plan_by_years(trade_days, train_years, eval_years,
                                     warmup, who=who, role=role)
    return _from_raw(raw, source="by_years", role=role)


def confirm(trade_days: Sequence[str], eval_years: int = 1, warmup: int = 0,
            who: str = "confirm") -> SegmentPlan:
    """在给定区间**尾部**再留 `eval_years` 年作评估窗（委托 `split.tail_holdout_plan`）。

    ⚠️ 这是「训练段内部再切一段折外确认」，`eval_years` 之外的部分全是训练段。
    `role="valid"`（它参与训练期的判断，不是终测）。
    """
    raw = _split.tail_holdout_plan(trade_days, eval_years=eval_years, warmup=warmup, who=who)
    return _from_raw(raw, source="confirm", role="valid")


def fold_plan(fold: FoldWindow, calendar: Sequence[str], warmup: int = 0,
              who: str = "") -> SegmentPlan:
    """一折的两段计划（折窗口唯一算法在 `validation.wfo.windows`，本函数只补预热归属）。

    折几何与 `by_months` 完全同构：`eval = 折评估窗`、`train = 之前 train_months 个月`，
    因此直接委托 `split_plan_by_months`，**不另写一套切分**——差异只在传进来的日期轴
    是「本折训练起点 ~ 本折评估终点」。
    """
    cal = [str(day_text) for day_text in (calendar or ())]
    ty, ey = (int(month_val) for month_val in (fold.months or (36, 12)))
    lo = str(fold.train[0])
    hi = str(fold.eval[1])
    # 扩窗：折窗口 train 的实际跨度（月）> 声明的 ty ⇒ 走 `train_months=None`（扩窗分支），
    # 否则按固定 ty 月重切、与折窗口不一致而误判为「内部错误」。
    _tr_span = len({str(day_text)[:6] for day_text in cal
                    if str(fold.train[0]) <= str(day_text) <= str(fold.train[1])})
    if _tr_span > ty:
        ty = None
    tag = f"[{who}] " if who else ""
    # 末折评估窗已被 `wfo.windows` 按数据末端裁短：以**折窗口实际的月数**为准。
    eval_months_real = len({str(day_text)[:6] for day_text in cal
                            if str(fold.eval[0]) <= str(day_text) <= str(fold.eval[1])})
    if eval_months_real:
        ey = eval_months_real
    days = _windows.days_between(cal, lo, hi)
    if not days:
        raise SystemExit(
            f"[validation.tuning.split_plan] 折 {fold.label} 区间 {lo}~{hi} 没有交易日")
    raw = _split.split_plan_by_months(days, ty, ey, warmup, who=who or fold.label,
                                      role=fold.role)
    plan = _from_raw(raw, source="fold", role=fold.role)
    for name, span in ((TRAIN, fold.train), (EVAL, fold.eval)):
        got = plan.range(name)
        if got != (str(span[0]), str(span[1])):
            raise SystemExit(
                f"{tag}折 {fold.label} 内部错误：{name} 段切出 {got}，"
                f"与折窗口 {tuple(span)} 不一致")
    return plan


def fold_plans(folds: Sequence[FoldWindow], calendar: Sequence[str], warmup: int = 0,
               whose: str = "") -> Dict[int, SegmentPlan]:
    """一批折 → `{折月: SegmentPlan}`（日志/校验用；不改变折清单本身）。"""
    return {int(fold_item.month): fold_plan(fold_item, calendar, warmup, who=whose)
            for fold_item in folds}


# --------------------------------------------------------------------------- #
# 四、读法
# --------------------------------------------------------------------------- #
def summary_of(plan: Any) -> Optional[Dict[str, Any]]:
    """`SegmentPlan` / None → JSON 友好的计划摘要（None → None）。"""
    if plan is None:
        return None
    if isinstance(plan, SegmentPlan):
        return plan.summary()
    return _split.plan_summary(dict(plan))


def describe_of(plan: Any) -> str:
    """`SegmentPlan` / dict → 一行可读摘要（日志用）。"""
    if isinstance(plan, SegmentPlan):
        return plan.describe()
    return _split.describe(dict(plan))


def eff_days_of(plan: Any, name: str) -> List[str]:
    """段有效交易日（扣掉训练段头部预热）：`SegmentPlan` / dict 都认。"""
    if isinstance(plan, SegmentPlan):
        return plan.eff_days(name)
    return [str(day_text) for day_text in ((plan or {}).get(f"{name}_eff_days") or ())]


def days_of(plan: Any, name: str) -> List[str]:
    """段交易日：`SegmentPlan` / dict 都认（dict 走 `f"{name}_days"` 键）。"""
    if isinstance(plan, SegmentPlan):
        return plan.days(name)
    return [str(day_text) for day_text in ((plan or {}).get(f"{name}_days") or ())]


__all__ = ["Span", "TRAIN", "EVAL", "SEGMENT_NAMES", "ROLES", "Segment", "SegmentPlan",
           "by_ratio", "by_months", "by_years", "confirm", "fold_plan", "fold_plans",
           "summary_of", "describe_of", "days_of", "eff_days_of"]
