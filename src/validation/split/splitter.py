# -*- coding: utf-8 -*-
"""validation.split.splitter：**数据集切分**（训练流程第二段）——`DataSplitter`。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: validation/split/splitter.py

## 这个类只做三件事

```python
dt = DataSplitter(train_doc["validation"], calendar, start=..., end=..., out_dir=result_dir)
plan    = dt.parse()          # 读 validation → 二分 / 三分；折年份（按步长派生）
samples = dt.samples(plan)    # 编样本册（不执行）
result  = dt.split(strategy)  # 逐样本：fit(sample, view) → inference(sample, view)，落盘 / 断点 / 失败隔离
```

## `validation` 块怎么被读（唯一判据）

| 参数 | 决定 |
|---|---|
| `split.{train_months,eval_months}` | 每折训练窗 / 评估窗月数（两段，都 ≥1） |
| `eval_role` | 评估段角色（`valid` / `test`，必填） |
| `fold_stride_months` | **折月步长**（缺省 12 = 每年同一月滚）；折数由 `start_month + k×步长` 派生 |

折几何一律由 `validation.wfo.windows::window` 派生（唯一实现），预热归属由
`validation.tuning.split_plan::fold_plan` 补（唯一实现）——本类**不重写任何切分算法**。

## 一折干什么

    seg = fold_plan(sample, calendar, warmup)      # 三段 + 预热归属
    太短 → 记 skipped（不算失败，不产曲线）
    已有同 schema 产物 → 复用（断点续跑）
    model = strategy.train(seg.train, seg.valid)   # 只看训练段（+验证段定档）
    out   = strategy.inference(model, seg.test)    # 测试段只前向一次
    落盘 <out>/folds/fold<YYYYMM>/fold.json        # 契约沿用 validation.wfo.protocol

单样本失败只记 `fails`、不打断整轮（WFO 最贵的坑是「一折崩了整轮白跑」）；
样本之间**串行**（折内并行仍只有策略自己的进程池，不在此新建并行层）。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from validation.eval_unit import FOLD, EvalUnit, EvalUnitSet
from validation.tuning import split_plan as plan_mod
from validation.wfo import protocol, windows
from validation.wfo.protocol import FoldResult
from validation.wfo.window_spec import fold_spec_of_axis

Span = Tuple[str, str]

#: 折产物 schema 的缺省值（切分口径变了必须升版，见 `DataSplitter.__init__`）
DEFAULT_SCHEMA = "split_m1"


# --------------------------------------------------------------------------- #
# 一、切分计划（`parse()` 的返回值）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SplitPlan:
    """一次切分的几何（只描述，不执行）。两段 + 评估角色（2026-11-23 起）。"""

    eval_role: str                  # valid（训练期选参）| test（终测只评估）
    train_months: int
    eval_months: int
    start_month: int
    end_month: int
    stride_months: int = 12
    fold_months: Tuple[int, ...] = ()

    def describe(self) -> str:
        folds = (f"{self.fold_months[0]}~{self.fold_months[-1]}，共 {len(self.fold_months)} 折"
                 if self.fold_months else "无折")
        return (f"两段滚动（步长 {self.stride_months}m，role={self.eval_role}）｜"
                f"train {self.train_months}m → eval {self.eval_months}m｜折月 {folds}"
                f"｜轴 {self.start_month}~{self.end_month}")

    def to_dict(self) -> Dict[str, Any]:
        return {"eval_role": self.eval_role,
                "train_months": int(self.train_months), "eval_months": int(self.eval_months),
                "start_month": int(self.start_month), "end_month": int(self.end_month),
                "stride_months": int(self.stride_months),
                "fold_months": [int(month_val) for month_val in self.fold_months]}


# --------------------------------------------------------------------------- #
# 二、切分结果
# --------------------------------------------------------------------------- #
@dataclass
class SplitResult:
    """一次切分的执行结果：逐样本结果 + 失败清单 + 跳过原因。"""

    plan: SplitPlan
    samples: EvalUnitSet
    results: Dict[str, FoldResult] = field(default_factory=dict)
    fails: List[str] = field(default_factory=list)
    skipped: Dict[str, str] = field(default_factory=dict)

    # ---- 取用 ----
    def ids(self) -> List[str]:
        return [sample_item.id for sample_item in self.samples]

    def ok_ids(self) -> List[str]:
        """真正产出了曲线的样本（跳过 / 失败的除外）。"""
        return [i for i, result_item in self.results.items()
                if i not in self.skipped and not (result_item.extra or {}).get("skipped")]

    def vids(self) -> List[str]:
        """样本结果里出现过的曲线名（如 `ret`），按首次出现顺序。"""
        seen: List[str] = []
        for result_item in self.results.values():
            for value in (result_item.curves or {}):
                if str(value) not in seen:
                    seen.append(str(value))
        return seen

    def oos(self, vid: str = "ret") -> Tuple[pd.Series, int]:
        """样本外拼接（先到先占；返回 `(日收益序列, 重叠日数)`）。"""
        from validation.wfo import report as wfo_report

        return wfo_report.concat_oos(list(self.results.values()), str(vid))

    def describe(self) -> str:
        return (f"{len(self.results)}/{len(self.samples)} 个折有结果"
                f"（跳过 {len(self.skipped)}、失败 {len(self.fails)}）")


# --------------------------------------------------------------------------- #
# 三、执行器
# --------------------------------------------------------------------------- #
class DataSplitter:
    """读 `validation` → 编样本册 → 逐样本调 `Strategy.train()/inference()`。

    参数
    ----
    validation_cfg : `train.yaml` 的 `validation` 块（`{split: {train_months, eval_months}, eval_role, fold_stride_months}`）
    calendar       : 交易日历（升序 `YYYYMMDD`；由 `RawDataCollector.calendar()` 提供）
    start / end    : 数据轴（来自配置的 `stock_candidates.start/end`；缺省用日历首尾）
    out_dir        : 折产物根目录（= `result_dir`，落 `folds/<sample.id>/fold.json`）；
                     `None` = 不落盘（内存跑，无断点）
    schema         : 折产物口径版本；**改切分口径必须升版**，否则旧折被误复用
    warmup         : 预热交易日数（切段前预估；策略内部实际 W 可更小）
    min_train_days / min_test_days : 段长门槛，不足记 skipped（不算失败）
    force          : 忽略已有折产物，全部重跑
    """

    def __init__(self, validation_cfg: Mapping[str, Any], calendar: Sequence[str], *,
                 start: Optional[str] = None, end: Optional[str] = None,
                 out_dir: Optional[str] = None, schema: str = DEFAULT_SCHEMA,
                 warmup: int = 0, min_train_days: int = 0, min_test_days: int = 0,
                 force: bool = False, verbose: bool = True) -> None:
        self.validation_cfg = dict(validation_cfg or {})
        cal = [str(day_text).replace("-", "") for day_text in (calendar or ())]
        if not cal:
            raise SystemExit(
                "[split] 交易日历为空：先跑 RawDataCollector.calendar()（读 TRADE_CAL）或显式传入")
        self.calendar: List[str] = cal
        self.start = _day(start)
        self.end = _day(end)
        self.out_dir = os.path.abspath(str(out_dir)) if out_dir else None
        self.schema = str(schema or DEFAULT_SCHEMA)
        self.warmup = max(int(warmup or 0), 0)
        self.min_train_days = max(int(min_train_days or 0), 0)
        self.min_test_days = max(int(min_test_days or 0), 0)
        self.force = bool(force)
        self.verbose = bool(verbose)

    # ------------------------------------------------------------------ #
    # ① 解析
    # ------------------------------------------------------------------ #
    def parse(self) -> SplitPlan:
        """读 `validation` → `SplitPlan`（两段；折月按 `fold_stride_months` 派生）。"""
        raw_value = dict(self.validation_cfg or {})
        split_cfg = dict(raw_value.get("split") or {})
        if not split_cfg:
            raise SystemExit(
                "[split] 缺 `validation.split`：必须显式声明折几何，例如\n"
                "    validation:\n"
                "      fold_stride_months: 12        # 折月步长（12 = 每年同一月滚）\n"
                "      eval_role: valid              # valid（训练期选参）/ test（终测只评估）\n"
                "      split: {train_months: 36, eval_months: 12}")
        ty = int(split_cfg.get("train_months", 36))
        ey = int(split_cfg.get("eval_months", 12))
        if ty < 1 or ey < 1:
            raise SystemExit(
                f"[split] validation.split 的 train_months/eval_months 必须 ≥1（得到 {ty}/{ey}）")
        role = str(raw_value.get("eval_role") or "").strip().lower()
        if role not in ("valid", "test"):
            raise SystemExit(
                f"[split] validation.eval_role 必须是 valid / test 且**必填**，得到 {raw_value.get('eval_role')!r}")
        stride = int(raw_value.get("fold_stride_months", 12) or 12)

        sy_axis, ey_axis = self._axis_months()
        # 首个可跑折 = 轴起点月 + train + eval − 1（训练窗起点恰好等于轴起点）；
        # 公式只写在 `window_spec.fold_spec_of_axis`（与各策略线回测入口同一份）。
        spec = fold_spec_of_axis(sy_axis, max(ey_axis, sy_axis), train_months=ty,
                                 eval_months=ey, eval_role=role, stride_months=stride,
                                 expanding=bool(split_cfg.get("train_months") is None))
        months = tuple(int(month_val) for month_val in spec.resolve_months())
        if not months:
            raise SystemExit(
                f"[split] 折月为空：轴 {sy_axis}~{ey_axis} 装不下 train {ty} + eval {ey}"
                f"（首个可跑折 = {spec.start_month}）；"
                f"请拉长 stock_candidates.start~end 或减小月数")
        return SplitPlan(eval_role=role, train_months=ty, eval_months=ey,
                         start_month=sy_axis, end_month=ey_axis,
                         stride_months=stride, fold_months=months)

    # ------------------------------------------------------------------ #
    # ② 编样本册
    # ------------------------------------------------------------------ #
    def samples(self, plan: Optional[SplitPlan] = None) -> EvalUnitSet:
        """`SplitPlan` → `EvalUnitSet`（只编册，不执行、不读盘）。"""
        plan = plan or self.parse()
        out: List[EvalUnit] = []
        for month_val in plan.fold_months:
            win = windows.window(int(month_val), self.calendar, plan.train_months,
                                 plan.eval_months)
            out.append(EvalUnit(
                id=f"fold{int(month_val)}", kind=FOLD,
                train=win["train"], eval=win["eval"], role=plan.eval_role,
                months=(plan.train_months, plan.eval_months),
                meta={"month": int(month_val), "source": "wfo"}))
        return EvalUnitSet(out, label=f"rolling/{plan.eval_role}")

    # ------------------------------------------------------------------ #
    # ③ 执行
    # ------------------------------------------------------------------ #
    def split(self, strategy: Any) -> SplitResult:
        """逐样本执行：跳过判定 → 断点命中 → `fit()` → `inference()` → 落盘。"""
        from structs.strategy import check_strategy

        who = check_strategy(strategy)
        plan = self.parse()
        samples = self.samples(plan)
        print(f"[split:{who}] {plan.describe()}", flush=True)
        print(f"[split:{who}] {samples.describe()}", flush=True)
        if self.verbose:
            for line in samples.describe_lines():
                print(f"[split:{who}]   {line}", flush=True)

        result_item = SplitResult(plan=plan, samples=samples)
        for sample in samples:
            cached = self._resume(sample)
            if cached is not None:
                result_item.results[sample.id] = cached
                print(f"[split:{who}] {sample.id} 已有同口径产物（schema={self.schema}），复用",
                      flush=True)
                continue

            seg = plan_mod.fold_plan(sample.to_fold_window(), self.calendar, self.warmup, who=who)
            reason = self._skip_reason(seg)
            if reason:
                skipped = FoldResult(
                    window=sample.to_fold_window(),
                    picks={"skipped": True, "reason": str(reason)},
                    extra={"skipped": True, "reason": str(reason),
                           "segments": _segments_of(seg), "month": int(sample.month)})
                result_item.results[sample.id] = skipped
                result_item.skipped[sample.id] = str(reason)
                self._save(sample, skipped)
                print(f"[split:{who}] {sample.id} 跳过：{reason}", flush=True)
                continue

            print(f"\n[split:{who}] ===== {sample.id} =====", flush=True)
            print(f"[split:{who}] {seg.describe()}", flush=True)
            t0 = time.time()
            try:
                strategy.fit(sample, seg)
                value = strategy.inference(sample, seg)
                out = _as_result(value, sample)
            except SystemExit as exc:
                result_item.fails.append(sample.id)
                print(f"[split:{who}] ❌ {sample.id} 失败：{exc}", flush=True)
            except Exception as exc:                       # noqa: BLE001 单样本隔离
                result_item.fails.append(sample.id)
                if os.environ.get("SPLIT_TRACEBACK"):
                    import traceback
                    traceback.print_exc()
                print(f"[split:{who}] ❌ {sample.id} 异常 {type(exc).__name__}: {exc}", flush=True)
            else:
                result_item.results[sample.id] = out
                self._save(sample, out)
                print(f"[split:{who}] ✅ {sample.id} 完成 {time.time() - t0:.1f}s", flush=True)

        print(f"[split:{who}] {result_item.describe()}", flush=True)
        if result_item.fails:
            print(f"[split:{who}] ❌ 失败样本 {result_item.fails}", flush=True)
        return result_item

    # ------------------------------------------------------------------ #
    # 断点续跑
    # ------------------------------------------------------------------ #
    def _resume(self, sample: EvalUnit) -> Optional[FoldResult]:
        """同 schema 的折产物存在即复用（断点续跑）；`out_dir=None` 或 `force=True` 时总返回 None。"""
        if not self.out_dir or self.force:
            return None
        fdir = protocol.fold_dir_of(self.out_dir, sample.to_fold_window())
        return protocol.load_fold(fdir, self.schema)

    def _save(self, sample: EvalUnit, result: FoldResult) -> None:
        """落盘（失败只告警，不影响本轮结果；下次会重跑该样本）。"""
        if not self.out_dir:
            return
        fdir = protocol.fold_dir_of(self.out_dir, sample.to_fold_window())
        try:
            protocol.save_fold(result, fdir, self.schema)
        except OSError as exc:
            print(f"[split] ⚠️ {sample.id} 产物落盘失败（不影响结果）：{exc}", flush=True)

    def _skip_reason(self, seg: Any) -> Optional[str]:
        """段长门槛：训练段 / 评估段不足 → 跳过原因（不像失败那样中断）。"""
        if self.min_train_days and len(seg.train.days) < self.min_train_days:
            return (f"训练段 {len(seg.train.days)} 天 < 门槛 {self.min_train_days} 天")
        if self.min_test_days and len(seg.eval.days) < self.min_test_days:
            return (f"评估段 {len(seg.eval.days)} 天 < 门槛 {self.min_test_days} 天")
        return None

    # ------------------------------------------------------------------ #
    # 轴
    # ------------------------------------------------------------------ #
    def _axis(self) -> Span:
        """数据轴 `(起, 止)`：配置给了就用配置，否则用日历首尾。"""
        lo = self.start or self.calendar[0]
        hi = self.end or self.calendar[-1]
        return (lo, hi)

    def _axis_months(self) -> Tuple[int, int]:
        lo, hi = self._axis()
        return (int(str(lo)[:6]), int(str(hi)[:6]))

    def describe(self) -> str:
        try:
            return self.parse().describe()
        except SystemExit as exc:
            return f"切分参数不可用：{exc}"


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _day(value: Any) -> Optional[str]:
    """`2021-01-04` / `20210104` / `now` / None → `YYYYMMDD`（`now` / None → None）。"""
    if value in (None, "", "null"):
        return None
    txt = str(value).strip().lower()
    if txt in ("now", "today"):
        return None
    return txt.replace("-", "")[:8]


def _segments_of(seg: Any) -> Dict[str, Any]:
    """`SegmentPlan` → 折产物 `extra.segments`（诊断用，两段 + 角色）。"""
    return {"train": list(seg.range("train")),
            "eval": list(seg.range("eval")),
            "role": str(seg.role),
            "train_eff": list(seg.train.eff_range),
            "warmup": int(seg.warmup),
            "warmup_source": seg.as_dict().get("warmup_source")}


def _as_result(value: Any, sample: EvalUnit) -> FoldResult:
    """策略 `inference()` 的返回值 → `FoldResult`（折产物契约的唯一形状）。

    允许两种：`FoldResult` 原样、或 `{curves, metrics, picks, extra}` 四键 dict
    （其余键并进 `extra`，不静默丢弃）。
    """
    win = sample.to_fold_window()
    if isinstance(value, FoldResult):
        if value.window is None:
            value.window = win
        return value
    if value is None:
        return FoldResult(window=win)
    if isinstance(value, dict):
        known = {"curves", "metrics", "picks", "extra"}
        extra = dict(value.get("extra") or {})
        extra.update({k: value for k, value in value.items() if k not in known})
        return FoldResult(window=win,
                          curves=dict(value.get("curves") or {}),
                          metrics=dict(value.get("metrics") or {}),
                          picks=dict(value.get("picks") or {}),
                          extra=extra)
    raise SystemExit(
        f"[split] {sample.id}: Strategy.inference() 必须返回 FoldResult 或 "
        f"{{curves, metrics, picks, extra}} dict，得到 {type(value).__name__}"
        "（契约见 structs/strategy/strategy.py）")


__all__ = ["Span", "DEFAULT_SCHEMA", "SplitPlan", "SplitResult", "DataSplitter"]
