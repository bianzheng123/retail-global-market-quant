# -*- coding: utf-8 -*-
"""validation.tuning.loop：**折循环的唯一实现**（逐折执行 / 断点续跑 / 失败隔离 / 样本外汇总）。

## 一折干什么（三段行为由 `validation.tuning.method.SegmentMethod` 声明）

    plan   = validation.tuning.split_plan.fold_plan(fold, 日历, W)      # 划分：唯一入口
    fitted = method.fit_train(plan.train)                         # 训练段：只拟合
    chosen = method.select_valid(fitted, plan.valid)              # 验证段：只在候选里挑
    result = method.evaluate_test(chosen, plan.test)              # 测试段：只评估一次
    save_fold(result)                                             # 落盘（schema 不一致即重跑）

本模块**只做编排**：不 import 任何策略域模块，不认识因子/择时/持仓数。
与 `validation.wfo.runner` 的分工：runner 负责「逐折串行 + 全轴装配 + 失败隔离 + 断点续跑」，
本模块把三段钩子包成 runner 认的 `run_fold`，并把折窗口换成 `plan.fold_plan`（含预热归属）。

## 日志（不读代码就能确认划分正确）

开跑前打印一次三段行为表与折几何；每折打印 `SegmentPlan.describe()`（段区间 + 预热来源）。

## 断点续跑

沿用 `validation/wfo/protocol.py` 的落盘契约：`<out>/folds/fold<YYYYMM>/fold.json`。
`schema` 由调用方给（策略域的 `constants.py`）；**改口径必须升版**，否则旧折产物会被误复用，
得到半新半旧的结果。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from validation.tuning import split_plan as plan_mod
from validation.tuning.method import SegmentMethod
from validation.wfo import protocol, report as wfo_report, runner
from validation.wfo.protocol import FoldResult, FoldWindow, WfoContext


# --------------------------------------------------------------------------- #
# 一、把三段钩子包成 runner 的单折执行体
# --------------------------------------------------------------------------- #
class _PhaseRunner:
    """`WfoMethod` 适配器：`run_fold` = `fit_train → select_valid → evaluate_test`。"""

    def __init__(self, method: SegmentMethod, calendar: Sequence[str], warmup: int,
                 verbose: bool = True) -> None:
        self.method = method
        self.calendar = [str(trade_date) for trade_date in (calendar or ())]
        self.warmup = int(warmup or 0)
        self.verbose = bool(verbose)
        self.name = getattr(method, "name", "") or method.__class__.__name__
        #: 每折的计划与预热（供汇总/报表用）
        self.plans: Dict[int, plan_mod.SegmentPlan] = {}

    # ---- 数据装配（完全委托策略）----
    def fold_window(self, year: int, fold_spec: Any) -> FoldWindow:
        return self.method.fold_window(year, fold_spec)

    def prepare(self, axis: Sequence[str]) -> Any:
        return self.method.prepare(axis)

    def fold_data(self, shared: Any, fold: FoldWindow) -> Any:
        return self.method.fold_data(shared, fold)

    # ---- 一折：两段，按 role 分派 ----
    def run_fold(self, fold: FoldWindow, fold_data: Any, ctx: WfoContext) -> FoldResult:
        t0 = time.time()
        plan = plan_mod.fold_plan(fold, self.calendar, self.warmup, who=self.name)
        self.plans[int(fold.month)] = plan
        if self.verbose:
            print(f"\n[{self.name}] ===== {fold.label} =====", flush=True)
            print(f"[{self.name}] {plan.describe()}", flush=True)

        segments = {"train": list(plan.range(plan_mod.TRAIN)),
                    "eval": list(plan.range(plan_mod.EVAL)),
                    "role": str(fold.role)}

        # ⓪ 折太短 → 跳过（记 skipped，不算失败；不产生曲线）
        reason = self.method.skip_fold(plan)
        if reason:
            print(f"[{self.name}] {fold.label} 跳过：{reason}", flush=True)
            return FoldResult(window=fold, curves={},
                              picks={"skipped": True, "reason": str(reason)},
                              extra={"schema": ctx.schema, "skipped": True,
                                     "reason": str(reason), "month": int(fold.month),
                                     "segments": segments})

        # ① 训练段：只拟合
        fitted = self.method.fit_train(plan.train)
        warm = int(self.method.warmup_report() or 0)
        if not (0 <= warm < max(len(plan.train.days), 1)):
            raise SystemExit(
                f"[{self.name}] {fold.label}：fit_train 回报的预热 {warm} 天越界"
                f"（训练段 {len(plan.train.days)} 天）；预热必须 0 ≤ W < 段长")
        if warm != plan.warmup:
            # W 由策略在实际入选集合上算出，可能小于切段时的估计值；以实际值为准记日志
            print(f"[{self.name}] {fold.label}：预热 {plan.warmup} → 实际 {warm} 天"
                  f"（有效训练区间 {len(plan.train.effective(warm))} 天）", flush=True)

        # ② 评估段：`valid` = 参与选参（训练期）；`test` = 选参在训练段、评估段只评一次
        trace = dict(segments, train_eff=list(plan.train.eff_range), warmup=int(warm),
                     warmup_source=plan.as_dict().get("warmup_source"))
        if fold.role == "valid":
            chosen = self.method.select_valid(fitted, plan.eval)
            picks = {key: value for key, value in chosen.items() if key != "fit"}
            print(f"[{self.name}] {fold.label} 评估段 role=valid：只产出选参结果"
                  "（训练期不产生任何测试曲线；终测由 test_model.py 重训后执行）", flush=True)
            return FoldResult(window=fold, curves={}, picks=picks,
                              extra={"schema": ctx.schema, "month": int(fold.month),
                                     "role": "valid", "segments": trace,
                                     "warmup_days": int(warm),
                                     "secs": round(time.time() - t0, 1)})

        chosen = self.method.select_valid(fitted, None)
        result = self.method.evaluate_test(chosen, plan.eval)
        if not isinstance(result, FoldResult):
            raise SystemExit(
                f"[{self.name}] {fold.label}：evaluate_test 必须返回 FoldResult，"
                f"得到 {type(result).__name__}")
        if int(result.window.month) != int(fold.month):
            raise SystemExit(
                f"[{self.name}] {fold.label}：evaluate_test 返回的窗口是 "
                f"{result.window.label}，与当前折 {fold.label} 不一致（评估段只评估一次）")

        # ---- 溯源信息（段几何 + 预热 + 耗时）----
        extra = dict(result.extra or {})
        extra.setdefault("segments", trace)
        extra.setdefault("warmup_days", int(warm))
        extra.setdefault("secs", round(time.time() - t0, 1))
        result.extra = extra
        return result


# --------------------------------------------------------------------------- #
# 二、入口
# --------------------------------------------------------------------------- #
def run_folds(method: SegmentMethod, ctx: WfoContext,
              months: Optional[Sequence[int]] = None,
              calendar: Optional[Sequence[str]] = None,
              warmup: Optional[int] = None,
              verbose: bool = True) -> Tuple[Dict[int, FoldResult], List[int]]:
    """跑一批折：`({折月: FoldResult}, 失败折月列表)`。

    `calendar` 缺省取 `method.calendar()`（策略提供，validation 不读盘）。
    `warmup` 缺省取 `method.plan_warmup()`（切段前的预估预热天数）。
    `ctx.schema` 建议由策略域给（产物口径变了必须升版）。
    """
    cal = [str(trade_date) for trade_date in (calendar if calendar is not None else method.calendar())]
    if not cal:
        raise SystemExit(f"[{getattr(method, 'name', '') or 'loop'}] 未提供交易日历"
                         "（method.calendar() 或 loop.run(calendar=...)）")
    warm = int(method.plan_warmup() if warmup is None else warmup)
    adapter = _PhaseRunner(method, cal, warm, verbose=verbose)
    if verbose:
        print(method.behavior_table(), flush=True)

    results, fails = runner.run_folds(adapter, ctx, months=months)
    # 失败折也要留痕（不然「跑了几折、哪折挂了」只能翻日志）
    if fails and verbose:
        print(f"[{getattr(method, 'name', '') or 'loop'}] ❌ 失败 {len(fails)} 折：{fails}",
              flush=True)
    return results, fails


def plans_of(method: SegmentMethod, ctx: WfoContext,
             months: Optional[Sequence[int]] = None,
             calendar: Optional[Sequence[str]] = None) -> Dict[int, plan_mod.SegmentPlan]:
    """只看划分（不跑回测）：`{折月: SegmentPlan}`，用于开跑前核对段几何。"""
    cal = [str(trade_date) for trade_date in (calendar if calendar is not None else method.calendar())]
    spec = ctx.spec
    fold_months = [int(month_num) for month_num in
                   (months if months is not None else spec.resolve_months())]
    warm = int(method.plan_warmup())
    out: Dict[int, plan_mod.SegmentPlan] = {}
    for month_num in fold_months:
        fold = method.fold_window(month_num, spec)
        out[month_num] = plan_mod.fold_plan(fold, cal, warm, who=getattr(method, "name", ""))
    return out


# --------------------------------------------------------------------------- #
# 三、样本外汇总（薄包装：重叠日去重规则只在 wfo.report 里实现一次）
# --------------------------------------------------------------------------- #
def concat_oos(results: Sequence[FoldResult], vid: str) -> Tuple[pd.Series, int]:
    """按折月拼接某条曲线的测试段日收益（重叠日先到先占），返回 `(序列, 重叠日数)`。"""
    return wfo_report.concat_oos(list(results), str(vid))


def summary(results: Sequence[FoldResult], out_dir: str, vids: Sequence[str],
            min_annual: Optional[float] = None, bench: Optional[pd.Series] = None) -> dict:
    """样本外汇总表（`summary.csv` / `yearly.csv` 的写入方在 `wfo.report`）。"""
    return wfo_report.write_summary(list(results), str(out_dir), vids=list(vids),
                                    min_annual=min_annual, bench=bench)


__all__ = ["run_folds", "plans_of", "concat_oos", "summary", "FoldResult", "WfoContext"]
