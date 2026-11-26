# -*- coding: utf-8 -*-
"""timings.s4_group_filter.group_filtering：**第 4 阶段编排（组合筛查 ⑤~⑥）+ 六步漏斗汇总**。

本阶段接在 `s3_single_filter.screening.apply_single_filter` 之后（后者跑完 ①~④ 并交出
`ctx`），只做共线 / 增量（FMB），产出 `passed` 与逐实例判定列。
**阶段单向依赖（s4 → s3）**，反向不行。

入参 `ctx` 就是 s3 的返回值（`labels` / `icir` / `panel`）——两步由
`index/study.py` 的 `step3_single_filter` / `step4_group_filter` 分别调用，
不存在「一次跑完」的组合入口。
`FUNNEL_STEPS` / `describe_funnel` 是控制台与报告共用的漏斗展示语义。
**2026-11-16：原 ⑦「折外确认」（`confirm_gate`）整步删除**——与选股侧同步，
组合层面的泛化证据统一由滚动样本外净值给出。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from timings.s4_group_filter.collinearity import collinearity_gate
from timings.s4_group_filter.fama_macbeth_filter import fama_macbeth_gate

#: 本阶段关键步骤（顺序即执行顺序）。timings 不落 `result/` 分步编号产物，
#: 因此没有选股侧 `artifacts.STAGE_STEPS` 那样的绑定；步号只用于日志与追溯。
STEPS: tuple[tuple[int, str, str], ...] = (
    (1, "collinearity", "⑤共线（相关 + 成组 VIF）"),
    (2, "fama_macbeth_filter", "⑥Fama–MacBeth 筛选"),
)


def _guard_steps() -> None:
    """import 期自检：步号必须 1..N 连续，且与 `FUNNEL_STEPS` 的第 ⑤~⑥ 段一一对应。"""
    orders = [n for n, _, _ in STEPS]
    if orders != list(range(1, len(STEPS) + 1)):
        raise SystemExit(f"[timings.s4] STEPS 步号必须 1..{len(STEPS)} 连续：{orders}")
    if len(FUNNEL_STEPS) != len(STEPS) + 4:
        raise SystemExit(
            f"[timings.s4] FUNNEL_STEPS 应有 4 段(①~④) + {len(STEPS)} 段(⑤~⑥)，"
            f"实际 {len(FUNNEL_STEPS)}")


#: 漏斗展示顺序（判定列 → 简称）；`ic_pass` 是第 ① 步（IC 粗筛）。
FUNNEL_STEPS = (("ic_pass", "①IC"), ("stability_pass", "②稳定性"), ("mono_pass", "③单调"),
                ("tradability_pass", "④换手"), ("corr_pass", "⑤共线"),
                ("incr_pass", "⑥增量"))

_guard_steps()


def apply_group_filter(frame: pd.DataFrame, ctx: Mapping, matrix: pd.DataFrame,
                       fwd_of: Mapping[str, pd.Series],
                       days: Sequence[str], gates: Mapping) -> pd.DataFrame:
    """第 ④ 阶段：在 s3 的产物上跑 **⑤共线 → ⑥Fama–MacBeth 筛选**。

    `frame` / `ctx` 是 `s3_single_filter.screening.apply_single_filter` 的返回值；
    `gates` = `timings.config.params.load_gates()` 的嵌套结构
    （`common` + `s3_single_filter.{step1..4}` + `s4_group_filter.{step1..2}`）。

    `fwd_of`（各因子自己的未来收益）是 ⑥ 增量回归的因变量；`days` 本阶段不直接用
    （⑤共线只用分位序列）。

    返回列在原有基础上增加：
    `corr_pass / dropped_by / vif / incr_pass / incr_t_nw / passed_steps`，并把 `passed` 补成
    「①IC ∧ ②稳定性 ∧ ③单调 ∧ ④可交易 ∧ ⑤共线 ∧ ⑥增量」（`None` 视为不拦）。
    """
    if frame is None or frame.empty:
        return frame
    out = frame.copy()
    labels, icir = ctx["labels"], ctx["icir"]
    s4 = gates["s4_group_filter"]

    # ⑤ 共线
    co = collinearity_gate(matrix, labels, icir, criteria=s4["step1_collinearity"])
    out = out.merge(co, on="实例", how="left")
    # ⑥ 增量正交（时序多元回归系数 NW-t；y = 候选自己的未来收益）
    inc = fama_macbeth_gate(matrix, labels, icir, fwd_of, criteria=s4["step2_fama_macbeth"])
    out = out.merge(inc, on="实例", how="left")

    def _ok(value: Any) -> Any:
        return True if value is None or (isinstance(value, float) and np.isnan(value)) else bool(value)

    steps, passed = [], []
    for _, row_item in out.iterrows():
        flags = [
            ("ic", bool(row_item["ic_pass"])),
            ("stability", _ok(row_item.get("stability_pass"))),
            ("mono", _ok(row_item.get("mono_pass"))),
            ("tradability", _ok(row_item.get("tradability_pass"))),
            ("corr", _ok(row_item.get("corr_pass"))),
            ("incr", _ok(row_item.get("incr_pass"))),
        ]
        bad = [k for k, ok in flags if not ok]
        steps.append("全部通过" if not bad else "未过：" + ",".join(bad))
        passed.append(not bad)
    out["passed_steps"] = steps
    out["passed"] = passed
    return out


def describe_funnel(frame: pd.DataFrame) -> str:
    """一行漏斗：`候选 52 → ①IC 9 → ②稳定性 6 → … → ⑦折外 3（最终 3）`。

    与 HTML 报告的漏斗表**同语义**：逐级累计（上一级没过的实例不进入下一级统计），
    `None` / NaN 视为该步不拦。控制台逐折打印用它，「N/M 入选」那一句看不出卡在哪一步。
    """
    if frame is None or frame.empty:
        return "因子筛选：候选 0"

    def _ok(col: str) -> pd.Series:
        if col not in frame.columns:
            return pd.Series(True, index=frame.index)
        return frame[col].map(
            lambda value: True if value is None or (isinstance(value, float) and np.isnan(value)) else bool(value)
        ).astype(bool)

    cum = pd.Series(True, index=frame.index)
    parts = [f"候选 {len(frame)}"]
    for col, label in FUNNEL_STEPS:
        cum = cum & _ok(col)
        parts.append(f"{label} {int(cum.sum())}")
    final = int(cum.sum())
    return "因子筛选：" + " → ".join(parts) + f"（最终 {final}）"


__all__ = ["FUNNEL_STEPS", "STEPS", "apply_group_filter", "describe_funnel"]
