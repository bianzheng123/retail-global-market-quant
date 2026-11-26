# -*- coding: utf-8 -*-
"""common.factor_operator.s3_single_filter.ic：**IC 统计与 IC 门槛判定**（中立层）。

两个唯一入口：

| 函数 | 做什么 | 谁在用 |
|---|---|---|
| `summarize_ic` | 「IC 序列 → 统计量」（`ic_mean` / `icir` / `ic_t_nw` / `ic_pos_ratio` / `n`），底层 `ic_engine.summarize_values` | 选股截面 IC 序列、择时滚动 IC 序列 |
| `judge_ic` | 「统计量 + 阈值 → 过没过 + 挂在哪条」，**条件集与比较符由调用方显式传入**；`ANY_OF_GROUPS` 内的条件互为「或」 | 选股 `freq_stats`（5 条件含 `ic_pearson_abs`、严格 `>`）、择时 `ic_gate`（含 `min_n` 共 5 条件、`>=`） |

## 为什么必须参数化（不许合并成一条路径）

两域的 IC 判据**语义同、边界不同**，硬合并会静默改读数：

| 差异 | 选股 | 择时 |
|---|---|---|
| 条件集 | `ic_spearman_abs` / `ic_pearson_abs` / `icir_abs` / `t_abs` / `pos_min` | 多一条 `min_n`（独立观测数下限），无 Pearson |
| 比较符 | **严格大于** `>` | **大于等于** `>=` |
| 样本前置 | 外层 `n > 1` 硬门槛 | 无（`min_n` 已在条件集内） |
| 统计量口径 | 每期**截面** Rank IC 序列 | **抽稀后**的滚动 IC 序列（`iloc[::h]`） |

所以本模块只提供「逐条件比对 + 汇总」的判定核，统计量怎么算、阈值取哪一档、条件取哪几条
全由调用方决定；`freq_stats`（读 `strategy_config.ic_criteria(freq)`）与 `ic_gate`
（读 `gates.yaml::step1_ic.by_predict_days`）的**壳仍留在各自域**。

## NaN 语义

实测值缺失 / 非有限（流式因子首日、宏观未发布、窗口不足）一律判**失败**——与两域原实现
（`abs(x or 0) > thr`、`x is None or not np.isfinite(x)`）逐位一致，不放宽也不收紧。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from common.factor_operator.ic_engine import summarize_values

#: 判定条件名（顺序 = `fail_on` 拼接顺序，与两域落盘列名逐字一致）
#: `ic_spearman_abs` 即原 `ic_abs`（2026-11-16 改名，与 `ic_pearson_abs` 对称）；
#: 选股与择时**都用这个元组**，所以只保留一个名字、不并存别名（红线 13）。
IC_CONDITIONS = ("min_n", "ic_spearman_abs", "icir_abs", "stat_abs", "pos_min")

#: **选股专用**五条件（不含 `min_n`：选股不判期数，见 `freq_stats`），
#: 比择时多一条 `ic_pearson_abs`；顺序即 `fail_on` 拼接顺序。
SCREEN_IC_CONDITIONS = ("ic_spearman_abs", "ic_pearson_abs", "icir_abs", "stat_abs", "pos_min")

#: **「或」组**（2026-11-20 用户决议）：组内**任一**条件通过即该组通过，全不通过才记 fail_on。
#: 为什么：`ic_spearman_abs`（Rank IC）与 `ic_pearson_abs`（线性 IC）测的是同一个「因子有没有
#: 预测力」，只是分布形态不同——A 股量价因子的关系是**排序型**（分组单调、组内非线性、长尾），
#: Rank IC 常 0.03~0.07 而线性 IC 只有 0.005~0.019；要求两条同时达标，等于只留「线性可分」的
#: 财报类因子（实测 347 个候选里 165 个死在 Pearson 这单独一条上，`upside_vol` Rank t=−20.0
#: 却因 Pearson=−0.0067 被判死）。改成「或」后，两把尺子任一能证明有预测力即放行。
#: 其它条件（`icir_abs` / `stat_abs` / `pos_min` / `min_n`）仍与组**串联**（逐条必过）。
ANY_OF_GROUPS = (("ic_spearman_abs", "ic_pearson_abs"),)

#: 条件名 → 统计量键（`min_n` 比的是有效样本数；其余比统计量的**绝对值**）。
#: `stat_abs` 的**门槛不在 rule 里**：它随有效期数现算（`stat_crit`：n≥n_cut 取配置常量
#: `t_alpha.large_n`、n<n_cut 取自助分位），见 `judge_ic`。
_METRIC_KEY = {
    "min_n": "n",
    "ic_spearman_abs": "ic_mean",
    "ic_pearson_abs": "ic_mean_pearson",
    "icir_abs": "icir",
    "stat_abs": "ic_stat_hac",
    "pos_min": "win_ratio",
}

#: 门槛随样本量现算的条件 → 阈值所在的 metrics 键（不读 `rule`）
_DYNAMIC_THRESHOLD = {"stat_abs": "stat_crit"}

#: 支持的比较符（选股 `>`、择时 `>=`，两域原有的边界口径不同，必须显式传）
COMPARATORS = (">", ">=")


def summarize_ic(ic: Any, name: Any, max_lag: Any=None, small_sample: Any=None) -> Any:
    """IC 数组（可含 NaN）→ 统计量 dict（委托 `ic_engine.summarize_values`，唯一实现）。

    `max_lag=None`（缺省）= NW 滞后阶按书 p65 式(2.65) 由序列期数现算；
    显式传值只服务单测对拍。

    `small_sample` = 判定用的分档参数（`crit_large` / `alpha_small` / `n_cut` / `min_n` / `n_boot` /
    `block_len` / `seed`）；不给则只出诊断列（`ic_t_nw`），`ic_stat_hac` 记 NaN。
    """
    return summarize_values(ic, name, max_lag=max_lag, small_sample=small_sample)


#: **结构性因子**（2026-11-22）：候选池的**定义性暴露**，不参与 alpha 强度门槛。
#:
#: 为什么需要（实证）：`small_cap_total_mv` 是小市值池的**定义性因子**——池本身就是按
#: `circ_mv < 25亿` 建的，它的作用是「跟住这类资产的 beta」，而不是「提供 alpha」。
#: 用 `icir_abs`（alpha 强度指标）去筛它属于**指标与目标错配**：
#:   · 顶层全训练段 ICIR = 0.372（能过 0.30 门槛）；
#:   · 折内 36 月窗 ICIR 只有 0.21~0.24 ⇒ **被门槛挡住**。
#: 后果实测：流水线臂（s3通过51/124）**从未选到 small_cap_total_mv**，年化 33~35%；
#: 而纳入它的臂（M3 62.47% / 研发强度 45.22%）年化高出 20pp+。
#:
#: **判定方式（机械、不看收益）**：因子的类别 `kind` 是否为 `size`——
#: `kind` 由因子库静态声明（`config/factor_library/<类别>.py`），与任何行情无关。
#: 扩充方式：若其它池也用门槛型 `filters`（如流动性 `avg_amount`），可在此扩为白名单集合。
STRUCTURAL_KINDS = ("size",)


def is_structural_kind(kind: Any) -> bool:
    """该**类别**是否属于「结构性（池定义性）暴露」（不参与 alpha 强度门槛）。

    **只判类别，不查因子库**：`common/` 是基础层，不得 import `equity_selection/`
    （层边界由 `scripts/smoke.py` 机械校验）。因子 id → 类别的映射由调用方
    （`s3_single_filter` 策略层）现查后传入。
    """
    return str(kind or "").strip().lower() in STRUCTURAL_KINDS


def is_structural_factor(factor_id: Any, kind: Any = None) -> bool:
    """该因子是否为候选池的**结构性（定义性）暴露**。

    `kind` **必须由调用方传入**（策略层已查因子库）；缺省时按非结构性处理，
    以保证基础层不反向依赖上层。
    """
    return is_structural_kind(kind)


def judge_ic(metrics: Mapping, rule: Mapping, *,
             conditions: Sequence[str] = IC_CONDITIONS,
             comparator: str = ">=") -> dict:
    """IC 门槛判定唯一实现：逐条件比对，返回 `{pass, fail_on, detail}`。

    参数
    ----
    metrics : 统计量字典，键见 `_METRIC_KEY`（`n` / `ic_mean` / `icir` / `ic_stat_hac` / `stat_crit` / `win_ratio`）
    rule    : 阈值字典，键与 `conditions` 同名（`min_n` / `ic_spearman_abs` / `ic_pearson_abs` / `icir_abs` / `pos_min`；
              `t_abs` 这一条的门槛**不取 rule**，取 `metrics["stat_crit"]`——它由有效期数现算）
    conditions : 参与判定的条件子集，**顺序决定 `fail_on` 的拼接顺序**
    comparator : `">"`（选股原口径）或 `">="`（择时原口径）

    返回
    ----
    `{"pass": bool, "fail_on": "a|b"（全过则空串）, "detail": {条件: (实测, 门槛, 是否通过)}}`

    说明：条目的比较一律取**绝对值**（反向因子不被一票否决）；`min_n` 比 `n` 本身
    （`n >= min_n` 等价于两域原来的 `if n < min_n: fail`）。缺失 / NaN 判失败。
    """
    if comparator not in COMPARATORS:
        raise ValueError(f"[judge_ic] comparator 只支持 {COMPARATORS}，收到 {comparator!r}")
    detail, fails = {}, []
    for name in conditions:
        if name not in _METRIC_KEY:
            raise ValueError(f"[judge_ic] 未知条件 {name!r}（可用 {IC_CONDITIONS}）")
        key = _METRIC_KEY[name]
        try:
            metric_value = float(metrics.get(key))          # None / 字符串 / NaN 统一进下面的 finite 判定
        except (TypeError, ValueError):
            metric_value = float("nan")
        try:
            # `t_abs` 的门槛随期数现算（正态分位 / 自助分位），不读 rule
            threshold = float(metrics.get(_DYNAMIC_THRESHOLD[name])) \
                if name in _DYNAMIC_THRESHOLD else float(rule[name])
        except (TypeError, ValueError):
            threshold = float("nan")
        if not np.isfinite(threshold):
            detail[name] = (metric_value, threshold, False)
            fails.append(name)
            continue
        if not np.isfinite(metric_value):
            ok = False
        elif comparator == ">":
            ok = abs(metric_value) > threshold
        else:
            ok = abs(metric_value) >= threshold
        detail[name] = (metric_value, threshold, ok)
        if not ok:
            fails.append(name)
    # ---- 「或」组（2026-11-20 用户决议：双 IC 从「且」改「或」）----
    # 组内**任一**条件通过即视为该组通过；组内全不通过才计入 fail_on（保留全部成员名，
    # 便于审计看出两条都差多少）。成员不在 conditions 里的组直接跳过（如择时线没有 Pearson）。
    for group in ANY_OF_GROUPS:
        present = [name for name in group if name in detail]
        if len(present) < 2:
            continue
        if any(detail[name][2] for name in present):
            fails = [name for name in fails if name not in present]
    return {"pass": not fails, "fail_on": "|".join(fails), "detail": detail}


__all__ = ["summarize_ic", "judge_ic", "IC_CONDITIONS", "SCREEN_IC_CONDITIONS",
           "ANY_OF_GROUPS", "COMPARATORS"]
