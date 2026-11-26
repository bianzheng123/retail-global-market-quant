# -*- coding: utf-8 -*-
"""timings.s3_single_filter.stratify：**第 3 步分层单调性**（时序等价物）。

## 为什么这一步不调选股算子

选股的 `common.factor_operator` 里没有分层算子：`stratify_groups` 是**截面 GPU 分组**
（每个交易日按因子值把**股票**分成 N 组），择时只有一条序列，没有「当日跨股票」。
时间维上的等价物是「按因子值把**交易日**分组看未来 h 日收益」，正是
`timings.evaluate.quantile_stats`。判据（相邻组递增比例 ≥ `min_mono`）与选股同族，
但**不假装调用了同一个函数**——写明这一例外，避免下一个人以为可以互换。

## 三个口径（2026-11-05 用户决议，均为「低频因子不再被日频口径判死」）

1. **抽稀到独立观测**：未来收益按因子自己的 `predict_days` 取（宏观 20 日），相邻 20 个
   交易日的 `(因子, 收益)` 对高度重叠。分层前先 `iloc[::h]`，否则每个分位组只有 1/h
   的有效样本，组间收益差是噪音（实测宏观 `mono_ratio` 恒在 0.25~0.5 的随机水平）。
2. **方向通道**：`directions[label] = -1` 时先把分位翻成 `1 − pct` 再判单调。宏观里
   `cpi` / `ppi` / `scissors` / 两融对 smallFreeCapLiq 是**稳定负相关**（NW-t 到 −8 ~ −10），
   硬要求「分位越高收益越高」会把它们全部判死；方向由上游 `stats.evaluate` 的
   `sign = sign(rank_ic)` 给出（与 `equal` / `max_icir` 定权同一个符号）。
3. **组数自适应**：`n_groups` 是上限，实际组数
   `min(n_groups, max(2, 独立观测数 // min_group_obs))`——5 年窗 × 月频只有约 60 个独立观测，
   硬切 5 组每组 12 个，`min_mono=0.6` 等于掷骰子。实际组数回写到 `mono_groups` 列供报告回显。
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from timings.s3_single_filter import evaluate as ev


def _independent_count(values: pd.Series, fwd: pd.Series, predict_days: int) -> int:
    """对齐后按 `predict_days` 抽稀的**独立观测数**
    （与 `quantile_stats(step=h)` 的分母一致）。"""
    frame = pd.concat([pd.Series(values, dtype="float64").rename("x"),
                    pd.Series(fwd, dtype="float64").rename("y")], axis=1, join="inner")
    n = int(frame.replace([np.inf, -np.inf], np.nan).dropna().shape[0])
    h = max(int(predict_days), 1)
    return n // h


def monotonicity_gate(matrix: pd.DataFrame, fwd_of: Mapping[str, pd.Series],
                      labels: Sequence[str],
                      *, n_groups: int, min_mono: float,
                      min_group_obs: int = 8,
                      directions: Mapping[str, int] = None,
                      predict_days: Mapping[str, int] = None) -> pd.DataFrame:
    """按时间维分位分组，检查未来收益是否基本单调（相邻组递增比例 ≥ `min_mono`）。

    `fwd_of` = `{实例 label: 未来收益}`，逐实例取**自己的 predict_days** 那一条
    （宏观月度用 20 日收益、日频量价用 5 日；混用会让月频因子的分组收益对不上持有期）。

    `directions` = `{实例: +1/-1}`（来自 `stats.evaluate` 的 `sign`）：`-1` 时先翻分位再判，
    因此「反向有效」的因子不再被一票否决。
    `min_group_obs` = 每个分位组至少要有多少个**独立观测**；决定实际组数（≤ `n_groups`）。
    """
    dirs = {str(k): int(direction_value) for k, direction_value in dict(directions or {}).items()}
    pd_map = {str(k): max(int(direction_value), 1) for k, direction_value in dict(predict_days or {}).items()}
    cap = max(int(n_groups), 2)
    floor_obs = max(int(min_group_obs), 2)
    rows = []
    for label_key in labels:
        label_key = str(label_key)
        fwd = fwd_of.get(label_key)
        if label_key not in matrix.columns or fwd is None:
            rows.append({"实例": label_key, "mono_pass": False, "mono_ratio": None,
                         "mono_groups": None})
            continue
        h = pd_map.get(label_key, 1)
        col = pd.Series(matrix[label_key], dtype="float64")
        if dirs.get(label_key, 1) < 0:
            col = 1.0 - col                      # 反向因子：翻分位后再判「越高越好」
        n_indep = _independent_count(col, fwd, h)
        groups = int(min(cap, max(2, n_indep // floor_obs)))
        q = ev.quantile_stats(col, fwd, n_groups=groups, step=h).sort_values("group")
        vals = q["mean_fwd"].to_numpy(dtype="float64")
        vals = vals[np.isfinite(vals)]
        ratio = (float((np.diff(vals) > 0).mean()) if vals.size >= 2 else 0.0)
        rows.append({"实例": label_key, "mono_pass": bool(ratio >= float(min_mono)),
                     "mono_ratio": round(ratio, 4), "mono_groups": groups})
    return pd.DataFrame(rows)


__all__ = ["monotonicity_gate"]
