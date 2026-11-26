# -*- coding: utf-8 -*-
"""timings.s4_group_filter.fama_macbeth_filter：**第 2 步 Fama–MacBeth 筛选**（时序多元回归系数显著性）。

2026-11-16 用户决议：与选股侧同步，把「残差弥散度」换成**回归系数的显著性**。
单资产没有截面，Fama–MacBeth 不适用，因此走书 p231 的**时序回归**分支：

    R_t = λ0 + Σ_j λ_j x_{j,t} + λ_c c_t + ε_t

其中 `R` = 该候选因子自己的未来收益（`fwd_of[label]`），`x_j` = 已入选因子的信号，
`c` = 待检验候选的信号。判据 = `|λ_c|` 的 **Newey–West t ≥ `min_inc_t`**（缺省 3.8）。

依据：石川等（2020）《因子投资：方法与实践》p231 ——「对于时序回归和 Fama–MacBeth
回归这两种常见检验手段，某个因子的 t-值应至少为 3.8 或 3.4 才可能是真正有效的」
（时序回归 = 3.8，截面 FMB = 3.4）。系数显著 ≡ 控制已选信号后仍有增量解释力
（p82 式 2.92–2.94 的 Gram–Schmidt 结论）。

逐轮结构（与选股一致）：按 |ICIR| 降序贪心，每轮把「已入选 + 候选」放进同一次回归，
达标才入选；首轮无控制变量（单变量回归）。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from common.factor_operator.hac import ols_hac_t
from common.factor_operator.s4_group_filter.fama_macbeth_filter import residualize_multi


def fama_macbeth_gate(matrix: pd.DataFrame, labels: Sequence[str], icir: Any,
                     fwd_of: Mapping[str, pd.Series], *,
                     criteria: Mapping[str, Any]) -> pd.DataFrame:
    """按 |ICIR| 降序逐轮加：候选的时序回归系数 |NW-t| ≥ `min_inc_t` 才留。

    参数
    ----
    matrix
        因子信号宽表（行=日期、列=实例 label）。
    labels
        候选实例清单（通常 = s3 通过集）。
    icir
        `{label: icir}`，决定贪心顺序（**顺序决定结果，打平不能重排**）。
    fwd_of
        `{label: 未来收益序列}`（各实例自己的 `predict_days`），回归的因变量。
    criteria
        `s4_group_filter.step2_fama_macbeth` 块：`min_inc_t` / `min_n`（+ 可选 `nw_max_lag`）。

    返回
    ----
    DataFrame：`实例 / incr_pass / incr_t_nw / incr_n`。首个候选恒通过（无控制变量时
    仍要求 |t| 达标——单变量回归也要显著）。
    """
    crit = dict(criteria or {})
    min_t = float(crit.get("min_inc_t", 3.8))
    min_ratio = float(crit.get("min_resid_ratio", 0.0) or 0.0)
    min_n = int(crit.get("min_n", 30))
    max_lag = crit.get("nw_max_lag")
    order = sorted([str(item) for item in labels if str(item) in matrix.columns],
                   key=lambda item: -abs(float(dict(icir).get(item, 0.0) or 0.0)))
    chosen: list[str] = []
    rows: list[dict[str, Any]] = []
    for label in order:
        fwd = fwd_of.get(label)
        if fwd is None:
            rows.append({"实例": label, "incr_pass": False, "incr_t_nw": None, "incr_n": 0})
            continue
        columns = {
            name: pd.to_numeric(matrix[name], errors="coerce")
            for name in (chosen + [label])
        }
        frame = pd.DataFrame({"__y__": pd.to_numeric(fwd, errors="coerce"),
                              **columns}).dropna()
        n = int(len(frame))
        if n < max(min_n, len(columns) + 2):
            rows.append({"实例": label, "incr_pass": False, "incr_t_nw": None, "incr_n": n})
            continue
        # 共线数值护栏：候选对已选信号正交后若几乎没有残差，λ 近奇异 → t 会虚高到 1e8 量级。
        # 时序口径用**整段** sd 比（`_row_sd_t` 是逐期截面 sd，不适用于单序列）。
        if chosen and min_ratio > 0:
            cand = frame[label].to_numpy(dtype="float64")[:, None]
            ctrls = [frame[name].to_numpy(dtype="float64")[:, None] for name in chosen]
            residual = residualize_multi(cand, ctrls, np.ones((n, 1), dtype=bool),
                                         min_n=min(min_n, n))[:, 0]
            sd_r = float(np.nanstd(residual, ddof=1))
            sd_c = float(np.nanstd(cand[:, 0], ddof=1))
            ratio = (sd_r / sd_c) if sd_c > 0 else 0.0
            if not np.isfinite(ratio) or ratio < min_ratio:
                rows.append({"实例": label, "incr_pass": False, "incr_t_nw": None,
                             "incr_n": n})
                continue
        X = np.column_stack([np.ones(n, dtype="float64")]
                            + [frame[name].to_numpy(dtype="float64") for name in columns])
        y_array = frame["__y__"].to_numpy(dtype="float64")
        _beta, t_values, n_used = ols_hac_t(y_array, X, max_lag=max_lag, min_n=min_n)
        t_cand = float(t_values[-1]) if np.isfinite(t_values[-1]) else None
        passed = bool(t_cand is not None and abs(t_cand) >= min_t)
        rows.append({"实例": label, "incr_pass": passed,
                     "incr_t_nw": (round(t_cand, 3) if t_cand is not None else None),
                     "incr_n": int(n_used)})
        if passed:
            chosen.append(label)
    return pd.DataFrame(rows)


__all__ = ["fama_macbeth_gate"]
