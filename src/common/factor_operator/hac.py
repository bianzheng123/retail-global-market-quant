# -*- coding: utf-8 -*-
"""common.factor_operator.hac：**HAC（异方差自相关稳健）推断的唯一实现**。

2026-11-18 之前仓里有三份互不一致的 Newey–West：

| 位置 | 口径 | 问题 |
|---|---|---|
| `ic_engine._nw_t`（第 1 步 IC 显著性） | 自动定阶 `J = nw_lag_auto(n)` | 基准实现 |
| `kernels/stability.py`（第 2 步稳定性批量核） | **固定 `J = 20`**，内联 Bartlett 求和 | 与基准口径不同，改一处不会同步 |
| `timings/s4_group_filter/fama_macbeth_filter.py::_ols_nw_t`（第 4 步增量系数） | 多元 OLS 的 HAC 协方差，**第三份** Bartlett | 同上 |

三份各自内联权重公式 `w_j = 1 − j/(J+1)`，任何一处改动都不会传导到另外两处。
本模块收拢成一份：**权重、滞后阶、方差口径只有一处定义**，三个消费方全部 import 这里。

## 口径（与迁入前逐位一致，改动即视为口径变更）

标量均值序列（`nw_t`）：
```
var = (1/n)·Σ(x−x̄)² + 2·Σ_{j=1..J} w_j·(1/n)·Σ_t (x_t−x̄)(x_{t−j}−x̄),   w_j = 1 − j/(J+1)
t   = x̄ / sqrt(var/n)
```
- **方差用总体口径**（除 `n`，不是 `n−1`）——与 `_nw_t` 历史实现一致；
- **不转换输入 dtype**：`float32` 输入按 float32 累加（稳定性批量核的存值口径），
  强行转 float64 会让 NW-t 漂到 1e-6 量级，在阈值边界翻案。

多元回归（`ols_hac_t`）：
```
cov = (X'X)⁻¹ · S · (X'X)⁻¹ · n/(n−k),  S = Σ_j w_j·(Xe_j'Xe_{−j} + 转置) + Xe'Xe
```
（`Xe = X ⊙ resid`，`X` **已含截距列**；与迁入前的 `_ols_nw_t` 逐位一致。）

## 滞后阶 `J` 由调用方决定

`nw_lag_auto(n)`（书 p65 式 2.65）是**IC 显著性档**的缺省；稳定性批量核一度固定 20，
两者的差异属口径选择而非实现细节，所以本模块只提供公式，不替调用方定 `J`。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def nw_lag_auto(n: int) -> int:
    """Newey-West 自动滞后阶：书中式(2.65) `J = ⌊4×(T/100)^(2/9)⌋`（p65 §2.4.3）。

    - 公式出处：石川等（2020）《因子投资：方法与实践》p64–p65 §2.4.3，
      原式来自 Newey and West (1994)；书 p66 明确第 3 章主流因子实证即按此法算标准误。
    - 追加小样本截断 `J ≤ n//4`：NW 的渐近要求是 `J/T → 0`，期数很少时公式值虽小，
      但占比可能过大，截断保证至少留 3/4 样本参与方差估计。
    """
    n = int(n)
    if n <= 0:
        return 0
    j = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    return max(0, min(j, n // 4))


def bartlett_weights(lag: int) -> Any:
    """Bartlett 核权重 `w_j = 1 − j/(J+1)`，`j = 1..J`（书 p65 式 2.66）。

    返回形状 `(J,)` 的 float64 数组；`J ≤ 0` 返回空数组（调用方不必判空）。
    """
    lag = max(int(lag), 0)
    return np.array([1.0 - j / (lag + 1.0) for j in range(1, lag + 1)], dtype=np.float64)


def nw_t(vals: Any, max_lag: Any = None) -> float:
    """Newey-West 调整的 t 值（标量均值序列）。

    `max_lag=None`（缺省）= 按 `len(vals)` 走 `nw_lag_auto`；显式传值服务单测与
    「固定滞后阶」的调用方（稳定性批量核）。

    **不转换 dtype**：`float32` 序列按 float32 累加，与历史实现逐位一致（见模块 docstring）。
    """
    n = len(vals)
    lag = nw_lag_auto(n) if max_lag is None else int(max_lag)
    mean = vals.mean()
    demean = vals - mean
    var = float(np.sum(demean ** 2) / n)
    for k in range(1, lag + 1):
        cov = float(np.sum(demean[k:] * demean[:-k]) / n)
        var += 2.0 * (1.0 - k / (lag + 1.0)) * cov
    se = np.sqrt(var / n) if var > 0 else float("nan")
    return mean / se if np.isfinite(se) and se > 0 else float("nan")


def ols_hac_t(y_array: Any, X: Any, max_lag: Any = None,
              min_n: int = 30) -> tuple[Any, Any, int]:
    """OLS 系数 + Newey–West(HAC) t 值（多元）。

    `y (n,)`、`X (n,k)`（**已含截距列**）。返回 `(beta (k,), t (k,), n)`。
    HAC 协方差 = `(X'X)^-1 · S · (X'X)^-1 · n/(n-k)`，`S` 用 Bartlett 核加权
    （与 `nw_t` 同一权重公式 `w_j = 1 − j/(J+1)`）。
    """
    n, feature_count = X.shape
    if n < max(int(min_n), feature_count + 2):
        nan = np.full(feature_count, np.nan)
        return nan, nan, int(n)
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y_array)
    resid = y_array - X @ beta
    lag = nw_lag_auto(n) if max_lag is None else int(max_lag)
    xe = X * resid[:, None]
    sample_array = xe.T @ xe
    for weight, j in zip(bartlett_weights(lag), range(1, lag + 1)):
        cross = xe[j:].T @ xe[:-j]
        sample_array += weight * (cross + cross.T)
    cov = xtx_inv @ sample_array @ xtx_inv * (n / max(n - feature_count, 1))
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = beta / se
    return beta, t_values, int(n)


__all__ = ["nw_lag_auto", "bartlett_weights", "nw_t", "ols_hac_t"]
