# -*- coding: utf-8 -*-
"""common.factor_operator.factors.momentum：动量振荡类双形态公式（kdj / williams_r）。"""
from __future__ import annotations

from typing import Any

import numpy as np


def _nz(value: Any) -> Any:
    return value.replace(0.0, np.nan)


def kdj(high: Any, low: Any, close: Any, *, n: int, k_smooth: int, d_smooth: int,
        min_periods: int) -> Any:
    """KDJ 的 `K − D`（通达信口径：`SMA(RSV, k_smooth, 1)`，不返回 J）。

    返回 `K − D` 而不是 J：J 在极端行情能到 ±30，滚动分位会被长尾带偏。
    """
    n, k_smooth, d_smooth = int(n), int(k_smooth), int(d_smooth)
    if min(n, k_smooth, d_smooth) < 1:
        raise ValueError(f"kdj: n/k_smooth/d_smooth 必须 ≥ 1（收到 {n}/{k_smooth}/{d_smooth}）")
    mp = int(min_periods)
    hi = high.rolling(n, min_periods=mp).max()
    lo = low.rolling(n, min_periods=mp).min()
    rsv = 100.0 * (close - lo) / _nz(hi - lo)
    k_line = rsv.ewm(alpha=1.0 / k_smooth, adjust=False, min_periods=k_smooth).mean()
    d_line = k_line.ewm(alpha=1.0 / d_smooth, adjust=False, min_periods=d_smooth).mean()
    return k_line - d_line


def williams_r(high: Any, low: Any, close: Any, *, window: int, min_periods: int) -> Any:
    """Williams %R 的**无量纲形式**：`−(H−close)/(H−L)`（−1 ~ 0，越接近 0 越强）。

    历史上择时侧用 `−100×` 的同式：两者只差常数倍，而择时侧入口就是滚动分位
    （单调变换不变），选股侧入口是截面 z-score（同样不变），因此统一成无量纲形式
    对两侧下游读数都没有影响。方向仍由调用方的 `direction=-1` 统一。
    """
    window = int(window)
    if window < 2:
        raise ValueError(f"williams_r: window({window}) 必须 ≥ 2")
    mp = int(min_periods)
    hi = high.rolling(window, min_periods=mp).max()
    lo = low.rolling(window, min_periods=mp).min()
    return -(hi - close) / _nz(hi - lo)


__all__ = ["kdj", "williams_r"]
