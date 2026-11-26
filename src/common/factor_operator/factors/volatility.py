# -*- coding: utf-8 -*-
"""common.factor_operator.factors.volatility：波动率类双形态公式（boll_width / vol_abs）。"""
from __future__ import annotations

from typing import Any

import numpy as np


def _nz(value: Any) -> Any:
    return value.replace(0.0, np.nan)


def realized_vol(returns: Any, *, window: int, min_periods: int, annualize: float = 252.0) -> Any:
    """滚动已实现年化波动：`std(ddof=1) × √annualize`（输入是收益序列，不再位移）。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"realized_vol: window({window}) 必须 ≥ 2")
    return (returns.rolling(window, min_periods=int(min_periods)).std(ddof=1)
            * float(annualize) ** 0.5)


def boll_width(close: Any, *, window: int, k: float, min_periods: int) -> Any:
    """布林带张口度：`(upper − lower) / ma = 2k·σ / ma`（越大波动越高）。"""
    window = int(window)
    k = float(k)
    if k <= 0:
        raise ValueError(f"boll_width: k({k}) 必须 > 0")
    mp = int(min_periods)
    ma = close.rolling(window, min_periods=mp).mean()
    sd = close.rolling(window, min_periods=mp).std(ddof=1)
    return (2.0 * k * sd) / _nz(ma)


def vol_abs(close: Any, *, window: int, cap: float, min_periods: int,
            annualize: float = 252.0) -> Any:
    """波动绝对阈值：已实现年化波动 `≤ cap` 记 1、否则 0；预热 NaN（`cap` 是年化小数）。"""
    window = int(window)
    cap = float(cap)
    if window < 2:
        raise ValueError(f"vol_abs: window({window}) 必须 ≥ 2")
    if not (0.0 < cap < 5.0):
        raise ValueError(f"vol_abs: cap({cap}) 必须在 (0, 5)（年化小数，如 0.40）")
    rv = realized_vol(close.pct_change(fill_method=None), window=window,
                      min_periods=min_periods, annualize=annualize)
    hit = (rv <= cap).astype("float64")
    return hit.where(np.isfinite(rv))


__all__ = ["boll_width", "realized_vol", "vol_abs"]
