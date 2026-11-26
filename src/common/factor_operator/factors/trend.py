# -*- coding: utf-8 -*-
"""common.factor_operator.factors.trend：趋势类双形态公式（dmi / channel_breakout / ma_abs）。

**Series/DataFrame 通用**：全部用 `np.maximum` 逐元素比较与 `rolling/ewm` 列内算子，
不用任何跨列（`axis=1`）聚合，因此面板的每一列 ≡ 该列单独计算。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _nz(value: Any) -> Any:
    """把 0 换成 NaN（避免除零把整列变成 inf）。"""
    return value.replace(0.0, np.nan)


def true_range(high: Any, low: Any, close: Any) -> Any:
    """真实波幅 `max(H−L, |H−C_prev|, |L−C_prev|)`（逐元素，支持 Series / DataFrame）。"""
    prev_close = close.shift(1)
    span = high - low
    up_gap = (high - prev_close).abs()
    down_gap = (low - prev_close).abs()
    return np.maximum(np.maximum(span, up_gap), down_gap)


def dmi(high: Any, low: Any, close: Any, *, window: int, min_periods: int) -> Any:
    """`(+DI − −DI) / 100`：Wilder 平滑的方向运动差（多头占优为正）。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"dmi: window({window}) 必须 ≥ 2")
    mp = int(min_periods)
    tr = true_range(high, low, close)
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = tr.ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean() / _nz(atr)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean() / _nz(atr)
    return (plus_di - minus_di) / 100.0


def channel_breakout(close: Any, *, window: int, min_periods: int) -> Any:
    """Donchian 通道突破：`close / 前 window 日最高 close − 1`（>0 = 创新高）。

    高点用 `rolling(window).max().shift(1)`——不含当日，否则当日收盘永远是自己的最大值。
    """
    window = int(window)
    if window < 2:
        raise ValueError(f"channel_breakout: window({window}) 必须 ≥ 2")
    peak = close.rolling(window, min_periods=int(min_periods)).max().shift(1)
    return close / _nz(peak) - 1.0


def ma_abs(close: Any, *, window: int, band: float, min_periods: int) -> Any:
    """均线绝对阈值：`收盘 ≥ MA×(1−band)` 记 1、否则 0；预热期 NaN。"""
    window = int(window)
    band = float(band)
    if window < 2:
        raise ValueError(f"ma_abs: window({window}) 必须 ≥ 2")
    if not (0.0 <= band < 1.0):
        raise ValueError(f"ma_abs: band({band}) 必须落在 [0, 1)")
    ma = close.rolling(window, min_periods=int(min_periods)).mean()
    hit = (close >= ma * (1.0 - band)).astype("float64")
    return hit.where(pd.notna(ma))


__all__ = ["channel_breakout", "dmi", "ma_abs", "true_range"]
