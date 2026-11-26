# -*- coding: utf-8 -*-
"""common.factor_operator.factors.volume：量能资金类双形态公式（obv / mfi / pv_corr）。"""
from __future__ import annotations

from typing import Any

import numpy as np


def _nz(value: Any) -> Any:
    return value.replace(0.0, np.nan)


def obv(close: Any, volume: Any, *, window: int, min_periods: int) -> Any:
    """OBV 归一化斜率：`(OBV_t − OBV_{t−window}) / Σvol(window)`（−1~1）。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"obv: window({window}) 必须 ≥ 2")
    mp = int(min_periods)
    signed = np.sign(close.diff()).fillna(0.0) * volume      # 涨 +vol / 跌 −vol / 平 0
    line = signed.cumsum()
    total = volume.rolling(window, min_periods=mp).sum()
    return (line - line.shift(window)) / _nz(total)


def mfi(high: Any, low: Any, close: Any, volume: Any, *, window: int, min_periods: int) -> Any:
    """MFI：`100 × 正资金流 / (正 + 负资金流)`（按典型价涨跌给 `tp×vol` 定向）。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"mfi: window({window}) 必须 ≥ 2")
    mp = int(min_periods)
    tp = (high + low + close) / 3.0
    money = tp * volume
    up = money.where(tp > tp.shift(1), 0.0)
    down = money.where(tp < tp.shift(1), 0.0)
    pos = up.rolling(window, min_periods=mp).sum()
    neg = down.rolling(window, min_periods=mp).sum()
    return 100.0 * pos / _nz(pos + neg)


def pv_corr(close: Any, volume: Any, *, window: int, min_periods: int) -> Any:
    """价量同向性：`corr(ret, Δlog(vol))` 在 `window` 日窗口内。

    用 `cov / (σx·σy)` 展开而不是 `rolling().corr(other)`：前者对 Series 与 DataFrame
    是同一份逐列算式（后者在两个 DataFrame 之间的列对齐行为依赖 pandas 版本）。
    ddof 在分子分母同时出现，取 0 或 1 结果一致。
    """
    window = int(window)
    if window < 3:
        raise ValueError(f"pv_corr: window({window}) 必须 ≥ 3")
    mp = int(min_periods)
    x = close.pct_change(fill_method=None)
    y = volume.pct_change(fill_method=None)
    mx = x.rolling(window, min_periods=mp).mean()
    my = y.rolling(window, min_periods=mp).mean()
    cov = (x * y).rolling(window, min_periods=mp).mean() - mx * my
    sx = x.rolling(window, min_periods=mp).std(ddof=0)
    sy = y.rolling(window, min_periods=mp).std(ddof=0)
    return cov / _nz(sx * sy)


__all__ = ["mfi", "obv", "pv_corr"]
