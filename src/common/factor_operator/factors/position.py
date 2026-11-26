# -*- coding: utf-8 -*-
"""common.factor_operator.factors.position：位置与回撤类双形态公式。

三个函数都是列内算子：

* `range_pos`  —— 收盘在近 window 日 [最低, 最高] 中的位置（0 最低 / 1 最高）；
* `drawdown`   —— `close / rolling_max(window) − 1`（≤0）；
* `nav_dd`     —— 同一算式，但语义是「净值相对近 window 日高点的回撤」。

`nav_dd` 与 `drawdown` 的差别只在**输入口径**：择时侧的 nav 是「复利净值 proxy」，
选股侧的 nav 由后复权 close 归一而来（两者只差一个正的常数因子，而
`x / rolling_max(x) − 1` 对正比例缩放不变），因此两个函数共用同一算式、分别命名，
避免下游把「价格回撤」与「净值回撤」当成同一个口径混用。
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _nz(value: Any) -> Any:
    return value.replace(0.0, np.nan)


def range_pos(high: Any, low: Any, close: Any, *, window: int, min_periods: int) -> Any:
    """区间位置：`(close − rolling_min(low)) / (rolling_max(high) − rolling_min(low))`。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"range_pos: window({window}) 必须 ≥ 2")
    mp = int(min_periods)
    hi = high.rolling(window, min_periods=mp).max()
    lo = low.rolling(window, min_periods=mp).min()
    return (close - lo) / _nz(hi - lo)


def drawdown(close: Any, *, window: int, min_periods: int) -> Any:
    """距区间高点回撤：`close / rolling_max(close, window) − 1`（≤0）。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"drawdown: window({window}) 必须 ≥ 2")
    peak = close.rolling(window, min_periods=int(min_periods)).max()
    return close / _nz(peak) - 1.0


def nav_dd(nav: Any, *, window: int, min_periods: int) -> Any:
    """净值回撤：`nav / rolling_max(nav, window) − 1`（≤0）；`nav` 缺列由调用方保证。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"nav_dd: window({window}) 必须 ≥ 2")
    peak = nav.rolling(window, min_periods=int(min_periods)).max()
    return nav / _nz(peak) - 1.0


__all__ = ["drawdown", "nav_dd", "range_pos"]
