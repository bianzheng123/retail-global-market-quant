# -*- coding: utf-8 -*-
"""📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:equity_selection/earnings_event/indicators.py

equity_selection.earnings_event.indicators：事件驱动策略**专属**的价格确认指标（纯计算，零 IO）。

职责边界（2026-11-02 用户裁决）
--------------------------------
`equity_selection.earnings_event` 是**事件驱动**策略（财报公布后找价格确认），与多因子选股是两条
方法论完全不同的策略线，**互不 import**。因此本策略需要的技术指标在包内自持，
不再借用多因子侧因子库（`factors`）的公式库。

⚠️ 与多因子侧 `factors/runtime/momentum.py::f_adx` 是**两份有意并存的实现**
（口径等价，各自演进），不是漏改、也不要「统一」回因子库：

| 项 | 口径 |
|---|---|
| `true_range` | `max(high-low, |high-prev_close|, |low-prev_close|)`，逐元素忽略 NaN |
| `adx` | TR 的 14 日均值、±DM 的 14 日均值、`DI = 100·DM/TR`、`ADX = 100·|+DI−−DI|/(+DI+−DI)` |

改动任一侧必须两边一起核对（等价性用一次性 `allclose` 对照即可，见 `trend.py` 的用法）；
指标口径变了要在该实验的 `README.md` 与结果文件的机制摘要里体现。

依赖：只用 numpy / pandas；**禁止**读盘、禁止 import 多因子侧因子库（`factors`）。
性能：全部宽表向量化（index=交易日 × columns=代码），**禁止**逐股票/逐日 Python 循环。
"""
from __future__ import annotations

from typing import Any
import warnings

import numpy as np
import pandas as pd


def _nanmax_stack(panels: Any) -> Any:
    """对多个同形面板逐元素取 max（忽略 NaN）。

    等价于 `pd.concat(panels, axis=1).max(axis=1)` 的面板版；全 NaN 切片会触发
    numpy 的 `All-NaN slice encountered` 警告，这里显式忽略（结果仍是 NaN，符合预期）。
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return pd.DataFrame(
            np.nanmax(np.stack([panel_df.to_numpy(dtype=np.float64) for panel_df in panels]), axis=0),
            index=panels[0].index, columns=panels[0].columns)


def true_range(high: Any, low: Any, close: Any) -> Any:
    """真实波幅 TR = max(high-low, |high-prev_close|, |low-prev_close|)。"""
    prev_close = close.shift(1)
    return _nanmax_stack([high - low, (high - prev_close).abs(), (low - prev_close).abs()])


def atr(high: Any, low: Any, close: Any, window: int = 14, normalize: bool = False) -> Any:
    """平均真实波幅：TR 的 `window` 日均值（价格量纲）。

    `normalize=True` 时再除以收盘价，与因子库 `f_atr` 的口径一致（无量纲、可跨股票比较）；
    默认**不归一**，因为本策略用它做「止损距离/波动预算」时需要价格量纲。
    """
    out = true_range(high, low, close).rolling(window).mean()
    return out / close.replace(0.0, np.nan) if normalize else out


def adx(high: Any, low: Any, close: Any, window: int = 14) -> Any:
    """ADX 趋势强度（**只衡量强度、不含方向**，方向由调用方另判）。

    · `adx ≥ 阈值` 只说明「在走趋势」，暴跌同样 ADX 很高；
    · 分母为 0（无波动 / 数据不足）时返回 NaN，不做填充 —— 由调用方决定「NaN 不买不卖」。
    """
    tr = true_range(high, low, close)
    tr_avg = tr.rolling(window).mean().replace(0.0, np.nan)

    up_move = high.diff()
    down_move = -low.diff()
    shape = (len(close.index), len(close.columns))
    plus_dm = pd.DataFrame(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=close.index, columns=close.columns)
    minus_dm = pd.DataFrame(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=close.index, columns=close.columns)
    assert plus_dm.shape == shape and minus_dm.shape == shape

    plus_di = 100.0 * plus_dm.rolling(window).mean() / tr_avg
    minus_di = 100.0 * minus_dm.rolling(window).mean() / tr_avg
    denom = (plus_di + minus_di).replace(0.0, np.nan)
    return 100.0 * (plus_di - minus_di).abs() / denom


__all__ = ["true_range", "atr", "adx"]
