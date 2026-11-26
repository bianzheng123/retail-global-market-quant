# -*- coding: utf-8 -*-
"""因子库 · 择时类别 `trend`（5 条，`equity=None` = 只用于择时）。

一个因子的全部信息都在这里：中文名、预热天数、依赖列（`timing.needs`）、计算函数体、
实例参数（`timing.params`，键集必须与 `fn` 的关键字参数名一致）、方向、归一窗口。

改完必跑：`python scripts/check_factor_library.py`
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common.factor_operator import factors as _dual
from common.factor_operator.dual_form.decl import FactorDecl, TimingSpec
from timings.config.params import min_periods_of

# ---- 计算体与共享 helper ----
def adx_wilder(ctx: Mapping[str, Any], window: int) -> pd.Series:
    """`ADX / 100`：`DX` 的 Wilder 平滑；只表达「趋势有多强」，不含涨跌方向。"""
    _plus_di, _minus_di, dx, w, mp = _directional(ctx, window)
    return dx.ewm(alpha=1.0 / w, adjust=False, min_periods=mp).mean() / 100.0


def _directional(ctx: Mapping[str, Any], window: int) -> tuple:
    """Wilder 的 `+DI` / `-DI` / `DX`（`adx_wilder` 专用；`dmi` 已在 common 层）。

    真实波幅 `TR = max(H−L, |H−C_prev|, |L−C_prev|)`；
    `+DM = max(H−H_prev, 0)` 当 `H−H_prev > L_prev−L`，否则 0；`-DM` 对称。
    """
    window = int(window)
    if window < 2:
        raise ValueError(f"DMI 窗口必须 ≥ 2（收到 {window}）")
    high, low, close = ctx.col("high"), ctx.col("low"), ctx.col("close")
    mp = min_periods_of(window)
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()],
                   axis=1).max(axis=1)
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = tr.ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean() / atr
    span = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / span
    return plus_di, minus_di, dx, window, mp


def boll_pos_ts(ctx: Mapping[str, Any], window: int, k: float) -> pd.Series:
    """收盘价在布林带中的相对位置（`ma ± k·σ`）。"""
    window = int(window)
    k = float(k)
    if k <= 0:
        raise ValueError(f"boll_pos_ts: k({k}) 必须 > 0")
    close = ctx.col("close")
    mp = min_periods_of(window)
    ma = close.rolling(window, min_periods=mp).mean()
    sd = close.rolling(window, min_periods=mp).std(ddof=1)
    width = 2.0 * k * sd
    return (close - (ma - k * sd)) / width.replace(0.0, np.nan)


def ma_dev_ts(ctx: Mapping[str, Any], fast: int, slow: int) -> pd.Series:
    """均线偏离：`(ma_fast − ma_slow) / ma_slow`。"""
    fast, slow = int(fast), int(slow)
    if slow <= fast:
        raise ValueError(f"ma_dev_ts: slow({slow}) 必须大于 fast({fast})")
    close = ctx.col("close")
    ma_f = close.rolling(fast, min_periods=min_periods_of(fast)).mean()
    ma_s = close.rolling(slow, min_periods=min_periods_of(slow)).mean()
    return (ma_f - ma_s) / ma_s.replace(0.0, np.nan)


def ma_slope_ts(ctx: Mapping[str, Any], window: int, lag: int) -> pd.Series:
    """均线斜率：`(ma − ma.shift(lag)) / ma`。"""
    window, lag = int(window), int(lag)
    if lag < 1:
        raise ValueError(f"ma_slope_ts: lag({lag}) 必须 ≥ 1")
    close = ctx.col("close")
    ma = close.rolling(window, min_periods=min_periods_of(window)).mean()
    return (ma - ma.shift(lag)) / ma.replace(0.0, np.nan)


def macd_ts(ctx: Mapping[str, Any], fast: int, slow: int, signal: int) -> pd.Series:
    """MACD 柱（归一化）：`(DIF − DEA)/close`。

    除以 close 是为了让不同价位的指数可比（MACD 原始量纲是「元」）。
    ⚠️ 与选股侧 `macd`（`DIF−DEA`，不除价格）是**两个因子**，故本 id 带 `_ts` 后缀。
    """
    fast, slow, signal = int(fast), int(slow), int(signal)
    if slow <= fast:
        raise ValueError(f"macd_ts: slow({slow}) 必须大于 fast({fast})")
    if signal < 1:
        raise ValueError(f"macd_ts: signal({signal}) 必须 ≥ 1")
    close = ctx.col("close")
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=min_periods_of(fast)).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=min_periods_of(slow)).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return (dif - dea) / close

FACTS = {
    'adx_wilder': FactorDecl(
        id='adx_wilder', category='trend', name='趋势强度 ADX（Wilder）',
        lookback_days=14, inputs=(),
        fn=adx_wilder,
        notes='Wilder-ADX / 100：趋势强度（方向中性）；与选股侧 adx（未平滑 DX）不是同一因子',
        equity=None,
        timing=TimingSpec(category='trend', params={'window': 14},
                          direction=1, label='趋势强度 ADX（Wilder）',
                          needs=('high', 'low', 'close',), markets=('us',),
                          predict_days=5)),

    'boll_pos_ts': FactorDecl(
        id='boll_pos_ts', category='trend', name='布林带位置（时序口径）',
        lookback_days=20, inputs=(),
        fn=boll_pos_ts,
        notes='(close − lower) / (upper − lower)：0=下轨、1=上轨（原 boll_pos）',
        equity=None,
        timing=TimingSpec(category='trend', params={'window': 20, 'k': 2.0},
                          direction=1, label='布林带位置（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),

    'ma_dev_ts': FactorDecl(
        id='ma_dev_ts', category='trend', name='均线偏离（时序口径）',
        lookback_days=60, inputs=(),
        fn=ma_dev_ts,
        notes='(ma_fast − ma_slow) / ma_slow（原 ma_dev）',
        equity=None,
        timing=TimingSpec(category='trend', params={'fast': 20, 'slow': 60},
                          direction=1, label='均线偏离（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),

    'ma_slope_ts': FactorDecl(
        id='ma_slope_ts', category='trend', name='均线斜率（时序口径）',
        lookback_days=60, inputs=(),
        fn=ma_slope_ts,
        notes='(ma − ma.shift(lag)) / ma（原 ma_slope）',
        equity=None,
        timing=TimingSpec(category='trend', params={'window': 60, 'lag': 5},
                          direction=1, label='均线斜率（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),

    'macd_ts': FactorDecl(
        id='macd_ts', category='trend', name='MACD 柱（时序口径）',
        lookback_days=26, inputs=(),
        fn=macd_ts,
        notes='(DIF − DEA) / close：DIF=EMA(fast)−EMA(slow)，DEA=EMA(DIF, signal)',
        equity=None,
        timing=TimingSpec(category='trend', params={'fast': 12, 'slow': 26, 'signal': 9},
                          direction=1, label='MACD 柱（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),
}
