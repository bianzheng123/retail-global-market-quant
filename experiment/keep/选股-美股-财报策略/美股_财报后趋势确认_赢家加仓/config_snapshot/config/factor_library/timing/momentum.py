# -*- coding: utf-8 -*-
"""因子库 · 择时类别 `momentum`（4 条，`equity=None` = 只用于择时）。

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
def cci(ctx: Any, window: int) -> pd.Series:
    """顺势指标：典型价偏离其均值的「平均绝对偏差」倍数（Lambert 原始口径）。

    ⚠️ **仅择时**：MAD 用 `rolling.apply` 的逐窗口 Python 回调，在 5000 列 × 4000 行的
    选股面板上要 2000 万次回调（违反「禁逐股循环」红线），因此不做双形态；
    配置里 `equity_selection: null`（见 `config/factor_library/timing/momentum.yaml`）。
    """
    window = int(window)
    if window < 2:
        raise ValueError(f"cci: window({window}) 必须 ≥ 2")
    high, low, close = ctx.col("high"), ctx.col("low"), ctx.col("close")
    mp = min_periods_of(window)
    tp = (high + low + close) / 3.0
    ma = tp.rolling(window, min_periods=mp).mean()
    mad = tp.rolling(window, min_periods=mp).apply(
        lambda window_values: float(np.abs(window_values - window_values.mean()).mean()),
        raw=True)
    return (tp - ma) / (0.015 * mad.replace(0.0, np.nan))


def long_momentum_ts(ctx: Any, window: int, skip: int) -> pd.Series:
    """长端动量（12-1）：跳过最近 `skip` 日，剔掉短期反转那一段。"""
    window, skip = int(window), int(skip)
    if window < 2:
        raise ValueError(f"long_momentum_ts: window({window}) 必须 ≥ 2")
    if skip < 0:
        raise ValueError(f"long_momentum_ts: skip({skip}) 必须 ≥ 0")
    close = ctx.col("close")
    return close.shift(skip) / close.shift(skip + window).replace(0.0, np.nan) - 1.0


def momentum_ts(ctx: Any, window: int) -> pd.Series:
    """区间动量：`close / close.shift(window) − 1`。"""
    window = int(window)
    if window < 1:
        raise ValueError(f"momentum_ts: window({window}) 必须 ≥ 1")
    close = ctx.col("close")
    return close / close.shift(window) - 1.0


def rsi_ts(ctx: Any, window: int) -> pd.Series:
    """Wilder RSI：`100 × avg_gain / (avg_gain + avg_loss)`（连续上涨时自然给 100，不出 inf）。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"rsi_ts: window({window}) 必须 ≥ 2")
    close = ctx.col("close")
    mp = min_periods_of(window)
    delta = close.diff()
    avg_gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean()
    avg_loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean()
    total = avg_gain + avg_loss
    return 100.0 * avg_gain / total.replace(0.0, np.nan)

FACTS = {
    'cci': FactorDecl(
        id='cci', category='momentum', name='CCI 顺势指标',
        lookback_days=20, inputs=(),
        fn=cci,
        notes='(TP − MA(TP)) / (0.015 × 平均绝对偏差)，TP=(high+low+close)/3',
        equity=None,
        timing=TimingSpec(category='momentum', params={'window': 20},
                          direction=1, label='CCI 顺势指标',
                          needs=('high', 'low', 'close',), markets=('us',),
                          predict_days=5)),

    'long_momentum_ts': FactorDecl(
        id='long_momentum_ts', category='momentum', name='长端动量 12-1（时序口径）',
        lookback_days=252, inputs=(),
        fn=long_momentum_ts,
        notes='close[t−skip] / close[t−skip−window] − 1（原 long_momentum）',
        equity=None,
        timing=TimingSpec(category='momentum', params={'window': 252, 'skip': 20},
                          direction=1, label='长端动量 12-1（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),

    'momentum_ts': FactorDecl(
        id='momentum_ts', category='momentum', name='区间动量（时序口径）',
        lookback_days=60, inputs=(),
        fn=momentum_ts,
        notes='close / close.shift(window) − 1（原 momentum；窗口可配，与 momentum_1m 不是同一口径）',
        equity=None,
        timing=TimingSpec(category='momentum', params={'window': 60},
                          direction=1, label='区间动量（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),

    'rsi_ts': FactorDecl(
        id='rsi_ts', category='momentum', name='RSI（时序口径）',
        lookback_days=14, inputs=(),
        fn=rsi_ts,
        notes='Wilder RSI（0~100）（原 rsi；窗口可配，与选股 rsi_14/rsi_20 不是同一口径）',
        equity=None,
        timing=TimingSpec(category='momentum', params={'window': 14},
                          direction=1, label='RSI（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),
}
