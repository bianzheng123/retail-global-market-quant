# -*- coding: utf-8 -*-
"""因子库 · 择时类别 `seasonality`（2 条，`equity=None` = 只用于择时）。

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
def days_to_month_end(ctx: Any) -> pd.Series:
    """月内位置：距月末的交易日数占本月交易日数的比例（0 = 月末，1 = 月初）。"""
    days = _days(ctx)
    n = days.size
    if n == 0:
        return pd.Series(dtype="float64")
    months = pd.Series(days).str.slice(0, 6)
    counts = months.value_counts()
    last_pos: dict = {}
    for i, month_value in enumerate(months):
        last_pos[month_value] = i
    remaining = np.array([last_pos[month_value] - i for i, month_value in enumerate(months)], dtype="float64")
    total = np.array([counts[month_value] for month_value in months], dtype="float64")
    return pd.Series(remaining / np.maximum(total - 1.0, 1.0), index=pd.Index(days))


def _days(ctx: Any) -> np.ndarray:
    """交易日字符串数组（`YYYYMMDD`，升序）。"""
    return np.array([str(trade_date) for trade_date in ctx.trade_days], dtype=object)


def pre_holiday(ctx: Any, gap_days: int, norm_days: int) -> pd.Series:
    """长假临近度：越靠近长假前的最后一个交易日值越大（平时 0）。

    `gap_days` 判定长假（相邻交易日间隔 > 该自然日数），`norm_days` 是归一化尺度
    （距长假超过 `norm_days` 个交易日即为 0）。
    """
    gap_days, norm_days = int(gap_days), int(norm_days)
    if gap_days < 1 or norm_days < 1:
        raise ValueError(
            f"pre_holiday: gap_days/norm_days 必须 ≥ 1（收到 {gap_days}/{norm_days}）")
    days = _days(ctx)
    n = days.size
    if n == 0:
        return pd.Series(dtype="float64")
    dts = pd.to_datetime(pd.Series(days), format="%Y%m%d", errors="coerce")
    gaps = dts.diff().dt.days.to_numpy()          # gaps[i] = days[i] − days[i−1]
    ends = np.where(gaps > gap_days)[0]           # 长假后第一个交易日
    pre_idx = np.unique(ends - 1)                 # 长假前最后一个交易日
    pre_idx = pre_idx[pre_idx >= 0]
    out = np.zeros(n, dtype="float64")
    if pre_idx.size:
        pos = np.searchsorted(pre_idx, np.arange(n), side="left")
        dist = np.full(n, np.inf, dtype="float64")
        has = pos < pre_idx.size
        dist[has] = pre_idx[pos[has]] - np.arange(n)[has]
        out = np.clip((norm_days - dist) / norm_days, 0.0, 1.0)
    return pd.Series(out, index=pd.Index(days))

FACTS = {
    'days_to_month_end': FactorDecl(
        id='days_to_month_end', category='seasonality', name='月末位置',
        lookback_days=0, inputs=(),
        fn=days_to_month_end,
        notes='距本月最后交易日的天数 / 本月交易日数（0=月末，1=月初）',
        equity=None,
        timing=TimingSpec(category='seasonality', params={},
                          direction=1, label='月末位置',
                          needs=('close',), markets=('us',),
                          predict_days=20)),

    'pre_holiday': FactorDecl(
        id='pre_holiday', category='seasonality', name='长假临近度',
        lookback_days=5, inputs=(),
        fn=pre_holiday,
        notes='(norm_days − 距下一个长假日程)/norm_days：长假前 10 个交易日内抬升到 1',
        equity=None,
        timing=TimingSpec(category='seasonality', params={'gap_days': 3, 'norm_days': 5},
                          direction=1, label='长假临近度',
                          needs=('close',), markets=('us',),
                          predict_days=20)),
}
