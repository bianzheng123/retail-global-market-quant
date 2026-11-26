# -*- coding: utf-8 -*-
"""因子库 · 择时类别 `valuation`（4 条，`equity=None` = 只用于择时）。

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
def erp_equity_bond(ctx: Any) -> pd.Series:
    """股权风险溢价：`1/pe_ttm − gov_10y/100`（比值，0.05 = 5 个百分点）。

    `pe_ttm ≤ 0`（亏损/异常）时倒数无意义 → NaN，不参与分位。
    """
    pe = _valuation_series(ctx, "pe_ttm")
    eyp = 1.0 / pe.where(pe > 0)
    return eyp - rate_series(ctx, "gov_10y") / 100.0


def _valuation_series(ctx: Any, name: str) -> pd.Series:
    """指数估值指标 → 与交易日对齐的 Series（缺失 → NaN）。"""
    tds = [str(trade_date) for trade_date in ctx.trade_days]
    vals = [np.nan if (valuation_value := ctx.valuation_value(name, trade_date)) is None else float(valuation_value) for trade_date in tds]
    return pd.Series(vals, index=pd.Index(tds), dtype="float64")


def index_pe_ttm(ctx: Any) -> pd.Series:
    """指数 PE(TTM) 原始水平；`direction=-1` 让「便宜」= 看多。"""
    return _valuation_series(ctx, "pe_ttm")



FACTS = {
    'index_pe_ttm': FactorDecl(
        id='index_pe_ttm', category='valuation', name='指数 PE(TTM)',
        lookback_days=0, inputs=(),
        fn=index_pe_ttm,
        notes='指数 PE(TTM)：估值越高越看空（内部取负）',
        equity=None,
        timing=TimingSpec(category='valuation', params={},
                          direction=-1, label='指数 PE(TTM)',
                          needs=('valuation',), markets=('hk',),
                          predict_days=20)),

}
