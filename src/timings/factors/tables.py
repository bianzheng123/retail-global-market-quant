# -*- coding: utf-8 -*-
"""timings.factors.tables：择时取数用的两张小表（**取数层**，不是因子定义）。

因子口径（函数体、参数、方向）在 `config/factor_library/timing/*.py`；本模块只回答
「这个因子该从哪张通道取值」，供 `s2_preprocess/asset_series.py` 装配序列时用。
"""
from __future__ import annotations

from typing import Dict, Tuple

#: 期货类因子 → 数据表（`basis` = 基差 / `holding` = 会员持仓）
FACTOR_TABLE: Dict[str, str] = {
    "basis_pct": "basis",
    "basis_mom": "basis",
    "fut_net_pos": "holding",
}

#: 走美债序列（而非国内信用利差）的因子
US_SERIES_FACTORS: Tuple[str, ...] = ("cn_us_spread_mom",)


__all__ = ["FACTOR_TABLE", "US_SERIES_FACTORS"]
