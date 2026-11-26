# -*- coding: utf-8 -*-
"""因子库 · 择时类别 `volume`（1 条，`equity=None` = 只用于择时）。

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
def vol_ratio_ma5_20(ctx: Any, short: int, long: int) -> pd.Series:
    """均量比：短均量 / 长均量（放量倍数）。"""
    short, long = int(short), int(long)
    if long <= short:
        raise ValueError(f"vol_ratio_ma5_20: long({long}) 必须大于 short({short})")
    vol = ctx.col("vol")
    fast = vol.rolling(short, min_periods=min_periods_of(short)).mean()
    slow = vol.rolling(long, min_periods=min_periods_of(long)).mean()
    return fast / slow.replace(0.0, np.nan)

FACTS = {
    'vol_ratio_ma5_20': FactorDecl(
        id='vol_ratio_ma5_20', category='volume', name='均量比（5/20）',
        lookback_days=20, inputs=(),
        fn=vol_ratio_ma5_20,
        notes='短期均量 / 长期均量：>1 = 放量（原 volume_ratio，与选股当日量比不同义）',
        equity=None,
        timing=TimingSpec(category='volume', params={'short': 5, 'long': 20},
                          direction=1, label='均量比（5/20）',
                          needs=('vol',), markets=('us',),
                          predict_days=5)),
}
