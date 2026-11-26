# -*- coding: utf-8 -*-
"""timings.s2_preprocess.matrix：**候选实例 × 交易日的分位矩阵**（对应选股 s2 的面板装配）。

每个实例的「因子值 + 滚动分位」**全轴只算一次**（可由 `cache` 跨调用复用），
折内切片由调用方 `reindex`，不重算——这是防前视与性能的共同前提：
筛选只看训练窗切片，但分位本身用的是「截至当日」的滚动历史（右端含当日）。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd

from timings import factors as _factors
from timings.s2_preprocess import normalize as _normalize


def score_matrix(instances: Sequence, ctx: Any,
                 cache: Optional[Dict[Tuple, pd.Series]] = None) -> pd.DataFrame:
    """候选实例 × 交易日 的分位矩阵（列 = `FactorInstance.label`，值 0~1，NaN = 缺数据）。

    每个实例的「因子值 + 滚动分位」**全轴只算一次**（可由 `cache` 跨调用复用），
    折内切片由调用方 `reindex`，不重算。
    """
    cache = {} if cache is None else cache
    tds = pd.Index([str(day_text) for day_text in ctx.trade_days])
    cols = {}
    for inst in instances:
        cached_series = cache.get(inst.key)
        if cached_series is None:
            raw = _factors.compute(inst.factor, ctx, dict(inst.params))
            cached_series = pd.Series(_normalize.rolling_pct(raw, inst.norm_window), dtype="float64")
            cached_series.index = cached_series.index.astype(str)
            cache[inst.key] = cached_series
        cols[inst.label] = cached_series.reindex(tds)
    if not cols:
        return pd.DataFrame(index=tds)
    return pd.DataFrame(cols, index=tds)


__all__ = ["score_matrix"]
