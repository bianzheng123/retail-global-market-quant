# -*- coding: utf-8 -*-
"""validation.wfo.metrics：滚动验证用到的**绩效窗口工具**（与市场/策略无关）。

`perf_window`（截一段日收益算绩效）每次折内评估都要用；它是**薄包装**，
指标口径全部在 `validation.metrics`（唯一实现）——本模块不重算任何指标。

换手均值 `mean_turnover` 已迁回 `validation.metrics`（2026-11-07）：换手是执行域的聚合口径，
折内评估与网格回测必须共用同一份实现，不能两处各写一遍。
"""
from __future__ import annotations

from typing import Mapping

import pandas as pd

from validation.metrics import perf


def perf_window(port: Mapping[str, float], lo: str, hi: str) -> dict:
    """截 `[lo, hi]` 区间的日收益算完整绩效，返回 `{"series": Series, **perf}`。

    `lo` / `hi` 为 `YYYYMMDD` 闭区间；序列按日期升序。空区间时 `perf` 会给出 0/NaN，
    调用方自行判断样本是否足够。
    """
    returns_series = pd.Series(dict(port), dtype="float64").sort_index()
    if len(returns_series):
        returns_series.index = returns_series.index.astype(str)
        returns_series = returns_series[(returns_series.index >= str(lo)) & (returns_series.index <= str(hi))]
    return {"series": returns_series, **perf({str(k): float(metric_value) for k, metric_value in returns_series.items()})}


__all__ = ["perf_window"]
