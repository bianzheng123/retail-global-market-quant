# -*- coding: utf-8 -*-
"""timings.s3_single_filter.turnover：**第 4 步换手 / 可交易性**。

* **AR(1)**：信号值的一阶自相关（跨期序列）——择时没有「截面 rank」，直接对分位序列算；
* **换手上限**：由「分位 > 0.5 → 满仓，否则空仓」这个中性二值代理把信号变成仓位再算
  `mean(|Δpos|)`（真实换手依赖各方案的 `buckets`，筛选阶段不该假定某个方案）；
* **门槛判定**：直接调 `common.factor_operator.s3_single_filter.turnover.apply_tradability_gate`（唯一实现，
  与选股的 `turnover_pct_max` 同一套判定），本模块只做输入适配。
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import pandas as pd

from common.factor_operator.s3_single_filter.turnover import (
    apply_tradability_gate, position_turnover, signal_ar1,
)


def _ar1(series: pd.Series) -> Optional[float]:
    """信号值的一阶自相关（跨期）；样本 < 30 或方差为 0 → None。

    实现在 `common.factor_operator.s3_single_filter.turnover.signal_ar1`（与选股 `panel_ar1`
    同一个判定门槛 `signal_ar1_min`）；本函数只保留原名供域内调用。
    """
    return signal_ar1(series)


def signal_turnover(matrix: pd.DataFrame, label: str) -> Optional[float]:
    """**仓位日换手**（单边，与选股 `turnover_daily` 同单位、同门槛量级）；缺数据 → None。

    用「分位 > 0.5 → 满仓，否则空仓」这个**中性二值代理**把信号变成仓位再算 `mean(|Δpos|)`：
    真实换手依赖各方案的 `buckets`，筛选阶段不该假定某个方案；二值代理与正式规则同量级，
    既能挡住「每天在 0/1 之间抖动」的噪音因子，又不会因为选了 3 档规则而误杀。
    """
    if label not in matrix.columns:
        return None
    score_series = pd.Series(matrix[label], dtype="float64")
    if int(score_series.notna().sum()) < 30:
        return None
    pos = (score_series > 0.5).astype("float64")
    return position_turnover(pos, side="single")


def tradability_gate(matrix: pd.DataFrame, turnover_by_label: Dict[str, float],
                     labels: Sequence[str], *, criteria: dict) -> pd.DataFrame:
    """AR(1) 下限 + 年化换手上限（用 `common.factor_operator.apply_tradability_gate` 施加，避免两套判定）。"""
    crit = dict(criteria or {})
    ar1_min = crit.get("ar1_min")
    pct_max = crit.get("turnover_pct_max")
    result_df = pd.DataFrame({
        "factor_id": [str(label_key) for label_key in labels],
        "pass": True,
        "fail_on": "",
        "signal_ar1": None,
        "ar1_fail_freq": "",
        "turnover_daily": [turnover_by_label.get(str(label_key)) for label_key in labels],
    })
    for i, label_key in enumerate(labels):
        a = _ar1(matrix[label_key]) if str(label_key) in matrix.columns else None
        result_df.loc[i, "signal_ar1"] = a
        if ar1_min is not None and a is not None and a < float(ar1_min):
            result_df.loc[i, "ar1_fail_freq"] = "ar1_low"
    out = apply_tradability_gate(result_df, pct_max=pct_max)
    return pd.DataFrame({
        "实例": out["factor_id"],
        "ar1": out["signal_ar1"],
        "turnover": out["turnover_daily"],
        "tradability_pass": out["pass"].astype(bool),
        "tradability_fail": out.get("fail_on", pd.Series([""] * len(out))).astype(str),
    })


__all__ = ["_ar1", "signal_turnover", "tradability_gate"]
