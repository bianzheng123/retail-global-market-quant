# -*- coding: utf-8 -*-
"""timings.s6_backtest.metrics：**分段绩效 11 列**（训练段 / 测试段，与多因子选股同构）。

用户 2026-11-04 口径：报告要跟多因子选股差不多，逐方案给

    训练段年化 / 训练段最大回撤 / 训练段夏普 / 训练段信息比率 / 训练段超额收益
    测试段年化 / 测试段最大回撤 / 测试段夏普 / 测试段信息比率 / 测试段超额收益
    平均单边换手

* **超额收益** = 该段年化 − **同区间买入持有该指数**的年化（指数择时没有选股基准）；
* **信息比率**（2026-11-07 新增）= 该段**日超额**（择时日收益 − 同区间买入持有日收益）
  的均值 ÷ 标准差(ddof=1) × √252；与多因子侧 `validation.metrics::excess.information_ratio`
  同一实现、同一口径，只是对照臂换成「买入持有该指数」。**只是展示列，不参与任何判定**；
* **平均单边换手** = `Σ|Δ仓位| ÷ (段内交易日/252)`，取**测试段**（口径与选股侧
  「组合换手」同族：单边、年化，不含成本）；
* 年化 / 回撤 / 夏普**薄包装 `validation.metrics.PerformanceMetrics`**（2026-11-04 用户决议：
  指标数学只留一份，见 `_perf`）。口径等价：`annual = nav^(252/n) − 1`、夏普不扣无风险、
  MDD 同定义；本模块只额外保留「样本 < 30 天 → 三项都 None」的门槛
  （择时分段可能只有十几个交易日，短段给年化会给出荒谬数值）。

滚动样本外逐折表每折一行（`wfo_folds.csv` / `screen_folds.csv` 用**同一套列名**，本模块是列名真身）。
"""
from __future__ import annotations

from typing import Any
import pandas as pd

from validation.metrics import PerformanceMetrics
from timings.config.params import ANNUALIZE

#: 两段的前缀（列名前缀 + 报告里的中文标签）
SEGMENTS = ("训练段", "测试段")

#: 段内最少交易日：少于它不给年化/回撤/夏普（与旧 `timings.evaluate.nav_stats` 门槛一致）
MIN_STAT_DAYS = 30


def _prep(series: Any) -> pd.Series:
    series_value = pd.Series(series, dtype="float64")
    series_value.index = series_value.index.astype(str)
    return series_value.sort_index()


def _perf(series: Any) -> dict:
    """日收益 → `{annual_return, max_drawdown, sharpe}`（薄包装 `PerformanceMetrics.summary`）。

    短段（< `MIN_STAT_DAYS` 天）返回三个 `None`：十几个交易日的年化是噪声，
    旧实现就是这么拦的，口径不能因为换实现而变松。
    """
    result_item = _prep(series).dropna()
    if len(result_item) < MIN_STAT_DAYS:
        return {"annual_return": None, "max_drawdown": None, "sharpe": None}
    perf_dict = PerformanceMetrics(result_item.to_dict()).summary()
    return {
        "annual_return": perf_dict.get("annual_return"),
        "max_drawdown": perf_dict.get("max_drawdown"),
        "sharpe": perf_dict.get("sharpe"),
    }


def segment_ir(rets: Any, base_rets: Any) -> float | None:
    """段内日收益 vs 同区间买入持有 → 信息比率（算术超额、`ddof=1`、×√252）。

    与多因子侧 `validation.metrics::excess.information_ratio` 同一实现；短段（沿用
    `MIN_STAT_DAYS`）或标准差为 0 返回 `None`（报告显示「—」，不填 0）。
    """
    result_item = _prep(rets).dropna()
    b = _prep(base_rets).dropna()
    if len(result_item) < MIN_STAT_DAYS or len(b) < 2:
        return None
    full = PerformanceMetrics(result_item.to_dict()).full(bench_ret=b.to_dict())
    ir = (full.get("excess") or {}).get("information_ratio")
    return None if ir is None else float(ir)


def segment_stats(rets: Any, pos: Any, base_rets: Any) -> dict:
    """一段已切好的区间 → `{年化, 最大回撤, 夏普, 信息比率, 超额收益, 平均单边换手}`。

    `rets`      : 该段的择时净值日收益（`timings.evaluate.timing_returns` 的产物）
    `pos`       : 该段仓位序列（dict / Series，`{date: 0~1}`）
    `base_rets` : 该段买入持有的日收益（同区间、同一交易日集合）
    """
    st = _perf(rets)
    bst = _perf(base_rets)
    ann = st.get("annual_return")
    b_ann = bst.get("annual_return")
    excess = (None if (ann is None or b_ann is None) else float(ann) - float(b_ann))
    perf_dict = _prep(pos).dropna()
    turn = None
    if len(perf_dict) >= 2:
        years = len(perf_dict) / float(ANNUALIZE)
        turn = float(perf_dict.diff().abs().iloc[1:].sum() / years) if years > 0 else None
    return {
        "年化": ann,
        "最大回撤": st.get("max_drawdown"),
        "夏普": st.get("sharpe"),
        "信息比率": segment_ir(rets, base_rets),
        "超额收益": excess,
        "平均单边换手": turn,
    }


def segment_columns(prefix: str) -> dict:
    """列名真身：`训练段年化 / … / 训练段夏普 / 训练段信息比率 / 训练段超额收益`（换手只取测试段）。"""
    cols = {k: f"{prefix}{k}" for k in ("年化", "最大回撤", "夏普", "信息比率", "超额收益")}
    if prefix == SEGMENTS[-1]:
        cols["平均单边换手"] = "平均单边换手"
    return cols


def segment_row(prefix: str, rets: Any, pos: Any, base_rets: Any) -> dict:
    """`segment_stats` → 带前缀列名的一行（训练段不带换手列，测试段带）。"""
    st = segment_stats(rets, pos, base_rets)
    cols = segment_columns(prefix)
    return {cols[k]: st.get(k) for k in cols}


#: 报告 / 表格里的展示顺序（真身，别在别处再拼一遍）
METRIC_COLUMNS = (
    ["训练段年化", "训练段最大回撤", "训练段夏普", "训练段信息比率", "训练段超额收益"]
    + ["测试段年化", "测试段最大回撤", "测试段夏普", "测试段信息比率", "测试段超额收益"]
    + ["平均单边换手"]
)

__all__ = ["METRIC_COLUMNS", "MIN_STAT_DAYS", "SEGMENTS", "segment_columns", "segment_ir",
           "segment_row", "segment_stats"]
