# -*- coding: utf-8 -*-
"""validation.backtest.market_data：市场数据装配（开盘成交所需的两段收益 / 价格宽表）。

回测成交口径为「周期末收盘出信号、**下周期首个交易日开盘**成交」，因此一个交易日的收益拆两段：

  · `gap`   = `open_t / close_{t-1} - 1`：隔夜段，由**旧持仓**承担（开盘成交之前）；
  · `intra` = `close_t / open_t - 1` ：日内段，由**新持仓**承担（开盘成交之后）。

两段都用 hfq（后复权）价，比值复权一致；停牌/缺数据为 NaN → 该股当日**不可成交**。

**设计**：`ExecutionReturns.for_days(...)` 是唯一入口（`build_execution_returns` 保留为委托）；
优先读宽表缓存（`data/wide_store`），不可用则逐股回退。只依赖 `common.util.io`，不 import 因子层。
涨跌停判定在 `validation.backtest.limits`（用不复权 raw 价），与本模块分开。
"""
from __future__ import annotations

import os
from typing import Any, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd

from data.store.ret_panel import cached_panel

from common.util.io import load_json

__all__ = ["ExecutionReturns", "build_price_panel", "build_execution_returns"]


def _code_series(rec: Any, field: Any) -> Any:
    """parquet 列式记录 → 以 trade_date 为索引的 Series（缺失返回 None）。"""
    dates = rec.get("trade_date") or []
    vals = rec.get(field) or []
    if not dates:
        return None
    return pd.Series([float(value) if value is not None else np.nan for value in vals],
                     index=[str(day_text) for day_text in dates], dtype="float64").sort_index()


class ExecutionReturns:
    """开盘成交两段收益的装配器（可选宽表缓存，逐股回退）。"""

    def __init__(self, trade_days: Sequence[str], union: Iterable[str], hfq_dir: str,
                 use_cache: bool = True) -> None:
        self.trade_days = list(trade_days)
        self.cols = sorted(union)
        self.hfq_dir = hfq_dir
        self.use_cache = bool(use_cache)

    # ------------------------------------------------------------------ #
    def for_days(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """返回 `(gap_ret, intra_ret)`，均为 float32 宽表。"""
        cols = self.cols
        if self.use_cache:
            op_df = cached_panel("hfq_open", self.trade_days, cols)
            cl_df = cached_panel("hfq_close", self.trade_days, cols)
            if op_df is not None and cl_df is not None:
                op = op_df.astype("float64")
                cl = cl_df.astype("float64")
                gap = (op / cl.ffill().shift(1) - 1.0).astype("float32")
                intra = (cl / op - 1.0).astype("float32")
                return gap, intra
        gap = pd.DataFrame(index=self.trade_days, columns=cols, dtype="float32")
        intra = pd.DataFrame(index=self.trade_days, columns=cols, dtype="float32")
        for i, code in enumerate(cols):
            rec = load_json(os.path.join(self.hfq_dir, f"{code}.json"), {}) or {}
            op = _code_series(rec, "open")
            cl = _code_series(rec, "close")
            if op is None or cl is None:
                continue
            op = op.reindex(self.trade_days)
            cl = cl.reindex(self.trade_days)
            prev_cl = cl.ffill().shift(1)
            gap[code] = (op / prev_cl - 1.0).astype("float32")
            intra[code] = (cl / op - 1.0).astype("float32")
            if (i + 1) % 1000 == 0:
                print(f"  [market] exec-returns {i+1}/{len(cols)} 只", flush=True)
        return gap, intra

    # ------------------------------------------------------------------ #
    def price_panel(self, field: str = "open") -> pd.DataFrame:
        """后复权价宽表（float32，index=trade_days，columns=union）：field ∈ open/close/high/low。"""
        cols = self.cols
        if self.use_cache and field in ("open", "high", "low", "close"):
            panel_df = cached_panel(f"hfq_{field}", self.trade_days, cols)
            if panel_df is not None:
                return panel_df.astype("float32")
        out = pd.DataFrame(index=self.trade_days, columns=cols, dtype="float32")
        for i, code in enumerate(cols):
            rec = load_json(os.path.join(self.hfq_dir, f"{code}.json"), {}) or {}
            series_value = _code_series(rec, field)
            if series_value is not None:
                out[code] = series_value.reindex(self.trade_days).astype("float32")
            if (i + 1) % 1000 == 0:
                print(f"  [market] {field} {i+1}/{len(cols)} 只", flush=True)
        return out

    # ------------------------------------------------------------------ #
    @classmethod
    def one_shot(cls, trade_days: Any, union: Any, hfq_dir: Any, use_cache: bool = True) -> Any:
        """便捷入口：直接返回 `(gap_ret, intra_ret)`。"""
        return cls(trade_days, union, hfq_dir, use_cache=use_cache).for_days()


# --------------------------------------------------------------------------- #
# 函数式入口（薄委托到 `ExecutionReturns`）
# --------------------------------------------------------------------------- #
def build_price_panel(trade_days: Any, union: Any, hfq_dir: Any, field: Any="open", use_cache: Any=True) -> Any:
    """后复权价宽表（`ExecutionReturns.price_panel`）。"""
    return ExecutionReturns(trade_days, union, hfq_dir, use_cache=use_cache).price_panel(field)


def build_execution_returns(trade_days: Any, union: Any, hfq_dir: Any, use_cache: Any=True) -> Any:
    """开盘成交两段收益（`ExecutionReturns.for_days`）。"""
    return ExecutionReturns(trade_days, union, hfq_dir, use_cache=use_cache).for_days()
