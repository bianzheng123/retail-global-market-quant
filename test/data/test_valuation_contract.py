# -*- coding: utf-8 -*-
"""估值列契约（2026-11-15：9 列 → 6 列）与「按板块剪列」的一致性。

守三件事：
  1. `VALUATION_COLS` 只有 6 列，且**已下线的三列不许回来**（pe_ttm / ps_ttm / float_share）；
  2. 宽表口径 `wide_store.VAL_TABLES` 与列契约逐项相等（少一张表 = 某列永远读不到）；
  3. `daily_basic` 请求字段 / 日线列序 / 非正值口径三处派生量都跟着契约走。
"""
import pytest

from data.store import valuation, wide_store
from data.sources.tushare import valuation_sync

#: 2026-11-15 下线的三列（个股口径零公式消费；`timings` 的 `pe_ttm` 是**指数**估值，另一数据集）
REMOVED = ("pe_ttm", "ps_ttm", "float_share")


def test_columns_are_six():
    assert valuation.VALUATION_COLS == (
        "total_mv", "circ_mv", "turnover_rate", "total_share", "pb", "dv_ttm")


def test_removed_columns_are_gone():
    for col in REMOVED:
        assert col not in valuation.VALUATION_COLS
        assert col not in valuation.TABLE_OF


def test_val_tables_match_contract():
    """宽表名 ↔ 估值字段必须一一对应（漏登记 = 该列不写进宽表）。"""
    assert set(wide_store.VAL_TABLES) == set(valuation.VALUATION_COLS)
    assert {valuation.TABLE_OF[f] for f in valuation.VALUATION_COLS} == \
        set(wide_store.VAL_TABLES.values())


def test_request_fields_follow_contract():
    parts = valuation.TUSHARE_FIELDS.split(",")
    assert parts[:2] == ["ts_code", "trade_date"]
    assert tuple(parts[2:]) == valuation.VALUATION_COLS


def test_daily_cols_follow_contract():
    assert valuation.DAILY_COLS[:10] == (
        "trade_date", "open", "high", "low", "close", "pre_close", "change", "pct_chg",
        "vol", "amount")
    assert valuation.DAILY_COLS[10:] == valuation.VALUATION_COLS
    assert len(valuation.DAILY_COLS) == 16


def test_mv_cols_is_explicit_subset():
    assert set(valuation.MV_COLS) == {"total_mv", "circ_mv", "turnover_rate", "total_share"}
    assert set(valuation.MV_COLS) <= set(valuation.VALUATION_COLS)


def test_sanitize_rules():
    assert valuation.sanitize("pb", -1.0) is None, "负净资产无意义 → 缺失"
    assert valuation.sanitize("pb", 1.5) == 1.5
    assert valuation.sanitize("dv_ttm", 0.0) == 0.0, "0 = 不分红，保留"
    assert valuation.sanitize("dv_ttm", -0.5) is None
    assert valuation.sanitize("total_mv", 0.0) == 0.0, "市值类不参与非正过滤"


def test_policies_only_all():
    assert valuation_sync.POLICIES == {"all": "VALUATION_COLS"}
    with pytest.raises(SystemExit):
        valuation_sync.fetch_valuation_sync(policy="extra")
