# -*- coding: utf-8 -*-
"""`selection_bridge` 的不变量：执行日偏移只认 `EXEC_OFFSET`、空仓期次 = 清仓、末端不成交。

为什么单独测：这个桥是「策略只写一份」的接缝——策略给的是「期次 → (代码, 权重)」，
引擎要的是「执行日 → 权重」。两边的日期错一位，回测照样跑得通、只是收益率整体平移，
不会报错也不会变红。所以用机械不变量守住三件事：
① `next_open` = +1 交易日、`same_close` = +0；② 空 tuple 必须落成「当天清仓」；
③ 信号日在数据末端（没有下一交易日）时该期直接丢弃，不往后顺延。
"""
from __future__ import annotations

import os
import sys

import pytest

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

DAYS = ["20260105", "20260106", "20260107", "20260108"]


def _sel(holdings):
    from structs.strategy.strategy import Selection

    return Selection(dates=tuple(holdings), holdings=holdings)


def test_exec_offset_comes_from_single_source():
    from validation.backtest.backtest_spec import EXEC_OFFSET
    from validation.backtest.selection_bridge import exec_day_of

    assert exec_day_of("20260105", DAYS, fill_at="next_open") == DAYS[1]
    assert exec_day_of("20260105", DAYS, fill_at="same_close") == DAYS[0]
    assert exec_day_of("20260105", DAYS, fill_at="intraday") == DAYS[1]
    assert set(EXEC_OFFSET) == {"next_open", "same_close", "breakout_close", "intraday"}


def test_tail_signal_is_dropped_not_shifted():
    from validation.backtest.selection_bridge import exec_day_of

    assert exec_day_of(DAYS[-1], DAYS, fill_at="next_open") == ""      # 末端没有下一日
    assert exec_day_of("20991231", DAYS, fill_at="same_close") == ""   # 不在日历里


def test_selection_maps_to_input():
    from validation.backtest.selection_bridge import selection_to_input

    sel = _sel({"20260105": (("000001.SZ", 0.6), ("000002.SZ", 0.4)),
                "20260106": ()})
    bt = selection_to_input(sel, trade_days=DAYS, fill_at="next_open")
    assert bt.universe["20260105"] == ("000001.SZ", "000002.SZ")
    assert bt.universe["20260106"] == ()                      # 空仓期次 = 当天清仓
    assert bt.weights["20260106"] == {"000001.SZ": 0.6, "000002.SZ": 0.4}
    assert "20260107" not in bt.weights                        # 空仓期次不产权重
    assert abs(sum(bt.weights["20260106"].values()) - 1.0) < 1e-12


def test_partial_position_uses_stock_weight_not_short_weights():
    """半仓必须写成「相对权重 1.0 + stock_weight 0.3」，**不是**「相对权重 0.3」。

    2026-11-20 口径统一后，`holdings` 是持仓内相对权重（Σ≈1），现金由 `stock_weight`
    表达。桥会按 `stock_weight` 缩放，余额自然留成现金（不补满仓）。
    """
    from structs.strategy.strategy import Selection
    from validation.backtest.selection_bridge import selection_to_input

    bt = selection_to_input(
        Selection(dates=("20260105",), holdings={"20260105": (("000001.SZ", 1.0),)},
                  stock_weight=0.3),
        trade_days=DAYS)
    assert abs(sum(bt.weights["20260106"].values()) - 0.3) < 1e-12


def test_bad_fill_at_fails_loudly():
    from validation.backtest.selection_bridge import selection_to_input

    with pytest.raises(SystemExit):
        selection_to_input(_sel({"20260105": ()}), trade_days=DAYS, fill_at="t0")


def test_stock_weight_is_the_single_multiplier():
    """`stock_weight` 是唯一的「相对权重 × 总仓位」乘法点：0.5 → 权重减半，0 → 全零。"""
    from structs.strategy.strategy import Selection
    from validation.backtest.selection_bridge import selection_to_input

    rows = {"20260105": (("000001.SZ", 0.6), ("000002.SZ", 0.4))}
    half = selection_to_input(Selection(dates=("20260105",), holdings=rows, stock_weight=0.5),
                              trade_days=DAYS)
    assert abs(half.weights["20260106"]["000001.SZ"] - 0.30) < 1e-12
    assert abs(sum(half.weights["20260106"].values()) - 0.5) < 1e-12

    flat = selection_to_input(Selection(dates=("20260105",), holdings=rows, stock_weight=0.0),
                              trade_days=DAYS)
    assert all(weight == 0.0 for weight in flat.weights["20260106"].values())


def test_total_asset_weights_are_rejected():
    """误传「占总资产」权重（Σ>1.5）必须在桥上硬失败，不许静默放大仓位。"""
    from structs.strategy.strategy import Selection
    from validation.backtest.selection_bridge import selection_to_input

    bad = Selection(dates=("20260105",),
                    holdings={"20260105": (("A", 0.8), ("B", 0.8), ("C", 0.5))})
    with pytest.raises(SystemExit):
        selection_to_input(bad, trade_days=DAYS)
