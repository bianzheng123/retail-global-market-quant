# -*- coding: utf-8 -*-
"""调仓规划器自检（`validation.backtest.rebalance.plan`）：五条规则各一条断言。

跑法：`python test/validation/backtest/test_rebalance.py`

  · 卖出优先：目标里没有的持仓先卖，卖出的钱买新票；
  · 卖不出续持：开盘跌停/停牌 → 保留原权重 + 进 pending；
  · 买不进摊满：涨停/停牌买不进的权重摊给可买标的（`fill_to_full=True`）；
  · 买不进留现金：`fill_to_full=False` 时缺口留现金；
  · no-trade band：偏离小于阈值不动；
  · 空目标语义：`liquidate` 清仓 / `noop` 保持持仓。
"""
import os
import sys

import numpy as np

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.backtest import rebalance as rb  # noqa: E402
from common.util import gpu  # noqa: E402

N = 4                                   # A B C D
T = gpu.torch()
DEV = gpu.require_cuda()
F64 = dict(dtype=T.float64, device=DEV)
FALSE = T.zeros((1, N), dtype=T.bool, device=DEV)
FALSE_ROW = T.zeros(N, dtype=T.bool, device=DEV)
TRUE_ROW = T.ones(1, dtype=T.bool, device=DEV)
FALSE_1 = T.zeros(1, dtype=T.bool, device=DEV)


def _vec(vals):
    """`{i: w}` → `(1, N)` 张量。"""
    out = T.zeros((1, N), **F64)
    for i, w in vals.items():
        out[0, i] = w
    return out


def _row(idx):
    """`set[int]` → `(N,)` bool 掩码（广播成 (1,N) 由调用方做）。"""
    out = T.zeros(N, dtype=T.bool, device=DEV)
    for i in idx:
        out[i] = True
    return out


def _run(cur, tgt, *, has_target=True, liquidate=False, pending=None,
         up=(), down=(), no_open=(), max_lev=1e9, fill_to_full=True, band=0.0):
    cur_t = _vec(cur)
    tgt_t = _vec(tgt)
    return rb.plan(
        cur_t, tgt_t, hold_mask=cur_t > 0,
        has_target=T.ones(1, dtype=T.bool, device=DEV) if has_target else FALSE_1,
        liquidate=T.ones(1, dtype=T.bool, device=DEV) if liquidate else FALSE_1,
        pending_exit=_row(pending or ())[None, :].expand(1, N),
        up=_row(up)[None, :], down=_row(down)[None, :], no_open=_row(no_open)[None, :],
        max_leverage=max_lev, fill_to_full=fill_to_full, band=band)


def _w(pl):
    return [round(float(x), 9) for x in pl.new_w[0].tolist()]


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_sell_first():
    """卖出优先：目标里没有的持仓全部清掉，新票按目标权重建仓。"""
    pl = _run({0: 0.5, 1: 0.5}, {2: 1.0})
    _assert(_w(pl) == [0.0, 0.0, 1.0, 0.0], f"[卖出优先] 权重应为 C=1，实际 {_w(pl)}")
    _assert(pl.sold[0, :2].all().item(), "[卖出优先] A/B 应被标记 sold")
    _assert(pl.bought[0, 2].item(), "[卖出优先] C 应被标记 bought")
    _assert(abs(float(pl.turn[0]) - 1.0) < 1e-9, f"[卖出优先] 换手应为 1.0，实际 {pl.turn[0]}")
    print("  ✓ 卖出优先：A/B 清仓 → C 满仓，turn=1.0")


def test_blocked_sell_keeps_weight():
    """跌停卖不出：保留原权重 + 进 pending；买入预算扣掉卖不出的旧仓。"""
    pl = _run({0: 0.5, 1: 0.5}, {2: 1.0}, down={1})
    _assert(_w(pl) == [0.0, 0.5, 0.5, 0.0], f"[卖不出] 应为 B=0.5 + C=0.5，实际 {_w(pl)}")
    _assert(pl.pending[0, 1].item(), "[卖不出] B 应进 pending 集合")
    _assert(abs(float(pl.stuck_w[0]) - 0.5) < 1e-9, f"[卖不出] stuck_w 应为 0.5，实际 {pl.stuck_w[0]}")
    print("  ✓ 卖不出续持：B 保留 0.5 并进 pending，买入预算只剩 0.5")


def test_blocked_buy_fill_to_full():
    """涨停买不进 + fill_to_full：跳过 C，权重摊给可买的 D。"""
    pl = _run({}, {2: 0.5, 3: 0.5}, up={2})
    _assert(_w(pl) == [0.0, 0.0, 0.0, 1.0], f"[摊满] 应全给 D，实际 {_w(pl)}")
    _assert(pl.blocked_buy[0, 2].item(), "[摊满] C 应记 blocked_buy")
    pl2 = _run({}, {2: 0.5, 3: 0.5}, up={2}, fill_to_full=False)
    _assert(_w(pl2) == [0.0, 0.0, 0.0, 0.5], f"[留现金] 应只买 D=0.5，实际 {_w(pl2)}")
    print("  ✓ 买不进：摊满 → D=1.0；严格口径 → D=0.5 留现金")


def test_no_trade_band():
    """偏离小于 band 不动（避免为 0.2% 的偏离付双边成本）。"""
    pl = _run({0: 0.5, 1: 0.5}, {0: 0.52, 1: 0.48}, band=0.05)
    _assert(_w(pl) == [0.5, 0.5, 0.0, 0.0], f"[band] 应完全不动，实际 {_w(pl)}")
    _assert(abs(float(pl.turn[0])) < 1e-12, f"[band] 换手应为 0，实际 {pl.turn[0]}")
    pl2 = _run({0: 0.5, 1: 0.5}, {0: 0.52, 1: 0.48})
    _assert(abs(float(pl2.turn[0]) - 0.02) < 1e-9, f"[band 关闭] 换手应为 0.02，实际 {pl2.turn[0]}")
    print("  ✓ no-trade band：偏离 2% < 5% → 不交易；关闭 band → 换手 0.02")


def test_empty_target_semantics():
    """空目标：noop 保持持仓，liquidate 全部平仓。"""
    pl_noop = _run({0: 1.0}, {}, has_target=True)
    _assert(_w(pl_noop) == [1.0, 0.0, 0.0, 0.0], f"[noop] 应保持 A=1，实际 {_w(pl_noop)}")
    pl_liq = _run({0: 1.0}, {}, has_target=True, liquidate=True)
    _assert(_w(pl_liq) == [0.0, 0.0, 0.0, 0.0], f"[liquidate] 应清仓，实际 {_w(pl_liq)}")
    _assert(pl_liq.sold[0, 0].item(), "[liquidate] A 应标记 sold")
    print("  ✓ 空目标：noop 保持持仓 / liquidate 清仓")


def test_no_signal_keeps_holdings():
    """当日无目标（has_target=False）：只处理待卖，其余持仓原样保留。"""
    pl = _run({0: 0.6, 1: 0.4}, {}, has_target=False)
    _assert(_w(pl) == [0.6, 0.4, 0.0, 0.0], f"[无信号] 应保持持仓，实际 {_w(pl)}")
    _assert(abs(float(pl.turn[0])) < 1e-12, f"[无信号] 换手应为 0，实际 {pl.turn[0]}")
    pl2 = _run({0: 0.6, 1: 0.4}, {}, has_target=False, pending={1})
    _assert(_w(pl2) == [0.6, 0.0, 0.0, 0.0], f"[待卖] 应卖掉 B，实际 {_w(pl2)}")
    print("  ✓ 无信号：保持持仓；待卖列表单独处理")


def main() -> int:
    tests = (test_sell_first, test_blocked_sell_keeps_weight, test_blocked_buy_fill_to_full,
             test_no_trade_band, test_empty_target_semantics, test_no_signal_keeps_holdings)
    for fn in tests:
        fn()
    print(f"[test_rebalance] ✓ {len(tests)} 项全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
