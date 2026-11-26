# -*- coding: utf-8 -*-
"""A 股逐项成本模型自检（`validation.backtest.cost` + 引擎逐票计费）。

跑法：`python test/validation/backtest/test_cost_itemized.py`（第 6/7 组需要 CUDA）

覆盖（对应 `docs/02_开发infra/模块_执行总览与选股链路.md` 的 `src/validation/backtest/cost/__init__.py` 小节）：
  1. **单笔手算**：`max(金额×佣金, 最低佣金) + 金额×双向规费 + (卖出 ? 金额×印花税 : 0)`；
  2. **最低佣金边界**：数额刚好越过 `min_commission / commission` 时不再触发；
  3. **买卖不对称**：卖出 − 买入 = 金额 × 印花税；
  4. **规模效应**：持仓越分散（每票金额越小）等效 bps 越高；
  5. **成本计划**：`min_comm_w = min_commission / capital`，且 `itemized` 之外的口径返回 None；
  6. **引擎逐票计费**：同一组合 itemized 的成本严格低于对称 0.2%，且都 > 0；
  7. **旧路径不变**：`cost_plan=None` 时逐位等于纯标量费率的结果。
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_WS, "src"))

from validation.backtest import (BacktestInput, BacktestEngine, BacktestSpec,  # noqa: E402
                      MarketPanel)
from validation.backtest.cost import (  # noqa: E402
    ASHARE_ITEMIZED, ashare_cost_plan, ashare_order_cost, ashare_side_bps,
    resolve_cost, resolve_cost_plan,
)

CODE = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
N_DAYS = 40


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _days(n=N_DAYS):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", periods=n)]


# --------------------------------------------------------------------------- #
def test_order_cost_manual():
    """1) 单笔手算：5000 元单边（佣金 1.25 元 < 5 元 → 触发最低佣金）。"""
    c = ASHARE_ITEMIZED
    reg = float(c["transfer_fee"]) + float(c["handling_fee"]) + float(c["supervision_fee"])
    buy = ashare_order_cost(5000, "buy")
    sell = ashare_order_cost(5000, "sell")
    _assert(buy["min_hit"] and sell["min_hit"], "[手算] 5000 元单笔应触发最低佣金")
    _assert(abs(buy["commission"] - float(c["min_commission"])) < 1e-9,
            f"[手算] 佣金应为最低 {c['min_commission']}，实际 {buy['commission']}")
    _assert(abs(buy["reg_fee"] - 5000 * reg) < 1e-6, "[手算] 双向规费 = 金额 × 三项之和")
    _assert(buy["stamp"] == 0.0, "[手算] 买入不应有印花税")
    _assert(abs(sell["stamp"] - 5000 * float(c["stamp_duty_sell"])) < 1e-9,
            "[手算] 卖出印花税 = 金额 × 0.05%")
    _assert(abs(buy["bps"] - 10.641) < 1e-3, f"[手算] 买入 bps 期望 10.641，实际 {buy['bps']}")
    _assert(abs(sell["bps"] - 15.641) < 1e-3, f"[手算] 卖出 bps 期望 15.641，实际 {sell['bps']}")
    print(f"  ✓ 单笔手算：5000 元 买 {buy['bps']:.3f}bp / 卖 {sell['bps']:.3f}bp（含最低佣金）")


def test_min_commission_boundary():
    """2) 最低佣金边界：金额 × 佣金率 = 5 元 时不再触发。"""
    c = ASHARE_ITEMIZED
    edge = float(c["min_commission"]) / float(c["commission"])
    below = ashare_order_cost(edge * 0.99, "buy")
    above = ashare_order_cost(edge * 1.01, "buy")
    _assert(below["min_hit"] is True, "[边界] 略低于临界应触发最低佣金")
    _assert(abs(below["commission"] - 5.0) < 1e-9, "[边界] 触发时佣金恰为 5 元")
    _assert(above["min_hit"] is False, "[边界] 略高于临界不应触发")
    _assert(abs(above["commission"] - edge * 1.01 * float(c["commission"])) < 1e-6,
            "[边界] 不触发时佣金 = 金额 × 佣金率")
    print(f"  ✓ 最低佣金边界：临界金额 {edge:.0f} 元（= 5 / 万2.5）")


def test_buy_sell_asymmetry():
    """3) 卖出 − 买入 = 金额 × 印花税（其余分项相同）。"""
    for notional in (3000.0, 5000.0, 200000.0):
        buy = ashare_order_cost(notional, "buy")
        sell = ashare_order_cost(notional, "sell")
        diff = sell["total"] - buy["total"]
        want = notional * float(ASHARE_ITEMIZED["stamp_duty_sell"])
        _assert(abs(diff - want) < 1e-6,
                f"[不对称] {notional:.0f} 元：卖-买 {diff:.6f} != 印花税 {want:.6f}")
    print("  ✓ 买卖不对称：差额恰为印花税（仅卖出）")


def test_scale_effect():
    """4) 规模效应：持仓越分散（每票金额越小），等效 bps 越高。"""
    b20 = ashare_side_bps(capital=100000, n_legs=20)
    b50 = ashare_side_bps(capital=100000, n_legs=50)
    _assert(abs(b20["notional"] - 5000) < 1e-9, "[规模] 10 万 ÷ 20 只 = 5000 元/票")
    _assert(b50["buy_bps"] > b20["buy_bps"], "[规模] 分散到 50 只，单边 bps 应更高")
    _assert(b20["min_hit_ratio"] == 1.0, "[规模] 5000 元/票必然触发最低佣金")
    print(f"  ✓ 规模效应：20 只 买 {b20['buy_bps']:.1f}bp / 50 只 买 {b50['buy_bps']:.1f}bp")


def test_cost_plan():
    """5) 成本计划：min_comm_w = min_commission / capital；非 itemized 返回 None。"""
    plan = ashare_cost_plan(capital=100000)
    _assert(plan["model"] == "itemized", "[计划] model 应为 itemized")
    _assert(abs(plan["min_comm_w"] - 5.0 / 100000) < 1e-12,
            f"[计划] min_comm_w 期望 5e-5，实际 {plan['min_comm_w']}")
    _assert(abs(plan["reg_rate"] - (float(ASHARE_ITEMIZED["transfer_fee"])
                                    + float(ASHARE_ITEMIZED["handling_fee"])
                                    + float(ASHARE_ITEMIZED["supervision_fee"]))) < 1e-15,
            "[计划] reg_rate 应为三项规费之和")
    _assert(resolve_cost_plan("0.2%") is None, "[计划] 对称档位不应产出计划")
    _assert(resolve_cost_plan(0.002) is None, "[计划] 数值费率不应产出计划")
    _assert(resolve_cost_plan("itemized") is not None, "[计划] itemized 应产出计划")
    _assert(abs(resolve_cost("itemized") - resolve_cost(None)) < 1e-15,
            "[计划] resolve_cost(None) 应等于 itemized 的对称等效")
    print(f"  ✓ 成本计划：min_comm_w={plan['min_comm_w']:.2e}，对称等效 {resolve_cost(None):.4%}")


def _panel(n=N_DAYS, seed=5):
    days = _days(n)
    rng = np.random.default_rng(seed)
    close = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, (n, len(CODE))), axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.005, (n, len(CODE))))
    prev = np.vstack([close[:1], close[:-1]])
    gap = pd.DataFrame(open_ / prev - 1.0, index=days, columns=CODE)
    intra = pd.DataFrame(close / open_ - 1.0, index=days, columns=CODE)
    ret = pd.DataFrame(close / prev - 1.0, index=days, columns=CODE)
    return days, MarketPanel.from_frames(
        days, gap, intra, ret=ret,
        open_px=pd.DataFrame(open_, index=days, columns=CODE),
        close_px=pd.DataFrame(close, index=days, columns=CODE))


def _targets(days):
    return {days[i]: {c: 0.25 for c in CODE} for i in range(0, N_DAYS, 5)}


def test_engine_itemized_vs_flat():
    """6) 引擎：itemized 成本严格低于对称 0.2%，且 min_comm_hit 有记录。"""
    days, panel = _panel()
    inp = BacktestInput(universe={}, weights=_targets(days))
    flat = BacktestEngine(panel, BacktestSpec(cost=0.002), unit="event").run(inp)
    item = BacktestEngine(
        panel, BacktestSpec(cost=resolve_cost("itemized"),
                            cost_plan=resolve_cost_plan("itemized")), unit="event").run(inp)
    c_flat = float(np.nansum(flat.cost_ratio.values))
    c_item = float(np.nansum(item.cost_ratio.values))
    _assert(c_flat > 0 and c_item > 0, "[引擎] 两种口径都应扣到成本")
    _assert(c_item < c_flat, f"[引擎] itemized 成本应低于 0.2%：{c_item:.6f} vs {c_flat:.6f}")
    _assert(int(item.stats.get("min_comm_hit") or 0) > 0, "[引擎] 应记录最低佣金触发笔数")
    print(f"  ✓ 引擎逐票计费：itemized Σ成本 {c_item:.6f} < 0.2% {c_flat:.6f}；"
          f"触发最低佣金 {int(item.stats.get('min_comm_hit') or 0)} 笔")


def test_legacy_path_identical():
    """7) 旧路径不变：`cost_plan=None` 两次跑净值逐位相同（对称费率仍是唯一输入）。"""
    days, panel = _panel(seed=9)
    inp = BacktestInput(universe={}, weights=_targets(days))
    a = BacktestEngine(panel, BacktestSpec(cost=0.002), unit="event").run(inp)
    b = BacktestEngine(panel, BacktestSpec(cost=0.002, cost_plan=None), unit="event").run(inp)
    _assert(np.array_equal(a.nav.values, b.nav.values), "[旧路径] cost_plan=None 应逐位不变")
    _assert(int(b.stats.get("min_comm_hit") or 0) == 0, "[旧路径] 不应产生最低佣金计数")
    print("  ✓ 旧路径不变：cost_plan=None 与纯标量费率逐位一致")


def main():
    print("[cost-itemized] A 股逐项成本自检")
    test_order_cost_manual()
    test_min_commission_boundary()
    test_buy_sell_asymmetry()
    test_scale_effect()
    test_cost_plan()
    test_engine_itemized_vs_flat()
    test_legacy_path_identical()
    print("[cost-itemized] ✓ 7 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
