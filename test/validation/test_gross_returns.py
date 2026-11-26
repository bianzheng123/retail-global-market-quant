# -*- coding: utf-8 -*-
"""毛收益自检：`validation.metrics.gross_returns`（净 + 成本占比 → 毛）+ 引擎端到端对拍。

跑法：`python test/validation/backtest/test_gross_returns.py`（第 6 组需要 CUDA；无卡时前 5 组仍会跑完并报错退出）

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md` 的「换手与成本」章）：
  1. **手算一致**：`gross = (1+r)(1+c)-1`，逐日对齐；
  2. **缺失按 0**：`cost_ratio` 里没有的日期 → 毛 = 净（不报错、不丢日期）；
  3. **空输入**：空净收益 → 空 dict；空成本 → 毛 = 净；
  4. **单调性**：成本全正时 毛年化 ≥ 净年化，且 `成本拖累` 与 `年化成本占比` 同量级；
  5. **零成本恒等**：`cost_ratio` 全 0 时两条序列逐位相同；
  6. **端到端对拍**（硬依赖 CUDA）：同一组合分别以 `cost=0` 与 `cost=0.002` 跑引擎，
     「加回法」算出的毛年化 vs 真跑零成本的净年化，偏差 < 0.05pp/年。
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))                 # test/validation/
_WS = os.path.dirname(os.path.dirname(_HERE))                      # 工作区根
sys.path.insert(0, os.path.join(_WS, "src"))

from validation.backtest import (BacktestInput, BacktestEngine, BacktestSpec,  # noqa: E402
                      MarketPanel)
from validation.metrics import PerformanceMetrics, gross_returns  # noqa: E402

CODE = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
T_DAYS = 60


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _days(n=T_DAYS):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", periods=n)]


# --------------------------------------------------------------------------- #
def test_manual_formula():
    """1) 逐日手算：`(1+r)(1+c)-1`。"""
    port = {"20200102": 0.01, "20200103": -0.02, "20200106": 0.0}
    cost = {"20200102": 0.002, "20200103": 0.002, "20200106": 0.0}
    got = gross_returns(port, cost)
    for d in port:
        want = (1 + port[d]) * (1 + cost[d]) - 1
        _assert(abs(got[d] - want) < 1e-15, f"[手算] {d}: {got[d]} != {want}")
    _assert(abs(got["20200102"] - 0.01202) < 1e-12, f"[手算] 期望 0.01202，实际 {got['20200102']}")
    print("  ✓ 手算：(1+r)(1+c)-1 逐日一致（含负收益、零成本）")


def test_missing_cost_zero():
    """2) 成本缺失的日期按 0 处理（毛 = 净），且不丢日期。"""
    port = {"20200102": 0.01, "20200103": 0.02}
    got = gross_returns(port, {"20200102": 0.002})
    _assert(got["20200102"] > port["20200102"], "[缺失] 有成本的日期应被加回")
    _assert(got["20200103"] == port["20200103"], "[缺失] 无成本日期必须等于净收益")
    _assert(set(got) == set(port), "[缺失] 日期集合应与净收益一致")
    print("  ✓ 缺失按 0：无成本日期毛=净，日期不丢")


def test_empty_inputs():
    """3) 空输入 / 空成本。"""
    _assert(gross_returns({}, {}) == {}, "[空] 空净收益应返回空 dict")
    _assert(gross_returns(None, None) == {}, "[空] None 应返回空 dict")
    port = {"20200102": 0.01}
    _assert(gross_returns(port, {}) == port, "[空] 空成本 → 毛 = 净")
    _assert(gross_returns(port, None) == port, "[空] None 成本 → 毛 = 净")
    print("  ✓ 空输入：{} / None 均优雅降级")


def test_monotonic_and_drag():
    """4) 成本全正时：毛年化 ≥ 净年化，拖累与年化成本占比同量级。"""
    rng = np.random.default_rng(7)
    days = _days(252)
    rets = {d: float(x) for d, x in zip(days, rng.normal(0.0005, 0.01, len(days)))}
    costs = {d: (0.002 * 0.8 if i % 5 == 0 else 0.0) for i, d in enumerate(days)}
    net = PerformanceMetrics(rets).summary()
    gross = PerformanceMetrics(gross_returns(rets, costs)).summary()
    drag = gross["annual_return"] - net["annual_return"]
    ann_cost = sum(costs.values()) / (len(days) / 252.0)
    _assert(gross["annual_return"] > net["annual_return"], "[单调] 毛年化应高于净年化")
    _assert(abs(drag - ann_cost) < 0.02,
            f"[单调] 成本拖累 {drag:.4f} 与年化成本 {ann_cost:.4f} 应同量级")
    print(f"  ✓ 单调性：毛年化 {gross['annual_return']:.2%} > 净 {net['annual_return']:.2%}"
          f"（拖累 {drag * 100:.2f}pp vs 年化成本 {ann_cost * 100:.2f}pp）")


def test_zero_cost_identity():
    """5) 成本全 0 → 毛序列与净序列逐位相同。"""
    days = _days(30)
    rets = {d: 0.001 * (i % 3 - 1) for i, d in enumerate(days)}
    costs = {d: 0.0 for d in days}
    got = gross_returns(rets, costs)
    _assert(all(got[d] == rets[d] for d in days), "[零成本] 毛应逐位等于净")
    print("  ✓ 零成本：毛 = 净（逐位）")


def _panel(n=T_DAYS, seed=0, constant=False):
    days = _days(n)
    k = len(CODE)
    if constant:
        close = np.full((n, k), 10.0)
        open_ = np.full((n, k), 10.0)
    else:
        rng = np.random.default_rng(seed)
        close = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, (n, k)), axis=0)
        open_ = close * (1.0 + rng.normal(0.0, 0.005, (n, k)))
    prev = np.vstack([close[:1], close[:-1]])
    gap = pd.DataFrame(open_ / prev - 1.0, index=days, columns=CODE)
    intra = pd.DataFrame(close / open_ - 1.0, index=days, columns=CODE)
    ret = pd.DataFrame(close / prev - 1.0, index=days, columns=CODE)
    return (days, MarketPanel.from_frames(
        days, gap, intra, ret=ret,
        open_px=pd.DataFrame(open_, index=days, columns=CODE),
        close_px=pd.DataFrame(close, index=days, columns=CODE)))


def test_end_to_end_against_zero_cost():
    """6) 端到端：加回法的毛年化 ≈ 真跑 cost=0 的净年化（< 0.05pp/年）。

    用**一年**（252 天）窗口：年化系数不再是 4.2 倍放大器，残差才是真实的近似误差
    （实测 0.01pp；60 天窗口会被年化放大到 0.05pp，不代表长期误差）。
    """
    n = 252
    days, panel = _panel(n=n, constant=False, seed=3)
    # 每周换一半仓位：制造持续换手（成本不可忽略）
    targets = {}
    for i in range(0, n, 5):
        picks = CODE[(i // 5) % 2::2] or CODE[:2]
        targets[days[i]] = {c: 1.0 / len(picks) for c in picks}
    inp = BacktestInput(universe={}, weights=targets)

    net_res = BacktestEngine(panel, BacktestSpec(cost=0.002), unit="event").run(inp)
    zero_res = BacktestEngine(panel, BacktestSpec(cost=0.0), unit="event").run(inp)

    _assert(len(net_res.cost_ratio) == len(net_res.port_ret),
            "[端到端] cost_ratio 应与日收益等长")
    _assert(float(net_res.cost_ratio.sum()) > 0, "[端到端] 应有非零成本记录")

    gross = gross_returns(net_res.port_ret.to_dict(), net_res.cost_ratio.to_dict())
    g = PerformanceMetrics(gross).summary()
    z = PerformanceMetrics(zero_res.port_ret.to_dict()).summary()
    diff_pp = abs(g["annual_return"] - z["annual_return"]) * 100
    _assert(diff_pp < 0.05,
            f"[端到端] 加回法毛年化 {g['annual_return']:.4%} 与真跑零成本 "
            f"{z['annual_return']:.4%} 相差 {diff_pp:.3f}pp（要求 < 0.05pp）")
    net = PerformanceMetrics(net_res.port_ret.to_dict()).summary()
    _assert(net["annual_return"] < g["annual_return"], "[端到端] 净年化应低于毛年化")
    print(f"  ✓ 端到端：毛 {g['annual_return']:.3%}（加回法）vs 零成本实跑 "
          f"{z['annual_return']:.3%}，偏差 {diff_pp:.4f}pp；净 {net['annual_return']:.3%}")


def main():
    print("[gross-returns] 毛收益口径自检（validation.metrics.gross_returns）")
    test_manual_formula()
    test_missing_cost_zero()
    test_empty_inputs()
    test_monotonic_and_drag()
    test_zero_cost_identity()
    test_end_to_end_against_zero_cost()
    print("[gross-returns] ✓ 6 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
