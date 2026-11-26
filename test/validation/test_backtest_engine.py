# -*- coding: utf-8 -*-
"""回测引擎自检：PIT / 杠杆计息 / 超限缩放 / 涨跌停可成交性 / batch 一致性。

跑法：`python test/validation/backtest/test_backtest_engine.py`（本机硬依赖 CUDA；无卡直接报错）

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md` 的回测引擎小节）：
  1. **point-in-time**：篡改 t 之后的全部行情，t 及之前的净值逐位不变；
  2. **杠杆计息**：`Σw = 1.5` 且融资年化 8% 时，日收益比无杠杆版每日低
     `(0.5 × 8% / 252)`，且收盘总仓位恒为 1.5；
  3. **超限缩放**：目标权重和 2.0 > 门限 1.5 → 等比缩放到 1.5 + `stats["leverage_clipped"]`；
  4. **涨跌停**：开盘涨停的票买不进（记 `blocked_buy`，仓位留现金）；
  5. **batch**：`B=4` 与逐条 `B=1` 的净值**逐位相同**（B=1 是 batch 的特例）。
"""
import os
import sys

import numpy as np
import pandas as pd

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.backtest import (BacktestInput, BacktestEngine, BacktestSpec,  # noqa: E402
                      MarketPanel)


def _in(targets):
    """目标权重 dict → 统一输入（事件单位：键就是执行日，不做周期校验）。"""
    return BacktestInput(universe={}, weights=targets)

T_DAYS = 60
CODE = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]


def _days(n=T_DAYS):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", periods=n)]


def _frames(constant=False, seed=0, n=T_DAYS):
    """构造 (T, N) 的行情四件套；`constant=True` 时价格恒为 10（收益全 0，便于精确断言）。"""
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
    close_df = pd.DataFrame(close, index=days, columns=CODE)
    open_df = pd.DataFrame(open_, index=days, columns=CODE)
    return days, gap, intra, ret, close_df, open_df


def _panel(constant=False, seed=0, perturb_after=None, n=T_DAYS, limit_map=None):
    """构造 MarketPanel；`perturb_after=k` 时把 k 之后的所有行情替换成另一套（PIT 用）。"""
    days, gap, intra, ret, close_df, open_df = _frames(constant=constant, seed=seed, n=n)
    if perturb_after is not None:
        _d2, gap2, intra2, ret2, close2, open2 = _frames(constant=False, seed=seed + 999, n=n)
        cut = perturb_after + 1
        for df, df2 in ((gap, gap2), (intra, intra2), (ret, ret2),
                        (close_df, close2), (open_df, open2)):
            df.iloc[cut:] = df2.iloc[cut:].to_numpy()
    return MarketPanel.from_frames(days, gap, intra, ret=ret, open_px=open_df,
                                   close_px=close_df, limit_map=limit_map)


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


# --------------------------------------------------------------------------- #
def test_pit():
    """篡改 t 之后的行情：t 及之前的净值必须**逐位**不变。"""
    days = _days()
    k = 30
    panel_a = _panel(seed=1)
    panel_b = _panel(seed=1, perturb_after=k)
    spec = BacktestSpec(cost=0.002)
    targets = {days[i]: {CODE[0]: 1.0, CODE[1]: 0.6} for i in range(0, T_DAYS, 7)}
    ra = BacktestEngine(panel_a, spec, unit="event").run(_in(targets))
    rb_ = BacktestEngine(panel_b, spec, unit="event").run(_in(targets))
    _assert(np.array_equal(ra.nav.values[:k], rb_.nav.values[:k]),
            f"[PIT] 第 {k} 天之前的净值被未来行情影响：\n{ra.nav.values[:k]}\n{rb_.nav.values[:k]}")
    _assert(not np.array_equal(ra.nav.values, rb_.nav.values), "[PIT] 篡改未来后净值应当变化")
    print("  ✓ PIT：篡改 t 之后行情，t 之前净值逐位不变")


def test_leverage_cost():
    """杠杆：无利息时总仓位恒 1.5；加 8% 年化后日收益 ≈ −(0.5 × 8% / 252)。"""
    days = _days()
    panel = _panel(constant=True)
    targets = {days[0]: {CODE[0]: 1.5}}
    lev0 = BacktestSpec(cost=0.0, allow_leverage=True, max_leverage=1.5, margin_rate=0.0)
    lev8 = BacktestSpec(cost=0.0, allow_leverage=True, max_leverage=1.5, margin_rate=0.08)
    nolev = BacktestSpec(cost=0.0, allow_leverage=False)
    r0 = BacktestEngine(panel, lev0, unit="event").run(_in(targets))
    r8 = BacktestEngine(panel, lev8, unit="event").run(_in(targets))
    # 不开杠杆时 1.5 > 门限 1.0 → 缩放为 1.0
    r_no = BacktestEngine(panel, nolev, unit="event").run(_in(targets))

    _assert(abs(r_no.gross.iloc[0] - 1.0) < 1e-9,
            f"[杠杆] 未开杠杆时总仓位应为 1.0，实际 {r_no.gross.iloc[0]}")
    _assert(abs(r0.gross.iloc[0] - 1.5) < 1e-9,
            f"[杠杆] 无利息时总仓位应恒为 1.5，实际 {r0.gross.iloc[0]}")
    _assert(abs(r0.nav.iloc[-1] - 1.0) < 1e-12, "[杠杆] 平坦行情 + 零成本零利息应保持净值 1.0")
    daily_drag = 0.5 * 0.08 / 252.0
    got = float(r8.port_ret.mean())
    _assert(abs(got + daily_drag) < 1e-5,
            f"[杠杆] 日均收益应约 -{daily_drag:.8f}（融资利息），实际 {got:.10f}")
    _assert(r8.nav.iloc[-1] < r0.nav.iloc[-1], "[杠杆] 计息后净值应低于无息版本")
    _assert(abs(r8.stats["leverage_clipped"]) == 0, "[杠杆] 1.5x 未超门限，不应触发缩放")
    print(f"  ✓ 杠杆：1.5x 无息 gross=1.5；年化 8% → 日均拖累 {daily_drag:.2e}")


def test_leverage_clip():
    """目标权重和 2.0 > 门限 1.5 → 等比缩放到 1.5 并计入 stats（不报错）。"""
    days = _days()
    panel = _panel(constant=True)
    targets = {days[0]: {CODE[0]: 1.0, CODE[1]: 1.0}}
    spec = BacktestSpec(cost=0.0, allow_leverage=True, max_leverage=1.5, margin_rate=0.0)
    res = BacktestEngine(panel, spec, unit="event").run(_in(targets))
    _assert(abs(res.gross.iloc[0] - 1.5) < 1e-9,
            f"[缩放] 缩放后总仓位应为 1.5，实际 {res.gross.iloc[0]}")
    _assert(res.stats["leverage_clipped"] == 1,
            f"[缩放] leverage_clipped 应为 1，实际 {res.stats['leverage_clipped']}")
    _assert(abs(res.stats["leverage_clip_max_raw"] - 2.0) < 1e-9,
            f"[缩放] 原始 Σw 应记录为 2.0，实际 {res.stats['leverage_clip_max_raw']}")
    _assert(res.stats["leverage_clip_sample_days"][0] == days[0], "[缩放] 应记录超限日期")
    print(f"  ✓ 超限缩放：Σw=2.0 → 1.5x，leverage_clip_max_raw="
          f"{res.stats['leverage_clip_max_raw']:.2f}")


def test_limit_up_blocks_buy():
    """开盘涨停买不进：仓位留现金，记 blocked_buy。"""
    days = _days()
    panel = _panel(constant=True, limit_map={days[0]: {"up": {CODE[0]}}})
    spec = BacktestSpec(cost=0.0, allow_leverage=False)
    res = BacktestEngine(panel, spec, unit="event").run(_in({days[0]: {CODE[0]: 1.0}}))
    _assert(res.stats["blocked_buy"] == 1,
            f"[涨停] blocked_buy 应为 1，实际 {res.stats['blocked_buy']}")
    _assert(abs(res.gross.iloc[0]) < 1e-12,
            f"[涨停] 买不进时不应有持仓，实际 gross={res.gross.iloc[0]}")
    _assert(abs(res.nav.iloc[-1] - 1.0) < 1e-12, "[涨停] 全程空仓应保持净值 1.0")
    print("  ✓ 涨停：买不进 → 仓位留现金（gross=0，blocked_buy=1）")


def test_delist_recovery():
    """退市按回收率 0 结算：净值一次性下跌该仓权重，记 delist 交易。"""
    days = _days()
    panel = _panel(constant=True)
    spec = BacktestSpec(cost=0.0, allow_leverage=False)
    targets = {days[0]: {CODE[0]: 1.0}}
    # 把 CODE[0] 的退市日设成第 5 天：通过重建 panel 注入 delist 掩码
    n = T_DAYS
    dl = np.zeros((n, len(CODE)), dtype=bool)
    dl[5:, 0] = True
    panel_dl = MarketPanel(panel.trade_days, panel.codes,
                           panel.gap_raw.cpu().numpy(), panel.intra_raw.cpu().numpy(),
                           ret=panel.ret_raw.cpu().numpy(), delist=dl)
    res = BacktestEngine(panel_dl, spec, unit="event").run(_in(targets))
    _assert(res.stats["delist_exits"] == 1, f"[退市] delist_exits 应为 1，实际 {res.stats['delist_exits']}")
    _assert(abs(res.nav.iloc[-1]) < 1e-12, f"[退市] 归零后净值应为 0，实际 {res.nav.iloc[-1]}")
    print("  ✓ 退市：回收率 0 → 净值归零（delist_exits=1）")


def test_batch_matches_single():
    """B=4 与逐条 B=1 逐位一致（B=1 只是 batch 的特例）。"""
    days = _days()
    panel = _panel(seed=3)
    spec = BacktestSpec(cost=0.002, allow_leverage=True, max_leverage=1.5, margin_rate=0.05)
    batch = [
        {days[i]: {CODE[0]: 1.0, CODE[1]: 0.5} for i in range(0, T_DAYS, 5)},
        {days[i]: {CODE[2]: 1.2} for i in range(0, T_DAYS, 10)},
        {days[i]: {CODE[0]: 0.6, CODE[3]: 0.6} for i in range(0, T_DAYS, 3)},
        {days[i]: {c: 0.4 for c in CODE} for i in range(0, T_DAYS, 20)},
    ]
    bt = BacktestEngine(panel, spec, unit="event")
    many = bt.run_batch([_in(t) for t in batch])
    for b, tg in enumerate(batch):
        one = bt.run(_in(tg))
        diff = float(np.max(np.abs(many[b].nav.values - one.nav.values)))
        # 归约顺序不同会带来 1ulp 级差异；超过 1e-12 就说明是口径不一致而不是浮点噪声
        _assert(diff < 1e-12, f"[batch] 第 {b} 条与单条结果不一致：最大差 {diff:.3e}")
    print("  ✓ batch：B=4 与逐条 B=1 一致（最大差 < 1e-12）")


def test_batch_stats_per_series():
    """batch 的**统计量逐条独立**（2026-11-21 修的广播 bug）。

    旧实现对 `(B,)`/`(B,N)` 张量直接 `.sum()` 得到标量再 `+=`，等于把「6 条的和」
    广播回每条（实测 B=6 时 `n_trades` 报 480 而不是 80）。
    """
    days = _days()
    panel = _panel(seed=11)
    spec = BacktestSpec(cost=0.002)
    targets = {days[i]: {CODE[0]: 0.5, CODE[1]: 0.5} for i in range(0, T_DAYS, 5)}
    bt = BacktestEngine(panel, spec, unit="event")
    many = bt.run_batch([_in(targets) for _ in range(6)])
    one = bt.run(_in(targets))
    counts = [int(r.stats["n_trades"]) for r in many]
    _assert(all(c == int(one.stats["n_trades"]) for c in counts),
            f"[batch-stats] 每条 n_trades 应等于单条 {one.stats['n_trades']}，实际 {counts}")
    _assert(all(r.stats["cash_turnover"] == one.stats["cash_turnover"] for r in many),
            "[batch-stats] cash_turnover 不应随 B 放大")
    print(f"  ✓ batch 统计逐条独立：n_trades={counts[0]}（B=6 不放大）")


def test_batch_position_series():
    """逐条 `position_series`（`(T,B)`）与单条一致；`None` 与序列**禁止混排**。"""
    days = _days()
    panel = _panel(seed=5)
    spec = BacktestSpec(cost=0.002)
    targets = {days[i]: {CODE[0]: 0.6, CODE[1]: 0.4} for i in range(0, T_DAYS, 4)}
    bt = BacktestEngine(panel, spec, unit="event")
    pos_a = {days[i]: (0.5 if i % 3 == 0 else 1.0) for i in range(0, T_DAYS, 4)}
    pos_b = {days[i]: 0.8 for i in range(0, T_DAYS, 4)}
    many = bt.run_batch([_in(targets)] * 3, position_series=[pos_a, pos_b, pos_a])
    for b, pos in enumerate((pos_a, pos_b, pos_a)):
        one = bt.run(_in(targets), position_series=pos)
        diff = float(np.max(np.abs(many[b].nav.values - one.nav.values)))
        _assert(diff < 1e-12, f"[position] 第 {b} 条与单条不一致：最大差 {diff:.3e}")
    try:
        bt.run_batch([_in(targets)] * 2, position_series=[None, pos_a])
    except SystemExit as exc:
        _assert("不能混排" in str(exc), f"[position] 报错文案应说明混排：{exc}")
    else:
        raise AssertionError("[position] None 与序列混排应直接报错（两条路径浮点不等价）")
    print("  ✓ 逐条 position_series 与单条一致；混排 None 明确报错")


def test_batch_universe_per_series():
    """逐条成分股（各批 universe 不同）时 batch 与单条**逐位一致**（2026-11-21 修的既有 bug）。

    旧实现只有一张 `(T,N)` 成分股掩码，在 `for b` 里逐批写同一张表 → 后一批**覆盖**前一批，
    于是把 universe 不同的候选合并成批时，前 B-1 条会拿到最后一条的候选域（净值差 3~7%）。
    单独 `run()`（B=1）永远看不出来，所以这个 bug 在引入批量化之前一直潜伏。
    """
    days = _days()
    panel = _panel(seed=13)
    spec = BacktestSpec(cost=0.002)
    targets = {days[i]: {CODE[0]: 0.5, CODE[2]: 0.5} for i in range(0, T_DAYS, 4)}
    # 每批用**不同**的成分股子集（含空集日与部分日）
    universes = []
    for k in range(4):
        uni = {d: {CODE[(k + j) % len(CODE)] for j in range(1 + k)} for d in days}
        uni[days[1]] = set()                       # 显式空集 = 当日剔除
        universes.append(uni)
    bt = BacktestEngine(panel, spec, unit="event")
    many = bt.run_batch([BacktestInput(universe=u, weights=targets) for u in universes])
    for b, uni in enumerate(universes):
        one = bt.run(BacktestInput(universe=uni, weights=targets))
        diff = float(np.max(np.abs(many[b].nav.values - one.nav.values)))
        _assert(diff < 1e-12,
                f"[universe] 第 {b} 条与单条不一致：最大差 {diff:.3e}"
                "（各批 universe 不同时，不能共用一张掩码）")
    tails = {round(float(r.nav.iloc[-1]), 9) for r in many}
    _assert(len(tails) > 1,
            f"[universe] 各批 universe 不同却得到相同净值 {tails} —— 掩码没生效")
    print(f"  ✓ 逐条 universe：4 条各不同，batch 与单条一致（{len(tails)} 种净值）")


def main() -> int:
    tests = (test_pit, test_leverage_cost, test_leverage_clip, test_limit_up_blocks_buy,
             test_delist_recovery, test_batch_matches_single,
             test_batch_stats_per_series, test_batch_position_series,
             test_batch_universe_per_series)
    for fn in tests:
        fn()
    print(f"[test_backtest_engine] ✓ {len(tests)} 项全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
