# -*- coding: utf-8 -*-
"""成交时点自检 —— `fill_at` 四档的「执行日偏移」与「收益归属」。

跑法：`python test/validation/backtest/test_fill_timing.py`（依赖 CUDA）

## 锁什么

1. **执行日偏移**：`same_close` = 信号日当天成交（偏移 0），其余三档 = 下一交易日（偏移 1）；
2. **段末不被静默丢弃**：偏移 0 时最后一天的信号**也会成交**（步数比偏移 1 多 1）；
3. **收益归属不同**：同一份行情、同一个信号，
   `next_open` 买在次日开盘（吃不到当日隔夜跳空），`same_close` 买在当日收盘（吃到之后整段）；
4. **成交价不同**：`next_open` 用开盘价、`same_close` 用收盘价（trade_log 的成交价可验）；
5. **实盘禁用**：`same_close` 在实盘换仓判定里直接报错（MOC 假设不可实盘）。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.backtest import BacktestInput, BacktestEngine, BacktestSpec  # noqa: E402
from validation.backtest.calendar import IterationCalendar, execution_signal_map  # noqa: E402
from validation.backtest.panel import MarketPanel  # noqa: E402
from validation.backtest.backtest_spec import EXEC_OFFSET  # noqa: E402

CODE = "000001.SZ"
DAYS = ["20200102", "20200103", "20200106"]      # 3 个交易日
OPEN = [10.0, 12.0, 12.0]                         # 第 2 天开盘跳空 +20%
CLOSE = [10.0, 12.0, 12.0]


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _panel():
    """3 天：d0 平盘 → d1 开盘直接 +20% 后走平 → d2 平盘。"""
    open_px = pd.DataFrame(np.asarray(OPEN, dtype=float).reshape(-1, 1),
                           index=DAYS, columns=[CODE])
    close_px = pd.DataFrame(np.asarray(CLOSE, dtype=float).reshape(-1, 1),
                            index=DAYS, columns=[CODE])
    prev_close = close_px.shift(1)
    gap = (open_px / prev_close - 1.0).fillna(0.0)
    intra = close_px / open_px - 1.0
    ret = (close_px / prev_close - 1.0).fillna(0.0)
    return MarketPanel.from_frames(DAYS, gap, intra, ret=ret,
                                   open_px=open_px, close_px=close_px,
                                   prev_close=prev_close)


def _run(fill_at):
    """首个信号日（d0）给 100% 目标，其余不给。"""
    spec = BacktestSpec(cost=0.0, fill_at=fill_at)
    cal = IterationCalendar(DAYS, "day", exec_offset=spec.exec_offset())
    weights = {cal.steps[0].exec_day: {CODE: 1.0}} if cal.steps else {}
    return BacktestEngine(_panel(), spec, unit="day").run(
        BacktestInput(universe={}, weights=weights)), cal


# --------------------------------------------------------------------------- #
def _case_offset_table():
    """① 偏移表：只有 `same_close` 是 0。"""
    _assert(EXEC_OFFSET == {"next_open": 1, "same_close": 0,
                            "breakout_close": 1, "intraday": 1},
            f"[偏移] EXEC_OFFSET 不对：{EXEC_OFFSET}")
    for fa, off in EXEC_OFFSET.items():
        cal = IterationCalendar(DAYS, "day", exec_offset=off)
        _assert(cal.exec_offset == off, f"[偏移] {fa} 日历偏移不对")
    print(f"  ✓ 偏移表：{EXEC_OFFSET}")


def _case_steps_not_dropped():
    """② 偏移 0 时最后一天的信号不被丢弃（步数 = 交易日数；偏移 1 = 交易日数 − 1）。"""
    n0 = len(IterationCalendar(DAYS, "day", exec_offset=0).steps)
    n1 = len(IterationCalendar(DAYS, "day", exec_offset=1).steps)
    _assert(n0 == len(DAYS), f"[段末] 偏移 0 应有 {len(DAYS)} 步，实际 {n0}")
    _assert(n1 == len(DAYS) - 1, f"[段末] 偏移 1 应有 {len(DAYS)-1} 步，实际 {n1}")
    last0 = IterationCalendar(DAYS, "day", exec_offset=0).steps[-1]
    _assert(last0.signal_day == last0.exec_day == DAYS[-1],
            f"[段末] 偏移 0 的最后一步应落在末日：{last0}")
    print(f"  ✓ 段末：偏移 0 有 {n0} 步（含末日）、偏移 1 有 {n1} 步")


def _case_mapping():
    """③ 信号日 → 执行日的映射：same_close 同日，next_open 次日。"""
    m_same = execution_signal_map(DAYS, "daily", fill_at="same_close")
    m_next = execution_signal_map(DAYS, "daily", fill_at="next_open")
    _assert(all(k == v for k, v in m_same.items()), f"[映射] same_close 应同日：{m_same}")
    _assert(all(k != v for k, v in m_next.items()), f"[映射] next_open 应跨日：{m_next}")
    print(f"  ✓ 映射：same_close {len(m_same)} 步同日 / next_open {len(m_next)} 步跨日")


def _case_return_attribution():
    """④ 收益归属：next_open 吃不到 d1 隔夜跳空，same_close 吃到（净值 1.0 vs 1.2）。"""
    res_next, _ = _run("next_open")
    res_same, _ = _run("same_close")
    nav_next = float(res_next.nav.iloc[-1])
    nav_same = float(res_same.nav.iloc[-1])
    _assert(abs(nav_next - 1.0) < 1e-12,
            f"[归属] next_open 买在跳空后的开盘价，净值应为 1.0，实际 {nav_next}")
    _assert(abs(nav_same - 1.2) < 1e-12,
            f"[归属] same_close 买在跳空前收盘价，净值应为 1.2，实际 {nav_same}")
    print(f"  ✓ 收益归属：next_open 净值 {nav_next:.4f}（错过跳空）/ "
          f"same_close {nav_same:.4f}（吃到跳空）")


def _case_entry_price():
    """⑤ 成交价：next_open 用开盘价（12），same_close 用收盘价（10）。"""
    px = {}
    for fa, want in (("next_open", 12.0), ("same_close", 10.0)):
        res, _ = _run(fa)
        opens = [t for t in res.trade_log if t.get("exit_reason") == "open_position"]
        _assert(opens, f"[成交价] {fa} 应有建仓记录，实际 {res.trade_log}")
        got = float(opens[0].get("entry_price") or 0.0)
        px[fa] = got
        _assert(abs(got - want) < 1e-9,
                f"[成交价] {fa} 建仓价应为 {want}，实际 {got}（trade_log={opens[0]}）")
    print(f"  ✓ 成交价：next_open {px['next_open']:.2f}（开盘）/ "
          f"same_close {px['same_close']:.2f}（收盘）")


def _case_live_guard():
    """⑥ 实盘禁用 same_close：换仓判定直接报错。"""
    from equity_selection.multifactor.predict import predict as P

    try:
        P.assert_live_fill_at("same_close")
    except SystemExit:
        print("  ✓ 实盘守卫：同一档在换仓判定处报错（MOC 假设不可实盘）")
    else:
        raise AssertionError("[实盘守卫] same_close 应当报错但没有")
    _assert(P.assert_live_fill_at("next_open") == "next_open", "[实盘守卫] next_open 应放行")


def _self_test():
    _case_offset_table()
    _case_steps_not_dropped()
    _case_mapping()
    _case_return_attribution()
    _case_entry_price()
    _case_live_guard()
    print("[backtest.fill_timing] ✓ 6 项全部通过")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
