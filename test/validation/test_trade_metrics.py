# -*- coding: utf-8 -*-
"""交易级指标自检：`validation.metrics.TradeMetrics` + `position_stats`（纯 CPU，无 GPU 依赖）。

跑法：`python test/validation/backtest/test_trade_metrics.py`

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md` 的 `src/validation/metrics.py` 小节）：
  1. **未平仓计入胜率**（2026-11-03 用户决议）：`include_open=True` 时胜率分母 = 已平仓 + 未平仓，
     未平仓按其 `ret`（最后交易日收盘浮动收益）判赢/负；`n_round_trips` 仍只数已平仓；
  2. **平均持有天数只算已平仓**：未平仓的 `hold_days` 是截断值，两档都必须排除它；
     自然日由 `entry_date` / `exit_date` 现算；
  3. **边界**：空台账、全盈利、全亏损（`profit_factor` 为 None）、零收益算负；
  4. **`position_stats`**：日均总仓位 / 区间 / 空仓天数占比，NaN 剔除，空输入返回 None 骨架。
"""
import os
import sys

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.metrics import TradeMetrics, position_stats  # noqa: E402


def _trade(code, entry, exit_, ret, hold_days, reason, weight=0.1):
    return {"code": code, "weight": weight, "entry_date": entry, "entry_price": 10.0,
            "exit_date": exit_, "exit_price": None, "ret": ret,
            "hold_days": hold_days, "exit_reason": reason}


#: 两个已平仓（1 盈 1 亏）+ 两个未平仓（1 浮盈 1 浮亏）
_LOG = [
    _trade("000001.SZ", "20200102", "20200131", 0.10, 20, "target_out"),
    _trade("000002.SZ", "20200203", "20200214", -0.05, 9, "target_out"),
    _trade("000003.SZ", "20200302", None, 0.02, 30, "open_position"),
    _trade("000004.SZ", "20200316", None, -0.03, 10, "open_position"),
]


def check_closed_only():
    """缺省口径（`include_open=False`）：只用已平仓，未平仓单列计数。"""
    s = TradeMetrics(_LOG).stats()
    assert s["n_round_trips"] == 2, s
    assert s["n_open"] == 2, s
    assert s["n_trades_scored"] == 2, s
    assert s["win_rate"] == 0.5, s
    assert s["avg_win"] == 0.1 and s["avg_loss"] == -0.05, s
    assert s["payoff_ratio"] == 2.0, s              # 0.10 / |−0.05|
    assert s["profit_factor"] == 2.0, s             # 0.10 / 0.05
    assert s["expectancy"] == 0.025, s              # (0.10 − 0.05) / 2
    assert s["avg_hold_days"] == 14.5, s            # (20 + 9) / 2
    assert s["avg_hold_calendar_days"] == 20.0, s   # (29 + 11) / 2


def check_include_open():
    """s7 口径（`include_open=True`）：未平仓按收盘浮盈计入胜率与盈亏比。"""
    s = TradeMetrics(_LOG).stats(include_open=True)
    assert s["n_round_trips"] == 2, s               # 语义不变：仍只数已平仓
    assert s["n_open"] == 2, s
    assert s["n_trades_scored"] == 4, s
    assert s["win_rate"] == 0.5, s                  # 赢：+0.10 / +0.02；负：−0.05 / −0.03
    assert s["avg_win"] == 0.06, s                  # (0.10 + 0.02) / 2
    assert s["avg_loss"] == -0.04, s                # (−0.05 − 0.03) / 2
    assert s["payoff_ratio"] == 1.5, s              # 0.06 / 0.04
    assert s["profit_factor"] == 1.5, s             # 0.12 / 0.08
    assert s["expectancy"] == 0.01, s               # (0.10 − 0.05 + 0.02 − 0.03) / 4
    assert s["best"] == 0.1 and s["worst"] == -0.05, s
    # 持有天数只算已平仓：两档必须相同
    assert s["avg_hold_days"] == 14.5, s
    assert s["avg_hold_calendar_days"] == 20.0, s


def check_open_only_loss():
    """只有浮亏的未平仓时：含未平仓口径下胜率为 0（浮亏就是输）。"""
    log = [_trade("000005.SZ", "20200401", None, -0.02, 12, "open_position")]
    s = TradeMetrics(log).stats(include_open=True)
    assert s["n_round_trips"] == 0 and s["n_open"] == 1, s
    assert s["n_trades_scored"] == 1 and s["win_rate"] == 0.0, s
    assert s["avg_hold_days"] is None, s            # 没有已平仓 → 平均持有为空
    # 缺省口径：没有已平仓 → 全部指标为空
    s2 = TradeMetrics(log).stats()
    assert s2["n_trades_scored"] == 0 and s2["win_rate"] is None, s2


def check_zero_ret_counts_as_loss():
    """零收益算负（与既有「`x > 0` 才叫赚」一致）。"""
    log = [_trade("000006.SZ", "20200506", "20200520", 0.0, 10, "target_out")]
    s = TradeMetrics(log).stats()
    assert s["win_rate"] == 0.0, s
    assert s["max_consecutive_losses"] == 1, s


def check_all_win_all_loss():
    """全盈利 / 全亏损：`profit_factor` 在无亏损时为 None。"""
    wins = [_trade("000007.SZ", "20200601", "20200610", 0.05, 8, "target_out"),
            _trade("000008.SZ", "20200611", "20200618", 0.03, 6, "target_out")]
    s = TradeMetrics(wins).stats()
    assert s["win_rate"] == 1.0 and s["profit_factor"] is None, s
    assert s["payoff_ratio"] is None, s               # 无亏损 → 分母为 0，不给伪值
    losses = [_trade("000009.SZ", "20200701", "20200710", -0.05, 8, "target_out")]
    s2 = TradeMetrics(losses).stats()
    assert s2["win_rate"] == 0.0 and s2["max_consecutive_losses"] == 1, s2


def check_empty():
    """空台账：全部为 None / 0，不抛错。"""
    s = TradeMetrics([]).stats(include_open=True)
    assert s["n_round_trips"] == 0 and s["n_open"] == 0 and s["n_trades_scored"] == 0, s
    assert s["win_rate"] is None and s["avg_hold_days"] is None, s
    assert s["max_consecutive_losses"] == 0, s


def check_position_stats():
    """平均仓位 = 日均总仓位；NaN 剔除，空仓日单列计数。"""
    gross = {"20200102": 1.0, "20200103": 0.5, "20200106": float("nan"), "20200107": 0.0}
    p = position_stats(gross)
    assert p["n_days"] == 3, p
    assert p["avg_gross"] == 0.5, p                  # (1.0 + 0.5 + 0.0) / 3
    assert p["max_gross"] == 1.0 and p["min_gross"] == 0.0, p
    assert p["n_flat_days"] == 1 and p["flat_day_ratio"] == 0.3333, p
    # 空 / 全 NaN → None 骨架
    for empty in ({}, None, {"20200102": float("nan")}):
        q = position_stats(empty)
        assert q["avg_gross"] is None and q["n_days"] == 0, (empty, q)


def main():
    checks = [
        ("缺省口径只算已平仓", check_closed_only),
        ("含未平仓口径（s7）", check_include_open),
        ("只有浮亏未平仓", check_open_only_loss),
        ("零收益算负", check_zero_ret_counts_as_loss),
        ("全盈利/全亏损", check_all_win_all_loss),
        ("空台账", check_empty),
        ("日均总仓位", check_position_stats),
    ]
    for name, fn in checks:
        fn()
        print(f"  ✓ {name}")
    print(f"\n[trade-metrics] ✓ {len(checks)} 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
