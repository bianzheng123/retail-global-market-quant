# -*- coding: utf-8 -*-
"""`empty_target`（空目标语义）回归自检 —— 2026-11-06 语义回归的护栏。

跑法：`python test/validation/backtest/test_empty_target.py`（本机硬依赖 CUDA；无卡直接报错）

## 为什么有这个文件

2026-11-02 回测层重构（`fa0c580`）把 `empty_target="liquidate"` 的判定从老引擎的

    liquidate = (is_exec and not target and empty_target == "liquidate")

写成了

    liquidate = (is_exec if empty_target == "liquidate" else zeros)

—— 丢了 `not target`。于是**每个「有目标的日子」都被当成「空目标日」清仓**，
事件策略（每个调仓日都给完整目标集合）在每个调仓日「全平仓 + 按目标重建」：
实测把「平均持仓 35 天 / 864 笔 / 年化 23.86%」打成「3 天 / 5805 笔 / 年化 −3.22%」。

本文件锁三条契约（全部用恒定价格，结果可精确断言）：

1. **连续非空目标不清仓**：每天给同一批票 → 只在首日建仓，之后不再产生 `target_out`；
2. **空目标日仍清仓**：`weights[day] = {}` → 该日全部卖出（保住老语义，否则最后一次止损会被静默跳过）；
3. **目标集合缩小只卖被剔除的票**：`{A,B,C}` → `{A,B}` 只卖 C，A/B 持仓延续。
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

CODES = ["000001.SZ", "000002.SZ", "000003.SZ"]
N_DAYS = 12


def _days(n=N_DAYS):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", periods=n)]


def _panel(n=N_DAYS):
    """恒定价格（10 元、开盘=收盘）→ 收益全 0，便于只断言「交易行为」本身。"""
    days = _days(n)
    px = np.full((n, len(CODES)), 10.0)
    close = pd.DataFrame(px, index=days, columns=CODES)
    gap = pd.DataFrame(np.zeros((n, len(CODES))), index=days, columns=CODES)
    intra = pd.DataFrame(np.zeros((n, len(CODES))), index=days, columns=CODES)
    ret = pd.DataFrame(np.zeros((n, len(CODES))), index=days, columns=CODES)
    return MarketPanel.from_frames(days, gap, intra, ret=ret, open_px=close, close_px=close)


def _run(weights, *, empty_target="liquidate"):
    data = BacktestInput(universe={}, weights=weights)
    spec = BacktestSpec(empty_target=empty_target, cost=0.0)
    return BacktestEngine(_panel(), spec, unit="event").run(data)


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _reasons(res):
    return [str(t.get("exit_reason")) for t in res.trade_log]


def _case_continuity():
    """① 连续非空目标：只建仓，不清仓（旧 bug 下会每天 target_out 再买回）。"""
    days = _days()
    w = {d: {CODES[0]: 0.4, CODES[1]: 0.4} for d in days[:6]}
    res = _run(w)
    rs = _reasons(res)
    _assert("target_out" not in rs, f"[连续目标] 不应出现 target_out（实际 {rs}）")
    _assert(res.stats["liquidate"] == 0,
            f"[连续目标] 不应计 liquidate（实际 {res.stats['liquidate']}）")
    _assert(len(res.trade_log) == 2,
            f"[连续目标] 应只有 2 笔（两只票各 1 笔未平仓），实际 {len(res.trade_log)}")
    _assert(all(r == "open_position" for r in rs),
            f"[连续目标] 全部应为未平仓持仓，实际 {rs}")
    print(f"  ✓ 连续非空目标：{len(res.trade_log)} 笔建仓、0 清仓、liquidate=0")


def _case_empty_target():
    """② 空目标日：仍应清仓（老语义，不能因为修 bug 弄丢）。"""
    days = _days()
    w = {days[0]: {CODES[0]: 0.4, CODES[1]: 0.4}, days[1]: {}}
    res = _run(w)
    rs = _reasons(res)
    _assert(rs.count("target_out") == 2, f"[空目标] 应有 2 笔 target_out，实际 {rs}")
    _assert(res.stats["liquidate"] >= 1,
            f"[空目标] liquidate 应计数 ≥1（实际 {res.stats['liquidate']}）")
    print(f"  ✓ 空目标日：{rs.count('target_out')} 笔清仓、liquidate={res.stats['liquidate']}")


def _case_subset_shrink():
    """③ 目标集合缩小：只卖被剔除的票，其余延续（不得整仓清空）。"""
    days = _days()
    w = {days[0]: {CODES[0]: 0.4, CODES[1]: 0.3, CODES[2]: 0.2},
         days[1]: {CODES[0]: 0.4, CODES[1]: 0.3}}
    res = _run(w)
    sold = [t for t in res.trade_log if t.get("exit_reason") == "target_out"]
    _assert(len(sold) == 1, f"[缩表] 应只卖 1 只（被剔除的那只），实际 {len(sold)} 笔")
    _assert(sold[0]["code"] == CODES[2],
            f"[缩表] 被卖的应是被剔除的 {CODES[2]}，实际 {sold[0]['code']}")
    _assert(res.stats["liquidate"] == 0,
            f"[缩表] 不是空目标日，liquidate 应为 0（实际 {res.stats['liquidate']}）")
    print(f"  ✓ 目标缩表：只卖 {sold[0]['code']}，其余持仓延续")


def _case_noop_unchanged():
    """④ `noop` 口径不受影响：空目标日保持持仓（选股侧依赖这条）。"""
    days = _days()
    w = {days[0]: {CODES[0]: 0.5}, days[1]: {}}
    res = _run(w, empty_target="noop")
    rs = _reasons(res)
    _assert("target_out" not in rs, f"[noop] 空目标不应清仓（实际 {rs}）")
    _assert(res.stats["liquidate"] == 0, "[noop] liquidate 应为 0")
    print(f"  ✓ noop 口径：空目标保持持仓（{len(res.trade_log)} 笔未平仓）")


def _self_test():
    _case_continuity()
    _case_empty_target()
    _case_subset_shrink()
    _case_noop_unchanged()
    print("[backtest.empty_target] ✓ 4 项全部通过"
          "（连续目标不清仓 / 空目标清仓 / 缩表只卖剔除票 / noop 不受影响）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
