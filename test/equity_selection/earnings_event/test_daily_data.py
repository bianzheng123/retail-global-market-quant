# -*- coding: utf-8 -*-
"""每日信号「多源容错链」自检（2026-11-06）。

跑法：`python test/equity_selection/earnings_event/test_daily_data.py`（全 mock，不触网、不启服务、不依赖 CUDA）

覆盖的契约（对应 `docs/03_策略研究/训练_配置与执行链路.md` 9.4 `daily_data.py` 条目）：
  1. **OpenD 自愈**：unit 未 active → 调 `systemctl --user start`，起来后返回 started=True；
     启动失败不抛错（返回 detail 让上层决定降级），不允许静默成功；
  2. **锁冲突重试**：`DataLockBusy` 有限重试（默认 3 次），前两次冲突、第三次成功仍算成功；
  3. **hfq 优先 + raw 兜底**：hfq 整列缺失的票改用 raw（不复权），`sources` 逐票记录，
     并给出「前复权口径可能失真」的告警；可用票数 0 → 抛 `NoMarketData`（上层跳过发送）。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.error.market import PoolEmptyNoQuotes  # noqa: E402
from equity_selection.earnings_event import daily_data as dd  # noqa: E402

CODES = ["AAA", "BBB", "CCC"]


def _days(n=10):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2024-01-02", periods=n)]


def _panel(codes, *, value=10.0, nan_codes=()):
    days = _days()
    px = pd.DataFrame({c: np.full(len(days), value) for c in codes}, index=days)
    for c in nan_codes:
        px.loc[:, c] = np.nan
    return {"open": px, "high": px, "low": px, "close": px, "vol": px * 0 + 1e6}


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


# --------------------------------------------------------------------------- #
def case_opend_self_heal():
    """① 未 active → 尝试 start；起来后 started=True。"""
    seq = iter([(3, "inactive"), (0, ""), (0, "active")])   # is-active 失败 → start 成功 → is-active 成功
    calls = []

    def fake_systemctl(*args, timeout=20):
        calls.append(args)
        return next(seq)

    orig = dd._systemctl
    dd._systemctl = fake_systemctl
    try:
        res = dd.ensure_futuopend(wait=2)
    finally:
        dd._systemctl = orig

    _assert(res["active"] and res["started"], f"应判定为已拉起，实际 {res}")
    _assert(any(a[:1] == ("start",) for a in calls), f"应调用 start，实际 {calls}")
    print(f"  ✓ OpenD 自愈：{res['detail']}（调用 {[a[0] for a in calls]}）")


def case_opend_start_fail_is_not_silent():
    """①b 启动失败不抛错，但 detail 里必须带失败原因（不能静默当成功）。"""
    seq = iter([(3, "inactive"), (1, "Job failed")])

    orig = dd._systemctl
    dd._systemctl = lambda *a, **k: next(seq)
    try:
        res = dd.ensure_futuopend(wait=0)
    finally:
        dd._systemctl = orig
    _assert(not res["active"], "启动失败应 active=False")
    _assert("失败" in res["detail"], f"detail 应带原因，实际 {res['detail']}")
    print(f"  ✓ 启动失败留痕：{res['detail']}")


def case_lock_retry():
    """② 锁冲突两次后成功 → ok=True、attempts=3。"""
    from data.store._data_lock import DataLockBusy

    state = {"n": 0}

    def fake_fetch(**kw):
        state["n"] += 1
        if state["n"] < 3:
            raise DataLockBusy("holder")
        return 0

    # guard=False：本用例注入的是假 fetch（不联网、不写库），绕开「美股盘中不抓日线」的收盘守卫
    res = dd.refresh_kline(retries=3, wait=0, fetch=fake_fetch, guard=False)
    _assert(res["ok"] and res["attempts"] == 3, f"应在第 3 次成功，实际 {res}")
    print(f"  ✓ 锁冲突重试：{res['attempts']} 次后成功")


def case_hfq_with_raw_fallback():
    """③ hfq 缺 BBB → 用 raw 兜底，sources 逐票记录并给告警。"""
    def fake_load(market, codes, start, end, fields=None, basis="hfq", verbose=False):
        # 2026-11-12 起 `hfq_dir` 换成 `basis`（"hfq" / "raw"）：只有不复权那次 BBB 才有价
        nan = ("BBB",) if basis != "raw" else ()
        return {"market": market, "panels": _panel(codes, nan_codes=nan),
                "trade_days": _days(), "events": None}

    md = dd.load_market_with_fallback(CODES, "20240101", "20241231", load=fake_load)
    _assert(md["sources"]["AAA"] == dd.SRC_HFQ, "AAA 应走 hfq")
    _assert(md["sources"]["BBB"] == dd.SRC_RAW, f"BBB 应降级 raw，实际 {md['sources']}")
    _assert(np.isfinite(md["panels"]["close"].iloc[-1]["BBB"]), "降级后 BBB 应有价格")
    _assert(any("不复权" in w for w in md["warnings"]), f"应有口径告警，实际 {md['warnings']}")
    print(f"  ✓ hfq 优先 + raw 兜底：{md['sources']}")


def case_no_data_raises():
    """③b 整池都缺 → PoolEmptyNoQuotes（上层据此跳过发送）。"""
    def fake_load(market, codes, start, end, fields=None, basis="hfq", verbose=False):
        return {"market": market, "panels": _panel(codes, nan_codes=tuple(codes)),
                "trade_days": _days(), "events": None}

    try:
        dd.load_market_with_fallback(CODES, "20240101", "20241231", load=fake_load)
    except PoolEmptyNoQuotes:
        print("  ✓ 整池无数据 → PoolEmptyNoQuotes（跳过发送而非发旧数据）")
        return
    raise AssertionError("整池无数据时应抛 PoolEmptyNoQuotes")


def case_stale_days():
    """④ 陈旧判定：20261029 → 20261106 差 6 个工作日。"""
    n = dd.stale_trade_days("20261029", today="20261106")
    _assert(n == 6, f"应落后 6 个工作日，实际 {n}")
    _assert(dd.stale_trade_days("20261106", today="20261106") == 0, "同日应为 0")
    print(f"  ✓ 陈旧判定：落后 {n} 个工作日")


def _self_test():
    case_opend_self_heal()
    case_opend_start_fail_is_not_silent()
    case_lock_retry()
    case_hfq_with_raw_fallback()
    case_no_data_raises()
    case_stale_days()
    print("[earnings.daily_data] ✓ 6 项全部通过"
          "（OpenD 自愈 / 失败留痕 / 锁重试 / raw 兜底 / 整池失败 / 陈旧判定）")


if __name__ == "__main__":
    _self_test()
    print("[selftest] 完成")
