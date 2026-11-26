# -*- coding: utf-8 -*-
"""`Backtest` / `Result` / `run_backtests` 自检 —— 门面与批量合并。

跑法：`python test/validation/backtest/test_facade.py`（依赖 CUDA，与其余回测自检一致）

## 锁什么

1. **合并 ≡ 逐条**：只差 `cost` 的多条回测，`run_backtests` 合并成一次批量推进后，
   每条 `port_ret` / `nav` 必须与单独 `Backtest.run()` **逐位相同**；
2. **降级不装**：spec 在 `overrides` 支持面之外的字段（如 `empty_target`）不同时，
   必须逐条执行（结果仍正确，且打印一次原因）；
3. **结果集取数**：按名字 / 序号取、`stats()` 是「策略 × 指标」表、`to_dicts()` 长度对齐；
4. **输入记忆化**：`Backtest.input()` 只算一次（同一对象），批量合并不重复算权重。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.backtest import Backtest, BacktestSpec, MarketPanel, Portfolio, run_backtests  # noqa: E402

CODES = ["A", "B", "C"]
KEYS = ("port_ret", "nav", "gross")


def _days(n=14):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", periods=n)]


def _frames(n=14):
    days = _days(n)
    rng = np.random.default_rng(21)
    gap = pd.DataFrame(rng.normal(scale=0.004, size=(n, len(CODES))),
                       index=days, columns=CODES)
    intra = pd.DataFrame(rng.normal(scale=0.006, size=(n, len(CODES))),
                         index=days, columns=CODES)
    ret = (1.0 + gap) * (1.0 + intra) - 1.0
    return days, gap, intra, ret


def _portfolio(days, *, name="pf"):
    """事件模式：目标由本函数给定，专注门面行为（不掺因子排序）。"""
    targets = {days[i]: {CODES[0]: 0.5, CODES[1]: 0.5} for i in (1, 4, 7, 10)}
    return Portfolio(name, mode="event", trade_days=days,
                     exec_signal={d: d for d in targets}, targets=targets,
                     universe_codes=CODES, holding_weight="equal", n_slots=2)


def _panel(days, gap, intra, ret):
    return MarketPanel.from_frames(days, gap, intra, ret=ret)


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _same(a, b):
    """两条 `BacktestResult` 的逐日序列完全一致。"""
    for k in KEYS:
        x, y = getattr(a, k), getattr(b, k)
        if not x.equals(y):
            return False, k
    return True, ""


# --------------------------------------------------------------------------- #
def _case_merge_equals_single():
    """① 只差 cost 的 3 条：合并批量推进 ≡ 各自单跑。"""
    days, gap, intra, ret = _frames()
    market = _panel(days, gap, intra, ret)
    pf = _portfolio(days)
    costs = (0.001, 0.002, 0.004)
    bts = [Backtest(pf, market=market, spec=BacktestSpec(cost=c, verbose=False),
                    unit="event", name=f"c{c}") for c in costs]

    from validation.backtest.engine import BacktestEngine

    calls = {"n": 0, "B": []}
    orig = BacktestEngine.run_batch

    def _spy(self, data_list, **kw):
        calls["n"] += 1
        calls["B"].append(len(data_list))
        return orig(self, data_list, **kw)

    BacktestEngine.run_batch = _spy
    try:
        merged = run_backtests(*bts)
    finally:
        BacktestEngine.run_batch = orig
    _assert(calls["n"] == 1 and calls["B"] == [3],
            f"[合并] 应只调 1 次 run_batch(B=3)，实际 {calls}")
    _assert(len(merged) == 3, f"[合并] 应 3 条，实际 {len(merged)}")
    for i, bt in enumerate(bts):
        single = bt.run()
        ok, field = _same(merged[i], single)
        _assert(ok, f"[合并] 第 {i} 条与单跑的 {field} 不一致（合并路径不得改变结果）")
    print(f"  ✓ 合并 ≡ 逐条（{len(bts)} 条，cost={costs}）")


def _case_downgrade():
    """② 不可 override 的字段不同 → 逐条降级（结果仍正确）。"""
    days, gap, intra, ret = _frames()
    market = _panel(days, gap, intra, ret)
    pf = _portfolio(days)
    a = Backtest(pf, market=market, spec=BacktestSpec(cost=0.002, empty_target="noop"),
                 unit="event", name="noop")
    b = Backtest(pf, market=market, spec=BacktestSpec(cost=0.002, empty_target="liquidate"),
                 unit="event", name="liquidate")
    res = run_backtests(a, b)
    _assert(len(res) == 2, f"[降级] 应 2 条，实际 {len(res)}")
    ok_a, f_a = _same(res[0], a.run())
    ok_b, f_b = _same(res[1], b.run())
    _assert(ok_a and ok_b, f"[降级] 结果与单跑不一致：{f_a or f_b}")
    print("  ✓ 降级逐条：empty_target 不同（结果与单跑一致，已打印原因）")


def _case_result_indexing():
    """③ 结果集：按名/序号取、stats() 宽表、to_dicts() 对齐。"""
    days, gap, intra, ret = _frames()
    market = _panel(days, gap, intra, ret)
    pf = _portfolio(days)
    bts = [Backtest(pf, market=market, spec=BacktestSpec(cost=c, verbose=False),
                    unit="event", name=nm)
           for c, nm in ((0.001, "low"), (0.003, "high"))]
    res = run_backtests(*bts)
    _assert(res["low"] is res[0], "[取数] 按名字取应等于第 0 条")
    _assert(res.names() == ["low", "high"], f"[取数] names 不对：{res.names()}")
    tbl = res.stats()
    _assert(isinstance(tbl, pd.DataFrame) and list(tbl.index) == ["low", "high"],
            f"[取数] stats() 行索引不对：{list(tbl.index)}")
    _assert("annual_return" in tbl.columns,
            f"[取数] stats() 缺 annual_return 列：{list(tbl.columns)[:8]}")
    _assert(len(res.to_dicts()) == 2, "[取数] to_dicts 长度不对")
    _assert(tbl.loc["high", "annual_return"] <= tbl.loc["low", "annual_return"] + 1e-12,
            "[取数] 高成本年化不应高于低成本（成本口径失灵？）")
    print(f"  ✓ 结果集：stats() {tbl.shape[0]}×{tbl.shape[1]}，年化 "
          f"{tbl.loc['low','annual_return']:.4f} vs {tbl.loc['high','annual_return']:.4f}")


def _case_input_memoized():
    """④ 输入记忆化：`input()` 两次同一对象；合并路径也复用它。"""
    days, gap, intra, ret = _frames()
    market = _panel(days, gap, intra, ret)
    bt = Backtest(_portfolio(days), market=market, spec=BacktestSpec(cost=0.002),
                  unit="event", name="memo")
    _assert(bt.input() is bt.input(), "[记忆化] input() 两次应返回同一对象")
    before = bt.input()
    run_backtests(bt)
    _assert(bt.input() is before, "[记忆化] run_backtests 不应重新计算输入")
    print("  ✓ 输入记忆化：input() / run_backtests 共用同一份 BacktestInput")


def _case_empty_batch():
    """⑤ 空批量直接报错（不静默返回空结果集）。"""
    try:
        run_backtests()
    except SystemExit:
        print("  ✓ 空批量：run_backtests() 报错")
    else:
        raise AssertionError("[空批量] 应当报错但没有")


def _self_test():
    _case_merge_equals_single()
    _case_downgrade()
    _case_result_indexing()
    _case_input_memoized()
    _case_empty_batch()
    print("[validation.backtest.facade] ✓ 5 项全部通过")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
