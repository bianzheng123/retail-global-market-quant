# -*- coding: utf-8 -*-
"""每日建议的「按上期建议推导持仓」自检（2026-11-06 上线）。

跑法：`python test/equity_selection/earnings_event/test_daily_advice.py`（纯 pandas，不依赖 CUDA / 网络 / 邮件）

覆盖的契约（对应 `docs/03_策略研究/训练_配置与执行链路.md` 9.4 与 README 第十二节）：
  1. **首期**：无上期建议 → 空持仓 → `build_advice` 给出建仓清单（不重复买）；
  2. **执行日开盘价**：上期建议的 `entry_price` = 执行日（第一个 > asof 的交易日）后复权开盘价；
  3. **尚未执行**：`asof` 已是最新交易日 → `pending=True`、空持仓（不建仓，避免重复买）；
  4. **跌破 MA50 卖出**：本期卖出的票不进下期 picks；
  5. **幂等**：同一 `asof` 重复落盘，历史只有一行；不同 `asof` 才追加。
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.earnings_event import daily as et_daily  # noqa: E402

CODES = ["AAA", "BBB"]


def _days(n=80):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2024-01-02", periods=n)]


def _panels(*, n=80, last_close=None):
    """递增价格（末行 > MA50），`last_close` 可覆盖末行收盘以构造「跌破 MA50」。"""
    days = _days(n)
    base = np.linspace(10.0, 12.0, n)
    close = pd.DataFrame({c: base for c in CODES}, index=days)
    if last_close is not None:
        close.iloc[-1, :] = last_close
    return {"open": close.copy(), "high": close.copy(), "low": close.copy(),
            "close": close, "vol": close * 0 + 1e6}


def _spec():
    # 选股块（2026-11-11 起）：`strategy_equity_selection.para.confirm.observe_window`
    return {
        "strategy_equity_selection": {
            "method": "earnings_trend",
            "n_holdings": 2,
            "stop_loss": {"fixed_pct": 0.08},
            "para": {"pyramid": {"steps": 2, "step_days": 5, "step_weight": [0.8, 0.4],
                                 "min_profit": 0.01, "max_gross": 1.5},
                     # 2026-11-13 起信号数值无代码缺省：ma_window / observe_window 必须显式写
                     "confirm": {"observe_window": 20, "ma_window": 50}},
        },
    }


def _advice(asof, picks):
    return {"asof": asof, "picks": picks, "sent": False}


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def case_first_period_buys_nothing_to_repeat():
    """① 首期：无上期建议 → 空持仓（不凭空产生持仓）。"""
    days = _days()
    panels = _panels()
    holdings, meta = et_daily.derive_holdings({}, panels, days)
    _assert(holdings == {}, f"首期应为空持仓，实际 {holdings}")
    _assert(meta["pending"] is False, "首期不应标记 pending")
    _assert(meta["asof"] is None, "首期 asof 应为 None")
    print("  ✓ 首期：空持仓、无 pending")


def case_entry_price_is_exec_open():
    """② entry_price = 执行日后复权开盘价，entry_date = 执行日。"""
    days = _days(6)
    panels = _panels(n=6)
    adv = _advice(days[1], [{"code": "AAA", "weight": 0.5, "level": 1}])
    holdings, meta = et_daily.derive_holdings(adv, panels, days)
    _assert(meta["exec_day"] == days[2], f"执行日应为 {days[2]}，实际 {meta['exec_day']}")
    _assert(abs(holdings["AAA"]["entry_price"] - float(panels["open"].iloc[2]["AAA"])) < 1e-9,
            "entry_price 应等于执行日开盘价")
    _assert(holdings["AAA"]["entry_date"] == days[2], "entry_date 应等于执行日")
    _assert(holdings["AAA"]["level"] == 1, "level 应沿用上期建议的档位")
    print(f"  ✓ 执行日 {days[2]} 开盘价推导，level={holdings['AAA']['level']} 保留")


def case_pending_when_asof_is_last_day():
    """③ asof 已是最新交易日 → 尚未执行：空持仓且 pending（不得重复建仓）。"""
    days = _days(6)
    panels = _panels(n=6)
    adv = _advice(days[-1], [{"code": "AAA", "weight": 0.5, "level": 0}])
    holdings, meta = et_daily.derive_holdings(adv, panels, days)
    _assert(meta["pending"] is True, "应标记 pending")
    _assert(holdings == {}, "pending 时不得推导出持仓")
    print("  ✓ 尚未执行：pending=True、空持仓（不重复买）")


def case_break_ma50_sells_and_drops_from_picks():
    """④ 收盘跌破 MA50 → sells 出原因，且不再进入本期 picks。"""
    days = _days()
    panels = _panels(last_close=8.0)          # 末行 8 < MA50(≈11.5)
    # 成本设 8.0（硬止损线 7.36）→ 只触发 MA50，不触发硬止损，专测趋势离场
    holdings = {"AAA": {"entry_price": 8.0, "entry_date": days[-3], "level": 0}}
    buys, adds, sells, holds, info = et_daily.build_advice(
        _spec(), panels, days, None, holdings)
    _assert(sells and sells[0]["code"] == "AAA", f"应收割 AAA，实际 {sells}")
    _assert("MA50" in sells[0]["reason"], f"原因应含 MA50，实际 {sells[0]['reason']}")
    picks = [h["code"] for h in holds] + [a["code"] for a in adds] + [b["code"] for b in buys]
    _assert("AAA" not in picks, f"卖出的票不得进入下期 picks，实际 {picks}")
    print(f"  ✓ 跌破 MA50 → 卖出（{sells[0]['reason'][:20]}…），不进本期 picks")


def case_compare_rows():
    """⑤ 上期 vs 本期对比：卖出 / 持有 各自成行。"""
    rows = et_daily.build_compare(
        [{"code": "AAA", "weight": 0.375, "level": 1}, {"code": "BBB", "weight": 0.125, "level": 0}],
        sells=[{"code": "BBB", "reason": "跌破 MA50"}],
        adds=[], holds_out=[{"code": "AAA", "weight": 0.375, "pnl": 0.05}],
        buys=[], prev_level={"AAA": 1, "BBB": 0})
    acts = {r["code"]: r["action"] for r in rows}
    _assert(acts["AAA"] == "持有", f"AAA 应为持有，实际 {acts}")
    _assert(acts["BBB"].startswith("卖出"), f"BBB 应为卖出，实际 {acts}")
    _assert(rows[0]["code"] == "BBB", "卖出应排在最前（按动作排序）")
    print(f"  ✓ 对比行：{acts}")


def case_history_idempotent():
    """⑥ 同一 asof 重复落盘只留一行；换 asof 才追加。"""
    d = tempfile.mkdtemp(prefix="advice_")

    et_daily.save_advice(d, _advice("20260101", [{"code": "AAA", "weight": 0.5, "level": 0}]))
    et_daily.save_advice(d, _advice("20260101", [{"code": "AAA", "weight": 0.5, "level": 1}]))
    _assert(len(et_daily.load_history(d)) == 1, "同 asof 重复写应只留一行")
    _assert(et_daily.load_history(d)[0]["picks"][0]["level"] == 1, "应按后写内容覆盖")

    et_daily.save_advice(d, _advice("20260102", []))
    _assert(len(et_daily.load_history(d)) == 2, "换 asof 应追加一行")
    _assert(et_daily.load_advice(d)["asof"] == "20260102", "advice.json 应指向最新一期")
    print("  ✓ 幂等：同 asof 覆盖、换 asof 追加")


def case_scope_codes_never_falls_back_to_union():
    """⑦ 候选域守卫：当日成员为空 → 硬失败；**不得**回退到全期并集。"""
    class _Pool:
        def __init__(self, days, members, codes):
            self._days, self._members, self.codes = days, members, codes

        def days(self):
            return tuple(self._days)

        def members(self, d):
            return tuple(self._members.get(str(d), ()))

    ok = _Pool(["20240102"], {"20240102": ("AAA", "BBB")}, ("AAA", "BBB", "OLD"))
    day, members = et_daily.scope_codes(ok, where="[test]")
    _assert(day == "20240102" and members == ("AAA", "BBB"), (day, members))

    # 当日成员为空，但全期并集非空 → 必须报错（旧实现会静默回退并集）
    empty = _Pool(["20240102"], {"20240102": ()}, ("OLD",))
    try:
        et_daily.scope_codes(empty, where="[test]")
    except SystemExit as e:
        text = str(e)
        _assert("候选池" in text and "不回退" in text, text[:120])
    else:
        raise AssertionError("当日成员为空时必须失败，不得回退全期并集")

    no_day = _Pool([], {}, ("OLD",))
    try:
        et_daily.scope_codes(no_day, where="[test]")
    except SystemExit as e:
        _assert("没有任何交易日" in str(e), str(e)[:120])
    else:
        raise AssertionError("池没有任何交易日时必须失败")
    print("  ✓ 当日成员为空 → 硬失败（全期并集不参与选股）")


def case_prev_picks_only_before_asof():
    """⑧ 结转豁免的证据 = **asof 之前最近一期** 的 picks（不含本期、不含未来期）。"""
    hist = [
        {"asof": "20260101", "picks": [{"code": "AAA"}]},
        {"asof": "20260105", "picks": [{"code": "AAA"}, {"code": "BBB"}]},
        {"asof": "20260109", "picks": [{"code": "CCC"}]},   # 本期自己
        {"asof": "20260112", "picks": [{"code": "DDD"}]},   # 未来期（不得被当成结转）
    ]
    _assert(et_daily.prev_picks_before(hist, "20260109") == ["AAA", "BBB"],
            et_daily.prev_picks_before(hist, "20260109"))
    _assert(et_daily.prev_picks_before(hist, "20260101") == [], "首期没有结转证据")
    _assert(et_daily.prev_picks_before([], "20260109") == [], "空历史 → 无结转")
    print("  ✓ 结转只认「asof 之前最近一期」，未来期不参与豁免")


def case_buys_respect_scope():
    """⑨ 新买入只能来自**当日成员**：面板里的「上期持仓」不得变成新买入。"""
    days = _days()
    panels = _panels()
    # 面板多一列 XXX（= 漂出池的上期持仓，需要价格判止损），但当日选股域只有 AAA/BBB
    for k in ("open", "high", "low", "close"):
        panels[k]["XXX"] = panels[k]["AAA"]
    panels["vol"]["XXX"] = 1e6
    events = pd.DataFrame([{"ts_code": "XXX", "earn_date": days[-1]}])
    buys, adds, sells, holds, info = et_daily.build_advice(
        _spec(), panels, days, events, {}, scope={"AAA", "BBB"})
    _assert(buys == [], f"池外票 XXX 不得被新买入，实际 {buys}")

    # 同一份输入不给 scope（旧调用）→ 会买入 XXX，说明差异确实来自 scope
    buys2, *_ = et_daily.build_advice(_spec(), panels, days, events, {})
    _assert([b["code"] for b in buys2] == ["XXX"], f"无 scope 时应买入 XXX，实际 {buys2}")
    print("  ✓ 新买入受 scope 约束：池外票不进场（无 scope 时才买）")


def case_require_fresh_threshold():
    """⑩ 行情新鲜度：正常滞后（=1，美股收盘后常态）放行；明显落后（>1）→ 失败。"""
    old = et_daily.dd.stale_trade_days
    try:
        et_daily.dd.stale_trade_days = lambda _d: 1
        _assert(et_daily.require_fresh(["20261112"]) == 1, "lag=1 应放行（美股收盘后常态）")
        et_daily.dd.stale_trade_days = lambda _d: 2
        try:
            et_daily.require_fresh(["20261111"], where="[test]")
        except SystemExit as e:
            text = str(e)
            _assert("落后 2 个工作日" in text and "scripts/fetch.py build" in text, text[:160])
            _assert(getattr(e, "kind", "") == "no_signal", "失败语义应为 no_signal（今天本就不该有信号）")
        else:
            raise AssertionError("lag=2 应判失败（不许只打印继续跑）")
    finally:
        et_daily.dd.stale_trade_days = old
    print("  ✓ 行情新鲜度：lag=1 放行 / lag>1 失败（带补数命令）")


def case_require_advice_executed():
    """⑪ 数据未推进（pending）→ 失败，不再静默 return 成功（否则会重发上期建议）。"""
    et_daily.require_advice_executed({"pending": False, "asof": "20261110"}, {})
    try:
        et_daily.require_advice_executed(
            {"pending": True, "asof": "20261110"}, {"asof": "20261110", "sent_at": "2026-11-11 05:10"})
    except SystemExit as e:
        text = str(e)
        _assert("执行日尚未到达" in text and "不要重复下单" in text, text[:160])
        _assert("2026-11-11 05:10" in text, "应带上期发送时间，便于判断是不是重复运行")
        _assert(getattr(e, "kind", "") == "no_signal", "失败语义应为 no_signal")
        _assert((getattr(e, "prev_advice", {}) or {}).get("asof") == "20261110",
                "prev_advice 应带上期信号日（邮件据此说明「上期仍有效」）")
    else:
        raise AssertionError("pending 必须判失败，不得静默返回成功")
    print("  ✓ 数据未推进：失败并说明「上期已生成/不要重复下单」")


def case_run_daily_failure_routing():
    """⑫ 失败去向：send=False 上抛（统一层发信）；send=True 自己发失败邮件并返回 1。"""
    old_impl, old_mail = et_daily._run_daily, et_daily._send_failure_mail
    sent = []
    et_daily._run_daily = lambda **k: (_ for _ in ()).throw(SystemExit("boom"))
    et_daily._send_failure_mail = lambda **k: sent.append(k)
    try:
        try:
            et_daily.run_daily(cfg_path="x/predict.yaml", result_dir="/tmp/x", send=False)
        except SystemExit:
            pass
        else:
            raise AssertionError("send=False 应原样上抛（交给编排层发失败邮件）")
        _assert(sent == [], "send=False 不得自己发信（避免双发）")

        rc = et_daily.run_daily(cfg_path="x/predict.yaml", result_dir="/tmp/x", send=True)
        _assert(rc == 1, f"send=True 失败应返回 1，实际 {rc}")
        _assert(len(sent) == 1, "send=True 失败应自己发一封失败邮件")
    finally:
        et_daily._run_daily, et_daily._send_failure_mail = old_impl, old_mail
    print("  ✓ 失败去向：send=False 上抛 / send=True 自建失败邮件（不双发）")


def _self_test():
    case_first_period_buys_nothing_to_repeat()
    case_entry_price_is_exec_open()
    case_pending_when_asof_is_last_day()
    case_break_ma50_sells_and_drops_from_picks()
    case_compare_rows()
    case_history_idempotent()
    case_scope_codes_never_falls_back_to_union()
    case_prev_picks_only_before_asof()
    case_buys_respect_scope()
    case_require_fresh_threshold()
    case_require_advice_executed()
    case_run_daily_failure_routing()
    print("[earnings.daily_advice] ✓ 12 项全部通过"
          "（首期空仓 / 开盘价推导 / 尚未执行 / 跌破MA50卖出 / 对比行 / 幂等 /"
          " 候选域守卫 / 结转证据 / 新买入受 scope 约束 / 行情新鲜度 / 数据未推进 / 失败去向）")


if __name__ == "__main__":
    _self_test()
    print("[selftest] 完成")
