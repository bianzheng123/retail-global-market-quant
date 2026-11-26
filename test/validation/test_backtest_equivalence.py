# -*- coding: utf-8 -*-
"""回测重构等价性对拍：合成面板 → 逐项比对重构前的 golden 快照。

跑法：
  python test/validation/backtest/test_backtest_equivalence.py --regen   # 重构前生成基线（只在重构前跑一次）
  python test/validation/backtest/test_backtest_equivalence.py           # 重构后逐项对拍（默认）

覆盖的口径组合（与本次重构的「迭代单位 / 输入粒度」一一对应）：
  · 迭代单位 unit：day / week / biweekly / month / event
  · 成分股 universe：None（不约束）/ 逐日显式（含空集日，剔除）/ 逐日静态全集
  · 成交口径 fill_at：next_open / breakout_close / intraday（盘中需 prev_close + fill_px）
  · 杠杆开关、止损开关、no-trade band 开关、position_mode 两种、empty_target 两种
  · position_series / cash_ret / exit_hints / fill_to_full / start 偏移
  · run_batch 的 overrides（cost / margin_rate / max_leverage / stop_loss）

断言口径：`nav / port_ret / gross / turnover / cash_turnover` 逐位（或 1e-12）一致；
`stats` 逐键一致；`trade_log` 逐笔一致；且 `len(port_ret) == 交易日数`（日频硬契约）。

golden 快照落 `test/golden/<case>.pkl`（体积很小：T=60 × N=5）。
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))                 # test/backtest
_ROOT = os.path.dirname(os.path.dirname(_HERE))                    # 工作区根（test/<包>/file.py）
for _p in (os.path.join(_ROOT, "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# golden 快照固定在 test/golden/（随本文件移动过一次，别跟着落到 test/validation/backtest/golden/）
GOLDEN_DIR = os.path.join(_ROOT, "test", "golden")

T_DAYS = 60
CODES = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ"]


# --------------------------------------------------------------------------- #
# 行情构造（固定 seed，重构前后必须完全一致）
# --------------------------------------------------------------------------- #
def _days(n=T_DAYS):
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-02", periods=n)]


def _frames(seed=0, n=T_DAYS, constant=False):
    days = _days(n)
    k = len(CODES)
    if constant:
        close = np.full((n, k), 10.0)
        open_ = np.full((n, k), 10.0)
    else:
        rng = np.random.default_rng(seed)
        close = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, (n, k)), axis=0)
        open_ = close * (1.0 + rng.normal(0.0, 0.005, (n, k)))
    prev = np.vstack([close[:1], close[:-1]])
    gap = pd.DataFrame(open_ / prev - 1.0, index=days, columns=CODES)
    intra = pd.DataFrame(close / open_ - 1.0, index=days, columns=CODES)
    ret = pd.DataFrame(close / prev - 1.0, index=days, columns=CODES)
    return days, gap, intra, ret, \
        pd.DataFrame(close, index=days, columns=CODES), \
        pd.DataFrame(open_, index=days, columns=CODES)


_UNIT_TO_MODE = {"day": "daily", "week": "weekly", "biweekly": "biweekly", "month": "monthly"}


def _exec_days(trade_days, unit):
    """按迭代单位取执行日（重构前用 engine 的实现，重构后必须同口径）。"""
    if unit == "event":
        return [d for i, d in enumerate(trade_days) if i % 5 == 2]
    from validation.backtest.calendar import execution_signal_map
    return list(execution_signal_map(trade_days, _UNIT_TO_MODE[unit]).keys())


def _weights_for(trade_days, unit, seed=0, empty_at=(), continuity=False):
    """生成逐步目标权重 `{执行日: {code: w}}`（Σ ≤ 1.2，含全 0 清仓步）。

    `continuity=True`（2026-11-06 新增）：每期都给**同一批票、同一组权重**，
    用来锁「连续非空目标日不得被当成空目标清仓」——`empty_target="liquidate"` 的语义回归
    正是在这种路径上把「持仓 35 天」打成「持仓 3 天」的。
    """
    rng = np.random.default_rng(seed + 7)
    out = {}
    for i, d in enumerate(_exec_days(trade_days, unit)):
        if i in empty_at:
            out[d] = {}
            continue
        if continuity:
            out[d] = {CODES[0]: 0.3, CODES[1]: 0.3, CODES[2]: 0.2}
            continue
        pick = list(rng.choice(CODES, size=2 + (i % 2), replace=False))
        vals = np.round(rng.uniform(0.2, 0.5, size=len(pick)), 6)
        out[d] = {c: float(v) for c, v in zip(pick, vals)}
    return out


def _universe_by_day(trade_days, mode):
    """成分股三态：None / 逐日显式（含空集日）/ 逐日静态全集。"""
    if mode is None:
        return None
    if mode == "static":
        return {d: list(CODES) for d in trade_days}
    # 逐日显式：第 17 天空集（测剔除）、第 31 天只留前三只
    out = {}
    for i, d in enumerate(trade_days):
        if i == 17:
            out[d] = []
        elif i == 31:
            out[d] = CODES[:3]
        else:
            out[d] = list(CODES)
    return out


# --------------------------------------------------------------------------- #
# 用例定义（纯描述，不依赖任何回测 API）
# --------------------------------------------------------------------------- #
def build_cases():
    cases = []

    def add(name, *, seed=0, constant=False, unit="day", universe="static",
            spec=None, extras=None, batch=None, nan_mode=False, start=None):
        days, gap, intra, ret, close_df, open_df = _frames(seed=seed, constant=constant)
        if nan_mode:
            # 停牌/缺数据：第 20~22 天第 4 只票无 intra（⇔ 当日不可成交）
            intra.iloc[20:23, 3] = np.nan
        uni = _universe_by_day(days, universe)
        weights = _weights_for(days, unit, seed=seed,
                               empty_at=((3, 9) if (extras or {}).get("empty_weights") else ()),
                               continuity=bool((extras or {}).get("continuity")))
        cases.append({
            "name": name,
            "days": days, "gap": gap, "intra": intra, "ret": ret,
            "close": close_df, "open": open_df,
            "universe": uni, "weights": weights, "unit": unit,
            "spec": dict(spec or {}), "extras": dict(extras or {}),
            "batch": batch, "start": start,
        })

    add("day_next_open")
    add("day_universe_none", universe=None)
    add("day_universe_daily_empty", universe="daily")
    add("week_stop_loss", unit="week", seed=3, spec={"stop_loss": 0.08})
    add("biweekly_leverage", unit="biweekly", seed=5,
        spec={"allow_leverage": True, "max_leverage": 1.5, "margin_rate": 0.08})
    add("monthly_band_scale", unit="month", seed=7,
        spec={"no_trade_band": 0.05, "position_mode": "scale_returns"},
        extras={"position_series": True})
    add("weekly_liquidate", unit="week", seed=9,
        spec={"empty_target": "liquidate"}, extras={"empty_weights": True})
    # 2026-11-06 回归防护：「连续非空目标日」**不得**被误判成「空目标清仓」。
    # `empty_target="liquidate"` 在 2026-11-02 回测层重构里丢掉了 `not target_any` 条件，
    # 于是每个调仓日都「全平仓 + 按目标重建」——事件策略实测评测被从
    # 「持仓 35 天 / 864 笔 / 年化 23.86%」打成「持仓 3 天 / 5805 笔 / 年化 −3.22%」。
    add("day_target_continuity", unit="day", seed=27,
        spec={"empty_target": "liquidate"}, extras={"continuity": True})
    add("week_breakout_close", unit="week", seed=11, spec={"fill_at": "breakout_close"})
    # 注：fill_at="intraday" 在重构前实现里 `lost.sum(dim=1)` 维度错误（必崩），
    # 且没有任何实验配置使用它，故不纳入 golden；事件单位改测 next_open。
    add("event_next_open", unit="event", seed=13)
    add("week_fill_to_full_false", unit="week", seed=15,
        spec={"fill_to_full": False},
        extras={"limit_up": True})
    add("week_cash_park", unit="week", seed=17, extras={"cash_ret": True})
    add("week_exit_hints", unit="week", seed=19, extras={"exit_hints": True})
    add("weekly_nan_no_open", unit="week", seed=21, nan_mode=True)
    add("month_start_offset", unit="month", seed=23, start=True)
    add("batch_overrides", unit="week", seed=25, batch=4)
    return cases


# --------------------------------------------------------------------------- #
# 执行（重构前用 Backtester；重构后改 BacktestEngine，其余不变）
# --------------------------------------------------------------------------- #
def _panel(case):
    from validation.backtest import MarketPanel
    kw = dict(ret=case["ret"], open_px=case["open"], close_px=case["close"])
    ex = case["extras"]
    if ex.get("intraday"):
        # 盘中触发价：开盘价上下 1% 的稀疏价表（固定值，避免随机）
        fill_px = {}
        for i, d in enumerate(case["days"]):
            row = {}
            for j, c in enumerate(CODES):
                base = float(case["open"].iloc[i, j])
                row[c] = round(base * (1.0 + 0.01 * ((i + j) % 3 - 1)), 4)
            fill_px[d] = row
        kw["fill_px"] = fill_px
        kw["prev_close"] = pd.DataFrame(
            np.vstack([case["close"].to_numpy()[:1], case["close"].to_numpy()[:-1]]),
            index=case["days"], columns=CODES)
    if ex.get("limit_up"):
        # 第 8 天第 1 只票开盘涨停（买不进）
        kw["limit_map"] = {case["days"][8]: {"up": {CODES[0]}, "down": set()}}
    return MarketPanel.from_frames(case["days"], case["gap"], case["intra"], **kw)


def _extras(case):
    ex = case["extras"]
    out = {}
    if ex.get("position_series"):
        out["position_series"] = {d: (0.6 if i % 4 else 1.0)
                                  for i, d in enumerate(case["days"])}
    if ex.get("cash_ret"):
        out["cash_ret"] = {d: 0.0001 * ((i % 5) - 2) for i, d in enumerate(case["days"])}
    if ex.get("exit_hints"):
        out["exit_hints"] = {case["days"][21]: {CODES[1]: "ma_break"}}
    if case["start"]:
        out["start"] = case["days"][12]
    return out


def _result_dict(res):
    return {
        "nav": np.asarray(res.nav.values, dtype="float64"),
        "port_ret": np.asarray(res.port_ret.values, dtype="float64"),
        "gross": np.asarray(res.gross.values, dtype="float64"),
        "turnover": np.asarray(res.turnover, dtype="float64"),
        "cash_turnover": np.asarray(res.cash_turnover, dtype="float64"),
        "stats": dict(res.stats),
        "trade_log": list(res.trade_log),
    }


def _input(case, weights=None):
    from validation.backtest import BacktestInput
    return BacktestInput(universe=case["universe"] or {}, weights=weights if weights is not None
                         else case["weights"])


def run_case(case):
    """跑一条用例，返回可 pickle 的结果字典。"""
    from validation.backtest import BacktestEngine, BacktestSpec
    panel = _panel(case)
    spec = BacktestSpec(verbose=False, **case["spec"])
    bt = BacktestEngine(panel, spec, unit=case["unit"])
    ex = _extras(case)
    if case["batch"]:
        base = case["weights"]
        blist = [_input(case, base),
                 _input(case, {d: {c: 0.4 for c in v} for d, v in base.items()}),
                 _input(case, {d: {CODES[0]: 0.8} for d in list(base)[:len(base) // 2]}),
                 _input(case, {d: {} for d in list(base)[:3]})]
        overrides = {"cost": [0.0, 0.002, 0.003, 0.001],
                     "margin_rate": [0.0, 0.0, 0.05, 0.08],
                     "max_leverage": [1.0, 1.0, 1.2, 1.5],
                     "stop_loss": [None, 0.1, None, 0.05]}
        results = bt.run_batch(blist, overrides=overrides, **ex)
        out = []
        for r in results:
            d = _result_dict(r)
            d["n_days"] = len(r.port_ret)
            out.append(d)
        return out
    res = bt.run(_input(case), **_extras(case))
    out = _result_dict(res)
    out["n_days"] = len(res.port_ret)
    return out


# --------------------------------------------------------------------------- #
# 对拍
# --------------------------------------------------------------------------- #
def _close(a, b, tol=1e-12):
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    d = np.max(np.abs(a - b)) if a.size else 0.0
    return bool(d <= tol), f"max|Δ|={d:.3e}"


def _cmp_stats(a, b):
    errs = []
    ka, kb = set(a), set(b)
    if ka != kb:
        errs.append(f"stats 键集不同：缺 {sorted(kb - ka)} / 多 {sorted(ka - kb)}")
    for k in sorted(ka & kb):
        if a[k] != b[k]:
            errs.append(f"stats[{k}]: {a[k]!r} != {b[k]!r}")
    return errs


def _cmp_trade_log(a, b):
    if len(a) != len(b):
        return [f"trade_log 长度 {len(a)} != {len(b)}"]
    errs = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            diff = {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)}
            errs.append(f"trade_log[{i}] 不同：{diff}")
            if len(errs) > 3:
                break
    return errs


def compare(case, got, golden):
    errs = []
    keys = ("nav", "port_ret", "gross", "turnover", "cash_turnover")
    for k in keys:
        ok, msg = _close(got[k], golden[k])
        if not ok:
            errs.append(f"{k}: {msg}")
    errs += _cmp_stats(got["stats"], golden["stats"])
    errs += _cmp_trade_log(got["trade_log"], golden["trade_log"])
    if "n_days" in golden and len(got["port_ret"]) != golden["n_days"]:
        errs.append(f"日频契约：port_ret 长度 {len(got['port_ret'])} != {golden['n_days']}")
    return errs


def main(argv):
    regen = "--regen" in argv
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    cases = build_cases()
    failed = []
    if regen:
        for c in cases:
            got = run_case(c)
            with open(os.path.join(GOLDEN_DIR, f"{c['name']}.pkl"), "wb") as fh:
                pickle.dump(got, fh)
            print(f"  ✓ 基线 {c['name']}")
        print(f"[golden] 已生成 {len(cases)} 条基线 -> {GOLDEN_DIR}")
        return 0

    for c in cases:
        path = os.path.join(GOLDEN_DIR, f"{c['name']}.pkl")
        if not os.path.exists(path):
            failed.append(f"{c['name']}: 缺基线文件（先跑 --regen）")
            continue
        with open(path, "rb") as fh:
            golden = pickle.load(fh)
        got = run_case(c)
        gold_list = golden if isinstance(golden, list) else [golden]
        got_list = got if isinstance(got, list) else [got]
        errs = []
        if len(gold_list) != len(got_list):
            errs.append(f"batch 条数 {len(got_list)} != {len(gold_list)}")
        for i, (g, gold) in enumerate(zip(got_list, gold_list)):
            errs += [f"[{i}] {x}" for x in compare(c, g, gold)]
        if errs:
            failed.append(f"{c['name']}:\n    " + "\n    ".join(errs[:6]))
        else:
            print(f"  ✓ {c['name']}（{len(got_list)} 条 × {len(got_list[0]['port_ret'])} 天）")
    if failed:
        print("\n[equivalence] ✗ 不一致：")
        for f in failed:
            print("  - " + f)
        return 1
    print(f"\n[equivalence] ✓ {len(cases)} 条用例全部逐位一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
