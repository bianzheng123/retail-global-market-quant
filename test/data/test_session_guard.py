# -*- coding: utf-8 -*-
"""收盘守卫（`data/freshness/session.py`）的时点判定测试——**不联网、不写库**。

覆盖：
  1. A 股时点矩阵（盘前 / 盘中 / 午休 / 收盘那一刻 / 收盘后 / 周末 / 节假日）；
  2. 美股按本地时区判定（夏令时与冬令时的 16:00 ET 都必须放行）；
  3. `latest_closed_day` 与 `inference.orchestrator._latest_closed_day` 同源同口径；
  4. `guard()`：盘中 `SystemExit`、收盘后放行、`QUANT_ALLOW_INTRADAY_FETCH=1` 显式放行；
  5. 抓数入口真的接上了守卫（`refresh.refresh` / `index_quote.fetch_snapshot`）；
  6. 快照读取只认收盘后的 `snapshot_time`（盘中半根 bar 永不进择时）；
  7. `scripts/fetch.py` 的「子命令 → 市场」表覆盖全部取数子命令（新增子命令漏登记即红）。

跑法：`python test/data/test_session_guard.py`（`python test/run_all.py` 也会收）。
**不依赖 pytest**：自带的 `_Patcher` 提供 setattr/setenv/delenv，退出时自动还原。
"""
import argparse
import datetime as dt
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data.freshness import session as S  # noqa: E402

#: 测试用 A 股日历（11-08 周日非交易日；11-06 周五、11-09 周一是交易日）
_DAYS = ["20261104", "20261105", "20261106", "20261109", "20261110"]

_NY = dt.timezone(dt.timedelta(hours=-5))       # 冬令时 EST（UTC−5）
_NY_DST = dt.timezone(dt.timedelta(hours=-4))   # 夏令时 EDT（UTC−4）
_SH = dt.timezone(dt.timedelta(hours=8))


class _Patcher:
    """极简 monkeypatch（自检脚本独立直跑，不依赖 pytest 的 fixture）。"""

    def __init__(self):
        self._undo = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for item in reversed(self._undo):
            if item[0] == "ENV":
                _, key, old = item
                if old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old
            else:
                obj, name, old = item
                setattr(obj, name, old)
        self._undo.clear()
        return False

    def setattr(self, obj, name, value):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def setenv(self, key, value):
        self._undo.append(("ENV", key, os.environ.get(key)))
        os.environ[key] = str(value)

    def delenv(self, key):
        self._undo.append(("ENV", key, os.environ.get(key)))
        os.environ.pop(key, None)


def _cn(hh, mm, day=9):
    return dt.datetime(2026, 11, day, hh, mm)


def _raises_systemexit(fn) -> str:
    try:
        fn()
    except SystemExit as e:
        return str(e)
    raise AssertionError("期望 SystemExit，实际没有抛")


# --------------------------------------------------------------------------- #
# 1. A 股时点矩阵
# --------------------------------------------------------------------------- #
def test_cn_session_matrix():
    cases = [
        ((8, 0), False, "盘前：市场没开，允许补历史"),
        ((9, 14), False, "集合竞价前"),
        ((9, 15), True, "集合竞价开始 = 盘中"),
        ((10, 0), True, "上午连续竞价"),
        ((11, 45), True, "午休仍算盘中（收盘价还没产生）"),
        ((13, 0), True, "下午开盘"),
        ((14, 59), True, "收盘前一分钟"),
        ((15, 0), False, "收盘那一刻起放行"),
        ((18, 35), False, "线上 18:35 链路"),
        ((23, 59), False, "夜间"),
    ]
    for (hh, mm), want, why in cases:
        got = S.in_session("cn", now=_cn(hh, mm), trade_days=_DAYS)
        assert got is want, f"cn {hh:02d}:{mm:02d} 应={'盘中' if want else '非盘中'}（{why}），实得 {got}"


def test_cn_weekend_and_holiday_not_blocked():
    # 11-08 周日：非交易日，任何时点都不拦
    assert S.in_session("cn", now=_cn(10, 0, day=8), trade_days=_DAYS) is False
    # 不在日历里的工作日（模拟节假日 11-11）：也不拦
    assert S.in_session("cn", now=dt.datetime(2026, 11, 11, 10, 0), trade_days=_DAYS) is False


def test_cn_closed_yet_and_latest_closed_day():
    assert S.closed_yet("cn", now=_cn(8, 0), trade_days=_DAYS) is False
    assert S.closed_yet("cn", now=_cn(14, 59), trade_days=_DAYS) is False
    assert S.closed_yet("cn", now=_cn(15, 0), trade_days=_DAYS) is True

    assert S.latest_closed_day("cn", now=_cn(10, 0), trade_days=_DAYS) == "20261106"
    assert S.latest_closed_day("cn", now=_cn(8, 0), trade_days=_DAYS) == "20261106"
    assert S.latest_closed_day("cn", now=_cn(15, 0), trade_days=_DAYS) == "20261109"
    assert S.latest_closed_day("cn", now=_cn(18, 35), trade_days=_DAYS) == "20261109"
    # 周日：回退到周五
    assert S.latest_closed_day("cn", now=_cn(10, 0, day=8), trade_days=_DAYS) == "20261106"


# --------------------------------------------------------------------------- #
# 2. 美股：按本地时区判定（夏令时不能错一小时）
# --------------------------------------------------------------------------- #
def test_us_respects_local_clock_across_dst():
    # 冬令时：16:00 EST 收盘 → 那一刻放行，15:59 仍是盘中
    assert S.in_session("us", now=dt.datetime(2026, 11, 9, 15, 59, tzinfo=_NY)) is True
    assert S.in_session("us", now=dt.datetime(2026, 11, 9, 16, 0, tzinfo=_NY)) is False
    # 夏令时：16:00 EDT 同样放行（北京 04:00），15:59 仍是盘中
    assert S.in_session("us", now=dt.datetime(2026, 7, 6, 15, 59, tzinfo=_NY_DST)) is True
    assert S.in_session("us", now=dt.datetime(2026, 7, 6, 16, 0, tzinfo=_NY_DST)) is False
    # 北京 05:00（冬令时）= 前一天 16:00 ET：线上美股定时器必须放行
    assert S.in_session("us", now=dt.datetime(2026, 11, 10, 5, 0, tzinfo=_SH)) is False


# --------------------------------------------------------------------------- #
# 3. 「最近已收盘交易日」口径：真身 data/freshness/session，推理侧包装必须同源
#    （2026-11-12：`inference/orchestrator.py` 的旧实现已上提为 session.latest_closed_day，
#      orchestrator 不再有该函数；现役包装是 inference/s4_position._latest_closed_day）
# --------------------------------------------------------------------------- #
def test_latest_closed_day_single_source():
    from data.freshness import session as sess
    from inference import s4_position

    cases = (
        ("cn", dt.datetime(2026, 11, 6, 10, 0, tzinfo=_SH), _DAYS, "20261105"),
        ("cn", dt.datetime(2026, 11, 6, 16, 0, tzinfo=_SH), _DAYS, "20261106"),
        ("us", dt.datetime(2026, 11, 6, 10, 0, tzinfo=_NY), None, "20261105"),
        ("us", dt.datetime(2026, 11, 6, 17, 0, tzinfo=_NY), None, "20261106"),
    )
    for market, now, days, want in cases:
        got = sess.latest_closed_day(market, now=now, trade_days=days)
        assert got == want, f"session.latest_closed_day({market}, now={now}) 应 {want}，实际 {got}"
        wrapped = s4_position._latest_closed_day(market, now=now, trade_days=days)
        assert wrapped == got, (f"s4_position 包装与 session 不同源：{wrapped} vs {got}"
                                f"（{market} @ {now}）")


# --------------------------------------------------------------------------- #
# 4. guard()：硬失败 / 放行 / 环境变量例外
# --------------------------------------------------------------------------- #
def test_guard_blocks_intraday_and_passes_after_close():
    with _Patcher() as mp:
        mp.delenv(S.ALLOW_ENV)
        msg = _raises_systemexit(
            lambda: S.guard(("cn",), now=_cn(10, 0), trade_days=_DAYS, reason="单元测试"))
        assert "收盘守卫" in msg and "收盘后可抓时间" in msg and S.ALLOW_ENV in msg

        # 收盘后 / 周末 / 非交易时段都不抛
        S.guard(("cn",), now=_cn(18, 35), trade_days=_DAYS)
        S.guard(("cn",), now=_cn(10, 0, day=8), trade_days=_DAYS)
        S.guard(("us",), now=dt.datetime(2026, 11, 9, 16, 0, tzinfo=_NY))


def test_guard_explicit_allow():
    with _Patcher() as mp:
        mp.setenv(S.ALLOW_ENV, "1")
        assert S.allowed_by_env() is True
        # 环境变量放行：不抛，且返回状态供日志
        states = S.guard(("cn",), now=_cn(10, 0), trade_days=_DAYS)
        assert states and states[0]["in_session"] is True
        # force=True 一样放行；force=False 强制拦（即使环境变量开着）
        S.guard(("cn",), now=_cn(10, 0), trade_days=_DAYS, force=True)
        _raises_systemexit(lambda: S.guard(("cn",), now=_cn(10, 0), trade_days=_DAYS, force=False))


# --------------------------------------------------------------------------- #
# 5. 抓数入口真的接上了守卫（不联网：盘中必然在联网前就 raise）
# --------------------------------------------------------------------------- #
def test_refresh_refuses_intraday():
    from data import refresh as data_refresh

    with _Patcher() as mp:
        mp.delenv(S.ALLOW_ENV)
        mp.setattr(S, "in_session", lambda *a, **k: True)      # 强制「此刻盘中」
        msg = _raises_systemexit(lambda: data_refresh.refresh(boards=("cn_main",)))
        assert "收盘守卫" in msg


def test_index_quote_refuses_intraday():
    from data.sources.futu import index_quote

    with _Patcher() as mp:
        mp.delenv(S.ALLOW_ENV)
        mp.setattr(S, "in_session", lambda *a, **k: True)
        msg = _raises_systemexit(lambda: index_quote.fetch_snapshot(strict=True))
        assert "收盘守卫" in msg


# --------------------------------------------------------------------------- #
# 6. 快照读取只认收盘后的时刻（盘中半根 bar 不参与择时）
# --------------------------------------------------------------------------- #
def test_latest_bar_filters_intraday_snapshot():
    import pandas as pd

    from data.sources.futu import index_quote

    rows = [
        {"ts_code": "000300.SH", "snapshot_time": "2026-11-09 10:30:00",
         "trade_date": "20261109", "open": 1.0, "high": 1.1, "low": 0.9,
         "close": 999.0, "vol": 1.0, "amount": 1.0, "pre_close": 1.0},
        {"ts_code": "000300.SH", "snapshot_time": "2026-11-09 15:00:05",
         "trade_date": "20261109", "open": 1.0, "high": 1.2, "low": 0.9,
         "close": 123.0, "vol": 1.0, "amount": 1.0, "pre_close": 1.0},
    ]
    df = pd.DataFrame(rows)
    with _Patcher() as mp:
        mp.setattr(index_quote, "read_panel_str", lambda *a, **k: df)
        # 不带 after：取最新一笔（收盘后那笔）
        assert index_quote.latest_bar("000300.SH", "20261109")["close"] == 123.0

        # 只有盘中快照时：收盘后过滤之后应为空 → 推理退回日线
        intraday_only = df.iloc[[0]].copy()
        mp.setattr(index_quote, "read_panel_str", lambda *a, **k: intraday_only)
        assert index_quote.latest_bar("000300.SH", "20261109", after="15:00:00") == {}


# --------------------------------------------------------------------------- #
# 7. scripts/fetch.py 的子命令表覆盖（新增取数子命令漏登记即红）
# --------------------------------------------------------------------------- #
def test_fetch_cli_market_table_covers_all_subcommands():
    import importlib

    sys.path.insert(0, os.path.join(_WS, "scripts"))
    try:
        fetch_cli = importlib.import_module("fetch")
        ap = fetch_cli._build_parser()
        subs = [a for a in ap._actions if isinstance(a, argparse._SubParsersAction)][0]
        names = set(subs.choices)
        covered = (set(fetch_cli._CMD_MARKETS) | set(fetch_cli._READ_ONLY_CMDS)
                   | set(fetch_cli._CMD_MARKET_ARG) | set(fetch_cli._SELF_GUARDED_CMDS)
                   | {"refresh"})
        missing = sorted(names - covered)
        assert not missing, (f"这些子命令没有在「子命令 → 市场」表登记"
                             f"（盘中不会被拦）：{missing}")
    finally:
        sys.path.remove(os.path.join(_WS, "scripts"))


def main() -> int:
    cases = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = []
    for fn in cases:
        try:
            fn()
            print(f"  ✓ {fn.__name__}")
        except AssertionError as e:
            failed.append(fn.__name__)
            print(f"  ✗ {fn.__name__}: {e}")
        except SystemExit as e:                       # 守卫的硬失败没被断言接住
            failed.append(fn.__name__)
            print(f"  ✗ {fn.__name__}: 未预期的 SystemExit：{e}")
    print(f"[session-guard] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
