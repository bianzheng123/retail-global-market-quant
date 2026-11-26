# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/freshness/session.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（不落新数据集：只读 `config/data/session.yaml` 与 `meta/trade_cal`）

session：**交易时段守卫**——本仓库的抓数只允许发生在「该市场收盘之后」（2026-11-09 用户规则）。

## 规则（一句话）

盘中（含集合竞价、午休、收市竞价）**任何抓数入口一律拒绝执行**，不允许把盘中的半根 bar
写进日线、也不允许把实时快照当成当日收盘价——收盘那一刻（含）起才放行。

## 为什么需要它（而不是靠「定时器设在 18:35」）

定时器只约束了**自动链路**。手动跑 `scripts/fetch.py refresh` / 根 `predict.py`、
或者临时补数，同样会走同一条写库路径；盘中跑一次就可能把「当日未收盘的 OHLCV」
当成收盘价写进日线，之后的因子/回测/信号全部带上这一格错误，而且**事后看不出来**
（数据是「有值」的，不是缺的）。所以判据必须落在代码里，并且是**硬失败**而不是静默跳过。

## 口径（真身 `config/data/session.yaml`）

| 市场 | 时区 | 时段 `[open, close)` | 交易日历 |
|---|---|---|---|
| `cn` | `Asia/Shanghai` | 09:15 ~ 15:00 | `data/meta/trade_cal`（缺失退化为工作日，更保守） |
| `hk` | `Asia/Shanghai` | 09:30 ~ 16:10（含收市竞价） | 工作日 |
| `us` | `America/New_York` | 09:30 ~ 16:00 | 工作日（不处理美国节假日，只会多拦不会放过） |

- **一律用市场本地时区**：美股不写「北京 04:00/05:00」，避免夏令时切换时错一小时；
- **到达 `close` 即视为已收盘**（`now >= close` 放行）——美股的 05:00 定时器正好落在
  冬令时 16:00 ET，属「收盘那一刻」，必须放行，否则美股链每天被自己拦掉；
- **非交易日不拦**：周末/节假日任何时刻都允许补数（当天本来就没有 bar）。

## 例外（唯一出口）

环境变量 `QUANT_ALLOW_INTRADAY_FETCH=1` 显式放行，用于「盘中只补历史缺口」这类
明确不会碰当日 bar 的补数。**不做成命令行开关**：默认必须是安全的，放行必须显式。

## 调用点（谁在用）

| 调用点 | 拦截对象 |
|---|---|
| `data/refresh.py::refresh` | 整条抓数编排（`scripts/fetch.py refresh` / 根 `predict.py`），按市场逐个判 |
| `data/sources/futu/index_quote.py::fetch_snapshot` | 富途实时指数快照（唯一「盘中实时」数据源） |
| `scripts/fetch.py::main` | 各单点取数子命令（按子命令→市场表） |
| `equity_selection/earnings_event/daily_data.py::refresh_kline` | 美股财报线的日线增量（`python predict.py --strategy 美股_财报后趋势确认_赢家加仓`，内部增量抓数） |
| `equity_selection/multifactor/predict/predict.py::_live_bar` | 只认**收盘后**抓到的快照，盘中快照永不进择时 |

## 本模块的纯度边界

`data/contract/board.py` 是纯常量+纯函数（不读盘）；本模块**刻意不纯**——需要读
`config/data/session.yaml` 与 `meta/trade_cal`。两者都在数据层内部，不引入 pandas、
不联网、不依赖 `data.store` 之外的业务包，因此仍可被采集层与编排层安全导入。
"""
from __future__ import annotations

import datetime as _dt
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence

#: 盘中放行的唯一出口（默认安全：只有显式置真才放行）
ALLOW_ENV = "QUANT_ALLOW_INTRADAY_FETCH"

#: 阈值真身（相对仓库根 `config/` 的路径）
PARAMS_REL = "data/session.yaml"

_TRUTHY = ("1", "true", "yes", "on", "y")


# --------------------------------------------------------------------------- #
# 一、配置读取（懒加载：本模块被 import 时不做任何 IO）
# --------------------------------------------------------------------------- #
def _cfg() -> Dict[str, Any]:
    """读 `config/data/session.yaml`（缺文件/格式错由 `util.params` 直接报错，不静默回落）。"""
    from common.util import params

    return dict(params.load(PARAMS_REL) or {})


def markets() -> tuple:
    """有守卫口径的市场（`("cn", "hk", "us")`，顺序同配置文件）。"""
    return tuple(str(market_name) for market_name in (_cfg().get("markets") or ()))


def spec(market: str) -> Dict[str, Any]:
    """单市场时段配置；未知市场直接报错（不猜、不退化）。"""
    market_name = str(market or "").strip().lower()
    cfgs = dict(_cfg().get("markets") or {})
    if market_name not in cfgs:
        raise SystemExit(f"[session] 未知市场 {market!r}（可选 {sorted(cfgs)}）；"
                         f"口径真身 config/{PARAMS_REL}")
    out = dict(cfgs[market_name] or {})
    for field_name in ("tz", "open", "close"):
        if not out.get(field_name):
            raise SystemExit(f"[session] config/{PARAMS_REL} 的 markets.{market_name} 缺 {field_name}")
    out["market"] = market_name
    return out


def _hhmm(text: str) -> _dt.time:
    """`"09:15"` → `time(9, 15)`（秒级缺省 0，容忍 `"16:10:00"`）。"""
    parts = str(text).strip().split(":")
    hh = int(parts[0])
    mm = int(parts[1]) if len(parts) > 1 else 0
    ss = int(parts[2]) if len(parts) > 2 else 0
    return _dt.time(hh, mm, ss)


def open_time(market: str) -> _dt.time:
    return _hhmm(spec(market)["open"])


def close_time(market: str) -> _dt.time:
    return _hhmm(spec(market)["close"])


def close_hhmmss(market: str) -> str:
    """收盘时刻字符串 `"15:00:00"`（供按快照时刻过滤用）。"""
    return close_time(market).strftime("%H:%M:%S")


# --------------------------------------------------------------------------- #
# 二、时间与日历
# --------------------------------------------------------------------------- #
def _tz(market: str) -> Any:
    from zoneinfo import ZoneInfo

    return ZoneInfo(str(spec(market)["tz"]))


def now_of(market: str, now: Optional[_dt.datetime] = None) -> _dt.datetime:
    """该市场本地时间（带时区）。`now` 无时区时**视为该市场本地时间**（测试/复算用）。"""
    tz = _tz(market)
    if now is None:
        return _dt.datetime.now(tz)
    if now.tzinfo is None:
        return now.replace(tzinfo=tz)
    return now.astimezone(tz)


def cn_trade_days(trade_cal_path: Optional[str] = None) -> List[str]:
    """A 股交易日历（`YYYYMMDD` 升序）；缺失返回 `[]`（调用方退化为工作日判定）。"""
    try:
        from data.store import paths as data_config
        from common.util.io import load_json

        cal = load_json(trade_cal_path or data_config.TRADE_CAL, []) or []
        return sorted(str(day_text) for day_text in cal)
    except Exception:                                   # noqa: BLE001 - 日历缺失不阻断
        return []


def is_trading_day(market: str, day: Optional[str] = None, *,
                   now: Optional[_dt.datetime] = None,
                   trade_days: Optional[Sequence[str]] = None) -> bool:
    """`day`（缺省=该市场今天）是否交易日。

    `calendar: trade_cal` → 查日历（**日历缺失时退化为工作日**，更保守）；
    `calendar: weekday`   → 周一~周五（不处理节假日）。
    """
    sp = spec(market)
    cur = now_of(market, now)
    day_text = str(day or cur.strftime("%Y%m%d"))
    if str(sp.get("calendar") or "weekday") == "trade_cal":
        days = list(trade_days) if trade_days is not None else cn_trade_days()
        if days:
            return day_text in set(days)
    try:
        return _dt.datetime.strptime(day_text, "%Y%m%d").weekday() < 5
    except ValueError:
        return False


def closed_yet(market: str, *, now: Optional[_dt.datetime] = None,
               trade_days: Optional[Sequence[str]] = None) -> bool:
    """**今天的收盘 bar 是否已可用**（非交易日恒为真——今天没有 bar，无需等）。

    判据只有一条：`now >= close`。盘前（08:00）与盘中（10:00）都算「未收盘」。
    """
    cur = now_of(market, now)
    if not is_trading_day(market, cur.strftime("%Y%m%d"), now=cur, trade_days=trade_days):
        return True
    return cur.time() >= close_time(market)


def in_session(market: str, *, now: Optional[_dt.datetime] = None,
               trade_days: Optional[Sequence[str]] = None) -> bool:
    """**此刻是否处于交易时段**（只有交易日才可能为真）。

    `[open, close)`：集合竞价开始即算盘中，到达 `close` 那一刻算已收盘（放行）。
    午休（11:30~13:00）仍算盘中——收盘价还没产生。
    """
    cur = now_of(market, now)
    if not is_trading_day(market, cur.strftime("%Y%m%d"), now=cur, trade_days=trade_days):
        return False
    time_value = cur.time().replace(second=0, microsecond=0)
    return open_time(market) <= time_value < close_time(market)


def latest_closed_day(market: str, *, now: Optional[_dt.datetime] = None,
                      trade_days: Optional[Sequence[str]] = None) -> str:
    """该市场**最近一个已收盘交易日**（`YYYYMMDD`；算不出返回空串）。

    口径与 `inference/orchestrator.py` 的「数据新鲜度」一致（本函数是它的真身）：
      · `calendar: trade_cal`：日历里不晚于今天、且「今天未收盘就不含今天」的最后一天；
      · `calendar: weekday`：按工作日回退（今天未收盘则回退一天）。
    """
    sp = spec(market)
    cur = now_of(market, now)
    today = cur.strftime("%Y%m%d")
    closed = closed_yet(market, now=cur, trade_days=trade_days)

    if str(sp.get("calendar") or "weekday") == "trade_cal":
        days = list(trade_days) if trade_days is not None else cn_trade_days()
        if not days:
            days = []
        cand = [day_text for day_text in days if day_text < today or (day_text == today and closed)]
        return cand[-1] if cand else ""

    day_text = cur.date()
    if not closed:
        day_text -= _dt.timedelta(days=1)
    while day_text.weekday() >= 5:
        day_text -= _dt.timedelta(days=1)
    return day_text.strftime("%Y%m%d")


# --------------------------------------------------------------------------- #
# 三、状态与守卫
# --------------------------------------------------------------------------- #
def state(market: str, *, now: Optional[_dt.datetime] = None,
          trade_days: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """单市场时点状态（日志/报错/预览共用，不含任何写盘动作）。"""
    sp = spec(market)
    cur = now_of(market, now)
    is_td = is_trading_day(market, cur.strftime("%Y%m%d"), now=cur, trade_days=trade_days)
    opened = in_session(market, now=cur, trade_days=trade_days)
    closed = closed_yet(market, now=cur, trade_days=trade_days)
    close_at = _dt.datetime.combine(cur.date(), close_time(market), tzinfo=cur.tzinfo)
    return {
        "market": str(market).strip().lower(),
        "tz": str(sp["tz"]),
        "now": cur.strftime("%Y-%m-%d %H:%M:%S"),
        "open": str(sp["open"]),
        "close": str(sp["close"]),
        "is_trading_day": bool(is_td),
        "in_session": bool(opened),
        "closed_yet": bool(closed),
        "close_at": close_at.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_closed_day": latest_closed_day(market, now=cur, trade_days=trade_days),
    }


def allowed_by_env() -> bool:
    """`QUANT_ALLOW_INTRADAY_FETCH` 是否显式放行（唯一出口；默认关）。"""
    return str(os.environ.get(ALLOW_ENV, "")).strip().lower() in _TRUTHY


def _blocked_message(blocked: Sequence[Dict[str, Any]], *, reason: str = "") -> str:
    """盘中拒绝的报错正文（给人看：现在几点、为什么拒、什么时候能跑、怎么强行放行）。"""
    lines = ["[收盘守卫] 拒绝抓数：以下市场此刻仍在交易时段（盘中不允许写库）"]
    for blocked_day in blocked:
        lines.append(
            f"  · {blocked_day['market']}：现在 {blocked_day['now']}（{blocked_day['tz']}），"
            f"交易时段 {blocked_day['open']}~{blocked_day['close']}，今天{'是' if blocked_day['is_trading_day'] else '不是'}交易日"
            f" → 收盘后可抓时间 {blocked_day['close_at']} 起")
    if reason:
        lines.append(f"  被拒的请求：{reason}")
    lines.append(
        "  规则（2026-11-09 用户决议）：本仓库**只允许在收盘后抓取数据**，"
        "盘中一律不拉实时行情——盘中的半根 bar 一旦写进日线，"
        "因子/回测/信号都会永久带着这一格错误且事后看不出来。")
    lines.append(
        f"  确实要盘中只补历史缺口（明确不碰当日 bar）："
        f"{ALLOW_ENV}=1 <命令>")
    return "\n".join(lines)


def guard(markets_in: Iterable[str], *, now: Optional[_dt.datetime] = None,
          force: Optional[bool] = None, trade_days: Optional[Sequence[str]] = None,
          reason: str = "") -> List[Dict[str, Any]]:
    """**抓数前的硬守卫**：任一市场处于交易时段即 `SystemExit`。

    参数：
      · `markets_in`：本次要抓的市场（`cn` / `hk` / `us`）；
      · `now`：注入时点（测试/复算用；缺省取当前时刻）；
      · `force`：`None` = 看环境变量 `QUANT_ALLOW_INTRADAY_FETCH`；`True` = 强制放行；
      · `reason`：被拒时显示给人看的「你刚才想干什么」（如板块/代码范围）。

    返回各市场状态列表（放行时供调用方打日志），**不做任何副作用**。
    """
    mkts: List[str] = []
    for market_name in markets_in or ():
        market_key = str(market_name or "").strip().lower()
        if market_key and market_key not in mkts:
            mkts.append(market_key)
    if not mkts:
        return []

    states = [state(market_name, now=now, trade_days=trade_days) for market_name in mkts]
    blocked = [market_key for market_key in states if market_key["in_session"]]
    if not blocked:
        return states

    allow = allowed_by_env() if force is None else bool(force)
    if allow:
        print("[收盘守卫] ⚠️ 盘中抓数已被显式放行（"
              f"{ALLOW_ENV}=1）：" + "、".join(market_key["market"] for market_key in blocked)
              + " —— 只可用于补历史缺口，不要写当日 bar", flush=True)
        return states
    raise SystemExit(_blocked_message(blocked, reason=reason))


def describe(markets_in: Optional[Iterable[str]] = None, *,
             now: Optional[_dt.datetime] = None) -> str:
    """人类可读的状态行（预览/日志用；不抛异常）。"""
    mkts = [str(market_name).strip().lower() for market_name in (markets_in or markets())]
    rows = []
    for market_name in mkts:
        market_key = state(market_name, now=now)
        rows.append(
            f"  · {market_key['market']:<3} {market_key['now']}（{market_key['tz']}）"
            f" 交易时段 {market_key['open']}~{market_key['close']}"
            f" | 交易日={'是' if market_key['is_trading_day'] else '否'}"
            f" | 盘中={'是' if market_key['in_session'] else '否'}"
            f" | 最近已收盘交易日={market_key['latest_closed_day'] or '—'}")
    return "\n".join(rows)


__all__ = [
    "ALLOW_ENV", "PARAMS_REL",
    "allowed_by_env", "close_hhmmss", "close_time", "closed_yet", "cn_trade_days",
    "describe", "guard", "in_session", "is_trading_day", "latest_closed_day",
    "markets", "now_of", "open_time", "spec", "state",
]
