# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.daily：财报趋势策略的**每日持仓信号**（收盘后运行，邮件推送）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:equity_selection/earnings_event/daily.py

设计原则
--------
· 全部信号来自已收盘的日线（美东 16:00 之后），不含未来信息；
· 输出「明天开盘该怎么做」，不是「现在该怎么做」；
· **择时与回测同一口径**（2026-11-05）：`timing_position()` 用「择时对象（`timings[].bench`，
  空 = 池内等权净值）+ strategy_timings.items 启用的那一档」算出今日可执行仓位；`0` = 不开新仓，
  `<1` = 新开仓权重按比例缩放。
  ⚠️ 有意差异：线上**不主动平仓**（离场只由均线/成本止损决定），回测的 `position_series`
  会在非事件日把总仓位调到目标（含减仓）——见 `docs/01_运维/训练运行_配置与执行命令.md` 9.3.1；
· **参数真身 = 实验 train.yaml**（`stock_candidates` / `strategy`（选股逻辑在
  `strategy_equity_selection.para`）/ `backtest`，与回测同一份），本模块不复制任何阈值；
· **候选域 = 逐日 PIT 成员**（2026-11-13）：每日信号只取 `stock_candidates` 当前段代表日的成员
  （`scope_codes`），当日为空即 `SystemExit`、**绝不回退全期并集**；新买入必须 ⊆ 当日成员
  （`require_within_scope`），持有期漂出池的结转仓位是唯一豁免（离场由止损/均线决定）；
· **持仓 = 上一期建议自动推导**（2026-11-06 起，不再人工回填）：`advice.json` 存最新一期
  `{asof, picks:[{code, weight, level}], sent}`，下一期把它按「执行日（第一个 > asof 的交易日）
  开盘价」换算成持仓，再交给 `build_advice` 判止损/加仓/补位。**假设用户严格照做**；
  `holdings.json` 已于 2026-11-13 删除（长期不读不写，持仓一律由上期建议推导）；
· **邮件参数 = 项目根 `.env`**（`SMTP_*` / `MAIL_TO`，密码永不入库）；
· 模块内**不出现任何实验路径**：`--config` 与 `--result-dir` 由调用方（`run.py`）注入；
· **不写配置快照**（2026-11-05）：`config_snapshot/` 只在回测（`run.py::backtest`）写——
  daily 是线上每日信号、结果落 `predict/*/result`，每天产生一棵配置树会污染线上目录且没有
  复现价值；要追「今天的信号用的哪套门槛」，参数真身就是实验 `train.yaml` + 根 `config/`，
  而每日产物的复现意义远低于一次跑几小时的回测。

用法（入口在 run.py，本模块不单独做 CLI）
----------------------------------------
  python predict.py --strategy 美股_财报后趋势确认_赢家加仓     # 线上每日信号（抓数 → 信号 → 落盘 → 发信）
  # 库调用：equity_selection.earnings_event.daily.run_daily(cfg_path=…, result_dir=…, send=…, refresh=…)
  #                                    ↑ predict.py → inference → equity_selection/earnings_event/strategy.py
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Sequence
import smtplib
from datetime import datetime, timedelta
from email.header import Header
from email.mime.text import MIMEText

import numpy as np
import pandas as pd
import yaml

from data.store import paths as data_config
from common.error.market import PoolEmptyNoQuotes
from equity_candidates import SignalBlocked
from data.store import market_feed as D
from equity_selection.earnings_event import primitives as et_prim
from equity_selection.earnings_event import daily_data as dd
from equity_selection.earnings_event import config_view as et_spec
from rendering.email.us_earnings_daily import render_daily_html

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src
_WS = os.path.dirname(_SRC)

#: 最新一期建议（**持仓的唯一来源**：上期建议 + 执行日开盘价 → 本期持仓）
ADVICE_FILE = "advice.json"
#: 每期一行，按 `asof` 覆盖去重（幂等键：同一交易日重复运行不多出一行）
ADVICE_HISTORY = "advice_history.jsonl"
LOOKBACK_DAYS = 760          # 只取最近两年多，够算 MA50 与 10 日斜率
#: 「行情明显落后」的判据（2026-11-13）：`stale_trade_days` = 最新交易日与今天的工作日差。
#: 美股定时任务在收盘后运行（Tue~Sat 05:00），此时最新收盘是**前一交易日** → 正常值恒为 1；
#: 大于 1 才说明数据确实没更新（判失败并写进失败邮件）。**不要把 1 判失败**，否则每天误报。
MAX_CALENDAR_LAG_DAYS = 1

#: 美股日线增量抓取的实现模块（`refresh=True` 时用）。2026-11-02 去 CLI 后直接 import 调 `run()`：
#: data 层是中立层，两条策略线都允许 import（红线 3 只禁止策略线之间互相 import）。
US_KLINE_MODULE = "data.sources.sina.us_kline"
TRADE_DAYS_PER_CAL_DAY = 1.4  # 日历日 → 交易日的粗略换算（加仓门槛用）


# --------------------------------------------------------------------------- #
# 配置与持仓
# --------------------------------------------------------------------------- #
def _load_env() -> None:
    """读项目根 `.env`（不入库）到 os.environ，不覆盖已有环境变量。"""
    path = os.path.join(_WS, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as source_file:
        for line in source_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, value = line.split("=", 1)
            os.environ.setdefault(k.strip(), value.strip().strip('"').strip("'"))


def load_mail_cfg(default_ssl: bool = True) -> dict:
    """邮件配置：`.env` 优先；缺项返回空 dict（调用方据此跳过发送）。"""
    _load_env()
    mail_config = {}
    if os.getenv("SMTP_HOST"):
        mail_config["smtp_host"] = os.environ["SMTP_HOST"]
    if os.getenv("SMTP_PORT"):
        mail_config["smtp_port"] = int(os.environ["SMTP_PORT"])
    if os.getenv("SMTP_USER"):
        mail_config["user"] = os.environ["SMTP_USER"]
    if os.getenv("SMTP_PASSWORD"):
        mail_config["password"] = os.environ["SMTP_PASSWORD"]
    if os.getenv("MAIL_TO"):
        mail_config["to"] = [item.strip() for item in os.environ["MAIL_TO"].replace(";", ",").split(",") if item.strip()]
    mail_config["ssl"] = (os.getenv("SMTP_SSL", "").strip().lower() not in ("0", "false", "no")
                if os.getenv("SMTP_SSL") else default_ssl)
    return mail_config


def advice_path(result_dir: str) -> str:
    return os.path.join(result_dir, ADVICE_FILE)


def history_path(result_dir: str) -> str:
    return os.path.join(result_dir, ADVICE_HISTORY)


def load_advice(result_dir: str) -> dict:
    """读上一期建议；不存在返回 {}（首期）。"""
    path = advice_path(result_dir)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as source_file:
        rec = json.load(source_file)
    if not isinstance(rec, dict):
        raise SystemExit(f"[daily] {path} 结构应为 {{asof, picks:[{{code,weight,level}}]}}")
    return rec


def save_advice(result_dir: str, rec: dict) -> str:
    """写最新一期建议，并按 `asof` 覆盖历史里的同键（幂等：重复运行不会多出一行）。"""
    os.makedirs(result_dir, exist_ok=True)
    path = advice_path(result_dir)
    with open(path, "w", encoding="utf-8") as out_file:
        json.dump(rec, out_file, ensure_ascii=False, indent=2)

    hist = [h for h in load_history(result_dir) if str(h.get("asof")) != str(rec.get("asof"))]
    hist.append(rec)
    hist.sort(key=lambda h: str(h.get("asof") or ""))
    with open(history_path(result_dir), "w", encoding="utf-8") as out_file:
        for h in hist:
            out_file.write(json.dumps(h, ensure_ascii=False) + "\n")
    return path


def load_history(result_dir: str) -> list:
    """读全部历史建议（按 asof 升序）；文件损坏的行跳过而不是整条炸掉。"""
    path = history_path(result_dir)
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as source_file:
        for line in source_file:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    out.sort(key=lambda h: str(h.get("asof") or ""))
    return out


def scope_codes(pool: Mapping[str, Any], *,
                where: str = "[daily]") -> tuple[str, list[str]]:
    """池**当前段代表日**的成员 → `(day, members)`；为空即 `SystemExit`（绝不回退并集）。

    候选域是**逐日 PIT 集合**（2026-11-13 用户口径）：小市值低流动池的成员随市值/成交额
    逐日进出，所以「今天能买谁」只能看「今天这一段」的成员。`CandidatePool.days()` 给出段代表日
    （A 股 = 逐日重算的最后一天；美股 = 清单快照日，段内成员相同）。

    当日成员为空时**硬失败**——回退到 `pool.codes`（全期并集）会买到当日不合格的票，
    而且没有任何提示；这正是本函数存在的理由。
    """
    days = pool.days()
    if not days:
        raise SignalBlocked(
            f"{where} 候选池没有任何交易日：stock_candidates 的 start/end 与板块池不一致。\n"
            f"  修复：python scripts/fetch.py build --config <predict.yaml>"
            f"（把板块池/行情更新到 end）；再检查 stock_candidates.start/end",
            kind="no_signal")
    day = days[-1]
    members = tuple(pool.members(day))
    if not members:
        raise SignalBlocked(
            f"{where} 候选池 {day} 当日成员为空（全期并集 {len(pool.codes)} 只）："
            f"这一天没有任何票落在候选域内。\n"
            f"  守卫语义：当日成员为空即失败，**不回退**全期并集/全市场。\n"
            f"  排查：① stock_candidates 的 boards/filters/topk 是否把池筛空；"
            f"② 板块池/市值宽表是否更新到 {day}（python scripts/fetch.py build）",
            kind="no_signal")
    return day, members


def prev_picks_before(history: Sequence[Mapping[str, Any]],
                      asof: str) -> list[str]:
    """历史建议里 **asof 之前最近一期** 的 picks 代码（结转豁免的唯一证据）。

    用途：线上建议 `picks` 允许含「上一期已持有、本期继续持有」的票（持有期漂出候选池是
    合法豁免），但豁免必须以**上一期确实买过**为证据；不能无条件放行全部持仓。
    取不到上一期（首期）→ 空列表 = 没有可用的结转豁免。
    """
    day = str(asof or "")
    before = [h for h in (history or []) if str(h.get("asof") or "") < day]
    if not before:
        return []
    rec = max(before, key=lambda h: str(h.get("asof") or ""))
    return [str(pick.get("code")) for pick in (rec.get("picks") or [])
            if str(pick.get("code") or "").strip()]


def require_fresh(trade_days: Sequence[str], *,
                  where: str = "[daily]") -> int:
    """行情新鲜度守卫（纯判定）：返回 `lag`；**明显落后即失败**，不是只打印。

    口径：`stale_trade_days` = 最新交易日与今天的工作日差。美股收盘后运行正常值恒为
    `MAX_CALENDAR_LAG_DAYS`（= 1，最新收盘是前一交易日），所以只有 `> 1` 才判失败。
    """
    if not trade_days:
        raise SystemExit(f"{where} 行情为空：没有任何交易日（检查数据源与 --refresh）")
    lag = dd.stale_trade_days(trade_days[-1])
    if lag > MAX_CALENDAR_LAG_DAYS:
        raise SignalBlocked(
            f"{where} 行情落后 {lag} 个工作日（最新交易日 {trade_days[-1]}）：\n"
            f"  本次不出新信号——美股收盘后运行正常滞后为 {MAX_CALENDAR_LAG_DAYS} 个工作日，"
            f"{lag} 天说明数据没有更新。\n"
            f"  修复：① python scripts/fetch.py build --config <predict.yaml>；"
            f"② 确认 FutuOpenD/数据源可用（--refresh 需要它抓 adj_factor）；③ 重跑 python predict.py",
            kind="no_signal")
    return lag


def require_advice_executed(hmeta: dict, prev: dict, *, where: str = "[daily]") -> None:
    """上期建议的可执行性守卫（纯判定）：`pending`（执行日未到）→ 失败，**不静默返回成功**。

    旧实现 `return 0` 会让统一层把上期 `advice.json` 当成今天的信号再发一封「成功」邮件。
    """
    if not (hmeta or {}).get("pending"):
        return
    asof = str((hmeta or {}).get("asof") or (prev or {}).get("asof") or "—")
    sent_at = str((prev or {}).get("sent_at") or "").strip()
    raise SignalBlocked(
        f"{where} 行情没有推进到上期建议（{asof}）的执行日之后：本期执行日尚未到达，"
        f"本次不出新信号。\n"
        f"  ① 如果只是同一天重复运行：上期建议"
        f"{'已于 ' + sent_at if sent_at else '已经生成'}，**不要重复下单**；\n"
        f"  ② 如果行情没更新：python scripts/fetch.py build --config <predict.yaml> 后重跑 "
        f"python predict.py；\n"
        f"  ③ 上期建议文件保持不动（失败不会覆盖它），下期仍按它推导持仓。",
        kind="no_signal",
        prev_advice={"asof": asof, "sent_at": sent_at})


def derive_holdings(advice: Mapping[str, Any], panels: Mapping[str, Any],
                    trade_days: Sequence[str],
                    raw_panels: Mapping[str, Any] | None = None
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    """把「上一期建议」换算成当前持仓 `(holdings, meta)`（2026-11-06 起唯一持仓来源）。

    口径：上期建议在**其执行日（`trade_days` 中第一个 > `asof` 的交易日）开盘**成交，
    所以 `entry_price` 取该日后复权开盘价（与 `close`/`ma50`/`low` 同口径——
    混用未复权价会让「浮盈 ≥1% 才加仓」判断偏移，复权因子可达百倍量级）。
    `level` 沿用上期建议的档位（加仓不改成本基准，与回测 `build_schedule` 的 `entry_px` 一致）。

    meta: `{asof, exec_day, pending, missing}`；`pending=True` 表示数据还没走到执行日
    （上期建议尚未成交）——此时返回空持仓且**上层不应建仓**，避免重复买。
    """
    meta = {"asof": None, "exec_day": None, "pending": False, "missing": []}
    if not advice:
        return {}, meta

    asof = str(advice.get("asof") or "")
    meta["asof"] = asof or None
    future_index = [i for i, trade_date in enumerate(trade_days) if str(trade_date) > asof]
    if not future_index:
        meta["pending"] = True
        return {}, meta
    ei = future_index[0]
    meta["exec_day"] = str(trade_days[ei])

    open_df = panels["open"]
    out = {}
    for pick in advice.get("picks") or []:
        stock_code = str(pick.get("code") or "")
        if not stock_code or stock_code not in open_df.columns:
            meta["missing"].append(stock_code or "?")
            continue
        price_value = float(open_df.iloc[ei][stock_code])
        if not (np.isfinite(price_value) and price_value > 0):
            meta["missing"].append(stock_code)
            continue
        out[stock_code] = {"entry_price": price_value, "entry_date": meta["exec_day"],
                  "level": int(pick.get("level") or 0),
                  "weight": float(pick.get("weight") or 0.0)}
    return out, meta


def build_compare(prev_picks: Sequence[Mapping[str, Any]],
                  sells: Sequence[Mapping[str, Any]],
                  adds: Sequence[Mapping[str, Any]],
                  holds_out: Sequence[Mapping[str, Any]],
                  buys: Sequence[Mapping[str, Any]],
                  prev_level: Mapping[str, Any] | None = None
                  ) -> list[dict[str, Any]]:
    """「上期 → 本期」对比行：`[{code, prev_weight, now_weight, level, pnl, action}]`。"""
    prev_level = dict(prev_level or {})
    prev_w = {str(pick.get("code")): float(pick.get("weight") or 0.0) for pick in (prev_picks or [])}
    rows = {}

    for sell_item in sells or []:
        stock_code = str(sell_item["code"])
        rows[stock_code] = dict(code=stock_code, prev_weight=prev_w.get(stock_code, 0.0), now_weight=0.0,
                       level=prev_level.get(stock_code, 0), pnl=None,
                       action=f"卖出（{sell_item.get('reason') or '—'}）")
    for a in adds or []:
        stock_code = str(a["code"])
        rows[stock_code] = dict(code=stock_code, prev_weight=prev_w.get(stock_code, 0.0), now_weight=float(a["new_weight"]),
                       level=int(a.get("level") or 0), pnl=None,
                       action=f"加仓 +{a['delta_weight'] * 100:.1f}pp")
    for h in holds_out or []:
        stock_code = str(h["code"])
        rows[stock_code] = dict(code=stock_code, prev_weight=prev_w.get(stock_code, 0.0), now_weight=float(h["weight"]),
                       level=prev_level.get(stock_code, 0), pnl=float(h.get("pnl") or 0.0), action="持有")
    for b in buys or []:
        stock_code = str(b["code"])
        rows[stock_code] = dict(code=stock_code, prev_weight=0.0, now_weight=float(b["weight"]),
                       level=0, pnl=None, action="新建仓")

    order = {"卖出": 0, "加仓": 1, "新建仓": 2, "持有": 3}
    return sorted(rows.values(),
                  key=lambda row: (order.get(str(row["action"])[:2], 9), row["code"]))


def _fmt_w(value: Any) -> str:
    return "—" if not value else f"{float(value) * 100:.1f}%"


def _fmt_pnl(value: Any) -> str:
    return "—" if value is None else f"{float(value) * 100:+.2f}%"


def compare_html(rows: Sequence[Mapping[str, Any]],
                 meta: Mapping[str, Any]) -> str:
    """把 `build_compare` 的结果渲染成邮件里的「上期 vs 本期」表（空则给首期提示）。"""
    if not rows:
        return ""
    head = (f"<p>上期建议 <b>{meta.get('asof') or '（无，首期）'}</b> → "
            f"执行日 <b>{meta.get('exec_day') or '—'}</b>（按开盘价成交）</p>")
    body = "".join(
        f"<tr><td>{row['code']}</td><td>{_fmt_w(row['prev_weight'])}</td>"
        f"<td>{_fmt_w(row['now_weight'])}</td><td>{row['level']}</td>"
        f"<td>{_fmt_pnl(row['pnl'])}</td><td>{row['action']}</td></tr>"
        for row in rows)
    return (head + '<table border="1" cellpadding="6" cellspacing="0" '
            'style="border-collapse:collapse;width:100%;font-size:13px">'
            '<tr style="background:#e6f0ff"><th>代码</th><th>上期权重</th><th>本期权重</th>'
            '<th>档位</th><th>浮盈</th><th>动作</th></tr>' + body + "</table>")


# --------------------------------------------------------------------------- #
# 指标与信号
# --------------------------------------------------------------------------- #
def moving_average(panel_df: pd.DataFrame, window: int, min_periods_ratio: float = 0.8) -> pd.DataFrame:
    return panel_df.rolling(int(window), min_periods=max(2, int(window * min_periods_ratio))).mean()


def timing_position(spec: Mapping[str, Any], panels: Mapping[str, Any],
                    trade_days: Sequence[str]
                    ) -> tuple[float | None, str]:
    """**收盘后的择时仓位** `(pos, describe)`；未启用择时返回 `(None, "")`。

    与回测 `run.py::timing_series` 是**同一口径**（硬要求：线上与回测不能各算一套）：
    择时对象 = 该档 `bench`（空 = 池内等权净值 `equal_weight_bench`；非空 = 官方指数日线，
    美股 `spx`，与对照基准同一实现）→ 复利净值（close-only），
    信号 = `strategy_timings.items` 里启用的那一档（`signal: composite`），
    仓位 = `position_series(ctx)[最后一个交易日]`（内部已 `shift(1)`，即「今天开盘可执行的仓位」）。

    ⚠️ 数据窗口必须够长：`norm_window`（通常 252）+ 因子预热（如 `ma_dev(fast=50, slow=100)` 要 100 日），
    不够时因子返回 NaN → 落 `default_pos`（配置里的显式缺省，不是代码硬编码）。
    """
    active = [timing_item for timing_item in ((spec.get("strategy_timings") or {}).get("items") or [])
              if timing_item.get("enabled")]
    if not active:
        return None, ""
    from timings import TimingContext, build_signal

    timing_item = active[0]
    signal = build_signal(str(timing_item["signal"]), timing_item.get("params") or {})
    close = panels["close"].astype("float64")
    # 择时对象（与回测同一个 `bench` 语义）：空 = 池内等权净值；spx 等 = 该官方指数日线收益
    bench_key = str(timing_item.get("bench") or "")
    if bench_key:
        market = str(spec.get("market") or "us")
        prim_df = None if market == "us" else et_prim.load_primitives(market=market)
        obj_ret, _meta = D.bench_returns_for(bench_key, market=market, trade_days=trade_days,
                                             prim_df=prim_df, close_df=close)
        print(f"[daily] 择时对象 {bench_key}：{_meta['index_basis']}", flush=True)
    else:
        obj_ret = D.equal_weight_bench(close, trade_days)
    rets = np.asarray([float(obj_ret.get(trade_date, 0.0)) for trade_date in trade_days], dtype="float64")
    nav = {trade_date: float(value) for trade_date, value in zip(trade_days, np.cumprod(1.0 + rets))}
    ctx = TimingContext(trade_days, bench_close=nav, nav=nav)
    pos = signal.position_series(ctx).get(str(trade_days[-1]))
    return (None if pos is None else float(pos)), signal.describe()


def compute_indicators(panels: Mapping[str, Any]) -> dict[str, Any]:
    close = panels["close"].astype("float64")
    ma50 = moving_average(close, 50)
    ma20 = moving_average(close, 20)
    slope = ma20 / ma20.shift(10) - 1.0        # MA20 斜率（10 日）
    return close, ma50, slope


def build_advice(spec: Mapping[str, Any], panels: Mapping[str, Any],
                 trade_days: Sequence[str], events: Any,
                 holdings: Mapping[str, Any],
                 raw_panels: Mapping[str, Any] | None = None,
                 pos_scale: float | None = None,
                 scope: Sequence[str] | None = None
                 ) -> tuple[list, list, list, list, dict]:
    """返回 (buys, adds, sells, holds, info) 五类结果。

    `pos_scale`（2026-11-05）：择时仓位（0~1）。`None` = 未启用择时（按满仓执行）；
    `0` = 今天不开新仓；`0.5` = 新开仓只上目标权重的一半（已有持仓不受影响——择时只缩放
    **新开仓规模**，不平仓、不改个股止损；清仓与否由跌破均线/成本止损决定）。

    `scope`（2026-11-13）：**当日候选域**（当日成员代码集合）。给了就**只允许从这里新买入**；
    `panels` 的列集可以比它大——多出来的列是「上期持仓」（持有期漂出池，需要价格来判止损/离场），
    它们只能出现在 sells/adds/holds_out，**不得新买入**。
    """
    close, ma50, slope = compute_indicators(panels)
    low = panels["low"].astype("float64")

    trade_date = trade_days[-1]                          # 最新交易日（收盘后）
    codes = list(close.columns)
    j = {stock_code: k for k, stock_code in enumerate(codes)}

    st = spec["strategy_equity_selection"]
    n = int(st["n_holdings"])
    w0 = 1.0 / n
    pyr = (st.get("para") or {}).get("pyramid") or {}
    max_gross = float(pyr.get("max_gross", 1.5))
    fixed_pct = float((st.get("stop_loss") or {}).get("fixed_pct") or 0.08)
    step_days = int(pyr.get("step_days", 5))
    step_w = pyr.get("step_weight", [])
    step_w = ([float(item) for item in step_w] if isinstance(step_w, list)
              else [float(step_w)] * int(pyr.get("steps", 0) or 0))
    min_profit = float(pyr.get("min_profit", 0.0))
    # 观察窗口真身在选股块（原 `screen.observe_window` 少了 `confirm` 一层 → 一直落到硬编码 20）
    window = int((((spec["strategy_equity_selection"].get("para") or {}).get("confirm") or {})
                  .get("observe_window")) or 20)

    held = set(holdings)

    # 信号用后复权（避免拆股跳空），但「买多少股」必须用真实市价 → 取 raw 收盘
    raw_close = (raw_panels["close"].astype("float64") if raw_panels is not None else None)

    def live_px(stock_code: str) -> float:
        """真实市价（未复权），拿不到时退回复权价并标注。"""
        for price_panel in (raw_close, close):
            if price_panel is None or stock_code not in price_panel.columns:
                continue
            value = price_panel.iloc[-1][stock_code]
            if np.isfinite(value) and value > 0:
                return float(value), (price_panel is raw_close)
        return None, False

    buys, sells, adds, holds_out = [], [], [], []
    missing = []          # 持仓里有、但当前面板找不到的票（退市/停牌/池变动）

    # ---- 1) 已有持仓：止损 / 离场 / 加仓 ----
    for stock_code, h in holdings.items():
        k = j.get(stock_code)
        if k is None:
            missing.append(stock_code)          # 不再静默丢弃：上层会显式告警（2026-11-06）
            continue
        c_last = float(close.iloc[-1, k])
        sl = float(h.get("entry_price") or c_last)
        lo = float(low.iloc[-1, k])
        ma_value = float(ma50.iloc[-1, k])
        slope_value = float(slope.iloc[-1, k])

        # 硬止损：当日最低触及 −fixed_pct
        if np.isfinite(lo) and lo <= sl * (1 - fixed_pct):
            sells.append(dict(code=stock_code,
                              reason=f"硬止损（盘中最低 ${lo:.2f} ≤ 成本 ${sl:.2f}×{1-fixed_pct:.2f}）"))
            continue
        # 趋势破坏：收盘跌破 MA50
        if np.isfinite(ma_value) and np.isfinite(c_last) and c_last <= ma_value:
            sells.append(dict(code=stock_code,
                              reason=f"跌破 MA50（收盘 ${c_last:.2f} ≤ MA50 ${ma_value:.2f}）"))
            continue

        # 加仓判断
        lvl = int(h.get("level", 0))
        entry_date = str(h.get("entry_date") or "")
        try:
            held_days = (pd.to_datetime(trade_date) - pd.to_datetime(entry_date)).days
        except Exception:  # noqa: BLE001
            held_days = 999
        nxt_lvl = lvl + 1
        can_add = (lvl < len(step_w)
                   and held_days >= nxt_lvl * step_days * TRADE_DAYS_PER_CAL_DAY
                   and np.isfinite(slope_value) and slope_value > 0
                   and np.isfinite(ma_value) and c_last > ma_value
                   and (c_last / sl - 1) >= min_profit)
        if can_add:
            cur_w = w0 * (1 + sum(step_w[:lvl]))
            new_w = w0 * (1 + sum(step_w[:nxt_lvl]))
            adds.append(dict(code=stock_code, reason=(f"持有 {held_days} 日、浮盈 {c_last/sl-1:+.1%}、"
                                             f"仍在 MA50 上方 → 升第 {nxt_lvl} 档"),
                             delta_weight=new_w - cur_w,
                             new_weight=new_w, level=nxt_lvl))
        else:
            holds_out.append(dict(code=stock_code, weight=w0 * (1 + sum(step_w[:lvl])),
                                  pnl=c_last / sl - 1, note="持有"))

    # ---- 2) 新买入：财报后 observe_window 日内 + 趋势确认（受择时仓位缩放） ----
    scale = 1.0 if pos_scale is None else max(0.0, min(1.0, float(pos_scale)))
    sell_codes = {sell_item["code"] for sell_item in sells}
    free_slot = max(0, n - len([item for item in holdings if item not in sell_codes]))
    scope_set = None if scope is None else {str(stock_code) for stock_code in scope}
    if free_slot > 0 and scale > 0 and events is not None and len(events):
        ev = events.copy()
        ev["earn_date"] = ev["earn_date"].astype(str).str.replace("-", "").str[:8]
        since = (pd.to_datetime(trade_date) - timedelta(days=window * TRADE_DAYS_PER_CAL_DAY)).strftime("%Y%m%d")
        recent = ev[(ev["earn_date"] <= trade_date) & (ev["earn_date"] >= since)]
        cands = []
        for _, row in recent.iterrows():
            stock_code = str(row["ts_code"])
            k = j.get(stock_code)
            if k is None or stock_code in held:
                continue
            # 候选域（2026-11-13）：新买入只准从**当日成员**里选。面板列可能含上期持仓
            # （漂出池的票要价格来判止损），但它们不得变成新买入。
            if scope_set is not None and stock_code not in scope_set:
                continue
            c_last, ma_value, slope_value = close.iloc[-1, k], ma50.iloc[-1, k], slope.iloc[-1, k]
            if not all(np.isfinite(value) for value in (c_last, ma_value, slope_value)):
                continue
            if slope_value > 0 and c_last > ma_value:
                lp, is_raw = live_px(stock_code)
                if lp is None:
                    continue
                cands.append(dict(code=stock_code, earn_date=row["earn_date"], close=lp,
                                  ma50=float(ma_value), slope=float(slope_value), is_raw=is_raw))
        # 按财报日先后（越近越优先）取空槽
        cands.sort(key=lambda item: item["earn_date"])
        for stock_code in cands[:free_slot]:
            buys.append(dict(code=stock_code["code"], ref_close=stock_code["close"], ma50=stock_code["ma50"],
                             slope_pct=stock_code["slope"] * 100, earn_date=stock_code["earn_date"],
                             weight=w0 * scale, is_raw=stock_code.get("is_raw", False)))

    gross_now = sum(h["weight"] for h in holds_out) + sum(a["new_weight"] for a in adds)
    gross_after = (sum(h["weight"] for h in holds_out)
                   + sum(a["new_weight"] for a in adds)
                   + sum(b["weight"] for b in buys))
    info = dict(
        date=trade_date, n=n, w0=w0, max_gross=max_gross,
        free_slot=free_slot, gross_now=gross_now, gross_after=gross_after,
        headroom_pct=max(0.0, max_gross - gross_after),
        holdings_n=len(holdings), sells_n=len(sells), adds_n=len(adds), buys_n=len(buys),
        timing_pos=(None if pos_scale is None else round(float(pos_scale), 4)),
        missing=missing,
    )
    return buys, adds, sells, holds_out, info


def safe_shares(usd: float, price: float) -> float:
    """按金额算股数。美股支持碎股，保留 2 位小数；高价股必须用碎股。"""
    if not price or price <= 0:
        return 0.0
    q = round(usd / price, 2)
    return q if q < 1 else (int(q) if abs(q - round(q)) < 0.01 else q)


# --------------------------------------------------------------------------- #
# 邮件
# --------------------------------------------------------------------------- #
def render_html(buys: Sequence[Mapping[str, Any]],
                adds: Sequence[Mapping[str, Any]],
                sells: Sequence[Mapping[str, Any]],
                holds_out: Sequence[Mapping[str, Any]],
                info: Mapping[str, Any],
                spec: Mapping[str, Any]) -> str:
    """每日建议的 HTML 邮件正文（**排版在 `rendering.email.us_earnings_daily`**）。

    本函数只做「实验配置 → 纯数据」的拆包（`spec["strategy"]` 原样交给渲染层），
    六节版式、内联样式与文案都不在这里——渲染层是中立层，不认识实验 `spec` 的其它块。
    """
    return render_daily_html(buys, adds, sells, holds_out, info,
                             (spec or {}).get("strategy") or {})


def send_mail(mail: dict, subject: str, html: str) -> bool:
    """发送 HTML 邮件。配置缺失或仍是占位符时只告警不发（避免定时任务每天写异常）。"""
    need = ("smtp_host", "smtp_port", "user", "password", "to")
    missing = [k for k in need if not mail.get(k)]
    if missing:
        print(f"[daily] ⚠️ 邮件配置缺 {missing}（项目根 .env 的 SMTP_HOST/PORT/USER/PASSWORD/MAIL_TO），"
              f"本次只生成 HTML 不发送")
        return False
    if "your_account" in str(mail.get("user", "")) or "your_app_password" in str(mail.get("password", "")):
        print("[daily] ⚠️ 邮件配置仍是占位符，本次只生成 HTML 不发送")
        return False
    msg = MIMEText(html, "html", "utf-8")
    msg["Subject"] = Header(subject, "utf-8")
    msg["From"] = mail["user"]
    msg["To"] = ", ".join(mail["to"])

    cls = smtplib.SMTP_SSL if mail.get("ssl", True) else smtplib.SMTP
    with cls(mail["smtp_host"], int(mail["smtp_port"]), timeout=30) as smtp_session:
        if not mail.get("ssl", True):
            smtp_session.starttls()
        smtp_session.login(mail["user"], mail["password"])
        smtp_session.sendmail(mail["user"], mail["to"], msg.as_string())
    print(f"[daily] 邮件已发送 → {mail['to']}")
    return True


# --------------------------------------------------------------------------- #
# 主流程（由 predict.py → inference → equity_selection/earnings_event/strategy.py 调 `run_daily()`）
# --------------------------------------------------------------------------- #
def run_daily(*, cfg_path: str, result_dir: str, send: bool = False,
         preview: bool = False, refresh: bool = False) -> int:
    """每日信号主流程（**失败必须可见**，2026-11-13 用户口径）。

    - `send=False`（统一入口 `inference_api.prepare`）：失败**原样上抛**，由编排层转 `failed`
      → 统一失败邮件（不在这里重复发，避免一封失败两封邮件）；
    - `send=True`（独立运行）：失败时自己发一封失败邮件（复用
      `rendering.email.signal_daily` 的失败模板），返回 1；不覆盖 `advice.json`。
    """
    try:
        return _run_daily(cfg_path=cfg_path, result_dir=result_dir, send=send,
                          preview=preview, refresh=refresh)
    except (SystemExit, Exception) as e:          # noqa: BLE001  KeyboardInterrupt 不接（人工中断不算故障）
        if not send:
            raise
        _send_failure_mail(cfg_path=cfg_path, result_dir=result_dir, exc=e)
        return 1


def _send_failure_mail(*, cfg_path: str, result_dir: str, exc: BaseException) -> None:
    """独立运行失败 → 一封失败邮件（标题带「（失败）」，正文含错误原文与修复命令）。

    渲染走 `rendering.email.signal_daily::render_text`（**只吃纯数据**，渲染层不认识本模块）；
    本函数只负责把异常摊成 payload、落盘、发信，各步失败都只打印（不能再炸一次）。
    """
    from datetime import datetime as _now_cls

    from rendering.email.signal_daily import render_text

    config_path = os.path.abspath(str(cfg_path or ""))
    name = os.path.basename(os.path.dirname(config_path)) or "美股_财报后趋势确认_赢家加仓"
    run_date = _now_cls.now().strftime("%Y%m%d")
    payload = {
        "run_date": run_date,
        "params_source": (os.path.relpath(config_path, _WS) if config_path else ""),
        "signal": {
            "strategy": name, "market": "us", "status": "failed",
            "asof": "", "latest_trade_day": "",
            "error": str(exc).strip() or f"{type(exc).__name__}（无错误文本）",
        },
        "notes": ["本封由财报线独立运行（send=True）的失败兜底发出；统一入口会自动发同样的一封。"],
    }
    subject, body = render_text(payload)

    try:
        os.makedirs(result_dir, exist_ok=True)
        mail_path = os.path.join(result_dir, f"mail_{run_date}.txt")
        with open(path, "w", encoding="utf-8") as out_file:
            out_file.write(f"主题：{subject}\n\n{body.rstrip()}\n")
        print(f"[daily] 失败邮件正文已存 {path}", flush=True)
    except OSError as e:
        print(f"[daily] ⚠️ 失败邮件正文落盘失败：{e}", flush=True)

    import html as _html

    try:
        ok = send_mail(load_mail_cfg(), subject,
                       '<pre style="font-family:ui-monospace,Menlo,monospace;white-space:pre-wrap">'
                       f"{_html.escape(body)}</pre>")
    except Exception as e:                         # noqa: BLE001  发信失败只打印（退出码已非零）
        print(f"[daily] ⚠️ 失败邮件发送异常：{type(e).__name__}: {e}", flush=True)
    else:
        if ok:
            print(f"[daily] 已发送失败邮件：{subject}", flush=True)


def _run_daily(*, cfg_path: str, result_dir: str, send: bool = False,
               preview: bool = False, refresh: bool = False) -> int:
    """每日信号主流程。参数全部由 run.py 注入（本模块不做 CLI）。"""
    if not cfg_path or not result_dir:
        raise SystemExit("[daily] 需要 --config 与 --result-dir（本模块不硬编码任何实验路径）")

    # 交付物契约（2026-11-13）：先校验原始 YAML（缺/空 `stock_candidates` 直接失败），
    # 再 `load_spec`——后者会用 DEFAULTS 补默认池，不能靠它兜底。
    from common.util import predict_file as pf
    pf.load_predict(str(cfg_path), deep=True)

    spec = et_spec.load_spec(os.path.abspath(cfg_path))
    market = spec.get("market")
    if market != "us":
        raise SystemExit(f"[daily] 每日信号当前只实现 market=us，收到 {market!r}")

    prev = load_advice(result_dir)

    st = spec["strategy_equity_selection"]
    print(f"[daily] 上期建议 {prev.get('asof') or '（无，首期）'} | 上限 "
          f"{float((st.get('pyramid') or {}).get('max_gross', 1.5)):.2f}x"
          f" | 单只基准 {100.0/int(st['n_holdings']):.1f}%（占总投资额，不显示金额）")
    print(f"[daily] 参数真身 {os.path.relpath(os.path.abspath(cfg_path), _WS)}"
          f" | 建议文件 {os.path.relpath(advice_path(result_dir), _WS)}")

    if refresh:
        opend = dd.ensure_futuopend()
        print(f"[daily-data] FutuOpenD：{opend['detail']}", flush=True)
        got = dd.refresh_kline()
        print(f"[daily-data] 增量抓取：{got['detail']}（第 {got['attempts']} 次）", flush=True)
        if not got["ok"]:
            print("[daily-data] ⚠️ 抓取未成功，将用本地最新数据（下一条会核对是否落后）", flush=True)

    # 池与回测同一份声明（spec.stock_candidates）：统一走 `equity_candidates.build_pool`。
    # 每日信号只关心「最近一天能买谁」→ 取池**当前段的代表日**成员（美股清单快照段内成员相同，
    # A 股是逐日重算的最后一天）。
    # ⚠️ 2026-11-13 用户口径：候选域是**逐日 PIT 集合**，当日成员为空时**硬失败**，
    #    绝不回退到全期并集（那样会买到当日不合格的票，且没有任何提示）。
    from equity_candidates import EquityCandidates
    from equity_selection.guard import require_within_scope
    _pool = EquityCandidates().members(et_spec.candidates_spec(spec), verbose=False)
    _day, _today = scope_codes(_pool, where=f"[daily] {os.path.basename(str(cfg_path))}")
    # 预加载名单 = 当日成员 ∪ 上期持仓（2026-11-13）：上期持仓可能已漂出候选池，
    # 但必须拿到它的价格才能判止损/离场（否则会被当成「无行情」静默清仓）。
    # ⚠️ 预加载名单 ≠ 选股域：新买入只准从 `_today` 里选（`build_advice(scope=...)`）。
    _prev_codes = [str(pick.get("code")) for pick in (prev.get("picks") or [])
                   if str(pick.get("code") or "").strip()]
    codes = sorted(set(_today) | set(_prev_codes))
    print(f"[daily] 候选池 {_day}：选股域 {len(_today)} 只（当日成员，唯一选股域）；"
          f"预加载 {len(codes)} 只 = 选股域 ∪ 上期持仓 {len(set(_prev_codes) - set(_today))} 只"
          f"（全期并集 {len(_pool.codes)} 只只作参考、不参与选股）", flush=True)
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=LOOKBACK_DAYS)).strftime("%Y%m%d")
    try:
        md = dd.load_market_with_fallback(codes, start, end)
    except PoolEmptyNoQuotes as e:
        print(f"[daily] ✗ {e} → 本次跳过（不发出基于旧数据的建议）", flush=True)
        return 2
    panels, raw_panels = md["panels"], md["raw_panels"]
    trade_days, events = md["trade_days"], md["events"]
    for w in md["warnings"]:
        print(f"[daily-data] ⚠️ {w}", flush=True)
    print(f"[daily] 数据 {trade_days[0]} ~ {trade_days[-1]}（{len(trade_days)} 个交易日）")

    # 候选域日期轴与行情不同步（2026-11-13 观测）：池由 `us_mv_panel`（SEC 股本 × 收盘）驱动，
    # 可能落后行情 1~3 个交易日。此时选股域仍是**池代表日**成员（PIT 守卫不允许用更晚日期），
    # 必须让人看见，否则「今天为什么没选出某只票」会被误读成因子问题。
    if _day and str(trade_days[-1]) > str(_day):
        print(f"[daily] ⚠️ 候选池只到 {_day}，行情已到 {trade_days[-1]}："
              f"本次选股域按池代表日 {_day} 的成员（不用更晚日期）；"
              f"要跟上行情先跑 python scripts/fetch.py build --config <predict.yaml>", flush=True)

    # 数据陈旧（2026-11-13 用户口径）：**明显落后即失败**（不是只打印），由失败邮件说明原因。
    # 正常滞后（美股收盘后跑 = 1 个工作日）放行，只提示一句。
    lag = require_fresh(trade_days, where=f"[daily] {os.path.basename(str(cfg_path))}")
    if lag >= 1:
        print(f"[daily] 行情滞后 {lag} 个工作日（最新 {trade_days[-1]}；"
              f"美股收盘后运行属于常态）", flush=True)

    # 持仓 = 上一期建议 × 执行日开盘价（2026-11-06 起，不再人工回填）
    holdings, hmeta = derive_holdings(prev, panels, trade_days, raw_panels)
    if hmeta["asof"]:
        print(f"[daily] 上期建议 {hmeta['asof']} → 执行日 {hmeta['exec_day'] or '（尚未到达）'}"
              f" | 推导持仓 {len(holdings)} 只")
    # 2026-11-13 用户口径：**不许静默**。旧实现 `return 0` 会让统一层把上期 `advice.json`
    # 当成今天的信号再发一封「成功」邮件；现在改为失败（纯判定在 `require_advice_executed`）。
    require_advice_executed(hmeta, prev, where=f"[daily] {os.path.basename(str(cfg_path))}")
    if hmeta["missing"]:
        print(f"[daily] ⚠️ 上期建议里这些票当前无行情，已从持仓排除：{', '.join(hmeta['missing'])}",
              flush=True)

    # 择时仓位（与回测同一口径；未启用时返回 None = 满仓执行）
    pos_scale, timing_desc = timing_position(spec, panels, trade_days)
    if timing_desc:
        print(f"[daily] 择时 {timing_desc}")
        print(f"[daily] 择时仓位：{pos_scale:.0%}"
              f"（0% = 今日不开新仓；已有持仓不受影响）")

    buys, adds, sells, holds_out, info = build_advice(
        spec, panels, trade_days, events, holdings, raw_panels=raw_panels, pos_scale=pos_scale,
        scope=_today)

    # 候选域守卫（2026-11-13）：**新买入必须 ⊆ 当日候选成员**。
    # 已有持仓（holds_out/adds）不参与校验——持有期漂出池（小市值涨破门槛）是合法豁免，
    # 离场只由止损/均线决定；但新买入借这个口子扩范围是不允许的。
    if buys:
        require_within_scope([b["code"] for b in buys], _today, asof=_day,
                             where=f"[daily] {os.path.basename(str(cfg_path))} 新买入")
    if info.get("missing"):
        print(f"[daily] ⚠️ 以下持仓在面板中找不到（退市/停牌/池变动），已排除："
              f"{', '.join(info['missing'])}", flush=True)

    print()
    print(f"=========== {info['date']} 收盘信号 ===========")
    print(f"持仓 {info['holdings_n']}/{info['n']} | 当前总仓位 {info['gross_now']*100:.0f}% "
          f"→ 执行后 {info['gross_after']*100:.0f}% "
          f"（杠杆 {max(0.0, info['gross_after']-1.0):.2f}x，上限 {info['max_gross']*100:.0f}%）"
          f" | 剩余额度 {info['headroom_pct']*100:.0f}%")
    if sells:
        print("\n【卖出】T+1 开盘")
        for sell_item in sells:
            print(f"  {sell_item['code']:<6} {sell_item['reason']}")
    if buys:
        print("\n【买入】T+1 开盘")
        for b in buys:
            print(f"  {b['code']:<6} 权重 {b['weight']*100:5.1f}%  参考价 ${b['ref_close']:.2f}  "
                  f"（财报 {b['earn_date']}，斜率 {b['slope_pct']:+.2f}%）")
    if adds:
        print("\n【加仓】T+1 开盘")
        for a in adds:
            print(f"  {a['code']:<6} +{a['delta_weight']*100:.1f}% → {a['new_weight']*100:.1f}% "
                  f"（第 {a['level']} 档）  {a['reason']}")
    if holds_out:
        print("\n【持有】")
        for h in holds_out:
            print(f"  {h['code']:<6} {h['weight']*100:5.1f}%  浮盈 {h['pnl']:+.2%}")

    # ---- 上期 vs 本期（2026-11-06：持仓由上期建议推导，这里给出「据此该怎么动」）----
    prev_level = {str(pick.get("code")): int(pick.get("level") or 0) for pick in (prev.get("picks") or [])}
    compare = build_compare(prev.get("picks"), sells, adds, holds_out, buys, prev_level=prev_level)
    if compare:
        tail = f"，执行日 {hmeta['exec_day']}" if hmeta["exec_day"] else ""
        print(f"\n【上期 → 本期】上期建议 {hmeta['asof'] or '（首期）'}{tail}")
        for row in compare:
            pnl = f"  浮盈 {row['pnl'] * 100:+.2f}%" if row["pnl"] is not None else ""
            print(f"  {row['code']:<6} {_fmt_w(row['prev_weight']):>6} → {_fmt_w(row['now_weight']):>6}"
                  f"  {row['action']}{pnl}")

    if not (sells or buys or adds):
        print("\n今日无操作，继续保持。")
    print()

    # ---- 本期建议落盘：下一期据此推导持仓（picks 只记目标权重与档位，成交价下期按开盘价回填）----
    picks = ([dict(code=h["code"], weight=float(h["weight"]), level=prev_level.get(str(h["code"]), 0))
              for h in holds_out]
             + [dict(code=a["code"], weight=float(a["new_weight"]), level=int(a["level"])) for a in adds]
             + [dict(code=b["code"], weight=float(b["weight"]), level=0) for b in buys])
    src_stat = {}
    for value in md["sources"].values():
        src_stat[value] = src_stat.get(value, 0) + 1
    # `pool_day`（2026-11-13）：本次选股域所用的**池代表日**。`asof` 是行情信号日，
    # 两者可能不同（美股池由市值面板驱动、可能滞后）；线上推理按 `pool_day` 复算成员做越界校验，
    # 不能用行情日——那样会在池未更新到该日时误判「全部越界」。
    rec = dict(asof=info["date"], pool_day=_day, picks=picks, timing_pos=info["timing_pos"],
               sent=False, sent_at=None, data_sources=src_stat, warnings=list(md["warnings"]))

    info["prev_html"] = compare_html(compare, hmeta)
    info["prev_asof"] = hmeta["asof"]
    info["exec_day"] = hmeta["exec_day"]

    if send or preview:
        html = render_html(buys, adds, sells, holds_out, info, spec)
        out = os.path.join(data_config.LOG, "earnings_daily", f"daily_{info['date']}.html")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as out_file:
            out_file.write(html)
        print(f"[daily] 邮件正文已存 {out}")
        if send:
            # `lag > MAX_CALENDAR_LAG_DAYS` 已在前面抛错（失败邮件说明原因），这里只处理正常发送
            # 与「同一天重复运行」的幂等。
            if prev.get("asof") == info["date"] and prev.get("sent"):
                print(f"[daily] {info['date']} 已发送过 → 跳过（一天只发一封）", flush=True)
            elif send_mail(load_mail_cfg(), f"[美股策略] {info['date']} 收盘信号", html):
                rec["sent"] = True
                rec["sent_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    save_advice(result_dir, rec)
    return 0
