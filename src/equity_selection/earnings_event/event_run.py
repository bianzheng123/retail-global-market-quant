# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.event_run：财报事件时机策略的回测 / 每日信号入口（库）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:equity_selection/earnings_event/event_run.py

流程：配置（五块 + market；选股逻辑在 `strategy_equity_selection.para`）→ 候选池（板块 + topk）
      → 市场装配 → 信号 → 目标权重
      → `validation.backtest.Portfolio(mode="event")` → `validation.backtest.Backtest`（`unit="event"`，内核仍是
        `BacktestEngine`）执行记账 → `validation.metrics` 出指标 → 落盘报告。

**本模块无命令行入口**（2026-11-02 去 CLI）：命令行壳是根 `train.py`（回测）
与 `predict.py`（每日信号，经 `equity_selection/earnings_event/strategy.py`）。
本模块暴露 `run_strategy_config(...)`（统一回测入口：按 `strategy_timings.items` 档数自动分派单跑 / WFO）、
`run_earnings_backtest(spec, cfg_path)`（回测核心）、`backtest(...)`（单跑）。
每日信号走 `equity_selection.earnings_event.daily::run_daily()`。

用法（统一入口，`strategy_timings.items` 写一档 = 单跑、多档 = 滚动 WFO 选参）：
  # ① 回测（默认本支线唯一的留存实验见 DEFAULT_CFG）
  python train.py --config experiment/keep/选股-美股-财报策略/美股_财报后趋势确认_赢家加仓/train.yaml

  # ② 每日持仓信号（收盘后；参数真身=同一个实验 train.yaml，持仓状态由上期
  #    result_dir/advice.json 推导，`holdings.json` 已于 2026-11-13 删除）
  python predict.py --strategy 美股_财报后趋势确认_赢家加仓

输出（回测：默认落 `<配置目录>/result` 与 `<配置目录>/doc`；daily：落 `--result-dir` 与 `log/earnings_daily/`）：
  result/metrics.json         组合级 + 交易级指标（胜率/赔率）+ 市场/池/机制摘要（自解释）
  result/equity_curve.csv     `trade_date,nav,drawdown,bench_nav`
  result/trade_log.csv        逐笔交易（含未平仓，`exit_reason=open_position`）
  result/events_funnel.csv    每个财报事件的漏斗（突破 / 无槽位 / 已持有 …）
  result/stats_by_pub_type.csv / stats_by_exit.csv   分组交易统计
  result/yearly_returns.csv   分年度收益（策略 vs 池内等权）
  doc/报告_<spec.name>.html / .md

## 配置快照（2026-11-05）

`backtest()` 开跑第一步把**整棵根 `config/` 树**快照进实验目录 `config_snapshot/config/` +
写 `manifest.json`（财报阈值真身 `config/equity_selection/earnings_event/params.yaml` 由此留痕），收尾补写
`used_files`。与选股 / 择时 / 合体共用 `util/config_snapshot.py`，口径见
`docs/02_开发infra/模块_执行总览与选股链路.md`「开跑前的训练参数快照」章。
**每日模式（`daily.py`）不写快照**：线上每日信号落 `predict/*/result`，不产生实验目录，
也不做「这次用了哪套门槛」的复现追溯（理由见该模块 docstring）。
"""
import os
import sys
from typing import Any, Mapping, Sequence

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src
_WS = os.path.dirname(_SRC)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from validation import metrics  # noqa: E402
from validation.backtest import cost as bt_cost  # noqa: E402
from validation.backtest import backtest_spec as bt_spec  # noqa: E402
from validation.backtest.params import margin_rate_for  # noqa: E402
from validation.backtest import Backtest, Portfolio  # noqa: E402
from validation.backtest.engine import BacktestInput  # noqa: E402
from validation.backtest.panel import MarketPanel  # noqa: E402
from data.store import market_feed as et_data
from equity_selection.earnings_event import primitives as et_prim  # noqa: E402
from equity_selection.earnings_event import report as et_report  # noqa: E402
from equity_selection.earnings_event import signals as et_signals  # noqa: E402
from equity_selection.earnings_event import config_view as et_spec  # noqa: E402
from equity_selection.earnings_event import trend as et_trend  # noqa: E402
from common.util import config_snapshot as _snapshot  # noqa: E402
from common.util.io import ensure_dir  # noqa: E402

DEFAULT_CFG = os.path.join(_WS, "experiment", "keep", "美股_财报后趋势确认_赢家加仓", "data_ready.yaml")


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _date_arg(value: Any, default: Any = None) -> str | None:
    """`YYYY-MM-DD` / `YYYYMMDD` / `now` / null → `YYYYMMDD` 字符串。"""
    if value in (None, "", "null"):
        return default
    text = str(value).strip().lower()
    if text in ("now", "today"):
        return default
    return text.replace("-", "")[:8]


def build_returns(open_df: pd.DataFrame,
                  close_df: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 `(gap, intra, ret)`：隔夜段 / 日内段 / 收盘到收盘，均为 float64 宽表。"""
    prev_close = close_df.ffill().shift(1)
    gap = open_df / prev_close - 1.0
    intra = close_df / open_df - 1.0
    returns = close_df / close_df.shift(1) - 1.0
    return gap, intra, returns


def yearly_table(port_ret: Mapping[str, float],
                 bench_ret: Mapping[str, float]
                 ) -> list[dict[str, Any]]:
    """分年度收益（逐年复合）+ 相对池内等权的信息比率 `ir`。

    `ir`（2026-11-07）取该年日收益子集，按 `validation.metrics` 的同一实现算
    「日超额均值 ÷ 标准差(ddof=1) × √252」；不足 2 天返回 None（报告显示「—」）。
    `excess`（年化相减）保留不动。
    """
    rows = {}
    for trade_date, daily_return in port_ret.items():
        rows.setdefault(trade_date[:4], []).append((trade_date, daily_return, bench_ret.get(trade_date, 0.0)))
    out = []
    for year in sorted(rows):
        items = rows[year]
        pr = float(np.prod([1 + a for _, a, _ in items]) - 1)
        br = float(np.prod([1 + b for _, _, b in items]) - 1)
        ir = None
        if len(items) >= 2:
            port = {trade_date: float(a) for trade_date, a, _ in items}
            bench = {trade_date: float(b) for trade_date, _, b in items}
            ir = (metrics.PerformanceMetrics(port).full(bench_ret=bench)
                  .get("excess") or {}).get("information_ratio")
        out.append({"year": year, "n_days": len(items), "annual_return": round(pr, 4),
                    "bench_return": round(br, 4), "excess": round(pr - br, 4),
                    "ir": (None if ir is None else round(float(ir), 4))})
    return pd.DataFrame(out)


def _group_stats(trade_df: pd.DataFrame, key: str) -> list[dict[str, Any]]:
    """按某列分组算胜率/赔率（只统计已平仓交易）。"""
    rows = []
    for k, g in trade_df.groupby(key, dropna=False):
        trade_stats = metrics.trade_stats(g.to_dict("records"))
        rows.append({key: k, **trade_stats})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 复用既有能力：择时（中立层 src/timings）与持仓权重（validation.backtest.weighting）
# --------------------------------------------------------------------------- #
def timing_object_returns(bench_key: str | None, *, market: str,
                          pool_ret: Mapping[str, float],
                          prim_df: pd.DataFrame | None = None,
                          close_df: pd.DataFrame | None = None,
                          trade_days: Sequence[str] | None = None
                          ) -> Mapping[str, float]:
    """**择时对象的日收益**（唯一口径，2026-11-11）：空 key = 池内等权净值；非空 = 原语等权代理。

    返回 `(rets, meta)`：`rets` 是 `{date: ret}`；`meta` 记口径说明（`index_basis` / `n_members` /
    `coverage`），最终由 `timing_series` 并进 `metrics.json` 的 `timings` 块。

    · 空 = **策略自己的池内等权净值**（`equal_weight_bench`，用户口径：被择时的是这套成分股本身）；
    · 非空 = 该市场的「第二类 key」：美股 = 官方指数 `spx`（收盘到收盘日线）；
      A 股 = 官方指数（hs300 等）或板块原语（`cn_main`/`cn_gem` 等权）。
    · 成员数为 0 时快速失败（不静默退化成全 0 收益，那会让择时变成「恒满仓」）。
    """
    b = str(bench_key or "")
    if not b:
        return pool_ret, {"index_basis": "池内等权净值（close-only，等权每日再平衡）",
                          "n_members": None, "coverage": None}
    return et_data.bench_returns_for(b, market=market, trade_days=trade_days,
                                     prim_df=prim_df, close_df=close_df)


def timing_series(spec: Mapping[str, Any], trade_days: Sequence[str],
                  bench_ret: Mapping[str, float] | None,
                  timing_cfg: Mapping[str, Any] | None = None,
                  bench_rets: Mapping[str, Any] | None = None,
                  bench_meta: Mapping[str, Any] | None = None
                  ) -> tuple[Mapping[str, float] | None, Mapping[str, Any] | None]:
    """`strategy_timings.items` 启用的那一档 → `({date: position}, meta)`；未启用 → `(None, None)`。

    **择时对象由该档 `bench` 决定**（2026-11-11 起真正生效，只有 close 序列）：
    - `bench` 空 / null → **策略自己的池内等权净值**（`bench_ret` 逐日复利成 nav）：
      用户口径是「用财报的股票做择时」——被择时的是这个组合本身；
    - `bench` = 官方指数 key（美股 `spx`）→ 该指数日线收益（`bench_rets[key]`，收盘到收盘）；
      A 股另有板块原语等权（`cn_main`/`cn_gem`）。
    - 两种情况都只有 `needs ⊆ {close, nav}` 的因子可用（`spec.validate` 已拦下依赖 high/low/vol 的因子）。

    `timing_cfg`（2026-11-05）：**显式指定一档**（WFO 逐档评估用，形如
    `{"enabled": True, "signal": "composite", "params": {...}, "bench": None}`）；
    `None` = 取配置里启用的那一档。传 `{"enabled": False}` 等价于「不择时」→ `(None, None)`。

    `bench_rets` / `bench_meta`（2026-11-11）：`{基准 key: {date: ret}}` 与
    `{基准 key: {index_basis, n_members, coverage}}`，由 `prepare_run` 按配置里声明过的
    bench key **一次性预计算**后下传（WFO 逐折逐档复用，不进循环）。缺省 None = 只有池内等权净值。
    `bench_meta` 会并进 `meta["object_meta"]`（报告要交代「这条择时代理有多全」，如 NASDAQ 只覆盖 162 只）。

    仓位语义：`build_signal(...).position_series(ctx)` 内部已做唯一一次 `shift(1)`
    （t 日开盘可执行的仓位），这里原样交给回测的 `position_series`，**不再二次位移**。
    """
    if timing_cfg is not None:
        active = [timing_cfg] if timing_cfg.get("enabled") else []
    else:
        active = [timing_item for timing_item in ((spec.get("strategy_timings") or {}).get("items") or [])
              if timing_item.get("enabled")]
    if not active:
        return None, None
    if len(active) > 1:
        raise SystemExit(
            "[et-run] strategy_timings.items 一次只支持一档启用（多档 = 网格，请走 "
            "`python train.py --config <配置>` 做滚动 WFO 选参）")
    timing_item = active[0]
    from timings import TimingContext
    from timings import build_signal

    bench_key = str(timing_item.get("bench") or "")
    obj_txt = et_spec.timing_object_text(bench_key)
    obj_ret = bench_ret
    if bench_key:
        obj_ret = (bench_rets or {}).get(bench_key)
        if obj_ret is None:
            raise SystemExit(
                f"[et-run] strategy_timings.items 档位的 bench={bench_key!r} 没有装配日收益："
                f"`prepare_run` 只预计算配置里声明过的 bench（当前 {sorted(bench_rets or {})}）")
    signal = build_signal(str(timing_item["signal"]), timing_item.get("params") or {})
    # 择时对象净值：逐日复利（float32/64 一致，向量化避免 4000+ 次 Python 循环）
    rets = np.asarray([float(obj_ret.get(trade_date, 0.0)) for trade_date in trade_days], dtype="float64")
    nav = {trade_date: float(value) for trade_date, value in zip(trade_days, np.cumprod(1.0 + rets))}
    ctx = TimingContext(trade_days, bench_close=nav, nav=nav)
    series = signal.position_series(ctx)
    out = {k: float(value) for k, value in series.items() if value is not None}
    vals = np.asarray(list(out.values()), dtype="float64")
    empty_days = int((vals <= 1e-9).sum()) if len(vals) else 0
    params = dict(timing_item.get("params") or {})
    _obj_info = dict((bench_meta or {}).get(bench_key) or {}) if bench_key else {}
    meta = {
        "signal": str(timing_item["signal"]),
        "describe": signal.describe(),
        "object": f"{obj_txt}（close-only）",
        "bench": bench_key or None,
        # 择时对象的覆盖度（原语等权代理时才有 n_members/coverage）：报告据此交代代理偏差
        "object_meta": _obj_info,
        "factors": [{"factor": str((i or {}).get("factor")),
                     "factor_params": dict((i or {}).get("factor_params") or {}),
                     "weight": float((i or {}).get("weight", 1.0))}
                    for i in (params.get("factors") or [])],
        "norm_window": params.get("norm_window"),
        "weight_scheme": str(params.get("weight_scheme") or "equal"),
        "sigmoid": params.get("sigmoid"),
        "buckets": params.get("buckets"),
        "default_pos": params.get("default_pos"),
        "avg_pos": round(float(vals.mean()), 4) if len(vals) else None,
        "empty_days": empty_days,
        "empty_ratio": round(empty_days / len(vals), 4) if len(vals) else None,
        "n_days": int(len(vals)),
    }
    print(f"[et-run] 择时 {signal.describe()}", flush=True)
    print(f"[et-run] 择时仓位（对象={obj_txt}）：平均 {vals.mean():.2%}，"
          f"空仓 {empty_days} 日（{empty_days / max(len(vals), 1):.1%}），共 {len(vals)} 日",
          flush=True)
    return out, meta


def build_input(targets: Mapping[str, Mapping[str, float]],
                codes: Sequence[str],
                trade_days: Sequence[str]) -> BacktestInput:
    """把事件调度产物包成**逐日信号**（2026-11-07 起由 `Portfolio(mode="event")` 承载）。

    保留本函数只为单测与旧脚本可直接取到 `BacktestInput`；主流程已改走
    `Portfolio`，语义与这里一致：
      · 覆盖 **全部** 交易日（不是只有事件日）——框架需要每天知道「今天可持有谁」；
      · `codes` = 候选池的全期并集（`EquityCandidates().members().codes`）；
      · `weights` 的键 = 执行日（事件日），其余日无持仓意图。
    """
    members = set(map(str, codes))
    return BacktestInput(universe={str(trade_date): members for trade_date in trade_days},
                         weights={str(k): value for k, value in (targets or {}).items()})


def apply_holding_weight(targets: Mapping[str, Mapping[str, float]],
                         holding_weight: str, returns: Mapping[str, float],
                         trade_days: Sequence[str], n_slots: int,
                         hw_params: Mapping[str, Any] | None = None
                         ) -> dict[str, dict[str, float]]:
    """把等权 targets 换成 `strategy.holding_weight` 指定的权重（复用 `engine.holdings_weights`）。

    `holdings_weights` 返回的是 **Σ=1** 的相对权重，这里再乘 `已持仓只数 / n_holdings`：
    保证「空槽 = 现金」的语义不变（不会因为只有 3 只就变成满仓）。
    """
    if holding_weight == "equal" or not targets:
        return targets
    from validation.backtest.weighting import holdings_weights, trailing_vol

    pos = {trade_date: i for i, trade_date in enumerate(trade_days)}
    out = {}
    for trade_date, tw in targets.items():
        codes = list(tw)
        i = pos.get(trade_date)
        vol = trailing_vol(returns, trade_days, i, codes, hw_params) if i is not None else {}
        w = holdings_weights(codes, holding_weight, None, vol_of_day=vol, params=hw_params)
        scale = len(codes) / max(int(n_slots), 1)
        out[trade_date] = {stock_code: value * scale for stock_code, value in w.items()}
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def prepare_run(spec: Mapping[str, Any], cfg_path: str) -> dict[str, Any]:
    """**装配阶段**（与择时无关，WFO 逐折复用）：池 → 行情/事件 → 信号宽表 → 突破扫描 → 基准/成本。

    为什么拆开（2026-11-05）：滚动 WFO 要在一个折内评估 ≤60 个择时档，每档只差一条
    `position_series`。若每档都重跑本函数，就白读 508 只 parquet × 900 次（约 10 小时）。
    折内可变的部分（调度 `build_schedule` 的起点、择时仓位、引擎执行）都在
    `run_variant` 里，本函数只做**跨折不变**的那一层。

    返回 dict（键见函数末尾）；`start` / `end` 是配置声明的全轴区间。
    """
    market = spec["market"]
    cand = et_spec.candidates_spec(spec)                   # CandidatesSpec（统一字段解析）
    start = _date_arg(cand.start, "20100101")
    end = _date_arg(cand.end, "20991231")

    # 候选池（唯一入口）：`EquityCandidates().members()`，与多因子共用；
    # 策略侧只拿「全期并集」预加载行情/事件 + 「某日成员」约束入场。
    from equity_candidates import EquityCandidates
    from equity_candidates.build import snapshot_mv
    from equity_candidates.parse.candidate_fields import describe as describe_pool
    pool = EquityCandidates().members(cand)
    codes = list(pool.codes)
    label = cand.label or describe_pool(cand)
    _mv = pool.meta
    print(f"[et-run] market={market} 池 {label}：并集 {len(codes)} 只（{_mv['n_days']} 个交易日）；"
          f"市值口径=总市值，取值日 {_mv['mv_date']}"
          + ("，**含市值前视**（快照日晚于回测起点）" if _mv["mv_lookahead"] else ""), flush=True)
    print(f"[et-run] 机制 {et_spec.mechanism_text(spec)}", flush=True)

    # 基准 / 停泊资产：美股走**官方指数 spx**（收盘到收盘）；A 股走板块原语等权
    # （美股「指数原语成员表」已于 2026-11-12 下线）
    prim_df = None if market == "us" else et_prim.load_primitives(market=market)
    bench_coverage = et_data.bench_note(market, prim_df)

    # 显式传 fields：load_market 的默认参数 fields=PRICE_FIELDS 在**定义时**就绑定了旧元组，
    # 后续给 PRICE_FIELDS 重新赋值不会影响默认值（元组不可变），会静默漏掉 vol
    md = et_data.load_market(market, codes, start, end, fields=et_data.PRICE_FIELDS)
    panels, trade_days, events = md["panels"], md["trade_days"], md["events"]
    # 选股块（strategy_equity_selection.para）：事件 / 排序 / 价格确认 / 空闲资金都在这里
    ssel = et_spec.selection_spec(spec)
    # 财报时段筛选（pub_g）：after = 只做盘后财报
    _pg = str((ssel.get("events") or {}).get("pub_g_filter") or "all")
    if _pg != "all":
        _n0 = len(events)
        if _pg == "after_unknown":
            events = events[events["pub_g"].isin(["after", "unknown"])].copy()
        else:
            events = events[events["pub_g"] == _pg].copy()
        print(f"[et-run] 财报时段筛选 pub_g={_pg}：事件 {_n0} → {len(events)}"
              f"（{events['pub_g'].value_counts().to_dict()}）", flush=True)

    open_df, close_df = panels["open"], panels["close"]
    high_df, low_df = panels["high"], panels["low"]

    sig = et_signals.from_spec(spec)
    ma = et_signals.moving_average(close_df, sig["ma_window"])
    bt_cfg = spec["backtest"]
    fill_at = str(bt_cfg.get("fill_at") or "next_open")
    stop_fill = str(bt_cfg.get("stop_fill") or "next_open")

    # ---- 买卖判定依据：均线穿透（默认）或 趋势确认 ----
    cf = ssel.get("confirm") or {}
    signal_mode = str(cf.get("signal_mode") or "ma_break")
    above_df = weak_df = None
    trend_meta = None
    if signal_mode == "trend":
        tr = cf.get("trend") or {}
        _am = float(tr.get("adx_min", 25.0))
        _sm = int(tr.get("slope_ma", 20))
        _slb = int(tr.get("slope_lookback", 10))
        _req = bool(tr.get("require_close_above_ma", False))
        _momd = int(tr.get("momentum_days", 0) or 0)
        _nhd = int(tr.get("near_high_days", 0) or 0)
        _nhm = float(tr.get("near_high_max", 0.10) or 0.10)
        _lma = int(tr.get("long_ma", 0) or 0)
        _smas_r = tr.get("slope_mas") or None
        tctx = et_trend.trend_panels(close_df, high_df, low_df, slope_ma=_sm,
                                     slope_lookback=_slb, momentum_days=_momd,
                                     near_high_days=_nhd, slope_mas=_smas_r)
        _long_ma_df = et_signals.moving_average(close_df, _lma) if _lma >= 2 else None
        _votes_r = et_trend.slope_votes(tctx["slopes"]) if _smas_r else None
        above_df = et_trend.trend_above(tctx["adx"], tctx["slope"], _am,
                                        votes=_votes_r,
                                        votes_min=((int(tr.get("slope_votes") or len(_smas_r)))
                                                   if _smas_r else None),
                                        close_df=close_df, ma_df=ma, require_ma=_req,
                                        mom=tctx.get("mom"), near_high=tctx.get("near_high"),
                                        near_high_max=_nhm, long_ma_df=_long_ma_df,
                                        touch_ma=bool(tr.get("touch_intraday", False)),
                                        high_df=(panels["high"].astype("float64")
                                                 if tr.get("touch_intraday") else None))
        weak_df = et_trend.trend_weak(
            tctx["adx"], tctx["slope"], _am, votes=_votes_r,
            out_votes=(int(tr.get("slope_exit_votes") or tr.get("slope_votes") or 0) or None),
            days=int(tr.get("slope_weak_days") or 1))
        trend_meta = {"adx_min": _am, "slope_ma": _sm, "slope_lookback": _slb,
                      "require_close_above_ma": _req,
                      "momentum_days": _momd, "near_high_days": _nhd,
                      "near_high_max": _nhm, "long_ma": _lma,
                      "desc": et_trend.describe(_am, _sm, _slb, _req)}
        print(f"[et-run] 趋势确认：{trend_meta['desc']}"
              f"（可买日占比 {above_df.to_numpy().mean():.1%}）", flush=True)

    # 双均线（rule=golden_cross）：快线 = ma_fast，慢线 = ma_window
    _cf = cf
    fast_df = None
    if str(_cf.get("rule")) in ("golden_cross", "gap_golden_cross"):
        fast_df = et_signals.moving_average(close_df, int(_cf.get("ma_fast", 10)))
        print(f"[et-run] 双均线：MA{int(_cf.get('ma_fast', 10))} 上穿 MA{int(_cf['ma_window'])} 买入 / "
              f"下穿卖出", flush=True)
    breakouts = et_signals.find_breakouts(events, close_df, ma, trade_days, sig,
                                          high_df=high_df, fill_at=fill_at,
                                          above_df=above_df, fast_df=fast_df,
                                          open_df=open_df,
                                          vol_df=panels.get("vol"),
                                          vol_ratio_min=float(_cf.get("vol_ratio_min") or 0))
    # ---- 逐日成员约束（2026-11-11）----
    # 候选池按 t-1 市值**逐日**重算（`equity_candidates`），所以「某只票今天能不能买」必须按
    # **信号当日（突破日）**的成员表判定：当日不在池内 → 该事件当日不产生入场信号
    # （status 标 `out_of_pool`，漏斗里单独计数）。
    # 说明：信号到成交只差一个交易日（`fill_at=next_open`），按信号日判定与按成交日判定的差异
    # 只发生在「进出池边界」那一天；这里选信号日口径，规则简单、可复现。
    if len(breakouts) and not pool.by_day:
        raise SystemExit(
            "[et-run] 候选池没有任何逐日成员（pool.by_day 为空），但已算出突破信号：\n"
            "  拒绝在「没有候选域约束」的情况下入场——否则全市场突破都会被当成可买。\n"
            "  排查：① stock_candidates 的 start/end 是否覆盖回测区间；"
            "② 板块池/市值宽表是否已构建（python scripts/fetch.py build --config <train.yaml>）")
    if pool.by_day and len(breakouts):
        _is_bo = breakouts["status"].astype(str) == "breakout"
        _b0 = int(_is_bo.sum())
        _allow = breakouts["breakout_date"].astype(str).map(
            lambda trade_date: set(pool.members(trade_date)))
        _keep = np.array([bool(_is_bo.iloc[i] and str(breakouts["ts_code"].iloc[i]) in _allow.iloc[i])
                          for i in range(len(breakouts))], dtype=bool)
        _drop = _is_bo & ~_keep
        breakouts.loc[_drop, "status"] = "out_of_pool"
        print(f"[et-run] 逐日成员约束：突破信号 {_b0} → {int(_keep.sum())}"
              f"（{int(_drop.sum())} 个突破日不在当日池内 → 不入场）", flush=True)

    # ---- 同日多信号争槽位时的排序 ----
    # 现在「先到先得」，而机会是过剩的（2 万+ 次突破 vs 千余笔成交）；改成按质量排序，
    # 是「不减机会、只改优先级」，与「加仓要浮盈门槛」同一种思路。
    _rk = str((ssel.get("rank") or {}).get("by") or "none")
    _rank_np, _rank_desc = None, True
    if _rk == "aog":
        # AOG = open_t / close_{t-1} − 1（盈余公告次日开盘跳空，PEAD 经典代理）
        _rank_np = (open_df.astype("float64")
                    / close_df.astype("float64").shift(1) - 1.0).to_numpy("float64")
    elif _rk == "slope":
        _rank_np = tctx["slope"].to_numpy("float64")             # 斜率越陡越优先
    elif _rk == "ma_premium":
        _rank_np = (close_df.astype("float64")
                    / ma.astype("float64") - 1.0).to_numpy("float64")
        _rank_desc = False                                       # 溢价越小（刚突破）越优先
    elif _rk == "mid_cap":
        # 市值「甜蜜区」优先：越接近 500 亿美元越优先（PEAD 在中等关注度最强）
        # 注意：这是**池子不变、只改同日冲突时的先后**，与「只做中盘池」是两回事
        # 市值用板块池最新一天的快照（辅助排序，不参与成员判定）
        _mc = snapshot_mv(cand)
        _rank_np = np.full((len(trade_days), len(codes)), np.nan)
        for _j, _c in enumerate(codes):
            _v = _mc.get(_c)
            if _v and np.isfinite(_v) and _v > 0:
                _rank_np[:, _j] = -abs(np.log(float(_v) / 5e10))   # 越接近 500 亿 → 值越大
    if _rk != "none":
        print(f"[et-run] 同日多信号排序：by={_rk}（desc={_rank_desc}）", flush=True)

    gap, intra, returns = build_returns(open_df, close_df)
    bench = et_data.equal_weight_bench(close_df, trade_days)
    # 注意：调度（build_schedule）与目标权重**不在这里**——它们依赖评估窗口起点，
    # 由 `run_variant(start=…)` 每折重建（WFO 的每折都是「从折首日空仓开始」）。

    # ---- 空闲资金停泊（现金腿；**选股阶段**没被个股占用的钱去哪） ----
    # ⚠️ 与择时是两个独立概念：择时管「总共几成仓」，cash 管「空出来的钱停在哪」。
    cash_cfg = ssel.get("cash") or {}
    park = str(cash_cfg.get("park_in") or "none")
    cash_ret, cash_meta = None, {"park_in": "none", "n_members": 0, "coverage": None}
    if park != "none":
        cash_ret, _park_meta = et_data.bench_returns_for(
            park, market=market, trade_days=trade_days, prim_df=prim_df, close_df=close_df)
        cash_meta = {"park_in": park, **{k: _park_meta[k] for k in ("index_basis", "n_members", "coverage")}}
        print(f"[et-run] 现金停泊 {park}：{_park_meta['index_basis']}，"
              f"切换成本={'计' if cash_cfg.get('cost_on_switch', True) else '不计'}", flush=True)

    # ---- 择时对象覆盖（`timings[].bench`，2026-11-11）----
    # 空 = 池内等权净值（缺省）；非空 = 该基准的原语成员等权代理。
    # 这里按配置里**声明过的 bench key 去重预计算一次**：WFO 逐折逐档复用，
    # 绝不进逐档循环（否则 ≤60 档 × 每折都要重算一遍等权成员收益）。
    timing_bench_rets, timing_bench_meta = {}, {}
    for _bk in sorted({str(timing_item.get("bench") or "") for timing_item in ((spec.get("strategy_timings") or {}).get("items") or [])
                       if isinstance(timing_item, dict)} - {""}):
        _r, _info = timing_object_returns(_bk, market=market, pool_ret=bench,
                                          prim_df=prim_df, close_df=close_df,
                                          trade_days=trade_days)
        timing_bench_rets[_bk] = _r
        timing_bench_meta[_bk] = _info
        print(f"[et-run] 择时对象 {_info['index_basis']}", flush=True)

    # ---- 多基准：`backtest.benchmark_pool` 里列出的指数（可选值 = config 指数清单，按市场过滤）----
    # 2026-11-13 起 `pool`（池内等权）已从对照列表下线；不写 = 不出对照曲线。
    benches = {}
    for name in (spec["backtest"].get("benchmark_pool") or []):
        name = str(name)
        bench_returns, _b_meta = et_data.bench_returns_for(
            name, market=market, trade_days=trade_days, prim_df=prim_df, close_df=close_df)
        benches[name] = bench_returns
        print(f"[et-run] 基准 {name}：{_b_meta['index_basis']}", flush=True)

    # ---- 成本：A 股 = 扁平 cost；美股 = 富途按笔（唯一口径，含每笔最低 + SEC/TAF + 滑点） ----
    if market == "us":
        cb = bt_cost.resolve_us_cost(bt_cfg.get("us_cost"), bt_cfg.get("account_size"),
                                     sig["n_holdings"])
        rate = cb["flat_bps"] / 1e4
        # 2026-11-06 恢复：美股走**引擎逐票逐笔**计费（每笔最低佣金 + 每股费率 + 卖出规费 + 滑点）。
        # `flat_bps`（18.06bp）只是「$1 万 / 8 只」时的折算值，净值长大后真实 bps 会掉到 1~2bp；
        # 若继续用扁平费率，会把成本拖累高估 ≈5pp/年（实测 19.43% vs 23.8%）。
        cost_plan = bt_cost.us_cost_plan(cb, capital=bt_cfg.get("account_size"))
        cost_meta = {"model": "per_order", "engine": "itemized", **cb, "plan": cost_plan}
        print(f"[et-run] 成本 {cb['broker']}：单笔 ${cb['notional']:.0f} → "
              f"买 {cb['buy_bps']:.2f} / 卖 {cb['sell_bps']:.2f} bps"
              f"（引擎逐笔：每笔最低 ${cost_plan['min_commission']:.2f} + "
              f"费率 {cost_plan['comm_rate'] * 1e4:.2f}bp + 规费/滑点 "
              f"{cost_plan['reg_rate'] * 1e4:.2f}bp）", flush=True)
    else:
        rate = bt_cost.resolve_cost(bt_cfg["cost"])
        cost_plan = None
        cost_meta = {"model": "flat", "single_side_bps": round(float(rate) * 1e4, 4)}

    # ---- 装配结果（**跨折不变**的部分，交给 run_variant 反复使用）----
    return {
        "spec": spec, "cfg_path": cfg_path, "market": market, "label": label,
        "boards": list(cand.boards), "topk": cand.topk, "pool_mv": _mv,
        "pool": pool, "bench_coverage": bench_coverage,
        "codes": codes,
        "prim_df": prim_df, "panels": panels, "trade_days": trade_days, "events": events,
        "open_df": open_df, "close_df": close_df, "high_df": high_df, "low_df": low_df,
        "ma": ma, "weak_df": weak_df, "fast_df": fast_df, "breakouts": breakouts,
        "sig": sig, "rank_np": _rank_np, "rank_desc": _rank_desc, "rank_by": _rk,
        "gap": gap, "intra": intra, "ret": returns, "bench": bench,
        "benches": benches, "cash_ret": cash_ret, "cash_meta": cash_meta,
        # 择时对象覆盖：该档 bench 非空时用它当择时序列（WFO 逐档复用，不重算）
        "timing_bench_rets": timing_bench_rets, "timing_bench_meta": timing_bench_meta,
        "rate": rate, "cost_plan": cost_plan, "cost_meta": cost_meta,
        "fill_at": fill_at, "stop_fill": stop_fill,
        "signal_mode": signal_mode, "trend": trend_meta, "blocks": md.get("blocks"),
        "start": start, "end": end,
    }


def _window_slice(setup: Mapping[str, Any], lo: str, hi: str
                  ) -> tuple[int, int]:
    """评估窗口 `[lo, hi]` 在交易日轴上的半开下标 `(i0, i1)`（覆盖全轴时 = `(0, T)`）。"""
    days = setup["trade_days"]
    i0 = 0
    if lo and lo > days[0]:
        i0 = next((i for i, trade_date in enumerate(days) if trade_date >= lo), len(days))
    i1 = len(days)
    if hi and hi < days[-1]:
        i1 = next((i for i, trade_date in enumerate(days) if trade_date > hi), len(days))
    return i0, i1


def _sub(series: Mapping[str, float] | None, lo: str, hi: str
         ) -> Mapping[str, float] | None:
    """`{date: value}` 按 `[lo, hi]` 过滤（None 原样返回）。"""
    if not series:
        return series
    return {trade_date: value for trade_date, value in series.items() if lo <= trade_date <= hi}


def run_variant(setup: Mapping[str, Any], *, start: str | None = None,
                end: str | None = None, timings: Any = None,
                label: str | None = None) -> dict[str, Any]:
    """**执行阶段**（可反复调用）：重建调度 → 目标权重 → 引擎回测 → 指标。

    · `timings = (pos_series, timing_meta)`；`pos_series=None` = 不择时（满仓）。
    · `start` / `end` 限定评估窗口（WFO 用）：窗口内 `build_schedule(start_c=start)`
      让每折**从空仓起步**（不继承折前持仓，避免折间状态泄漏）；窗口覆盖全轴时
      与改造前逐位等价（`run_earnings_backtest` 就是这么调的）。
    """
    spec = setup["spec"]
    market = setup["market"]
    codes = setup["codes"]
    sig = setup["sig"]
    trade_days_all = setup["trade_days"]
    start = start or setup["start"]
    bt_start = start if start > trade_days_all[0] else trade_days_all[0]

    # 三种止损口径统一在 signals.build_schedule 判定（同一「收盘判定→次日开盘卖」口径），
    # 因此引擎的 stop_loss 一律传 None（A 股路径不受影响）。
    sched = et_signals.build_schedule(
        setup["close_df"], setup["ma"], trade_days_all, setup["breakouts"], sig,
        start_c=bt_start, open_df=setup["open_df"], fill_at=setup["fill_at"],
        low_df=setup["low_df"], weak_df=setup["weak_df"], stop_fill=setup["stop_fill"],
        fast_df=setup["fast_df"], rank_np=setup["rank_np"], rank_desc=setup["rank_desc"],
        t1=(market == "a_share"))       # A 股 T+1：当日买入当日不可卖
    hw = str(spec["strategy_equity_selection"].get("holding_weight") or "equal")
    targets = apply_holding_weight(sched["targets"], hw, setup["ret"], trade_days_all,
                                   sig["n_holdings"])

    i0, i1 = _window_slice(setup, bt_start, end)
    days = trade_days_all[i0:i1]
    lo, hi = days[0], days[-1]
    targets = _sub(targets, lo, hi) or {}
    exit_hints = _sub(sched["exit_hints"], lo, hi) or {}
    pos_series, timing_meta = (timings or (None, None))
    pos_series = _sub(pos_series, lo, hi) if pos_series is not None else None
    cash_ret = _sub(setup["cash_ret"], lo, hi) if setup["cash_ret"] is not None else None
    fill_px = _sub(sched.get("fill_px"), lo, hi)

    def _sl(panel_df: pd.DataFrame | None) -> pd.DataFrame | None:
        return None if panel_df is None else panel_df.iloc[i0:i1]

    _panel = MarketPanel.from_frames(
        days, _sl(setup["gap"]), _sl(setup["intra"]), ret=_sl(setup["ret"]),
        open_px=_sl(setup["open_df"]), close_px=_sl(setup["close_df"]),
        fill_px=fill_px,
        limit_map=setup["blocks"])       # A 股涨跌停：开盘封板买不进 / 跌停卖不出（美股 None）
    bt_cfg = spec["backtest"]
    cash_cfg = et_spec.selection_spec(spec).get("cash") or {}
    # 融资年化利率是**固定常量**（2026-11-13 起实验 `backtest.margin_rate` 已注销）：
    # 真身 `config/validation/backtest/engine.yaml::leverage.margin_rate`，按市场分档。
    # ⚠️ 本支线**恒开杠杆**（金字塔加仓最高 2.2x）——开关不能再用「利率 > 0」隐式表达，
    # 否则以后把 config 里的利率改成 0 会静默关掉加仓（年化从 ~35% 掉到 ~25%）。
    _margin = float(margin_rate_for(market))
    # 口径迁移提示（2026-11-07）：事件策略的「当日收盘成交」现由 `same_close` 表达；
    # `breakout_close` 在本策略仍是「当日收盘」（历史别名），但公共层同名的含义是「次日收盘」，
    # 容易误读。数字不变，只提示改用规范名。
    if str(setup["fill_at"]) == "breakout_close":
        print("[et-run] ⚠️ fill_at='breakout_close' 在本策略按「信号日当天收盘」执行（历史别名）；"
              "公共层同名档位指「次日收盘」。建议配置改为 fill_at: same_close 以消除歧义。",
              flush=True)
    _spec = bt_spec.BacktestSpec(
        cost=float(setup["rate"]), fill_at=setup["fill_at"], fill_to_full=False,
        cash_cost=bool(cash_cfg.get("cost_on_switch", True)),
        cost_plan=setup.get("cost_plan"),   # 美股：逐票逐笔（每笔最低佣金），见 prepare_run
        empty_target="liquidate",         # 空 target = 全部平仓（否则最后一次止损会被静默跳过）
        # 美股路径允许加仓（pyramid 最高 2.2x、daily.max_gross 1.5）：门限放到 3.0 不构成约束，
        # 融资成本仍按「Σw > 1 的部分 × margin_rate / 252」逐日计提。
        allow_leverage=True, max_leverage=3.0, margin_rate=_margin)
    # 一条策略 = 一个 Portfolio（event 模式）：候选/权重由事件日程给出，
    # 本类只做「透传 + 槽位缩放」；成交与记账仍在内核 SimulationLoop。
    #
    # ⚠️ `holding_weight="equal"` 是**刻意**的：权重已由上面 `apply_holding_weight`
    # 按 `strategy.holding_weight` 预缩放（且波动窗口取全历史，先缩放后切片才能逐位复现）。
    # 这里若再传 `vol_inverse` 会二次缩放 → 数字变化。槽位缩放同理已在上一步完成。
    portfolio = Portfolio(
        f"earnings_{market}", mode="event", trade_days=days,
        exec_signal={str(trade_date): str(trade_date) for trade_date in targets},
        holding_weight="equal", targets=targets, universe_codes=codes,
        exit_hints=exit_hints, ret_panel=setup["ret"])
    backtest_result = Backtest(portfolio, market=_panel, spec=_spec, unit="event",
                   position_series=pos_series, exit_hints=exit_hints,
                   cash_ret=cash_ret).run().to_dict()

    # 数据卫生兜底：非有限收益（价格缺口导致）按 0 处理并显式告警，绝不静默放过
    pr = backtest_result["port_ret"]
    bad = [trade_date for trade_date, daily_return in pr.items() if not np.isfinite(daily_return)]
    if bad:
        print(f"[et-run] ⚠️ {len(bad)} 个交易日收益非有限（已按 0 处理）: {bad[:5]}", flush=True)
        for trade_date in bad:
            pr[trade_date] = 0.0

    bench = setup["bench"]
    benches = setup["benches"]
    cost_meta = setup["cost_meta"]
    cash_meta = dict(setup["cash_meta"])
    metrics_result = metrics.full_metrics(pr, bench_ret=bench, benches=benches,
                             trade_log=backtest_result["trade_log"])
    nav = metrics.perf(pr)["nav"]
    gross = backtest_result["gross"]
    gvals = [gross.get(trade_date, 0.0) for trade_date in pr]
    cash_turn = backtest_result.get("cash_turnover") or []
    cash_meta["avg_cash_ratio"] = round(float(np.mean([1.0 - g for g in gvals])), 4) if gvals else 0.0
    cash_meta["switch_turnover"] = round(float(np.sum(cash_turn)), 4)
    stop_cfg = spec["strategy_equity_selection"].get("stop_loss") or {}
    trig = {}
    for trade_row in backtest_result["trade_log"]:
        trig[trade_row["exit_reason"]] = trig.get(trade_row["exit_reason"], 0) + 1
    metrics_result["stop"] = {"mode": stop_cfg.get("mode"), "pct": stop_cfg.get("pct"),
                 "fixed_pct": stop_cfg.get("fixed_pct"), "trigger_counts": trig}
    metrics_result["cash"] = cash_meta
    metrics_result["cost"] = cost_meta
    metrics_result["exposure"] = {
        "avg_gross": round(float(np.mean(gvals)), 4) if gvals else 0.0,
        "days_invested_ratio": round(float(np.mean([1.0 if g > 1e-9 else 0.0
                                                    for g in gvals])), 4) if gvals else 0.0,
        "avg_positions": round(float(np.mean(gvals)) * sig["n_holdings"], 2) if gvals else 0.0,
    }

    trades = pd.DataFrame(backtest_result["trade_log"])
    if len(trades):
        meta = sched["entry_meta"]
        trades["pub_g"] = [meta.get((trade_row.code, trade_row.entry_date), {}).get("pub_g", "unknown")
                           for trade_row in trades.itertuples()]
        trades["earn_date"] = [meta.get((trade_row.code, trade_row.entry_date), {}).get("earn_date")
                               for trade_row in trades.itertuples()]
        trades = trades.sort_values(["entry_date", "code"]).reset_index(drop=True)

    funnel = et_signals.merge_funnel(setup["breakouts"], sched["status"])
    yearly = yearly_table(pr, bench)

    return {
        "spec": spec, "cfg_path": setup["cfg_path"], "market": market, "label": setup["label"],
        "boards": setup["boards"], "topk": setup["topk"],
        "pool_mv": setup["pool_mv"], "pool": setup["pool"],
        "bench_coverage": setup["bench_coverage"],
        "codes": codes,
        "trade_days": days, "events": setup["events"], "breakouts": setup["breakouts"],
        "funnel": funnel, "sched": sched, "res": backtest_result, "metrics": metrics_result, "nav": nav,
        "bench": bench, "trades": trades, "yearly": yearly, "rate": setup["rate"],
        "sig": sig, "benches": benches, "cash": cash_meta, "cost": cost_meta,
        "fill_at": setup["fill_at"], "signal_mode": setup["signal_mode"],
        "trend": setup["trend"], "timings": timing_meta, "timing_label": label,
        "mechanism": et_spec.mechanism_text(spec),
        "start": setup["start"], "end": setup["end"], "bt_start": bt_start,
        # 归因用的**全轴**行情（`trade_days` 是本次评估窗口，WFO 逐折会短于全轴；
        # 归因要按「入场日 → 出场日」在原轴上定位，因此单独给出全轴轴与面板）。
        "panels": setup["panels"], "panels_trade_days": setup["trade_days"],
        "ma": setup["ma"],
    }


def run_earnings_backtest(spec: Mapping[str, Any],
                          cfg_path: str) -> dict[str, Any]:
    """单跑（改造前的唯一入口）：装配一次 → 按 `strategy_timings.items` 生成择时仓位 → 执行一次。

    输出字段与拆分前**逐字不变**（`save_outputs` 依赖其中同名键）。
    需要「多档择时网格 + 滚动样本外选参」由 `run_strategy_config` 自动转
    `equity_selection.earnings_event.wfo.run_timing_wfo`（同一根入口 `python train.py`）。
    """
    setup = prepare_run(spec, cfg_path)
    pos_series, timing_meta = timing_series(spec, setup["trade_days"], setup["bench"],
                                            bench_rets=setup["timing_bench_rets"],
                                            bench_meta=setup["timing_bench_meta"])
    return run_variant(setup, timings=(pos_series, timing_meta))


def save_outputs(out: Mapping[str, Any], result_dir: str, doc_dir: str,
                 write_report: bool = True, attribution: Any = None,
                 attribution_error: str | None = None) -> dict[str, Any]:
    """落盘 result/* 与 doc/ 报告。

    `attribution`：`attribution.attribute_result()` 的摘要（dict）；`None` = 本次没算
    或算失败。摘要写进 `metrics.json` 的 `attribution` 字段，明细 CSV 由归因自己落盘，
    人读内容由 `report.write_all(attribution=...)` 渲染成报告章节。
    `attribution_error`：归因失败的原始错误串（非空时一并写进 metrics.json，便于排障；
    **不让归因失败影响回测本身的结论数据**）。
    """
    ensure_dir(result_dir)
    ensure_dir(doc_dir)
    metrics_result = dict(out["metrics"])
    spec = out["spec"]

    trades = out["trades"]
    if len(trades):
        by_pub = _group_stats(trades, "pub_g")
        by_exit = _group_stats(trades, "exit_reason")
        trades.to_csv(os.path.join(result_dir, "trade_log.csv"), index=False, encoding="utf-8-sig")
        by_pub.to_csv(os.path.join(result_dir, "stats_by_pub_type.csv"),
                      index=False, encoding="utf-8-sig")
        by_exit.to_csv(os.path.join(result_dir, "stats_by_exit.csv"),
                       index=False, encoding="utf-8-sig")
        by_pub_out = by_pub.drop(columns=["avg_win", "avg_loss"], errors="ignore")
    else:
        by_pub = by_exit = by_pub_out = pd.DataFrame()

    out["funnel"].to_csv(os.path.join(result_dir, "events_funnel.csv"),
                         index=False, encoding="utf-8-sig")
    out["yearly"].to_csv(os.path.join(result_dir, "yearly_returns.csv"),
                         index=False, encoding="utf-8-sig")

    # 净值 / 回撤曲线
    nav = out["nav"]
    dates = sorted(nav)
    nav_s = pd.Series([nav[trade_date] for trade_date in dates], index=dates)
    peak = nav_s.cummax()
    dd = nav_s / peak - 1.0
    bench = out["bench"]
    bench_nav = pd.Series([bench.get(trade_date, 0.0) for trade_date in dates], index=dates).add(1).cumprod()
    # gross：每日总仓位（>1 表示用了杠杆），便于检查资金利用率与空仓时间
    _g = out["res"].get("gross")           # {date: 总仓位}，>1 表示用了杠杆
    if isinstance(_g, dict):
        _gross = pd.Series([float(_g.get(trade_date, 0.0)) for trade_date in dates], index=dates).round(4)
    elif _g is not None:
        _gross = pd.Series(list(_g)[:len(dates)], index=dates).round(4)
    else:
        _gross = pd.Series([float("nan")] * len(dates), index=dates)
    curve = pd.DataFrame({"trade_date": dates, "nav": nav_s.values.round(6),
                          "drawdown": dd.values.round(6), "bench_nav": bench_nav.values.round(6),
                          "gross": _gross.values})
    curve.to_csv(os.path.join(result_dir, "equity_curve.csv"), index=False, encoding="utf-8-sig")

    meta = {
        "strategy": "earnings_timing_breakout",
        "experiment": os.path.basename(os.path.dirname(os.path.abspath(out["cfg_path"]))),
        "market": out["market"],
        # 候选池口径（2026-11-11 起由 `equity_candidates` 统一）：板块 + topk + 市值口径三件套
        "pool": {"kind": "stock_candidates", "boards": [str(b) for b in out["boards"]],
                 "topk": out["topk"], "label": out["label"],
                 "n_codes": len(out["codes"]),
                 "mv_field": out["pool_mv"].get("mv_field"),
                 "mv_date": out["pool_mv"].get("mv_date"),
                 "mv_lookahead": out["pool_mv"].get("mv_lookahead"),
                 "snapshot_degraded": out["pool_mv"].get("snapshot_degraded"),
                 "bench_coverage": out["bench_coverage"]},
        # 选股块（2026-11-11 起 = strategy_equity_selection.para，含 events/rank/confirm/cash）：
        # 旧产物里的 `"screen"` 键不再生成（旧 result/metrics.json 保留留痕）
        "para": et_spec.selection_spec(spec),
        "signal_mode": out.get("signal_mode"),
        "trend": out.get("trend"),
        "strategy_params": {k: value for k, value in spec["strategy_equity_selection"].items()
                            if k != "para"}
                           | {"timings_enabled": [timing_item for timing_item in spec["strategy_timings"].get("items") or []
                                                  if timing_item.get("enabled")]},
        # 择时（由可执行参数生成，不是散文）：未启用时只留 {"enabled": False}
        "timings": (out.get("timings") or {"enabled": False}),
        "mechanism": out["mechanism"],
        "data_range": [out["trade_days"][0], out["trade_days"][-1]],
        "backtest_start": out["bt_start"],
        "cost_single_side": out["rate"],
        "fill_at": out["fill_at"],
        "cost": out["cost"],
        "cash": out["cash"],
        "benchmarks": out.get("benchmarks") or metrics_result.get("benchmarks") or {},
        # 逐笔止损归因（2026-11-11 起随回测自动产出）：摘要进 metrics.json，
        # 明细在 result/trade_attribution.csv 等；失败只留错误串，不影响上面的结论数据。
        "attribution": attribution or {},
        "attribution_error": attribution_error,
        "config": os.path.relpath(out["cfg_path"], _WS),
        "stats": out["res"]["stats"],
        "notes": [
            "原语成员表是当前时点快照（幸存者偏差，历史成分无法还原）",
            "财报日历是事后快照，只用了日期与盘前/盘后标记，未用任何财务数字",
            "pub_type 未知（REGULAR/空）的事件按「财报日次一交易日」保守处理",
            "未平仓交易（exit_reason=open_position）不计入胜率/赔率",
        ],
    }
    payload = {**meta, **metrics_result}
    if len(by_pub_out):
        payload["trade_by_pub_type"] = by_pub_out.to_dict("records")
    with open(os.path.join(result_dir, "metrics.json"), "w", encoding="utf-8") as metrics_file:
        json.dump(payload, metrics_file, ensure_ascii=False, indent=2, default=str)

    if write_report:
        et_report.write_all(out, doc_dir, curve, by_pub=by_pub, by_exit=by_exit,
                            attribution=attribution or {})
    return payload


def _attribute(out: Mapping[str, Any], result_dir: str, doc_dir: str,
               write_report: bool = True) -> tuple[Any, str | None]:
    """跑止损归因，**失败只降级不抛出**（归因是解释性产物，不该阻断回测结论）。

    返回 `(摘要 dict | None, 错误串 | None)`；错误串会写进 `metrics.json` 的
    `attribution_error`，人读告警同时打一行日志。
    """
    try:
        from equity_selection.earnings_event import attribution as et_attr

        summary = et_attr.attribute_result(
            out, result_dir=result_dir, doc_dir=doc_dir, write_report=write_report)
        return summary, None
    except (Exception, SystemExit) as e:            # noqa: BLE001  归因是解释层
        err = f"{type(e).__name__}: {e}"
        print(f"[et-run] ⚠️ 止损归因失败（不影响回测结论）：{err}", flush=True)
        return None, err


def backtest(*, config: Mapping[str, Any] | None = None, out: str | None = None,
             overrides: Sequence[str] = (),
             no_report: bool = False) -> dict[str, Any]:
    """单跑：读 config → 跑 `run_earnings_backtest` → 归因 → 落 `result/` 与 `doc/`。

    **无 CLI 语义**：命令行走根 `train.py`（它按配置结构分派到本函数，
    或按 `strategy_timings.items` 档数转 WFO，见 `run_strategy_config`）；每日信号走
    `predict.py` → `inference` → `equity_selection/earnings_event/strategy.py` → `equity_selection.earnings_event.daily::run_daily()`。
    """
    cfg_path = os.path.abspath(config or DEFAULT_CFG)
    spec = et_spec.load_spec(cfg_path, list(overrides or ()))
    # 命令行改了候选股口径，就别再用配置里那句 label（否则报告会把 A 池写成 B 池）
    if any(str(o).startswith(("stock_candidates.boards", "stock_candidates.size"))
           for o in overrides or ()):
        spec["stock_candidates"]["label"] = None
    market = spec["market"]
    # 基准 / 停泊 key 的可用性仍查原语成员表（与候选池口径无关）
    try:
        prim_df = None if market == "us" else et_prim.load_primitives(market=market)
        avail = et_data.bench_keys(market, prim_df)
    except SystemExit:
        avail = None
    et_spec.validate(spec, avail)

    exp_dir = os.path.dirname(cfg_path)
    # 开跑第一步：配置快照（整棵根 `config/` 树 + manifest.json；与选股/择时同一实现，
    # 财报阈值真身 `config/equity_selection/earnings_event/params.yaml` 由此留痕）。放开头而不是收尾，
    # 是因为跑一次几小时，收尾再拷会把中途改过的门槛误记成本次生效的口径。
    # 现目录用 `exp_dir`（配置所在目录 = 实验目录）而不是 `result_dir` 的父目录：
    # `out` 指到 `predict/` 时不该往线上目录写快照。
    _snapshot.snapshot_config(exp_dir, entry="earnings", source_yaml=cfg_path)
    result_dir = os.path.abspath(out or os.path.join(exp_dir, "result"))
    doc_dir = os.path.join(os.path.dirname(result_dir), "doc")
    try:
        run_result = run_earnings_backtest(spec, cfg_path)
        # 归因在 save_outputs 之前算：摘要要一起写进 metrics.json，报告章节也要用它
        attr, attr_err = _attribute(run_result, result_dir, doc_dir, write_report=not no_report)
        payload = save_outputs(run_result, result_dir, doc_dir, write_report=not no_report,
                               attribution=attr, attribution_error=attr_err)
        payload["_result_dir"] = result_dir
    finally:
        # 收尾只补 manifest 的 used_files 索引，不重拷配置树
        _snapshot.update_manifest_used(exp_dir)
    return payload


def run_strategy_config(*, config: Mapping[str, Any] | None = None,
                        out: str | None = None,
                        overrides: Sequence[str] = (),
                        no_report: bool = False) -> dict[str, Any]:
    """**统一回测入口**（根 `train.py` 转调）：按 `strategy_timings.items` 启用的档数选路径。

    · 启用 **0/1 档** → 单跑 `backtest()`（与改造前逐位一致，多跑一遍归因）；
    · 启用 **2+ 档（网格）** → 滚动样本外选参 `wfo.run_timing_wfo()`，不再要求用户换脚本。

    这是**策略内部**的路径选择（不是入口壳）：档数由配置决定，命令行只给一个 `--config`。
    多档路径的归因说明：WFO 的样本外结果是逐折持仓的拼接，没有单条完整持仓轨迹，
    因此不产归因表；定稿时把选中档写死成 `strategy_timings.items` 的一档再跑一次本入口即自动产出。
    """
    cfg_path = os.path.abspath(config or DEFAULT_CFG)
    spec = et_spec.load_spec(cfg_path, list(overrides or ()))
    from timings.s5_composite.variants import expand_timings

    active = [value for value in expand_timings((spec.get("strategy_timings") or {}).get("items") or [])
              if value.get("enabled")]
    if len(active) <= 1:
        return backtest(config=cfg_path, out=out, overrides=overrides, no_report=no_report)

    print(f"[et-run] strategy_timings.items 启用 {len(active)} 档 = 网格 → 滚动样本外选参"
          f"（不产逐笔归因；定稿写死一档后重跑即自动产出）", flush=True)
    from equity_selection.earnings_event.wfo import run_timing_wfo

    return run_timing_wfo(cfg_path, out=out, no_report=no_report,
                          overrides=tuple(overrides or ()))
