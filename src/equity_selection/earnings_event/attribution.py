# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.attribution：逐笔止损归因（**只算数据，不拼 HTML**）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:equity_selection/earnings_event/attribution.py

回答三个问题：

  1. 每一笔被止损打掉的交易，「买入价 → 止损线」到底有多远（`stop_distance`）？
     —— 均线止损的止损位 = `MA(ma_window) × (1 - pct)`，当买入价远离均线（财报跳空暴涨）
        时这个距离可以到 30%~80%，止损名存实亡。
  2. 期间最大浮盈（`peak_gain`）最终吐掉了多少（`giveback` = 峰值 → 卖出价）？
  3. 破线到真正卖出有没有滞后（`first_break_lag`，正常应为 1 天 = 次日开盘成交）？

产出（实验 `result/` 与 `doc/`）：

  · `trade_attribution.csv`  逐笔：ret / hold_days / mae / peak_gain / giveback / stop_distance / lag
  · `repeat_stop_index.csv`  按票聚合：同一只票被止损多少次 / 累计收益（找出「老挨打」的票）
  · `stop_case_index.csv`    代表案例索引（默认「收益最差 10 笔 + 回吐最大 3 笔」，供报告画图）
  · `extremes_index.csv`     赢家 / 输家各 5 笔的趋势特征（`signal_mode=trend` 才有）
  · 以及 `report.write_attribution()` 生成的 HTML 报告（2026-11-02 起不再产 Markdown）

**触发方式（2026-11-11 起）**：归因不再是独立命令/脚本，回测跑完自动算——
`equity_selection.earnings_event.event_run.backtest()` → `attribute_result(out, ...)`
（消费内存中的行情面板，不重读 parquet）；摘要进 `metrics.json::attribution`，
人读章节进回测主报告。失败只告警、不阻断回测结论。

用法（本模块是库，**无命令行入口**）：
  python train.py --config experiment/keep/选股-美股-财报策略/美股_财报后趋势确认_赢家加仓/train.yaml   # 归因随回测自动产出
  # 只想重算归因（不重跑回测）→ 库调用 `run_attribution(config=...)`
"""
import os
from typing import Any
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src
_WS = os.path.dirname(_SRC)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.store import market_feed as et_data  # noqa: E402
from equity_selection.earnings_event import report as et_report  # noqa: E402
from equity_selection.earnings_event import signals as et_signals  # noqa: E402
from equity_selection.earnings_event import config_view as et_spec  # noqa: E402
from common.util.io import ensure_dir  # noqa: E402

DEFAULT_CFG = os.path.join(_WS, "experiment", "keep", "美股_财报后趋势确认_赢家加仓", "train.yaml")

# 止损距离分箱（入场价 → 止损线）；越远说明「止损」越形同虚设
DIST_BINS = [-1.0, 0.05, 0.10, 0.20, 0.30, 99.0]
DIST_LABELS = ["<5%", "5–10%", "10–20%", "20–30%", ">30%"]


# --------------------------------------------------------------------------- #
# 一、逐笔指标
# --------------------------------------------------------------------------- #
def load_trades(result_dir: Any) -> Any:
    """读 `trade_log.csv`（只留已平仓 + 未平仓两类，未平仓不参与止损统计）。"""
    fp = os.path.join(result_dir, "trade_log.csv")
    if not os.path.exists(fp):
        raise SystemExit(f"[et-attr] 找不到 {fp}；先跑 src/equity_selection/earnings_event/event_run.py")
    trades_df = pd.read_csv(fp, dtype={"entry_date": str, "exit_date": str})
    if "exit_date" in trades_df.columns:
        trades_df["exit_date"] = trades_df["exit_date"].astype(str).str.replace(r"\.0$", "", regex=True).str[:8]
    trades_df["entry_date"] = trades_df["entry_date"].astype(str).str[:8]
    return trades_df


def _stop_level(ma_v: Any, entry_px: Any, mode: Any, pct: Any, fixed_pct: Any) -> Any:
    """当日有效止损线（价格）；`None` = 当日起不到保护作用。"""
    levels = []
    # 注意：pct=0 合法（= 收盘跌破均线本身就走），不能用 `and pct` 判真假
    if mode in ("ma_break", "ma_break_or_fixed") and pct is not None and np.isfinite(ma_v):
        levels.append(ma_v * (1.0 - pct))
    if mode in ("fixed_pct", "ma_break_or_fixed") and fixed_pct and entry_px:
        levels.append(entry_px * (1.0 - fixed_pct))
    if not levels:
        return np.nan
    return float(max(levels))          # 取「更高的那条线」= 先触发的那条（对多头是更早的保护）


def attach_metrics(trades: Any, close_df: Any, open_df: Any, ma_df: Any, trade_days: Any, params: Any) -> Any:
    """给每笔已平仓交易算出 mae / peak_gain / giveback / stop_distance / first_break_lag。

    `params` 是 `signals.from_spec()` 的结果（含 ma_window 派生出的 ma_df 已外部算好）。
    """
    mode = str(params.get("stop_mode") or "none")
    pct = params.get("stop_loss_pct")
    fixed_pct = params.get("stop_fixed_pct")
    pos = {day_text: i for i, day_text in enumerate(trade_days)}
    col = {code_text: j for j, code_text in enumerate(close_df.columns)}
    C = close_df.to_numpy(dtype="float64")
    O = open_df.reindex(index=trade_days, columns=close_df.columns).to_numpy(dtype="float64")
    M = ma_df.reindex(index=trade_days, columns=close_df.columns).to_numpy(dtype="float64")

    rows = []
    for row_item in trades.itertuples():
        j = col.get(row_item.code)
        i0, i1 = pos.get(row_item.entry_date), pos.get(row_item.exit_date)
        if j is None or i0 is None or i1 is None or i1 <= i0:
            continue
        entry_px = float(row_item.entry_price) if row_item.entry_price == row_item.entry_price else float(O[i0, j])
        if not np.isfinite(entry_px) or entry_px <= 0:
            continue
        seg_c = C[i0:i1 + 1, j]
        seg_m = M[i0:i1 + 1, j]
        peak = float(np.nanmax(seg_c)) if np.isfinite(seg_c).any() else entry_px
        exit_px = float(row_item.exit_price) if row_item.exit_price == row_item.exit_price else float(O[i1, j])
        # 首次满足止损条件的那一天（用于算滞后）
        first_break = -1
        for k in range(len(seg_c)):
            lvl = _stop_level(seg_m[k], entry_px, mode, pct, fixed_pct)
            if np.isfinite(lvl) and np.isfinite(seg_c[k]) and seg_c[k] < lvl:
                first_break = k
                break
        rows.append({
            "code": row_item.code,
            "entry_date": row_item.entry_date,
            "exit_date": row_item.exit_date,
            "ret": float(row_item.ret),
            "hold_days": int(row_item.hold_days),
            "entry_price": round(entry_px, 4),
            "exit_price": round(exit_px, 4) if np.isfinite(exit_px) else None,
            "ma_at_entry": round(float(seg_m[0]), 4) if np.isfinite(seg_m[0]) else None,
            "ma_premium": (round(entry_px / float(seg_m[0]) - 1.0, 4)
                           if np.isfinite(seg_m[0]) and seg_m[0] > 0 else None),
            # 止损距离 = 1 - 止损线/买入价（正数 = 规则层面允许亏多少，如 0.415 = 允许亏 41.5%）
            "stop_distance": (round(1.0 - _stop_level(seg_m[0], entry_px, mode, pct, fixed_pct) / entry_px, 4)
                              if np.isfinite(_stop_level(seg_m[0], entry_px, mode, pct, fixed_pct)) else None),
            "mae": round(float(np.nanmin(seg_c)) / entry_px - 1.0, 4),
            "peak_gain": round(peak / entry_px - 1.0, 4),
            "peak_date": trade_days[i0 + int(np.nanargmax(seg_c))],
            "giveback": (round(peak / exit_px - 1.0, 4)
                         if np.isfinite(exit_px) and exit_px > 0 else None),
            "first_break_lag": (int(row_item.hold_days) - first_break) if first_break >= 0 else None,
            "trigger": row_item.exit_reason,
            "earn_date": getattr(row_item, "earn_date", None),   # 报告里用来画财报日标记
            "window_start": trade_days[max(0, i0 - 20)],
            "window_end": trade_days[min(len(trade_days) - 1, i1 + 5)],
        })
    return pd.DataFrame(rows)


def stop_distance_table(attr: Any) -> Any:
    """止损距离分箱表：笔数 / 平均收益 / 胜率 / 最差单笔。"""
    a = attr[attr["stop_distance"].notna()].copy()
    if not len(a):
        return pd.DataFrame()
    b = pd.cut(a["stop_distance"], DIST_BINS, labels=DIST_LABELS)
    g = a.groupby(b, observed=False)
    out = pd.DataFrame({
        "止损距离": DIST_LABELS,
        "笔数": g.size().reindex(DIST_LABELS).fillna(0).astype(int).values,
        "平均收益": g["ret"].mean().reindex(DIST_LABELS).round(4).values,
        "胜率": g["ret"].apply(lambda x: float((x > 0).mean()) if len(x) else np.nan)
        .reindex(DIST_LABELS).round(3).values,
        "最差单笔": g["ret"].min().reindex(DIST_LABELS).round(4).values,
    })
    return out


def pick_cases(attr: Any, n_worst: Any=10, n_giveback: Any=3) -> Any:
    """自动选代表案例：收益最差 N 笔 + 峰值回吐最大 M 笔（去重，按收益升序）。

    N 默认 10 = 覆盖全部「单笔亏超 15%」的极端样本（当前样本 467 笔里共 10 笔）。
    """
    if not len(attr):
        return attr
    worst = attr.nsmallest(max(0, n_worst), "ret")
    give = attr[attr["giveback"].notna()].nlargest(max(0, n_giveback), "giveback")
    row_index = list(dict.fromkeys(list(worst.index) + list(give.index)))
    cases = attr.loc[row_index].copy()
    cases["_why"] = ""
    for i in worst.index:
        cases.loc[i, "_why"] = "亏损最大"
    for i in give.index:
        if i in cases.index:
            cur = cases.loc[i, "_why"]
            cases.loc[i, "_why"] = (cur + "+回吐最大") if cur else "回吐最大"
        else:
            cases.loc[i, "_why"] = "回吐最大"
    return cases.sort_values("ret")


def pick_repeat_cases(attr: Any, n: Any=6, min_times: Any=3) -> Any:
    """按票聚合「同一只票被止损多少次」，取次数最多（累计收益最差优先）的前 n 只。

    动机：「单笔亏多少」只回答一笔为什么亏；用户真正要问的是「为什么这只票老挨打」——
    必须把同一只票的多笔交易放在一条价格轨迹上看（价格在均线上下反复震荡 → 站上就买、
    跌破就卖）。所以这里按票聚合，渲染侧再把「最近几笔」画进同一张图。

    参数
    ----
    attr      : `attach_metrics` 的输出（逐笔已平仓归因）
    n         : 取前几只
    min_times : 止损次数下限（< 该值不入选）

    返回
    ----
    (index_df, replay_list)
      index_df   : code / n_stops / n_win / n_loss / cum_ret / worst / best / avg_ret /
                   avg_hold / avg_premium（**全部** n_stops ≥ min_times 的票，按 n_stops desc,
                   cum_ret asc 排序；只有 replay_list 取前 n）
      replay_list: [{code, stats, trades}]，`trades` 是该票全部已平仓交易（entry_date 升序）；
                   窗口切分留给渲染侧（那里才有 trade_days 的位置索引）
    """
    if not len(attr):
        return pd.DataFrame(), []
    a = attr.copy()
    g = a.groupby("code")
    row_index = pd.DataFrame({
        "n_stops": g.size(),
        "n_win": g["ret"].apply(lambda x: int((x > 0).sum())),
        "n_loss": g["ret"].apply(lambda x: int((x <= 0).sum())),
        "cum_ret": g["ret"].sum().round(4),
        "worst": g["ret"].min().round(4),
        "best": g["ret"].max().round(4),
        "avg_ret": g["ret"].mean().round(4),
        "avg_hold": g["hold_days"].mean().round(1),
        "avg_premium": g["ma_premium"].mean().round(4),
    }).reset_index()
    row_index = row_index[row_index["n_stops"] >= max(1, int(min_times))]
    row_index = row_index.sort_values(["n_stops", "cum_ret"], ascending=[False, True])
    # 返回**完整**聚合表（表格要看全部「止损 ≥ min_times 次」的票），只有图谱取前 n
    replay = []
    for row_item in row_index.head(max(0, n)).itertuples(index=False):
        sub = a[a["code"] == row_item.code].sort_values("entry_date")
        replay.append({
            "code": row_item.code,
            "stats": {k: getattr(row_item, k) for k in ("n_stops", "n_win", "n_loss", "cum_ret",
                                                 "worst", "best", "avg_ret", "avg_hold",
                                                 "avg_premium")},
            "trades": sub,
        })
    return row_index, replay


def pick_examples(attr: Any, n: Any=2) -> Any:
    """挑「盈利 + 买入时贴着均线」的正例，用于展示机制（现有案例全是亏损，容易被误判为逻辑错）。

    条件：`ret > 0` 且 `ma_premium <= 5%`（买入价没远离均线），按收益从高到低取 n 笔。
    """
    if not len(attr):
        return attr.iloc[0:0].assign(_why=[])
    a = attr[(attr["ret"] > 0) & (attr["ma_premium"].abs() <= 0.05)].copy()
    if not len(a):
        return a.assign(_why=[])
    a = a.nlargest(max(1, int(n)), "ret").copy()
    a["_why"] = "机制示例（盘中上穿）"
    return a


def pick_extremes(attr: Any, n: Any=5) -> Any:
    """盈利最多 n 笔 + 亏损最多 n 笔（按单笔收益排序）。

    动机：用户要看「大赢家 / 大输家长什么样」，据此判断该用哪个指标区分；
    两组并列展示才能对比形态，所以一次返回两个 DataFrame（带 `group` 列）。
    """
    if not len(attr):
        empty = attr.iloc[0:0].copy()
        empty["group"] = []
        return empty, empty
    w = attr.sort_values("ret", ascending=False).head(max(0, int(n))).copy()
    w["group"] = "winner"
    l = attr.sort_values("ret").head(max(0, int(n))).copy()
    l["group"] = "loser"
    return w, l


def factor_features(rows: Any, slope_df: Any, adx_df: Any, trade_days: Any) -> Any:
    """逐笔算「入场前一日 / 持仓期 / 卖出前一日」的斜率与 ADX 特征。

    口径要点
    --------
    · 入场时点取 `entry_date` 的**前一交易日**：`fill_at=next_open` 下信号日是入场前一日，
      取入场当天会用到未来数据（前视偏差）；
    · 持仓期统计区间 = `[entry_date, exit_date]`，用于看「趋势维持了多久」；
    · 因子 NaN（warmup / 缺数据）按有效格统计；全缺给 None（不写 0，避免误导）。
    """
    if slope_df is None or adx_df is None or not len(rows):
        return pd.DataFrame()
    pos = {day_text: i for i, day_text in enumerate(trade_days)}
    cols = list(slope_df.columns)
    sv_all = slope_df.to_numpy(dtype="float64")
    av_all = adx_df.to_numpy(dtype="float64")
    out = []
    for _, row_item in rows.iterrows():
        code = str(row_item["code"])
        if code not in cols:
            continue
        i0, i1 = pos.get(str(row_item["entry_date"])), pos.get(str(row_item["exit_date"]))
        if i0 is None or i1 is None or i1 < i0:
            continue
        j = cols.index(code)
        sv, av = sv_all[:, j], av_all[:, j]
        si, xi = max(i0 - 1, 0), max(i1 - 1, 0)
        seg_s, seg_a = sv[i0:i1 + 1], av[i0:i1 + 1]
        ok_s = np.isfinite(seg_s)
        out.append({
            "group": row_item.get("group"),
            "code": code,
            "entry_date": row_item["entry_date"], "exit_date": row_item["exit_date"],
            "ret": round(float(row_item["ret"]), 4),
            "hold_days": int(row_item["hold_days"]),
            "trigger": row_item.get("trigger"),
            "adx_entry": float(av[si]) if np.isfinite(av[si]) else None,
            "slope_entry": float(sv[si]) if np.isfinite(sv[si]) else None,
            "slope_pos_ratio": (round(float((seg_s[ok_s] > 0).mean()), 3)
                                if ok_s.any() else None),
            "slope_min": (round(float(np.min(seg_s[ok_s])), 4) if ok_s.any() else None),
            "adx_mean": (round(float(np.nanmean(seg_a)), 1)
                         if np.isfinite(seg_a).any() else None),
            "adx_max": (round(float(np.nanmax(seg_a)), 1)
                        if np.isfinite(seg_a).any() else None),
            "adx_exit": float(av[xi]) if np.isfinite(av[xi]) else None,
            "slope_exit": float(sv[xi]) if np.isfinite(sv[xi]) else None,
            "peak_gain": row_item.get("peak_gain"),
            "giveback": row_item.get("giveback"),
            "earn_date": (str(row_item.get("earn_date")).split(".")[0][:8]
                          if row_item.get("earn_date") is not None
                          and row_item.get("earn_date") == row_item.get("earn_date") else None),
            "n_days": int(ok_s.sum()),
        })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# 二、主流程（**随回测自动执行**：消费内存里的 out，不重读行情）
# --------------------------------------------------------------------------- #
def _summary(attr: Any, dist: Any, repeat_idx: Any, cases: Any, report_html: Any, result_dir: Any) -> dict:
    """归因摘要（写进 `metrics.json::attribution`；全部可机读）。"""

    def _q(col: Any, q: Any) -> Any:
        series_value = attr[col].dropna() if (len(attr) and col in attr) else pd.Series(dtype="float64")
        return round(float(series_value.quantile(q)), 4) if len(series_value) else None

    return {
        "trades": int(len(attr)),
        "stop_distance_median": _q("stop_distance", 0.5),
        "stop_distance_p90": _q("stop_distance", 0.9),
        "stop_distance_max": _q("stop_distance", 1.0),
        "giveback_median": _q("giveback", 0.5),
        "repeat_codes": int(len(repeat_idx)),
        "cases": int(len(cases)),
        "report_html": report_html,
        "files": sorted(file_handle for file_handle in os.listdir(result_dir)
                        if file_handle.endswith(("_index.csv", "_attribution.csv"))),
        "dist": dist.to_dict("records") if len(dist) else [],
    }


def attribute_result(out: Any, *, result_dir: Any, doc_dir: Any, write_report: Any=True) -> dict:
    """逐笔止损归因（**回测内部自动调用**，不再有独立脚本/子命令）。

    `out` 由 `equity_selection.earnings_event.event_run.run_variant()` 产出，必须含
    `spec` / `trades` / `panels` / `panels_trade_days` / `ma`——全轴行情**已在内存**，
    因此不再像改造前那样重读 500 只票的 parquet。

    落盘（`result_dir`）：
      · `trade_attribution.csv`  逐笔：ret / hold_days / mae / peak_gain / giveback / stop_distance / lag
      · `stop_case_index.csv`    代表案例索引（默认「收益最差 10 笔 + 回吐最大 3 笔」+ 正例）
      · `repeat_stop_index.csv`  按票聚合：同一只票被止损多少次 / 累计收益
      · `extremes_index.csv`     赢家 / 输家各 5 笔的趋势特征（`signal_mode=trend` 时才有）
    人读：`doc/` 下的详细归因页（`report.write_attribution`）。

    返回摘要 dict（由 `run.backtest` 并入 `metrics.json`）。
    """
    spec = out["spec"]
    panels = out["panels"]
    trade_days = out["panels_trade_days"]
    close_df = panels["close"].astype("float64")
    open_df = panels["open"].astype("float64")
    ma_df = out["ma"]
    params = et_signals.from_spec(spec)

    ensure_dir(result_dir)
    ensure_dir(doc_dir)
    print(f"[et-attr] 止损口径 {params['stop_mode']} "
          f"(pct={params['stop_loss_pct']}, fixed_pct={params['stop_fixed_pct']})", flush=True)

    trades = out["trades"]
    closed = (trades[trades["exit_reason"] != "open_position"].copy()
              if len(trades) else trades)
    attr = attach_metrics(closed, close_df, open_df, ma_df, trade_days, params)
    attr.to_csv(os.path.join(result_dir, "trade_attribution.csv"), index=False,
                encoding="utf-8-sig")
    if not len(attr):
        print("[et-attr] ⚠️ 没有已平仓交易 → 只写空表，不生成归因报告", flush=True)
        return _summary(attr, pd.DataFrame(), pd.DataFrame(), attr, "", result_dir)

    # 案例：正例置顶（先看「教科书式穿越」），再看亏损最大的
    cases = pick_cases(attr)
    ex = pick_examples(attr)
    if len(ex):
        cases = pd.concat([ex, cases]).drop_duplicates(subset=["code", "entry_date"], keep="first")
    idx_cols = ["code", "entry_date", "exit_date", "ret", "hold_days", "entry_price", "exit_price",
                "ma_at_entry", "ma_premium", "stop_distance", "peak_date", "peak_gain",
                "giveback", "first_break_lag", "trigger"]
    cases.reindex(columns=idx_cols).to_csv(os.path.join(result_dir, "stop_case_index.csv"),
                                           index=False, encoding="utf-8-sig")

    # ---- 赢家 vs 输家（趋势模式才画因子面板）----
    winners, losers = pick_extremes(attr, n=5)
    extremes = (pd.concat([winners, losers]) if len(winners) else pd.DataFrame())
    slope_df = adx_df = None
    fast_df = None
    adx_min = None
    feat = None
    # 选股块（2026-11-11 起 = strategy_equity_selection.para；原顶层 screen）
    _ssel = spec["strategy_equity_selection"].get("para") or {}
    if str((_ssel.get("confirm") or {}).get("signal_mode") or "ma_break") == "trend":
        from equity_selection.earnings_event import trend as et_trend
        _tr = (_ssel.get("confirm") or {}).get("trend") or {}
        adx_min = float(_tr.get("adx_min", 25.0))
        tctx = et_trend.trend_panels(close_df, panels["high"].astype("float64"),
                                     panels["low"].astype("float64"),
                                     slope_ma=int(_tr.get("slope_ma", 20)),
                                     slope_lookback=int(_tr.get("slope_lookback", 10)))
        slope_df, adx_df = tctx["slope"], tctx["adx"]
        if len(extremes):
            feat = factor_features(extremes, slope_df, adx_df, trade_days)
            if len(feat):
                feat.to_csv(os.path.join(result_dir, "extremes_index.csv"),
                            index=False, encoding="utf-8-sig")
                print(f"[et-attr] 赢家/输家各 5 笔 → extremes_index.csv（"
                      f"{int((feat.group == 'winner').sum())} 赢 / "
                      f"{int((feat.group == 'loser').sum())} 亏）", flush=True)

    # 双均线：快线宽表（golden_cross 时画第二条线 + 金叉死叉标记）
    _cf2 = _ssel.get("confirm") or {}
    if str(_cf2.get("rule")) == "golden_cross":
        fast_df = et_signals.moving_average(close_df, int(_cf2.get("ma_fast", 10)))

    repeat_idx, replays = pick_repeat_cases(attr)
    if len(repeat_idx):
        repeat_idx.to_csv(os.path.join(result_dir, "repeat_stop_index.csv"),
                          index=False, encoding="utf-8-sig")

    dist = stop_distance_table(attr)
    print(f"[et-attr] 逐笔归因 {len(attr)} 笔 → trade_attribution.csv / stop_case_index.csv")
    if len(repeat_idx):
        top = repeat_idx.iloc[0]
        print(f"[et-attr] 反复止损复盘：聚合 {len(repeat_idx)} 只（≥3 次），画图 {len(replays)} 只；"
              f"最多 {int(top['n_stops'])} 次：{top['code']}，累计 {top['cum_ret']:+.1%}", flush=True)
    print(f"[et-attr] 止损距离中位 {attr['stop_distance'].median():.1%}"
          f"，P90 {attr['stop_distance'].quantile(0.9):.1%}"
          f"，最大 {attr['stop_distance'].max():.1%}", flush=True)

    report_html = ""
    if write_report:
        # 归因在 save_outputs 之前跑，metrics.json 还没写 → 页头指标直接由内存结果拼
        _meta = {
            "pool": {"label": out.get("label"),
                     "n_codes": len(out.get("codes") or ())},
            "data_range": [trade_days[0], trade_days[-1]],
            "strategy_params": {"n_holdings": (spec.get("strategy") or {}).get("n_holdings")},
            "cost_single_side": out.get("rate"),
        }
        try:
            report_html = et_report.write_attribution(
                out_dir=doc_dir, result_dir=result_dir, spec=spec, params=params,
                attr=attr, cases=cases, dist=dist, replay=replays, repeat_idx=repeat_idx,
                close_df=close_df, open_df=open_df, ma_df=ma_df, trade_days=trade_days,
                high_df=panels["high"], low_df=panels["low"],
                slope_df=slope_df, adx_df=adx_df, adx_min=adx_min,
                extremes=extremes, extremes_feat=feat, fast_df=fast_df, meta=_meta)
            print(f"[et-attr] 报告 -> {report_html}", flush=True)
        except (Exception, SystemExit) as e:            # noqa: BLE001  报告失败不吞掉明细
            print(f"[et-attr] ⚠️ 详细归因页生成失败（明细 CSV 已在）：{type(e).__name__}: {e}",
                  flush=True)
            report_html = ""

    return _summary(attr, dist, repeat_idx, cases, report_html, result_dir)


def run_attribution(*, config: Any=DEFAULT_CFG, result_dir: Any=None, codes: Any=None,
                    no_report: Any=False) -> int:
    """**调试用**：从已落盘的 `result/trade_log.csv` 复算归因（不是入口，无 CLI）。

    正常路径不需要它——回测（`equity_selection.earnings_event.event_run.backtest`）会自动调用
    `attribute_result()`。本函数保留给「只想重算归因、不想重跑回测」的排障场景：
    它按配置重新装配行情（较慢），再走同一份 `attribute_result`。
    """
    cfg_path = os.path.abspath(config or DEFAULT_CFG)
    spec = et_spec.load_spec(cfg_path)
    result_dir = os.path.abspath(result_dir or os.path.join(os.path.dirname(cfg_path), "result"))
    doc_dir = os.path.join(os.path.dirname(result_dir), "doc")
    params = et_signals.from_spec(spec)
    from equity_candidates import EquityCandidates
    cand = et_spec.candidates_spec(spec)
    codes_all = list(EquityCandidates().members(cand, verbose=False).codes)   # 全期并集（行情装配用）
    start = str(cand.start or "20100101").replace("-", "")[:8]
    print(f"[et-attr] 池 {len(codes_all)} 只（调试路径：重新装配行情）", flush=True)
    panels, trade_days = et_data.load_panels(codes_all, start, "20991231", verbose=False)
    close_df = panels["close"].astype("float64")
    out = {
        "spec": spec,
        "trades": load_trades(result_dir),
        "panels": panels,
        "panels_trade_days": trade_days,
        "ma": et_signals.moving_average(close_df, params["ma_window"]),
    }
    attribute_result(out, result_dir=result_dir, doc_dir=doc_dir, write_report=not no_report)
    return 0
