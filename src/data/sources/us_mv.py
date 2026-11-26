# -*- coding: utf-8 -*-
"""派生美股**逐日总市值宽表** → `data/meta/us_mv_panel.parquet`。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/us_mv.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:meta/us_mv_panel

## 口径（point-in-time）

    mv(t) = shares(最后一期 filed_date <= t 的披露) × raw_close(t)

* **股本按公告日生效**：`filed_date` 是市场能看到该数字的第一天（SEC 提交日），
  用 `end_date`（报告期末）会偷看未来（10-Q 通常在期末后 30~45 天才提交）；
* **价格用不复权收盘**：`total_mv` 是「当时股价 × 当时股数」，后复权价会把历史价格放大数倍；
* 两次披露之间股本不变 → 市值只随价格波动（季度粒度是数据事实，不做插值伪造）。

## 质量分级（面板报告里逐项计数，报告正文必须披露）

| `shares_basis` | 含义 |
|---|---|
| `sec` | 来自 SEC 披露（`meta/us_shares` 的 `dei` / `us-gaap` 股本科目） |
| `derived` | 兜底：`us_stock_list.market_cap / 快照日收盘`（= **今天的股数回溯**）。
**逐格**填充：该票该日 SEC 无记录（ADR / IFRS 20-F / 多类股缺口 / 2009 年前）就填，不做整只判定 |

## 已知剩余偏差（不隐藏）

* **存活偏差**：`us_stock_list` 只含在市标的，退市股拿不到清单（futu 只返回在市、tushare `us_basic` 仅 1 只有退市日、
  `meta/security_status/us` 无退市日）→ 历史 top600 只在「今天还活着」的票里选；
* **`derived` 票的股本维度前视**：那批票（实测 124 只 / 26% 市值，含 GOOGL/META/TSM/V/MA）股数用今日值。

## 用法

    python scripts/fetch.py us-mv                 # 全量重建（读 us_shares + 宽表 raw_close）
    python scripts/fetch.py us-mv --start 20100101 --end 20261231
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd

from common.util import params
from common.util.io import ensure_dir, load_json, save_json
from data.sources.fetch_contract import FetchResult
from data.store import paths as config, wide_store

SHARE_CFG = dict(params.load("data/fetch.yaml")["us_shares"])


def _calendar(start: Optional[str], end: Optional[str]) -> List[str]:
    """美股交易日历 = 真实标普500 指数日线的交易日（2004 起连续，不自造）。"""
    index_path = os.path.join(config.US_INDEX_DIR, "spx.parquet")
    if not os.path.exists(index_path):
        raise SystemExit(f"[us-mv] 缺美股交易日历 {index_path}（先跑 python scripts/fetch.py us-index）")
    frame = pd.read_parquet(index_path)
    col = "trade_date" if "trade_date" in frame.columns else frame.columns[0]
    days = [str(raw_frame) for raw_frame in frame[col].astype(str)]
    days = sorted({raw_frame for raw_frame in days if len(raw_frame) == 8})
    if start:
        days = [raw_frame for raw_frame in days if raw_frame >= str(start)]
    if end:
        days = [raw_frame for raw_frame in days if raw_frame <= str(end)]
    if not days:
        raise SystemExit("[us-mv] 交易日历为空（检查 start/end 与 spx 数据区间）")
    return days


def _snapshot_shares() -> Dict[str, tuple]:
    """`{ts_code: (shares_now, snapshot_date)}` —— 兜底股数（快照市值 / 快照日收盘）。"""
    rec = load_json(config.US_STOCK_LIST, None) or {}
    codes = [str(code) for code in (rec.get("ts_code") or [])]
    caps = list(rec.get("market_cap") or [])
    snaps = [str(snapshot_item).replace("-", "") for snapshot_item in (rec.get("snapshot_date") or [])]
    out: Dict[str, tuple] = {}
    if not codes:
        return out
    snap = snaps[0] if snaps else ""
    if not snap:
        return out
    # 快照日可能晚于行情覆盖末日（宽表通常落后 1~5 天）→ 取快照日之前最近的可用收盘
    lo_day = _calendar(None, snap)[-15:] if snap else []
    if not lo_day:
        return out
    close, _ = _close_panel(codes, lo_day)
    if close is None or close.empty:
        return out
    last_px = close.ffill().iloc[-1]
    used_day = str(close.ffill().index[-1])
    for i, code in enumerate(codes):
        try:
            cap = float(caps[i])
        except (TypeError, ValueError, IndexError):
            continue
        close_px = last_px.get(code)
        if cap > 0 and close_px is not None and np.isfinite(close_px) and close_px > 0:
            out[code] = (cap / float(close_px), used_day)
    return out


def _close_panel(codes: List[str], days: List[str]) -> tuple:
    """不复权收盘面板 `(DataFrame, 兜底只数)`：宽表优先，缺的票按票文件补。

    为什么要有兜底：宽表分片（`kline/us_daily/raw`）由 `wide_store` 定期收口，可能落后按票文件
    几天（实测 2026-11-12：宽表末日 20261029、按票文件 20261111，105 只票在宽表里缺最后几天）。
    按票目录是「抓数写入兜底目录」（`config.US_RAW_DIR`），这里只对它做**只读补齐**，不写回宽表。
    """
    close = wide_store.load("raw_close", days=days, codes=codes, market="us")
    if close is None:
        close = pd.DataFrame(np.nan, index=pd.Index(days), columns=codes)
    close = close.reindex(index=days).reindex(columns=codes)
    need = [code for code in codes if not close[code].notna().any()]
    if need:
        last = days[-1]
        need = need + [code for code in codes if code not in need and not np.isfinite(close.at[last, code])]
    filled = 0
    for code in need:
        raw_path = os.path.join(config.US_RAW_DIR, f"{code}.parquet")
        if not os.path.exists(raw_path):
            continue
        raw_frame = pd.read_parquet(raw_path, columns=["trade_date", "close"])
        raw_frame = raw_frame.dropna().astype({"trade_date": str})
        close_series = pd.Series(raw_frame["close"].astype(float).to_numpy(), index=raw_frame["trade_date"].to_numpy())
        close[code] = close[code].fillna(close_series.reindex(days))
        filled += 1
    return close.astype("float64"), filled


def _shares_matrix(sh: pd.DataFrame, codes: List[str], days: List[str]) -> pd.DataFrame:
    """股本事件表（`filed_date` → `shares`）→ 每个交易日的在用股本（前向填充，公告日生效）。

    逐票 `searchsorted`：`filed <= t` 的最后一条；首次披露之前为 NaN（不向过去外推）。
    """
    di = np.array(days, dtype="U8")
    out = np.full((len(days), len(codes)), np.nan, dtype="float64")
    sub = sh[sh["ts_code"].astype(str).isin(set(codes))]
    for code, g in sub.groupby("ts_code"):
        j = codes.index(str(code))
        g = g.sort_values(["filed_date", "end_date"])
        filed = g["filed_date"].astype(str).to_numpy(dtype="U8")
        vals = g["shares"].astype(float).to_numpy()
        pos = np.searchsorted(filed, di, side="right") - 1
        ok = pos >= 0
        out[ok, j] = vals[pos[ok]]
    return pd.DataFrame(out, index=pd.Index(days), columns=codes)


def build_us_mv(*, start: Optional[str] = None, end: Optional[str] = None,
                dry_run: bool = False) -> FetchResult:
    """股本（按公告日） × 不复权收盘 → `meta/us_mv_panel`（index=交易日, columns=ts_code）。"""
    if not os.path.exists(config.US_SHARES):
        raise SystemExit(f"[us-mv] 缺历史股本 {config.US_SHARES}（先跑 python scripts/fetch.py us-shares）")
    sh = pd.read_parquet(config.US_SHARES)
    if sh.empty:
        raise SystemExit(f"[us-mv] 股本表为空：{config.US_SHARES}（重跑 us-shares）")
    for code in ("ts_code", "filed_date", "shares"):
        if code not in sh.columns:
            raise SystemExit(f"[us-mv] 股本表缺列 {code}（schema {list(sh.columns)}）")

    days = _calendar(start, end)
    # 宇宙 = 全市场清单 ∪ 已有股本的票（2026-11-12：真 PIT，topk 600 才真正筛人）
    stock_list = load_json(config.US_STOCK_LIST, None) or {}
    codes = sorted(set(sh["ts_code"].astype(str)) | {str(code) for code in (stock_list.get("ts_code") or [])})
    if not codes:
        raise SystemExit("[us-mv] 宇宙为空（us_shares 与 us_stock_list 都没有代码）")
    close, n_fallback = _close_panel(codes, days)
    shares_m = None
    keep = [code for code in codes if close[code].notna().any()]
    if len(keep) < len(codes):
        print(f"[us-mv] 无任何行情的 {len(codes)-len(keep)} 只不进入面板（清单里有代码、没有日线）", flush=True)
        codes = keep
        close = close[codes]
        shares_m = None
    if close.notna().sum().sum() == 0:
        raise SystemExit("[us-mv] 美股不复权收盘不可用：先跑 python scripts/fetch.py us-kline-sina")

    if shares_m is None:
        shares_m = _shares_matrix(sh, codes, days)

    # ---- 兜底（逐日粒度）：SEC 没覆盖到的日期/票 → 快照股数（今日股本回溯），逐格标记 ----
    snap = _snapshot_shares()
    na_mask = shares_m.isna().to_numpy()
    filled = 0
    tick_derived, tick_no_shares = [], []
    for j, code in enumerate(codes):
        col = shares_m.iloc[:, j]
        if code in snap:
            if na_mask[:, j].any():
                shares_m.iloc[:, j] = col.fillna(float(snap[code][0]))
                filled += int(na_mask[:, j].sum())
                if col.notna().any():
                    tick_derived.append(code)          # 部分日期来自 SEC、部分来自快照
                elif na_mask[:, j].all():
                    tick_derived.append(code)          # 全部来自快照
        elif not col.notna().any():
            tick_no_shares.append(code)                # 无 SEC 也无快照 → 无法排名
    n_sec_only = sum(1 for code in codes if code not in tick_derived and code not in tick_no_shares)
    mv = shares_m * close
    mv = mv.where(close.notna(), np.nan)
    # ---- derived 的**有效**影响面（2026-11-12 加）----
    # `derived_cells` 把「该票当年还没上市」的空白也算进去了（乘 close 之后仍是 NaN，不影响排名），
    # 会把人吓一跳（占 53%）。真正有害的只有「有价格、但股本来自今日值」的格子，以及
    # 落到 topN 成员里的比例 —— 这才是报告必须披露的数字。
    has_px = np.isfinite(close.to_numpy(dtype="float64"))
    derived_eff = has_px & na_mask
    priced_codes = int((has_px.any(axis=0)).sum())
    eff_codes = int((derived_eff.any(axis=0)).sum())
    topn = int(config.CFG.get("us_top_n") or 600)
    vals = mv.to_numpy(dtype="float64")
    topn_by_year: Dict[str, float] = {}
    for year in range(int(days[0][:4]), int(days[-1][:4]) + 1):
        rows = [i for i, raw_frame in enumerate(days) if raw_frame.startswith(str(year))]
        if not rows:
            continue
        shares = []
        for i in rows:
            row = vals[i]
            ok = np.isfinite(row) & (row > 0)
            row_index = np.flatnonzero(ok)
            if not len(row_index):
                continue
            if len(row_index) > topn:
                row_index = row_index[np.argsort(-row[row_index], kind="mergesort")[:topn]]
            shares.append(float(derived_eff[i][row_index].mean()))
        if shares:
            topn_by_year[str(year)] = round(float(np.mean(shares)), 4)
    report_derived_share = float(derived_eff.sum()) / max(int(has_px.sum()), 1)
    priced_years = [raw_frame[:4] for i, raw_frame in enumerate(days) if has_px[i].any()]
    first_priced_year = priced_years[0] if priced_years else days[0][:4]
    report = {
        "calendar": [days[0], days[-1], len(days)],
        "codes": len(codes),
        "shares_basis": {
            "sec_only": n_sec_only,
            "has_derived_cells": len(tick_derived),
            "no_shares": len(tick_no_shares),
            "derived_cells": filled,
            "cells_total": int(shares_m.size),
            "priced_codes": priced_codes,
            "priced_derived_cells": int(derived_eff.sum()),
            "priced_cells": int(has_px.sum()),
            "priced_derived_share": round(float(derived_eff.sum()) / max(int(has_px.sum()), 1), 4),
            "priced_derived_codes": eff_codes,
        },
        "topn_derived_by_year": topn_by_year,
        "derived_by_year": {str(year): int(na_mask[[i for i, raw_frame in enumerate(days) if raw_frame.startswith(str(year))]].sum())
                            for year in range(int(days[0][:4]), int(days[-1][:4]) + 1)},
        "derived_codes": sorted(tick_derived)[:300],
        "no_shares_codes": sorted(tick_no_shares),
        "coverage_by_year": {str(year): int(mv.loc[mv.index.str.startswith(str(year))].notna().sum(axis=1).median())
                             for year in range(int(days[0][:4]), int(days[-1][:4]) + 1)},
        "source": {
            "shares": "SEC EDGAR XBRL（meta/us_shares，按 filed_date 生效）",
            "close": f"宽表 raw_close（不复权）；{n_fallback} 只按票文件兜底补齐（宽表落后）",
            "calendar": "data/kline/us_daily_index/spx.parquet",
            "derived_rule": "逐格：该票该日 SEC 无股本记录 → 用「market_cap/快照收盘」反推股数"
                            "（= 今日股本回溯）；这些格子逐格计数，不做整只判定",
        },
        "known_bias": {
            "survivorship": "无退市股清单（免费源不可得，证据见 log/reports/us_delisted_gap.json："
                            "futu 只返在市、tushare 无权限、SEC 只给当前 ticker）→ 历史 topN 只在"
                            "「今天还活着」的票里选，方向已知（回测偏高）、幅度无法量化",
            "derived_shares": f"**有价格的格子**里 {report_derived_share:.1%} 的股本来自「今日股本回溯」"
                              f"（{eff_codes}/{priced_codes} 只在市票至少有一天如此）；"
                              f"落到 topN 成员上的占比见 topn_derived_by_year"
                              f"（2007-2008 为 100%，因 SEC XBRL 强制披露始于 2009）",
            "listing": "未上市年份无价格 → 该票当年不参与排名（不是数据缺失，是它当时不能交易）",
            "calendar_head": "交易日历从 2004 起，但美股不复权日线的实际覆盖起点更晚"
                             f"（{first_priced_year} 年才有成员）→ 之前年份池为空",
        },
    }
    print(f"[us-mv] 日历 {days[0]}~{days[-1]}（{len(days)} 天）× {len(codes)} 只；"
          f"全 SEC {n_sec_only} 只 / 含 derived 日期段 {len(tick_derived)} 只 / 无股本 {len(tick_no_shares)} 只"
          f"（derived 单元 {filled}/{shares_m.size}）", flush=True)
    print(f"[us-mv] ⚠️ 有价格格子里股本 derived 占 {report_derived_share:.1%}"
          f"（{int(derived_eff.sum())}/{int(has_px.sum())}）；topN 成员上的 derived 占比逐年："
          + "、".join(f"{year}:{ratio_value:.0%}" for year, ratio_value in topn_by_year.items()), flush=True)
    if dry_run:
        return FetchResult.done("meta/us_mv_panel", detail={"dry_run": True, **report})
    ensure_dir(os.path.dirname(config.US_MV_PANEL))
    mv.astype("float32").to_parquet(config.US_MV_PANEL)
    save_json(report, config.US_MV_REPORT)
    print(f"[us-mv] 已落盘 {config.US_MV_PANEL}（{mv.shape[0]} 天 × {mv.shape[1]} 只）；"
          f"报告 {config.US_MV_REPORT}", flush=True)
    return FetchResult.done("meta/us_mv_panel", rows=int(mv.shape[0]),
                            detail={"path": config.US_MV_PANEL, "codes": len(codes),
                                    "sec_only": n_sec_only, "has_derived": len(tick_derived),
                                    "no_shares": len(tick_no_shares)})


__all__ = ["build_us_mv"]
