# -*- coding: utf-8 -*-
"""美股**抓数名单**（市值前 N）—— 2026-11-12 取代旧的「美股指数成分池 / 原语成员表」。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/futu/us_pool.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:meta/us_pool_codes

## 为什么改成「市值前 N」

美股财报线（`src/equity_selection/earnings_event/`）的选股范围从「指数成分」改为
**按总市值取前 N 只**（2026-11-12 用户决议），因此不再需要标普500/纳指30 的成分抓取，
也不再需要「指数原语成员表」（`us_index_primitives.parquet` 已下线）。

## 怎么来（纯离线，不联网）

读 `data/meta/us_stock_list.parquet`（futu 美股全市场清单，含 `market_cap` 快照），
按 `market_cap` 降序取前 `N`（`config.CFG["us_top_n"]`，当前 600），写
`data/meta/us_pool_codes.parquet`：

    ts_code / name / exchange / market_cap / snapshot_date

**这份名单同时是美股日线（raw/hfq/adj）与财报事件的默认取数范围**（`sina/us_kline.py`、
`futu/us_kline.py`、`futu/us_earnings.py` 的 `MEMBERS_PATH`）。

## ⚠️ 时点口径（必须在报告里披露）

`market_cap` 是**单行快照**（`snapshot_date`），不是逐日市值。用它定名单 =
「以快照日的市值排名选股」，回测起点早于快照日时**含市值前视**；
`equity_candidates.build_pool` 会打印同一告警。

## 名单口径（2026-11-12 起：历史 topN 并集）

有 `meta/us_mv_panel`（SEC 股本 × 不复权收盘的逐日市值）时，名单 =
**历史每日 topN 的并集 ∪ 最新一日 topN**。为什么取并集：回测里「当年在前 600、今天掉出」的票
如果没有行情/事件，池里有票也永远不交易（静默漏单）。面板缺失时才退回「今日快照 topN」。

## 用法

    python scripts/fetch.py us-pool                 # 重建名单（按上面的口径）
    python scripts/fetch.py us-pool --top-n 800     # 改规模（临时）
    python scripts/fetch.py us-pool --check         # 只打印，不落盘
"""
from __future__ import annotations

import os
from typing import Any
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import time

import numpy as np
import pandas as pd

from data.sources.fetch_contract import FetchResult
from data.store import paths as config
from common.util.io import ensure_dir, load_json, save_json

#: 落盘列（下游按列名取值）
POOL_COLS = ("ts_code", "name", "exchange", "market_cap", "snapshot_date")


def _panel_codes(n: int) -> tuple:
    """从逐日市值面板取「历史每日 topN 并集 ∪ 最新一日 topN」→ `(codes, info)`。"""
    panel_path = getattr(config, "US_MV_PANEL", "")
    if not panel_path or not os.path.exists(panel_path):
        return [], {}
    panel_df = pd.read_parquet(panel_path)
    if panel_df.empty:
        return [], {}
    cols = [str(column_name) for column_name in panel_df.columns]
    vals = panel_df.to_numpy(dtype="float64")
    union = set()
    for i in range(vals.shape[0]):
        row = vals[i]
        ok = np.isfinite(row) & (row > 0)
        row_indexes = np.flatnonzero(ok)
        if len(row_indexes) > n:
            row_indexes = row_indexes[np.argsort(-row[row_indexes], kind="mergesort")[:n]]
        union.update(cols[j] for j in row_indexes)
    last = vals[-1]
    ok = np.isfinite(last) & (last > 0)
    row_indexes = np.flatnonzero(ok)
    if len(row_indexes) > n:
        row_indexes = row_indexes[np.argsort(-last[row_indexes], kind="mergesort")[:n]]
    cur = {cols[j] for j in row_indexes}
    return sorted(union | cur), {"n_union": len(union | cur), "n_current_top": len(cur),
                                 "panel": [str(panel_df.index[0]), str(panel_df.index[-1]), int(len(panel_df))]}


def _top_n(top_n: Any=None) -> int:
    """名单规模：显式参数 > `config.CFG["us_top_n"]`；必须为正。"""
    n = int(config.CFG["us_top_n"] if top_n is None else top_n)
    if n <= 0:
        raise SystemExit(f"[us-pool] top_n 必须为正整数，当前 {n!r}")
    return n


def build_pool_codes(*, top_n: Any=None, dry_run: Any=False) -> FetchResult:
    """按 `us_stock_list` 的市值快照取前 N 只 → `data/meta/us_pool_codes.parquet`。

    不做联网校验、不剔除板块（市值前 600 自然只落在 NASDAQ/NYSE 主板）；
    已退市标记不在清单里（`us_stock_list` 由 futu 正股清单派生，退市票不在其中）。
    """
    n = _top_n(top_n)
    codes_panel, info = _panel_codes(n)
    if codes_panel:
        rec = {column_name: [] for column_name in POOL_COLS}
        rows = []
        caps = {}
        src = load_json(config.US_STOCK_LIST, None) or {}
        for column_name, cap, nm, ex, sd in zip(src.get("ts_code") or [], src.get("market_cap") or [],
                                      src.get("name") or [], src.get("exchange") or [],
                                      src.get("snapshot_date") or []):
            caps[str(column_name)] = (nm, ex, sd, cap)
        for column_name in codes_panel:
            nm, ex, sd, cap = caps.get(column_name, (None, None, None, None))
            rows.append({"ts_code": column_name, "name": nm, "exchange": ex,
                         "market_cap": cap, "snapshot_date": sd})
        rec = {k: [row_item[k] for row_item in rows] for k in POOL_COLS}
        print(f"[us-pool] 面板口径：历史每日 top{n} 并集 ∪ 当前 top{n} = {len(codes_panel)} 只"
              f"（当前 top{n} {info['n_current_top']} 只；面板 {info['panel'][0]}~{info['panel'][1]}）",
              flush=True)
        if dry_run:
            return FetchResult.done("meta/us_pool_codes", detail={"dry_run": True, **info,
                                                                  "rows": len(codes_panel)})
        ensure_dir(os.path.dirname(config.US_POOL_CODES))
        save_json(rec, config.US_POOL_CODES,
                  meta={"ts_code": "US_POOL_CODES",
                        "source": f"us_mv_panel 每日 top{n} 并集（{info['panel'][0]}~{info['panel'][1]}）",
                        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        print(f"[us-pool] 已落盘 -> {config.US_POOL_CODES}", flush=True)
        return FetchResult.done("meta/us_pool_codes", rows=len(codes_panel),
                                detail={"path": config.US_POOL_CODES, **info})
    src = load_json(config.US_STOCK_LIST, None)
    if not src or not src.get("ts_code"):
        raise SystemExit(
            f"[us-pool] 缺美股清单 {config.US_STOCK_LIST}\n"
            "  先跑：python scripts/fetch.py us-stock-list")

    codes = [str(column_name) for column_name in src["ts_code"]]
    names = list(src.get("name") or [None] * len(codes))
    exchanges = list(src.get("exchange") or [None] * len(codes))
    caps = list(src.get("market_cap") or [None] * len(codes))
    snap = list(src.get("snapshot_date") or [None] * len(codes))

    rows = []
    for i, code in enumerate(codes):
        cap = caps[i] if i < len(caps) else None
        try:
            cap_f = float(cap)
        except (TypeError, ValueError):
            continue
        if not (cap_f > 0):
            continue
        rows.append({
            "ts_code": code,
            "name": names[i] if i < len(names) else None,
            "exchange": exchanges[i] if i < len(exchanges) else None,
            "market_cap": cap_f,
            "snapshot_date": snap[i] if i < len(snap) else None,
        })
    if len(rows) < n:
        print(f"[us-pool] ⚠️ 有效市值只有 {len(rows)} 只 < 目标 {n}（清单 {len(codes)} 行）", flush=True)
    picked = sorted(rows, key=lambda row_item: (-row_item["market_cap"], row_item["ts_code"]))[:n]

    rec = {column_name: [row_item[column_name] for row_item in picked] for column_name in POOL_COLS}
    exchanges_count = {}
    for row_item in picked:
        exchanges_count[str(row_item["exchange"])] = exchanges_count.get(str(row_item["exchange"]), 0) + 1
    print(f"[us-pool] 市值前 {len(picked)} 只（清单 {len(codes)} 行，"
          f"快照日 {sorted({str(row_item['snapshot_date']) for row_item in picked})}，交易所 {exchanges_count}）",
          flush=True)
    if not picked:
        raise SystemExit("[us-pool] 空名单，拒绝落盘（检查 us_stock_list 的 market_cap）")
    if dry_run:
        print(f"[us-pool] dry-run 样本（前 10）：{rec['ts_code'][:10]}（未落盘）", flush=True)
        return FetchResult.done("meta/us_pool_codes", detail={"dry_run": True, "rows": len(picked)})

    ensure_dir(os.path.dirname(config.US_POOL_CODES))
    save_json(rec, config.US_POOL_CODES,
              meta={"ts_code": "US_POOL_CODES",
                    "source": f"derive:us_stock_list(market_cap desc, top {len(picked)})",
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"[us-pool] 已落盘 -> {config.US_POOL_CODES}", flush=True)
    return FetchResult.done("meta/us_pool_codes", rows=len(picked),
                            detail={"path": config.US_POOL_CODES, "top_n": n})


__all__ = ["POOL_COLS", "build_pool_codes"]
