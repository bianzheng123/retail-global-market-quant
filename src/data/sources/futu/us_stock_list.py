# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/futu/us_stock_list.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:meta/us_stock_list

fetch_us_stock_list：**美股全市场正股清单**（= 美股唯一板块 `us_all` 的成员真身）。

定位：`data/meta/board_pools/us_all.parquet`（快照池）由本表的 `board` 列派生；
**美股不按交易所切分板块**，`board` 列恒为 `us_all`。`exchange` 列保留，只服务
日线取数前缀映射（`data/sources/akshare/us_kline.py`），**不参与板块判定**。

口径：
  · 数据源：富途 `get_stock_basicinfo(Market.US, SecurityType.STOCK)`（一次调用返回
    全市场正股，实测 2026-10-28 纳指单市场 4,228 只）；ETF/权证/优先股被 SecurityType 过滤；
  · 板块：一律 `us_all`（`data.contract.board.US_BOARDS[0]`），不按交易所筛选、不含 OTC 概念；
  · 代码口径：落盘用 tushare 美股格式 `AAPL`（**无后缀**），与 `data/kline/us_daily/` 一致；
  · 市值：`get_market_snapshot` 的 `total_market_val`（美元），分批 200 只/批，失败留空不阻断
    （板块池按市值排序时缺市值的票排在末尾，不会静默入池首位）；
  · 快照口径：整表是**一次抓取的时间点快照**，`snapshot_date` 列记录日期；没有逐日历史
    （美股没有「逐日成分」概念，历史回测请用日线自带的日期轴）。

输出（data/meta/us_stock_list.parquet，列式 dict）：
  ts_code / name / exchange / board / market_cap / snapshot_date / list_date

用法（本模块是库，无命令行入口；手工补数走 `scripts/fetch.py us-stock-list`）：
  python scripts/fetch.py us-stock-list                    # 全量
  python scripts/fetch.py us-stock-list --no-cap           # 不取市值（快，只落清单）
  python scripts/fetch.py us-stock-list --check            # 只打印统计，不落盘
  python scripts/fetch.py us-stock-list --limit 200        # 小样本试跑

依赖：FutuOpenD 已运行并登录（本模块**必须**联网，无离线模式）。
"""
import os
from typing import Any
import sys
import time

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.sources.fetch_contract import FetchResult, acquire_lock  # noqa: E402
from data.store import paths as config  # noqa: E402
from data.contract.board import US_BOARDS  # noqa: E402
from common.util.io import save_json  # noqa: E402

OUT_PATH = config.US_STOCK_LIST

#: 美股唯一板块（不按交易所切分）
US_BOARD = US_BOARDS[0]

FUTU_HOST = config.CFG["futu_host"]
FUTU_PORT = config.CFG["futu_port"]
SNAP_CHUNK = 200            # 快照接口单批上限（实测 200/批稳定）
UNKNOWN_NAME = "未知股票"

COLUMNS = ("ts_code", "name", "exchange", "board", "market_cap", "snapshot_date",
           "list_date")

#: 富途 `listing_date` 的「无数据」表示（实测老股大量为 1970-01-01 / 空）
_NO_LIST_DATE = ("", "1970-01-01", "1970/01/01", "None", "nan")


def _chunks(items: Any, n: Any) -> Any:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _ts_code_of(futu_code: Any) -> Any:
    """'US.AAPL' -> 'AAPL'（项目契约：美股无后缀）。"""
    code_text = str(futu_code or "")
    return code_text[3:] if code_text.startswith("US.") else code_text


def load_rows(q: Any) -> Any:
    """全量拉一次正股清单，返回 [{ts_code, name, exchange, board, list_date}]（已剔除未知股票）。

    板块恒为 `us_all`（美股不按交易所切分）；`exchange` 只是原始交易所字段，供日线取数映射。
    `list_date`（上市日，YYYYMMDD）来自富途 `listing_date`；**`1970-01-01`/空 → None**。
    实测口径（2026-11-11，13091 行）：近年 IPO 全覆盖（ARM/RDDT/CRWV/TEM/ALAB/FIG 都有），
    缺的都是几十年老股（JPM/JNJ/AVGO/LLY 等）→ 对 `exclude_new_days`（只关心「是不是刚上市」）
    没有实质影响：None 一律按「老股，不剔除」处理，并在日志里报未知条数。
    """
    from futu import Market, RET_OK, SecurityType

    ret_code, payload = q.get_stock_basicinfo(Market.US, SecurityType.STOCK)
    if ret_code != RET_OK:
        raise RuntimeError(f"get_stock_basicinfo(Market.US) 失败: {payload}")
    rows, skipped = [], {"unknown": 0}
    for row_item in payload.to_dict("records"):
        code = _ts_code_of(row_item.get("code"))
        exch = str(row_item.get("exchange_type") or "").strip().upper()
        if not code or str(row_item.get("name")) == UNKNOWN_NAME or int(row_item.get("stock_id") or 0) <= 0:
            skipped["unknown"] += 1
            continue
        _ld = str(row_item.get("listing_date") or "").strip()
        rows.append({"ts_code": code, "name": str(row_item.get("name") or ""),
                     "exchange": exch, "board": US_BOARD,
                     "list_date": (None if _ld in _NO_LIST_DATE else _ld.replace("-", ""))})
    print(f"[us-stock-list] 富途返回 {len(payload)} 行，纳入 {len(rows)} 只"
          f"（板块 {US_BOARD}；跳过 {skipped}）", flush=True)
    return rows


def fill_market_caps(q: Any, rows: Any, verbose: Any=True) -> Any:
    """批量补总市值（美元）到 rows 上；失败留 None（不阻断）。

    快照接口限频「每 30 秒最多 60 次」，与历史 K 线共用同一对参数
    （`config/data/fetch.yaml` → `CFG["futu_rate_limit"]` / `futu_rate_window`，留余量 55/30s）；
    不分批限速时全市场清单（约 1.3 万只 = 66 批）会连续超限、市值整片留空。
    """
    from futu import RET_OK          # 2026-11-09：此前只在 load_rows 里 import，这里漏了 → NameError

    from data.sources.ratelimit import RateLimiter
    from data.store import paths as config

    limiter = RateLimiter(config.CFG["futu_rate_limit"], config.CFG["futu_rate_window"])
    codes = [row_item["ts_code"] for row_item in rows]
    caps = {}
    failed_batches, failed_sample = 0, ""
    for chunk in _chunks(codes, SNAP_CHUNK):
        limiter.wait()
        ret_code, payload = q.get_market_snapshot(["US." + code_text for code_text in chunk])
        if ret_code != RET_OK:
            # 常见原因：批内含 OTC 等富途不提供快照的标的 → 整批拒（其余票市值一并留空）。
            # 美股池排名读 `meta/us_mv_panel`（SEC 股本 × 收盘），不依赖本列，故不阻断、
            # 也不逐批刷屏（全市场清单约 66 批，逐条打印会淹没日志）。
            failed_batches += 1
            failed_sample = failed_sample or str(payload)[:80]
            continue
        for row_item in payload.to_dict("records"):
            try:
                caps[_ts_code_of(row_item.get("code"))] = float(row_item.get("total_market_val"))
            except (TypeError, ValueError):
                continue
        if verbose:
            print(f"  市值进度 {min(len(caps), len(codes))}/{len(codes)}", flush=True)
    if failed_batches:
        print(f"  [warn] {failed_batches} 批快照失败（批内含不可快照标的，市值留空）："
              f"{failed_sample}；美股排名读 meta/us_mv_panel，不依赖该列", flush=True)
    for row_item in rows:
        row_item["market_cap"] = caps.get(row_item["ts_code"])
    return sum(1 for row_item in rows if row_item["market_cap"])


def build_rec(rows: Any, snapshot_date: Any) -> Any:
    """rows -> 列式 dict（按市值降序 + 代码排序，保证落盘可复现）。"""
    rows = sorted(rows, key=lambda row_item: (-(row_item.get("market_cap") or -1.0), row_item["ts_code"]))
    rec = {code_text: [] for code_text in COLUMNS}
    for row_item in rows:
        rec["ts_code"].append(row_item["ts_code"])
        rec["name"].append(row_item["name"])
        rec["exchange"].append(row_item["exchange"])
        rec["board"].append(row_item["board"])
        rec["market_cap"].append(row_item.get("market_cap"))
        rec["snapshot_date"].append(snapshot_date)
        rec["list_date"].append(row_item.get("list_date"))
    return rec


def fetch_us_stock_list(*, no_cap: Any=False, limit: Any=0,
                        dry_run: Any=False) -> FetchResult:
    """抓美股全市场正股清单（`us_all` 成员真身）并覆盖落盘。

    `limit` = 只取前 N 只（小样本）；`dry_run=True` = 打印样本不落盘（原 `--check` 的功能版）。
    2026-11-12 起返回 `FetchResult`（`data.sources.fetch_contract` 契约）。
    """
    from futu import OpenQuoteContext


    snapshot_date = time.strftime("%Y-%m-%d")
    q = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
    try:
        rows = load_rows(q)
        if limit:
            rows = rows[:limit]
        n_cap = 0
        if not no_cap and rows:
            n_cap = fill_market_caps(q, rows)
    finally:
        q.close()

    if not rows:
        raise SystemExit("[us-stock-list] 清单为空：检查 FutuOpenD 是否登录、富途是否返回正股")

    print(f"[us-stock-list] 共 {len(rows)} 只（板块 {US_BOARD}），有市值 {n_cap} 只", flush=True)
    if dry_run:
        print(f"   dry-run 样本 {rows[:3]}（未落盘）", flush=True)
        return FetchResult.done("meta/us_stock_list", detail={"dry_run": True,
                                                             "rows": len(rows)})

    rec = build_rec(rows, snapshot_date)
    save_json(rec, OUT_PATH,
              meta={"source": "futu:get_stock_basicinfo(Market.US)+get_market_snapshot",
                    "snapshot_date": snapshot_date,
                    "board": US_BOARD,
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"[us-stock-list] 落盘 -> {OUT_PATH}（{len(rows)} 只 / 板块 {US_BOARD}）",
          flush=True)
    return FetchResult.done("meta/us_stock_list", rows=len(rows),
                            detail={"path": OUT_PATH, "board": US_BOARD})
