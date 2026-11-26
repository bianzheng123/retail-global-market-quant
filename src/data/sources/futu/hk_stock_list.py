# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/futu/hk_stock_list.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:meta/hk_stock_list

fetch_hk_stock_list：**港股全市场正股清单**（= 港股板块归属的唯一数据真身）。

定位：`data/meta/universe_hk.parquet`（港股 universe，只作面板列定义/数据上界）与
`data/meta/board_pools/hk_{main,gem}.parquet`（快照池）都由本表的 `board` 列派生。

口径：
  · 数据源：富途 `get_stock_basicinfo(Market.HK, SecurityType.STOCK)`（一次返回港股全量正股）；
  · 板块：**主板 / GEM**（与 A 股主板/创业板同构）
      `hk_main` = 主板；`hk_gem` = GEM（创业板）
    判定优先级：① 富途返回的板块字段（若含 `GEM`/`MAIN` 字样，如 `HK_GEM`/`HK_MAINBOARD`）；
                ② 回退到代码段规则 `08xxx` = GEM（`data.contract.board.board_of` 的同一套规则）。
  · 代码口径：富途 `HK.00700` → 落盘 `00700.HK`（tushare 契约，与 A 股 `.SH/.SZ` 同构）；
  · 市值：`get_market_snapshot` 的 `total_market_val`（**港元**，与美股美元口径不同，
    禁止跨市场直接比大小），失败留空不阻断；
  · 快照口径：整表是一次抓取的时间点快照，`snapshot_date` 记录日期。

输出（data/meta/hk_stock_list.parquet，列式 dict）：
  ts_code / name / board / market_cap / snapshot_date / list_date

⚠️ 数据现状（2026-10-29）：本脚本**只落清单**；港股**日线尚未采集**
（`data/kline/hk_daily/` 为空，见 `src/data/sources/futu/hk_kline.py` 骨架）。
在日线补齐前，`hk_*` 板块可用于研究/清单核对，但**不能**进因子筛选与回测。

用法（本模块是库，无命令行入口；手工补数走 `scripts/fetch.py hk-stock-list`）：
  python scripts/fetch.py hk-stock-list                 # 全量清单 + 市值
  python scripts/fetch.py hk-stock-list --no-cap        # 不取市值（快）
  python scripts/fetch.py hk-stock-list --check         # 只打印板块分布，不落盘
  python scripts/fetch.py hk-stock-list --limit 200     # 小样本试跑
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
from data.contract.board import board_of  # noqa: E402
from common.util.io import save_json  # noqa: E402

OUT_PATH = config.HK_STOCK_LIST

FUTU_HOST = config.CFG["futu_host"]
FUTU_PORT = config.CFG["futu_port"]
SNAP_CHUNK = 200
UNKNOWN_NAME = "未知股票"

COLUMNS = ("ts_code", "name", "board", "market_cap", "snapshot_date", "list_date")

#: 富途 `listing_date` 的「无数据」表示（实测老股大量为 1970-01-01 / 空）
_NO_LIST_DATE = ("", "1970-01-01", "1970/01/01", "None", "nan")


def _chunks(items: Any, n: Any) -> Any:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _ts_code_of(futu_code: Any) -> Any:
    """'HK.00700' -> '00700.HK'（项目契约：tushare 风格，数字在前、市场后缀在后）。"""
    code_text = str(futu_code or "")
    return f"{code_text[3:]}.HK" if code_text.startswith("HK.") else code_text


def _board_of(ts_code: Any, raw: Any) -> Any:
    """港股板块：优先富途板块字段，回退代码段规则（08xxx = GEM）。"""
    for key in ("board", "exchange_type", "stock_owner"):
        board_name = str(raw.get(key) or "").upper()
        if "GEM" in board_name:
            return "hk_gem"
        if "MAIN" in board_name:
            return "hk_main"
    return board_of(ts_code)


def load_rows(q: Any) -> Any:
    """全量拉一次港股正股清单，返回 [{ts_code, name, board, list_date}]。

    `list_date`（上市日，YYYYMMDD）来自富途 `listing_date`；`1970-01-01`/空 → None
    （实测缺的都是几十年老股：00002 中电控股 / 00005 汇丰控股；近年 IPO 全覆盖）→
    对 `exclude_new_days` 无实质影响：None 按「老股，不剔除」处理并计数。
    """
    from futu import Market, RET_OK, SecurityType

    ret_code, payload = q.get_stock_basicinfo(Market.HK, SecurityType.STOCK)
    if ret_code != RET_OK:
        raise RuntimeError(f"get_stock_basicinfo(Market.HK) 失败: {payload}")
    rows, skipped = [], 0
    for row_item in payload.to_dict("records"):
        code = _ts_code_of(row_item.get("code"))
        if not code or str(row_item.get("name")) == UNKNOWN_NAME or int(row_item.get("stock_id") or 0) <= 0:
            skipped += 1
            continue
        board = _board_of(code, row_item)
        if board not in ("hk_main", "hk_gem"):
            skipped += 1
            continue
        _ld = str(row_item.get("listing_date") or "").strip()
        rows.append({"ts_code": code, "name": str(row_item.get("name") or ""), "board": board,
                     "list_date": (None if _ld in _NO_LIST_DATE else _ld.replace("-", ""))})
    print(f"[hk-stock-list] 富途返回 {len(payload)} 行，纳入 {len(rows)} 只（跳过 {skipped}）",
          flush=True)
    return rows


def fill_market_caps(q: Any, rows: Any, verbose: Any=True) -> Any:
    """批量补总市值（港元）到 rows 上；失败留 None（不阻断）。"""
    from futu import RET_OK

    codes = [row_item["ts_code"] for row_item in rows]
    caps = {}
    for chunk in _chunks(codes, SNAP_CHUNK):
        ret_code, payload = q.get_market_snapshot(["HK." + code_text.split(".")[0] for code_text in chunk])
        if ret_code != RET_OK:
            print(f"  [warn] get_market_snapshot 失败，本批 {len(chunk)} 只市值留空: "
                  f"{str(payload)[:80]}", flush=True)
            continue
        for row_item in payload.to_dict("records"):
            try:
                caps[_ts_code_of(row_item.get("code"))] = float(row_item.get("total_market_val"))
            except (TypeError, ValueError):
                continue
        if verbose:
            print(f"  市值进度 {min(len(caps), len(codes))}/{len(codes)}", flush=True)
    for row_item in rows:
        row_item["market_cap"] = caps.get(row_item["ts_code"])
    return sum(1 for row_item in rows if row_item["market_cap"])


def build_rec(rows: Any, snapshot_date: Any) -> Any:
    """rows -> 列式 dict（按「板块 + 市值降序」排序，保证落盘可复现）。"""
    rows = sorted(rows, key=lambda row_item: (row_item["board"], -(row_item.get("market_cap") or -1.0), row_item["ts_code"]))
    rec = {code_text: [] for code_text in COLUMNS}
    for row_item in rows:
        rec["ts_code"].append(row_item["ts_code"])
        rec["name"].append(row_item["name"])
        rec["board"].append(row_item["board"])
        rec["market_cap"].append(row_item.get("market_cap"))
        rec["snapshot_date"].append(snapshot_date)
        rec["list_date"].append(row_item.get("list_date"))
    return rec


def fetch_hk_stock_list(*, no_cap: Any=False, limit: Any=0, dry_run: Any=False) -> FetchResult:
    """抓港股全市场正股清单（主板 / GEM）并覆盖落盘。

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
        raise SystemExit("[hk-stock-list] 清单为空：检查 FutuOpenD 是否登录、是否有港股行情权限")

    by_board = {}
    for row_item in rows:
        by_board[row_item["board"]] = by_board.get(row_item["board"], 0) + 1
    print(f"[hk-stock-list] 共 {len(rows)} 只，板块分布 {by_board}，有市值 {n_cap} 只", flush=True)
    if dry_run:
        print(f"   dry-run 样本 {rows[:3]}（未落盘）", flush=True)
        return FetchResult.done("meta/hk_stock_list", detail={"dry_run": True,
                                                             "rows": len(rows)})

    rec = build_rec(rows, snapshot_date)
    save_json(rec, OUT_PATH,
              meta={"source": "futu:get_stock_basicinfo(Market.HK)+get_market_snapshot",
                    "snapshot_date": snapshot_date,
                    "boards": sorted(by_board),
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"[hk-stock-list] 落盘 -> {OUT_PATH}（{len(rows)} 只 / {len(by_board)} 个板块）",
          flush=True)
    return FetchResult.done("meta/hk_stock_list", rows=len(rows),
                            detail={"path": OUT_PATH, "boards": sorted(by_board)})
