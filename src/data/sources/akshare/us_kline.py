# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/akshare/us_kline.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：与新浪共用 `kline/us_daily/raw`、`hfq`、`us_kline_fail`；
   落盘器是 `data/sources/sina/us_kline.py::fetch_kline`，本模块只提供「按票取行」）

美股日线**第二源**（东方财富 `push2his`，经 akshare `stock_us_hist`）。

## 为什么需要它（2026-11-10 事故）

美股定时器在美东 16:00（北京 05:00）**收盘那一刻**起跑，主源（新浪）的当日日线还没发布：
实测 2026-11-10 05:00:45 落盘的 `raw/AAPL.parquet` 末行仍是 `20261106`（周五），
而 20:11 美东（= 09:11 北京）同一接口已能取到 `2026-11-09`（收 350.69）。
单一数据源 = 单点故障，所以补一个**独立后端**：主源未发布/不可用时由它接管。

选源逻辑不在本模块：`data/sources/us_kline_router.py` 负责「探针 → 选源 → 必要时等发布」；
本模块只回答「给我这只票的全历史不复权日线」。

## 口径

| 项 | 口径 |
|---|---|
| 数据源 | 东方财富 K 线接口 `push2his.eastmoney.com/api/qt/stock/kline/get`（akshare `stock_us_hist` 封装） |
| 证券代码 | 必须带市场前缀：`105.`=NASDAQ / `106.`=NYSE / `107.`=AMEX。本项目用 `data/meta/us_stock_list.parquet` 的 `exchange` 列映射（**仅取数前缀，不是板块划分**）；首前缀失败再依次试另外两个（兜住元数据错标，如 `ET` 标 US_AMEX 实为 NYSE 时也能取到） |
| 行格式 | 归一成与新浪**完全同形**的 `{d, o, h, l, c, v, a}`，直接复用 `adapter.from_sina_us_daily` 的契约转换（`v`=股、`a`=美元，单位与新浪一致，**不换算**） |
| 实测 | 2026-11-10 09:20 北京：`105.AAPL` 4,945 行（2007-03-19 起，末行 2026-11-09）、单只 ~0.2s；`106.JNJ` / `106.BLK` 同形态；`107.ET` / `106.BRK.B` 取不到（东财代码口径不同）→ 记失败，不猜 |
| 复权 | **不做**。hfq 仍由本地 `raw × adj_factor`（富途 `get_rehab`）计算，与 raw 来源无关 |
| 历史起点 | `config.CFG["us_start"]`（2007-03-19）；比新浪短（新浪 AAPL 从 1984），但 2010 起口径一致 |

## ⚠️ 已知边界

- **非官方 API**：akshare 直连东财公开页，字段名随版本变动；解析失败必须明确报错并列出实际列名（不静默返回空）。
- 代码前缀缺失（`BRK.B` 这类带点票）东财口径不同，取不到就记进 `us_kline_fail`，**不要用别名猜**（猜错会把别家公司的价格写成这只票）。
- `stock_us_spot_em()`（全表 13,897 行）实测耗时 **149 秒**且带 tqdm 进度条 → **不要**用它建代码映射；
  单只 `stock_us_hist` 只要 0.2s，按 meta 的 exchange 映射即可。

用法（库模块，无 CLI）：`data/sources/us_kline_router.py` 在选源判定为 `em` 时调用 `fetch_merged`。
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.store import paths as config  # noqa: E402
from common.util.io import load_json  # noqa: E402

#: exchange（`data/meta/us_*.parquet::exchange`）→ 东财 secid 前缀。
#: ⚠️ 这是**取数前缀映射**，不是板块划分（美股板块只有 `us_all` 一块）。
PREFIX_BY_EXCHANGE: Dict[str, str] = {
    "US_NASDAQ": "105",
    "US_NYSE": "106",
    "US_AMEX": "107",
}
#: 首前缀失败时依次重试的前缀（覆盖元数据 exchange 错标；最多 2 次额外请求）
ALL_PREFIXES = ("105", "106", "107")

#: 东财返回列（2026-11-10 实测）；换成别的列名就报错，不猜
COL_DATE = "日期"
COL_OPEN = "开盘"
COL_HIGH = "最高"
COL_LOW = "最低"
COL_CLOSE = "收盘"
COL_VOL = "成交量"
COL_AMOUNT = "成交额"
REQUIRED_COLS = (COL_DATE, COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE, COL_VOL, COL_AMOUNT)

SINCE = config.CFG["us_start"].replace("-", "")       # 20070319
#: 单只请求的重试次数与退避（与新浪同量级；东财对连续请求较宽容）
RETRY = 1
SLEEP = 2.0

_exchange_cache: Optional[Dict[str, str]] = None


# --------------------------------------------------------------------------- #
# 代码映射
# --------------------------------------------------------------------------- #
def exchange_map() -> Dict[str, str]:
    """`ts_code -> exchange`（来自 `us_stock_list`；进程内缓存一次）。"""
    global _exchange_cache
    if _exchange_cache is not None:
        return _exchange_cache
    out: Dict[str, str] = {}
    for path in (getattr(config, "US_STOCK_LIST", None),):
        if not path:
            continue
        rec = load_json(path, None) or {}
        codes = rec.get("ts_code") or []
        exs = rec.get("exchange") or []
        for code_text, e in zip(codes, exs):
            if code_text and e and str(code_text) not in out:
                out[str(code_text)] = str(e)
    _exchange_cache = out
    return out


def secid_candidates(code: str) -> List[str]:
    """该票的东财 secid 候选（首选项在前）：`['105.AAPL', '106.AAPL', '107.AAPL']`。"""
    code = str(code).strip().upper()
    first = PREFIX_BY_EXCHANGE.get(exchange_map().get(code, ""), "")
    order = ([first] if first else []) + [prefix_part for prefix_part in ALL_PREFIXES if prefix_part != first]
    return [f"{prefix_part}.{code}" for prefix_part in order]


# --------------------------------------------------------------------------- #
# 取数
# --------------------------------------------------------------------------- #
def _rows_from_df(api_frame: Any) -> List[dict]:
    """akshare DataFrame → 新浪同形行列表 `{d,o,h,l,c,v,a}`。"""
    miss = [code_text for code_text in REQUIRED_COLS if code_text not in api_frame.columns]
    if miss:
        raise RuntimeError(f"东财美股日线缺列 {miss}（实际列：{list(api_frame.columns)}）")
    out: List[dict] = []
    for row_item in api_frame.to_dict("records"):
        day_text = str(row_item.get(COL_DATE) or "")[:10]
        if len(day_text) != 10:
            continue
        out.append({
            "d": day_text,
            "o": row_item.get(COL_OPEN),
            "h": row_item.get(COL_HIGH),
            "l": row_item.get(COL_LOW),
            "c": row_item.get(COL_CLOSE),
            "v": row_item.get(COL_VOL),
            "a": row_item.get(COL_AMOUNT),
        })
    return out


def fetch_rows(secid: str, *, since: str = SINCE, end: str = "") -> List[dict]:
    """单只 secid 的全历史不复权日线（行列表，升序）；失败重试后抛异常。"""
    import akshare as ak

    end = end or time.strftime("%Y%m%d")
    last: Optional[Exception] = None
    for i in range(RETRY + 1):
        try:
            api_frame = ak.stock_us_hist(symbol=secid, period="daily", start_date=since,
                                  end_date=end, adjust="")
            if api_frame is None or len(api_frame) == 0:
                raise RuntimeError("东财返回 0 行")
            return _rows_from_df(api_frame)
        except Exception as e:               # noqa: BLE001
            last = e
            if i < RETRY:
                time.sleep(SLEEP)
    raise RuntimeError(f"东财请求失败({secid}): {last}")


def fetch_merged(code: str) -> List[dict]:
    """与 `sina.us_kline.fetch_merged` 同签名：按候选前缀依次尝试，返回首份非空行列表。

    全部前缀都失败才抛异常（异常文本带上试过的 secid，便于在 fail 报告里定位）。
    """
    errs: List[str] = []
    for secid in secid_candidates(code):
        try:
            rows = fetch_rows(secid)
        except Exception as e:               # noqa: BLE001
            errs.append(f"{secid}: {e}")
            continue
        if rows:
            return rows
        errs.append(f"{secid}: 0 行")
    raise RuntimeError("东财全部前缀失败 → " + " | ".join(errs))


def latest_day(code: str) -> str:
    """探针：该票在东财的**末行交易日**（`YYYYMMDD`；取不到返回空串，不抛异常）。

    只请求最近 `PROBE_DAYS` 天（探针只要「有没有推进到某一天」，不需要全历史）。
    """
    from datetime import date, timedelta

    since = (date.today() - timedelta(days=PROBE_DAYS)).strftime("%Y%m%d")
    try:
        rows = fetch_rows(secid_candidates(code)[0], since=since)
    except Exception:                        # noqa: BLE001  探针失败 = 该源未就绪
        return ""
    return str(rows[-1]["d"]).replace("-", "") if rows else ""


#: 探针回看天数（20 = 覆盖长周末 + 连续节假日，仍只要 15 根左右的 bar）
PROBE_DAYS = 20


__all__ = [
    "ALL_PREFIXES", "PREFIX_BY_EXCHANGE", "PROBE_DAYS", "REQUIRED_COLS", "SINCE",
    "exchange_map", "fetch_merged", "fetch_rows", "latest_day", "secid_candidates",
]
