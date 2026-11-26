# -*- coding: utf-8 -*-
"""data.universe：**年度候选股票集合**——行情仓库的唯一主轴。

📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/universe_panel.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:meta/universe_by_year

## 为什么要它（2026-11-09，用户口径）

原来的建库顺序是"各字段各自决定存哪些列"：某票某日有 `daily_basic` 就在估值表里建一列，
没有就不建；`status` 又并入了历史并集。结果**同一年里同一只票在不同表中地位不同**：

| 字段 | 2026 片列数 |
|---|---|
| `raw_vol`/`raw_close`/`hfq_close`/`adj_factor` | 5602 |
| `mv_total_mv`/`mv_circ_mv` | 4779 |
| `pe_ttm` | 4760 |
| `status` | 5861 |

正确口径是「**先有候选股，再有它的属性**」：先确定该年在市候选，再由它决定所有字段存哪些列；
某字段缺数据就留空值（NaN / 未知位），**不是整列消失**。

## 候选集合的定义（唯一一条）

    universe_year(y) = 该年 `raw_vol` 至少有一天非空的票

这条定义天然满足三条边界，不需要再按 `delist_date` 过滤列：

| 场景 | 结果 | 原因 |
|---|---|---|
| 当年退市的票 | **保留在当年** | 当年有 bar（退市日之前都在交易） |
| 往年已退市的票 | 当年**不出现** | 当年没有 bar |
| 新上市的票 | 当年**进入** | 首次有 bar 的那一年 |

> 与抓取侧的区别：抓取候选用的是 `delist_date < 目标交易日`（未来不会有新 bar，不必发请求）；
> 那是"要不要抓"，这里是"当年存不存这一列"，两者不冲突。

## 写入列轴：`column_axis(year, market, boards)`（2026-11-15 用户口径）

`universe_year` 回答的是「该年**有哪些票**」（全市场名义上界）；但**写盘列轴**还要再按
策略候选池声明的板块收窄一次，否则「策略只选主板+创业板」而宽表里躺着科创/北交的列：

    column_axis(y, "cn", ("cn_main", "cn_gem")) = universe_year(y) ∩ 板块成员

- 板块判定只用 `data.contract.board::board_filter`（纯代码规则，零 IO）——`src/data/` 不得
  import `src/equity_candidates/`（`scripts/smoke.py` 第 19 项），所以板块只能由**编排层
  传下来的 `boards`** 给出，不能在本层读 `stock_list` 或池定义；
- `boards` 为空 = 不裁（手工全量路径）；美股板块需交易所字段 → 显式 SystemExit；
- 三个消费方（`wide_store` 写盘 / `wide_verify` 列一致 / `dataset_status` 状态列）必须
  走同一个函数，否则「同年同列集」的断言会各自解释一套口径。

## 物化缓存

- `data/meta/universe_by_year.parquet`（`year, ts_code`）+ `data/meta/universe_by_year/<year>.json`
  （`n` / `codes_hash` / `built_at`）；
- `rebuild()` 从 `raw_vol` 年片 **schema** 重建（不读数据本体，单年毫秒级）；
- 读不到缓存时 `universe_year()` 直接回落到 schema，**不会因缓存缺失而卡住写盘**；
- 宽表被**一次性剪列**（`wide_store.prune_columns`）后必须 `rebuild()`，否则缓存仍报旧列集，
  `wide_verify` 的「列一致」会立刻判红。
"""
import hashlib
import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

import pyarrow.parquet as pq

from data.store import paths as config, wide_meta

#: 物化缓存文件名（`data/meta/` 下；**按市场分文件**，见 `_suffix`）
CACHE_NAME = "universe_by_year.parquet"
META_DIR_NAME = "universe_by_year"


def _suffix(market: str) -> str:
    """市场后缀：A 股沿用历史文件名（无后缀），其它市场加 `_<market>`。

    2026-11-10 修：此前 `_cache_path()` / `_meta_path()` **不带市场**，所有市场共用
    `data/meta/universe_by_year.parquet`。US 侧 `universe_year(y, "us")` 于是读到 A 股代码，
    而 `wide_store.append_wide` 用它当「当年列集合」→ 美股分片被整片裁剪成 A 股列。
    实测事故：2026-11-10 09:35 美股同步把 `us_daily/raw_close/incremental/2026.parquet`
    的 1637 列（美股）换成 5602 列（A 股代码），有值列全丢。
    """
    market_name = str(market or "cn").strip().lower()
    return "" if market_name == "cn" else f"_{market_name}"


def _cache_path(market: str = "cn") -> str:
    return os.path.join(config.META, f"universe_by_year{_suffix(market)}.parquet")


def _meta_path(year: str, market: str = "cn") -> str:
    return os.path.join(config.META, f"{META_DIR_NAME}{_suffix(market)}", f"{year}.json")


def codes_hash(codes: Sequence[str]) -> str:
    """列集合指纹（升序拼接后取 sha256 前 16 位）——用来断言"同年同列集"。"""
    h = hashlib.sha256()
    for code_text in sorted(str(raw_item) for raw_item in codes):
        h.update(code_text.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _years_of(market: str) -> List[str]:
    years = list(wide_meta.frozen_years(market, "raw_vol"))
    inc = wide_meta.incremental_year(market, "raw_vol")
    if inc:
        years.append(inc)
    return sorted(set(years))


def from_shard(year: str, market: str = "cn") -> List[str]:
    """直接从 `raw_vol` 年片 **schema** 取候选（不读数据）。缺片返回空列表。"""
    path = wide_meta.shard_exists(market, "raw_vol", str(year))
    if not path:
        return []
    try:
        names = pq.ParquetFile(path).schema.names
    except Exception:                       # noqa: BLE001  坏片不阻断写盘
        return []
    return sorted(str(n) for n in names if not str(n).startswith("__"))


@lru_cache(maxsize=8)
def _load_cache(_mtime: float, market: str) -> Dict[str, List[str]]:
    """从物化缓存读全部年份（`_mtime` 只作缓存键，变了自然失效；**按市场分文件**）。"""
    path = _cache_path(market)
    if not os.path.exists(path):
        return {}
    try:
        tb = pq.read_table(path)
    except Exception:                       # noqa: BLE001
        return {}
    if "year" not in tb.column_names or "ts_code" not in tb.column_names:
        return {}
    out: Dict[str, List[str]] = {}
    for year_text, code_text in zip(tb.column("year").to_pylist(), tb.column("ts_code").to_pylist()):
        out.setdefault(str(year_text), []).append(str(code_text))
    return {year_text: sorted(value) for year_text, value in out.items()}


def cached(market: str = "cn") -> Dict[str, List[str]]:
    path = _cache_path(market)
    mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
    return _load_cache(mtime, market)


def universe_year(year: str, market: str = "cn") -> List[str]:
    """该年候选股票集合（升序）。缓存缺失时回落到 `raw_vol` 片 schema。"""
    year = str(year)
    hit = cached(market).get(year)
    if hit:
        return hit
    return from_shard(year, market)


def column_axis(year: str, market: str = "cn", boards: Any=None) -> List[str]:
    """该年**写入列轴** = `universe_year(year)` ∩ 板块成员（`boards` 为空 = 不裁）。

    为什么需要（2026-11-15 用户口径）：策略候选池只声明了 `boards: [main, gem]`，但宽表列轴
    此前一律取 `universe_year`（= 全市场，含科创/北交）→ 写盘范围与策略范围不一致，
    日志里看不出差异（只有一个 5602 的列数）。列轴因此必须由**编排层传下来的 `boards`** 派生。

    为什么不在本层读 `stock_list` / 池定义：`src/data/` 不得 import `src/equity_candidates/`
    （`scripts/smoke.py` 第 19 项）。板块判定只用 `data.contract.board` 的**纯代码规则**
    （`board_filter`，零 IO）：A 股 / 港股可判；美股单板块 `us_all` 但列轴来自
    `meta/us_mv_panel` / 清单快照、不由「A 股年度列集」裁剪 → 显式 SystemExit
    （当前没有任何 us 步骤传 `boards`）。
    """
    codes = universe_year(year, market)
    if not boards:
        return codes
    from data.contract import board as board_mod

    mkt = board_mod.market_key(market)
    bl = board_mod.normalize_boards(boards)
    bad = [b for b in bl if board_mod.BOARD_MARKET.get(b) != mkt]
    if bad:
        raise SystemExit(
            f"[universe-panel] 板块 {bad} 不属于 market={mkt!r}：一个市场的列轴只能用本市场板块"
            f"（可选 {list(board_mod.MARKET_BOARDS[mkt])}）")
    if mkt == "us":
        raise SystemExit(
            f"[universe-panel] 美股板块 {list(bl)} 的列轴不按板块裁"
            f"（美股只有 us_all 一块，列轴来自 meta/us_mv_panel / 清单快照）：请勿给美股步骤传 boards")
    pred = board_mod.board_filter(bl)
    return [code_text for code_text in codes if pred(code_text)]


def all_years(market: str = "cn") -> List[str]:
    return _years_of(market)


def rebuild(market: str = "cn", years: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """从 `raw_vol` 各年片重建候选缓存；返回 `{年: 票数}`。幂等。"""
    import pandas as pd

    years = [str(year_text) for year_text in (years or _years_of(market))]
    rows, counts = [], {}
    for year_text in years:
        codes = from_shard(year_text, market)
        if not codes:
            continue
        counts[year_text] = len(codes)
        rows.extend({"year": year_text, "ts_code": code_text} for code_text in codes)
        os.makedirs(os.path.dirname(_meta_path(year_text, market)), exist_ok=True)
        with open(_meta_path(year_text, market), "w", encoding="utf-8") as file_handle:
            json.dump({"year": year_text, "n": len(codes), "codes_hash": codes_hash(codes),
                       "built_at": pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S")},
                      file_handle, ensure_ascii=False, indent=1)
    if rows:
        os.makedirs(config.META, exist_ok=True)
        temp_path = _cache_path(market) + ".tmp"
        pd.DataFrame(rows).to_parquet(temp_path, index=False, compression="zstd")
        os.replace(temp_path, _cache_path(market))
    _load_cache.cache_clear()
    return counts


__all__ = ["CACHE_NAME", "META_DIR_NAME", "codes_hash", "from_shard", "cached",
           "universe_year", "column_axis", "all_years", "rebuild"]
