# -*- coding: utf-8 -*-
"""data.store.wide_meta：行情宽表分片的**元数据真身**（三层 + 写入流水 + 年度翻篇）。

📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/wide_meta.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/ashare_daily

## 为什么有它（2026-11-09）

宽表从「派生缓存」升格为**行情唯一存储形态**，落点是
`data/kline/<market>_daily/<field>/<year>.parquet`（历史冻结）+ `.../incremental/<year>.parquet`（当年可变）。
一旦宽表成了真相，就必须能自证四件事，否则没人敢删按票文件：

1. **我是谁**：这个分片是哪年、哪些股票、多少行、首末交易日；
2. **我没被动过**：冻结片写入后内容哈希不再变化（变了就是「有人改历史」）；
3. **我今天写进去了什么**：增量片每次写入的 before/after（可审计、可回滚定位）；
4. **我什么时候翻篇**：跨年时把增量片冻结、开新的增量片（原子三步）。

对应本模块的四组能力：读/写分片伴随文件（sidecar）、刷新字段级与市场级索引、
追加写入流水、执行年度翻篇。

## 三层元数据（体积与写入频率都是设计目标）

| 层 | 文件 | 频率 | 体积 |
|---|---|---|---|
| 市场级索引 | `<market>_daily/_meta.json` | 每天 1 次 | ≤50KB |
| 字段级索引 | `<field>/_index.json` | 每天 1 次（只改增量段） | 2~5KB |
| 分片 sidecar | `<field>/<year>.meta.json`（冻结）/ `<field>/incremental/<year>.meta.json`（增量） | 冻结片只写一次 | 60~70KB/年 |
| 写入流水 | `<field>/incremental/<year>.writes.jsonl` | 每次写 1 行 | 几 KB/年 |

**刻意不存**：完整交易日列表（只存 `first_day/last_day/rows/days_hash`）、格子明细、
修改前后全量快照（只留 `sha_before/sha_after`）——这些要么能从 parquet 读出来、要么存了也必然与
物理文件不一致。

## 指纹口径

- `codes_hash`：列集合指纹 = `sha1("\\n".join(sorted(codes)))`，用于「出现新股票」判定与冻结片防篡改；
- `days_hash`：交易日序列指纹，同上；
- `file_sha256`：文件内容哈希，**只在迁移/全量校验时重算**（日常比对元数据里记录的旧值即可）；
- `universe_codes_hash`：全历史累计并集指纹，判断「是否新增股票」只看它。

## 年度翻篇（rollover）

每个自然年首个交易日、首次写入前执行：`rename 增量片 → <year>.parquet` →
`chmod 444` → 改 sidecar 为 `kind=frozen` 并补 `frozen_at` → 刷新字段/市场索引 →
（新增量片由下一次写入懒创建）。三步都是幂等的：中途崩溃后下次启动自检能自愈
（同时存在冻结片与增量片时以增量片为准并告警）。
"""
import hashlib
import json
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from data.store import paths as config
from common.util.io import read_panel

SCHEMA_VERSION = 3

#: 分片侧文件后缀（`.meta.json` / `.writes.jsonl` 都在同一目录，按后缀区分，不建子目录）
META_SUFFIX = ".meta.json"
WRITE_LOG_SUFFIX = ".writes.jsonl"

#: 冻结片只读权限（防日常写入路径误改历史）
FROZEN_MODE = 0o444
#: 冻结片压缩档（只写一次，值得压狠）；增量片每天重写，用快速压缩
FROZEN_COMPRESSION = "zstd"
INCREMENTAL_COMPRESSION = "snappy"


# --------------------------------------------------------------------------- #
# 一、路径
# --------------------------------------------------------------------------- #
def market_root(market: str = "cn") -> str:
    return config.market_daily_dir(market)


def field_root(market: str, field: str) -> str:
    return config.field_dir(market, field)


def incremental_root(market: str, field: str) -> str:
    return config.incremental_dir(market, field)


def shard_path(market: str, field: str, year: str) -> str:
    """冻结片路径 `<市场根>/<字段>/<年>.parquet`。"""
    return os.path.join(field_root(market, field), f"{year}.parquet")


def incremental_path(market: str, field: str, year: str) -> str:
    """当年增量片路径 `<市场根>/<字段>/incremental/<年>.parquet`。"""
    return os.path.join(incremental_root(market, field), f"{year}.parquet")


def shard_meta_path(market: str, field: str, year: str, kind: str) -> str:
    base = incremental_root(market, field) if kind == "incremental" else field_root(market, field)
    return os.path.join(base, f"{year}{META_SUFFIX}")


def write_log_path(market: str, field: str, year: str) -> str:
    return os.path.join(incremental_root(market, field), f"{year}{WRITE_LOG_SUFFIX}")


def field_index_path(market: str, field: str) -> str:
    return os.path.join(field_root(market, field), "_index.json")


def market_meta_path(market: str) -> str:
    return os.path.join(market_root(market), "_meta.json")


# --------------------------------------------------------------------------- #
# 二、目录盘点
# --------------------------------------------------------------------------- #
def _list_parquet_years(root: str) -> List[str]:
    """`<root>` 下形如 `2026.parquet` 的年份（升序）。"""
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return sorted(n[:4] for n in names if n.endswith(".parquet") and len(n) == len("2026.parquet")
                  and n[:4].isdigit())


def frozen_years(market: str, field: str) -> List[str]:
    return _list_parquet_years(field_root(market, field))


def incremental_year(market: str, field: str) -> str:
    """当前增量片年份（不存在返回空串）。按契约最多一个。"""
    years = _list_parquet_years(incremental_root(market, field))
    if len(years) > 1:
        print(f"[wide-meta] ⚠️ {market}/{field} 增量目录有多个年份 {years}（应为 1 个）",
              flush=True)
    return years[-1] if years else ""


def fields_of_market(market: str = "cn") -> List[str]:
    """市场根下的字段目录（含 `incremental/` 或 `*.parquet` 的子目录）。"""
    root = market_root(market)
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    out = []
    for n in names:
        dir_name = os.path.join(root, n)
        if not os.path.isdir(dir_name) or n.startswith("."):
            continue
        if os.path.isdir(os.path.join(dir_name, "incremental")) or _list_parquet_years(dir_name):
            out.append(n)
    return out


def shard_exists(market: str, field: str, year: str) -> str:
    """返回该年可用分片路径（增量片优先）；都不存在返回空串。"""
    inc = incremental_path(market, field, year)
    if os.path.exists(inc):
        return inc
    fro = shard_path(market, field, year)
    if os.path.exists(fro):
        return fro
    return ""


def shard_kind(market: str, field: str, year: str) -> str:
    if os.path.exists(incremental_path(market, field, year)):
        return "incremental"
    if os.path.exists(shard_path(market, field, year)):
        return "frozen"
    return ""


# --------------------------------------------------------------------------- #
# 三、指纹与哈希
# --------------------------------------------------------------------------- #
def _sha1_lines(items: Iterable[str]) -> str:
    h = hashlib.sha1()
    for text_item in items:
        h.update(str(text_item).encode("utf-8"))
        h.update(b"\n")
    return "sha1:" + h.hexdigest()


def codes_hash(codes: Sequence[str]) -> str:
    return _sha1_lines(sorted(str(stock_code) for stock_code in codes))


def days_hash(days: Sequence[str]) -> str:
    return _sha1_lines([str(trade_date) for trade_date in days])


def file_sha256(path: str) -> str:
    """文件内容哈希（分块读，1.2GB 级别也不吃内存）。文件不存在返回空串。"""
    if not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def codes_of_shard(market: str, field: str, year: str) -> List[str]:
    """该年分片的列清单（读 parquet schema，不读数据）。"""
    path = shard_exists(market, field, year)
    if not path:
        return []
    try:
        import pyarrow.parquet as pq
        names = list(pq.ParquetFile(path).schema.names)
    except Exception:                     # noqa: BLE001  损坏/非 parquet
        return []
    return [n for n in names if n != "__index_level_0__"]


# --------------------------------------------------------------------------- #
# 四、JSON 原子读写
# --------------------------------------------------------------------------- #
def _read_json(path: str, default: dict) -> dict:
    if not os.path.exists(path):
        return dict(default)
    try:
        with open(path, encoding="utf-8") as file_handle:
            return json.load(file_handle)
    except (OSError, ValueError):
        return dict(default)


def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=1)
    os.replace(temp_path, path)


# --------------------------------------------------------------------------- #
# 五、分片 sidecar
# --------------------------------------------------------------------------- #
def write_shard_meta(market: str, field: str, year: str, kind: str,
                     frame: Optional[pd.DataFrame] = None, *, days: Optional[Sequence[str]] = None,
                     compression: str = "", extra: Optional[Dict] = None,
                     file_bytes: Optional[int] = None, sha256: Optional[str] = None) -> dict:
    """写一份分片伴随文件（冻结片/增量片共用）。返回写入的 dict。

    参数留空则从 `frame` 推导（行数/列数/列清单/指纹）。`sha256` 不给且 `kind=="incremental"`
    时**不重算**（每天重算 10MB 不贵，但增量片每写必变，需由调用方传入真实值）。
    """
    path = incremental_path(market, field, year) if kind == "incremental" \
        else shard_path(market, field, year)
    rows = int(frame.shape[0]) if frame is not None else 0
    cols = [str(column_name) for column_name in frame.columns] if frame is not None else []
    days_list = [str(trade_date) for trade_date in (days if days is not None else
                                  (list(frame.index) if frame is not None else []))]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "market": str(market),
        "field": str(field),
        "year": str(year),
        "kind": str(kind),
        "file": os.path.relpath(path, market_root(market)),
        "file_bytes": int(file_bytes if file_bytes is not None else
                          (os.path.getsize(path) if os.path.exists(path) else 0)),
        "file_sha256": str(sha256 or ""),
        "compression": str(compression or (FROZEN_COMPRESSION if kind != "incremental"
                                           else INCREMENTAL_COMPRESSION)),
        "rows": rows,
        "cols": len(cols),
        "first_day": days_list[0] if days_list else "",
        "last_day": days_list[-1] if days_list else "",
        "days_hash": days_hash(days_list),
        "codes_hash": codes_hash(cols),
        "codes": cols,
        "empty_cells": (float(frame.isna().to_numpy().mean()) if frame is not None and rows and cols
                        else 0.0),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    prev = _read_json(shard_meta_path(market, field, year, kind), {})
    payload["created_at"] = prev.get("created_at") or payload["created_at"]
    if kind == "incremental":
        payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        payload["write_log"] = os.path.relpath(write_log_path(market, field, year),
                                               market_root(market))
        prev_codes = set(map(str, prev.get("codes") or []))
        payload["added_codes"] = sorted(set(cols) - prev_codes) if prev_codes else []
    else:
        payload["frozen_at"] = payload["created_at"]
    if extra:
        payload.update(extra)
    _write_json(shard_meta_path(market, field, year, kind), payload)
    return payload


def read_shard_meta(market: str, field: str, year: str, kind: str = "") -> dict:
    """读分片伴随文件；`kind` 留空时按磁盘实际形态（增量优先）推断。"""
    kind = kind or shard_kind(market, field, year) or "frozen"
    return _read_json(shard_meta_path(market, field, year, kind), {})


# --------------------------------------------------------------------------- #
# 六、写入流水
# --------------------------------------------------------------------------- #
def append_write_log(market: str, field: str, year: str, entry: Dict) -> None:
    """追加一行写入流水（JSONL，一天最多一行；`result ∈ {append, skip, shrink_rejected}`）。"""
    path = write_log_path(market, field, year)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rec.update({k: log_value for k, log_value in (entry or {}).items() if k != "at"})
    with open(path, "a", encoding="utf-8") as file_handle:
        file_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_write_log(market: str, field: str, year: str, tail: int = 0) -> List[dict]:
    path = write_log_path(market, field, year)
    if not os.path.exists(path):
        return []
    out = []
    try:
        with open(path, encoding="utf-8") as file_handle:
            for line in file_handle:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    except (OSError, ValueError):
        return out
    return out[-tail:] if tail else out


# --------------------------------------------------------------------------- #
# 七、索引刷新（字段级 + 市场级）
# --------------------------------------------------------------------------- #
def refresh_field_index(market: str, field: str, *, dtype: str = "") -> dict:
    """重建 `<field>/_index.json`：冻结片清单 + 增量段 + 累计并集指纹。"""
    frozen = {}
    all_codes = set()
    n_rows = 0
    first_day, last_day = "", ""
    for year_text in frozen_years(market, field):
        shard_meta = read_shard_meta(market, field, year_text, "frozen")
        codes = list(map(str, shard_meta.get("codes") or [])) or codes_of_shard(market, field, year_text)
        all_codes.update(codes)
        n_rows += int(shard_meta.get("rows") or 0)
        first_day = first_day or str(shard_meta.get("first_day") or "")
        last_day = str(shard_meta.get("last_day") or last_day)
        frozen[year_text] = {"rows": int(shard_meta.get("rows") or 0), "cols": int(shard_meta.get("cols") or len(codes)),
                     "meta": os.path.basename(shard_meta_path(market, field, year_text, "frozen")),
                     "sha": str(shard_meta.get("file_sha256") or "")}
    inc = {}
    iy = incremental_year(market, field)
    if iy:
        shard_meta = read_shard_meta(market, field, iy, "incremental")
        codes = list(map(str, shard_meta.get("codes") or [])) or codes_of_shard(market, field, iy)
        all_codes.update(codes)
        n_rows += int(shard_meta.get("rows") or 0)
        first_day = first_day or str(shard_meta.get("first_day") or "")
        last_day = str(shard_meta.get("last_day") or last_day) or last_day
        inc = {"year": iy, "rows": int(shard_meta.get("rows") or 0),
               "cols": int(shard_meta.get("cols") or len(codes)),
               "meta": os.path.relpath(shard_meta_path(market, field, iy, "incremental"),
                                       field_root(market, field)),
               "sha": str(shard_meta.get("file_sha256") or "")}
    payload = {
        "schema_version": SCHEMA_VERSION,
        "market": str(market),
        "field": str(field),
        "dtype": dtype,
        "first_day": first_day,
        "last_day": last_day,
        "n_rows": n_rows,
        "n_cols": len(all_codes),
        "universe_codes_hash": codes_hash(sorted(all_codes)),
        "frozen": frozen,
        "incremental": inc,
        "consistency": {
            "frozen_and_incremental_same_year": bool(iy and iy in frozen),
            "incremental_multi_year": len(_list_parquet_years(incremental_root(market, field))) > 1,
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }
    _write_json(field_index_path(market, field), payload)
    return payload


def refresh_market_meta(market: str, fields: Optional[Sequence[str]] = None,
                        rebuild: Optional[Sequence[str]] = None) -> dict:
    """重建市场级索引 `_meta.json`（字段清单 + 末交易日 + 增量年份 + 累计并集指纹）。

    `fields` = **本次涉及的字段**，会与磁盘上已有字段取并集（2026-11-09 修）：
    旧实现直接用传入列表覆盖 `fields`，于是「只重建一张表」会把市场索引缩成一张，
    其余表在索引里消失（smoke 的 `check_wide_store` 随即报「市场索引缺 xx」）。

    `rebuild` = **只重算这些字段的字段级索引**；`None`（缺省）保留原语义 = 全部重算。
    为什么要它（2026-11-22）：`append_wide` 每次写盘都要把市场级索引跟上，而全量重算
    20 个字段实测 758ms（单字段 42ms）——日线/估值/状态位每天各写一次就是几秒白花。
    给定 `rebuild` 时，其余字段直接读**磁盘上已有的** `_index.json`（它们刚刚才写，
    或者本轮根本没动），语义仍是「市场级 = 各字段级的最新汇总」，不是第二套算法。
    """
    fields = sorted(set(fields_of_market(market)) | set(fields or []))
    recompute = set(rebuild) if rebuild is not None else None
    tables = {}
    last_day, inc_year = "", ""
    all_codes = set()
    for field_name in fields:
        if recompute is None or field_name in recompute:
            field_index = refresh_field_index(market, field_name)
        else:
            field_index = read_field_index(market, field_name)
        tables[field_name] = {"last_day": field_index.get("last_day", ""),
                     "first_day": field_index.get("first_day", ""),
                     "n_rows": field_index.get("n_rows", 0), "n_cols": field_index.get("n_cols", 0),
                     "universe_codes_hash": field_index.get("universe_codes_hash", ""),
                     "incremental_year": (field_index.get("incremental") or {}).get("year", ""),
                     "index": os.path.join(field_name, "_index.json")}
        if field_index.get("last_day", "") > last_day:
            last_day = field_index["last_day"]
        if (field_index.get("incremental") or {}).get("year"):
            inc_year = max(inc_year, field_index["incremental"]["year"])
    payload = {
        "schema_version": SCHEMA_VERSION,
        "market": str(market),
        "fields": fields,
        "last_day": last_day,
        "incremental_year": inc_year,
        "column_policy": "per_year_fixed",
        "tables": tables,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_json(market_meta_path(market), payload)
    return payload


def read_market_meta(market: str = "cn") -> dict:
    return _read_json(market_meta_path(market), {"schema_version": SCHEMA_VERSION,
                                                 "market": market, "tables": {}})


def read_field_index(market: str, field: str) -> dict:
    return _read_json(field_index_path(market, field), {})


def field_stamp(market: str, field: str) -> dict:
    """该字段的**磁盘版本戳**：进程内缓存判定「要不要重算」的唯一依据。

    组成 = `_index.json` 的 `last_day` + 该年分片（优先增量片）的 `(mtime_ns, size)`：

    · `_index.json` 由 `wide_store.append_wide()` 在**写盘同一个函数**里刷新
      （`refresh_field_index`），所以它天然就是「这张表最新到哪天」的真相；
    · 分片 `mtime_ns` / `size` 覆盖「同一天被重写/修订」（`last_day` 不变但数值变了）。

    为什么必须有它（2026-11-24 线上事故）：`equity_candidates.resolve._METRIC_CACHE`
    是**进程级**门槛矩阵缓存，键只有 `(宽表名, 窗口, lag)`、不含数据版本。线上每日推理
    是「先抓数写盘、后推理读盘」的**同一个进程**：抓数计划阶段为算按票名单先解了一次池
    （那时刻盘上只有到昨日为止的数据），矩阵被缓存；写盘后仍命中该缓存 → 当日（t-1 口径）
    掩码整列为空 → 误报「当日池为空」。缓存条目记住本函数的返回值，每次取用前重读一次
    （实测约 0.02ms），戳不同即作废重算。

    返回 keys：`field` / `last_day` / `shard` / `mtime_ns` / `size` / `stamp`
    （`stamp` = `"<last_day>|<mtime_ns>|<size>"`，可直接当缓存版本号比较）。
    """
    index = read_field_index(market, field) or {}
    last_day = str(index.get("last_day") or "")
    year = last_day[:4] if len(last_day) >= 4 else time.strftime("%Y")
    shard = shard_exists(market, field, year) if year else ""
    if not shard:                                    # 该年没有分片（如只有历史冻结片）
        years = frozen_years(market, field)
        shard = shard_path(market, field, years[-1]) if years else ""
    mtime_ns = 0
    size = 0
    if shard:
        try:
            stat = os.stat(shard)
            mtime_ns = int(stat.st_mtime_ns)
            size = int(stat.st_size)
        except OSError:
            shard = ""
    return {
        "field": str(field),
        "last_day": last_day,
        "shard": shard,
        "mtime_ns": mtime_ns,
        "size": size,
        "stamp": f"{last_day}|{mtime_ns}|{size}",
    }


def market_last_day(market: str = "cn", fields: Optional[Sequence[str]] = None) -> str:
    """市场内**所有被问字段**的公共末交易日（取最小，最保守）。字段为空返回空串。"""
    fields = list(fields or ["raw_close", "hfq_close"])
    days = []
    for field_name in fields:
        field_index = read_field_index(market, field_name)
        trade_date = str(field_index.get("last_day") or "")
        if not trade_date:
            iy = incremental_year(market, field_name)
            trade_date = str(read_shard_meta(market, field_name, iy, "incremental").get("last_day") or "") if iy else ""
        if trade_date:
            days.append(trade_date)
    return min(days) if days else ""


# --------------------------------------------------------------------------- #
# 八、年度翻篇
# --------------------------------------------------------------------------- #
def rollover(market: str = "cn", *, today: Optional[str] = None,
             fields: Optional[Sequence[str]] = None, verbose: bool = True) -> dict:
    """把「已过去的年份」的增量片冻结成正式片（原子三步），并返回汇总。

    · 触发条件：增量片年份 `< 目标年份`（目标年份 = `today[:4]`，缺省取系统日期）；
    · 原子三步：`os.replace(增量片 → <year>.parquet)` → `chmod 444` → 改写 sidecar 为 frozen；
    · 幂等：已冻结的年份再跑一次不做任何事；冻结片与增量片同时存在时以增量片为准并告警；
    · **不会**创建新的增量片（由下一次写入懒创建），所以空表不会凭空出现一年分片。
    """
    target_year = str(today or time.strftime("%Y%m%d"))[:4]
    fields = list(fields or fields_of_market(market))
    moved = {}
    for field_name in fields:
        iy = incremental_year(market, field_name)
        if not iy or iy >= target_year:
            continue
        src = incremental_path(market, field_name, iy)
        dst = shard_path(market, field_name, iy)
        if os.path.exists(dst):
            print(f"[wide-meta] ⚠️ {market}/{field_name} {iy} 年同时存在冻结片与增量片，"
                  f"保留增量片并跳过（请人工确认）", flush=True)
            continue
        frame = read_panel(src)
        os.replace(src, dst)
        try:
            os.chmod(dst, FROZEN_MODE)
        except OSError:
            pass
        old_meta_path = shard_meta_path(market, field_name, iy, "incremental")
        if os.path.exists(old_meta_path):
            os.remove(old_meta_path)
        meta = write_shard_meta(market, field_name, iy, "frozen", frame,
                                compression=FROZEN_COMPRESSION,
                                sha256=file_sha256(dst),
                                file_bytes=os.path.getsize(dst) if os.path.exists(dst) else 0,
                                extra={"rolled_over_from": "incremental"})
        refresh_field_index(market, field_name)
        moved[field_name] = {"year": iy, "rows": meta.get("rows"), "cols": meta.get("cols"),
                    "sha256": meta.get("file_sha256")}
        if verbose:
            print(f"[wide-meta] 翻篇 {market}/{field_name}：{iy} 年增量片已冻结"
                  f"（{meta.get('rows')}×{meta.get('cols')}）", flush=True)
    if moved:
        refresh_market_meta(market, fields)
    return {"market": market, "target_year": target_year, "frozen": moved}


def check_consistency(market: str = "cn", fields: Optional[Sequence[str]] = None) -> List[str]:
    """三条硬性一致性断言（返回问题列表，空 = 通过）。

    ① 增量目录年份唯一；② 同一年份不得同时存在冻结片与增量片；③ 元数据与磁盘一一对应。
    """
    problems: List[str] = []
    for field_name in (fields or fields_of_market(market)):
        inc_years = _list_parquet_years(incremental_root(market, field_name))
        if len(inc_years) > 1:
            problems.append(f"{market}/{field_name}: 增量目录有多个年份 {inc_years}")
        for year_text in inc_years:
            if os.path.exists(shard_path(market, field_name, year_text)):
                problems.append(f"{market}/{field_name}: {year_text} 年冻结片与增量片并存")
        field_index = read_field_index(market, field_name)
        disk = set(frozen_years(market, field_name)) | set(inc_years)
        meta_years = set((field_index.get("frozen") or {}).keys()) | \
                     ({field_index["incremental"]["year"]} if (field_index.get("incremental") or {}) else set())
        if field_index and disk != meta_years:
            problems.append(f"{market}/{field_name}: 元数据年份 {sorted(meta_years)} 与磁盘 {sorted(disk)} 不一致")
    return problems


__all__ = [
    "FROZEN_COMPRESSION", "FROZEN_MODE", "INCREMENTAL_COMPRESSION", "SCHEMA_VERSION",
    "append_write_log", "check_consistency", "codes_hash", "codes_of_shard", "days_hash",
    "field_index_path", "field_root", "field_stamp", "fields_of_market", "file_sha256", "frozen_years",
    "incremental_path", "incremental_root", "incremental_year", "market_last_day",
    "market_meta_path", "market_root", "read_field_index", "read_market_meta",
    "read_shard_meta", "read_write_log", "refresh_field_index", "refresh_market_meta",
    "rollover", "shard_exists", "shard_kind", "shard_meta_path", "shard_path",
    "write_log_path", "write_shard_meta",
]
