# -*- coding: utf-8 -*-
"""data.store.factor_inspect：**因子看板的只读检视层**（不写盘、不含阈值）。

台账：`docs/01_运维/数据_数据集清单_目录级.md` 的 `cache/factors` 与 `cache/screen` 两节「下游」行
（本模块**不落任何数据集**，只读既有面板与 IC 缓存，因此没有自己的 DATA-ANCHOR）。

给监控看板的「因子看板」栏目提供三组与「某次运行」无关的全局视图：

| 视图 | 数据源 | 成本 |
|---|---|---|
| 因子清单（`catalog_rows`） | `config/factor_library/**` 声明真身（经 `common.factor_operator.dual_form.catalog`） | 毫秒级（装载有 mtime 签名缓存） |
| 面板概况（`panel_meta` / `panel_profile`） | `data/cache/factors/**/f_<id>.parquet` | `meta` 只读 footer（约 14ms/个）；`profile` 抽样列读最新截面 |
| 指标统计（`ic_caches` / `ic_stats`） | `data/cache/screen/ic/<签名>/<因子>.json` 里**已经算好的** IC 序列 | 单套签名约 1~2s，按目录 mtime 缓存 |

## 为什么读既有的三处、而不新建产物

因子指标的真身一直存在：`screen_cache` 的 `ic` 表按签名缓存了**原始 Rank / Pearson IC 序列**
（`{"stamp": …, "series": {"kind": …, "by_freq"/"series": …}}`），统计量在 `summarize_ic` 里
1ms 就能重算。看板直接读它即可，再存一份「因子指标表」只会多一份会过期的副本。

## 三条必须让使用者看见的限制（原样返回给看板）

1. IC 缓存目录名是 **sha1 签名**，签名输入（池 / 区间 / 预处理 / 频率）不落盘 —— 只能显示
   「签名短码 + 覆盖因子数 + 目录时间」，**不得臆测**它对应哪个池；
2. 择时线没有 IC 磁盘缓存（`src/timings/` 只有进程内缓存），因此择时视图只给声明清单；
3. 面板的覆盖率 / 分位是**抽样列估算**（默认抽 160 列），不是全表精确值，返回体带 `estimate`。

## 边界

* 只读：本模块**不含任何写接口**（无 `open(..., "w")` / `to_parquet` / `makedirs`）；
* 不 import 任何策略线（`equity_selection/**` / `timings/**`）——只看中立层与数据层；
* 不做判定：`summarize_ic` 只算统计量，`pass / fail_on` 需要阈值视图，属策略层，本层不碰。
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Mapping, Sequence

from common.factor_operator.dual_form import catalog
from common.factor_operator.s3_single_filter.ic import summarize_ic
from common.util import params as _params
from data.store import paths, screen_cache as scache

#: 面板概况的默认抽样列数（全表 65MB/4941 列，全读会拖垮轮询）
PROFILE_SAMPLE_COLS = 160
#: IC 统计的进程内缓存套数上限（每套约 353 个因子）
_IC_CACHE_LIMIT = 4

_META_CACHE: dict[str, tuple] = {}
_PROFILE_CACHE: dict[str, tuple] = {}
_IC_CACHE: dict[str, tuple] = {}
_CATALOG_CACHE: dict[str, tuple] = {}


# --------------------------------------------------------------------------- #
# 一、因子清单（声明真身）
# --------------------------------------------------------------------------- #
def panel_paths() -> dict[str, str]:
    """`data/cache/factors/**/f_<id>.parquet` → `{因子 id: 绝对路径}`（每次现扫，353 个约 10ms）。"""
    root = paths.FACTORS_DIR
    found: dict[str, str] = {}
    if not os.path.isdir(root):
        return found
    for dirpath, _dirnames, names in os.walk(root):
        for name in names:
            if name.startswith("f_") and name.endswith(".parquet"):
                factor_id = name[2:-len(".parquet")]
                found.setdefault(factor_id, os.path.join(dirpath, name))
    return found


def _catalog_signature() -> tuple:
    """声明层的轻量签名：`catalog.load()` 自带 mtime 缓存，这里再加一层「本函数结果」缓存。"""
    entries = catalog.load()
    return (id(entries), len(entries))


def catalog_rows(line: str = "equity") -> dict:
    """全库因子声明 + 面板存在性（**与运行无关**）。

    参数
    ----
    line
        `equity`（选股，取 `entry.equity_selection is not None`）或
        `timing`（择时，取 `entry.timing is not None`）。

    返回
    ----
    `{"rows": [...], "summary": {...}, "source": "config/factor_library"}`；
    每条含 `has_panel`，缺面板的因子**照样出现**（这是旧看板「因子数莫名变化」的修复点）。
    """
    line = "timing" if str(line) == "timing" else "equity"
    signature = (line, _catalog_signature())
    cached = _CATALOG_CACHE.get(line)
    if cached is not None and cached[0] == signature:
        return cached[1]

    panels = panel_paths() if line == "equity" else {}
    rows: list[dict] = []
    for factor_id, entry in catalog.load().items():
        declaration = entry.decl
        if declaration is None:                     # 迁移期 .yaml 条目：没有属性可展示
            continue
        if line == "timing":
            if entry.timing is None:
                continue
        elif entry.equity_selection is None:
            continue
        timing = declaration.timing
        path = panels.get(str(factor_id), "")
        rows.append({
            "factor_id": str(factor_id),
            "name": declaration.name,
            "category": declaration.category,
            "freq": str(declaration.freq),
            "lookback": int(declaration.lookback_days),
            "inputs": list(declaration.inputs),
            "notes": declaration.notes,
            "is_dual": bool(entry.is_dual),
            "predict_days": int(timing.predict_days) if timing is not None else None,
            "direction": int(timing.direction) if timing is not None else None,
            "needs": list(timing.needs) if timing is not None else [],
            # 择时因子来自指数序列，不走个股因子面板：这里留 None，避免误报「缺面板」
            "has_panel": (bool(path) if line == "equity" else None),
            "panel_rel": (os.path.relpath(path, paths.DATA) if path else ""),
            "panel_bytes": (os.path.getsize(path) if path else 0),
        })
    rows.sort(key=lambda row: (str(row["category"]), str(row["factor_id"])))
    summary = {
        "n_total": len(rows),
        "n_panel": (sum(1 for row in rows if row["has_panel"]) if line == "equity" else None),
        "n_no_panel": (sum(1 for row in rows if not row["has_panel"]) if line == "equity" else None),
        "by_category": _count_by(rows, "category"),
        "by_freq": _count_by(rows, "freq"),
    }
    payload = {"rows": rows, "summary": summary, "source": "config/factor_library"}
    _CATALOG_CACHE[line] = (signature, payload)
    return payload


def _count_by(rows: Sequence[Mapping], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        name = str(row.get(key) or "未分类")
        counts[name] = counts.get(name, 0) + 1
    return counts


def freq_map() -> dict[str, str]:
    """`因子 id → 原生频率`（IC 缓存按因子自身频率取档时用）。"""
    out: dict[str, str] = {}
    for factor_id, entry in catalog.load().items():
        if entry.decl is not None:
            out[str(factor_id)] = str(entry.decl.freq)
    return out


# --------------------------------------------------------------------------- #
# 二、面板概况（parquet 元数据 + 抽样截面）
# --------------------------------------------------------------------------- #
def panel_meta(factor_id: str) -> dict | None:
    """面板结构信息：行数 / 列数 / 文件大小 / 日期首末（只读 parquet footer，不读数据）。"""
    path = panel_paths().get(str(factor_id))
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    cache_key = (path, stat.st_mtime_ns, stat.st_size)
    cached = _META_CACHE.get(str(factor_id))
    if cached is not None and cached[0] == cache_key:
        return dict(cached[1])

    import pyarrow.parquet as pq

    try:
        metadata = pq.ParquetFile(path).metadata
    except Exception as exc:                        # noqa: BLE001 —— 损坏面板只影响本行
        return {"error": f"{type(exc).__name__}: {exc}"}
    start = end = None
    try:
        row_group = metadata.row_group(0)
        for index in range(row_group.num_columns):
            column = row_group.column(index)
            if column.path_in_schema == "__index_level_0__":
                statistics = column.statistics
                if statistics is not None and statistics.has_min_max:
                    start, end = str(statistics.min), str(statistics.max)
                break
    except Exception:                               # noqa: BLE001 —— 无统计信息就当未知
        pass
    meta = {
        "rows": int(metadata.num_rows),
        "cols": max(0, int(metadata.num_columns) - 1),   # 去掉 index 列
        "bytes": int(stat.st_size),
        "start": start,
        "end": end,
    }
    _META_CACHE[str(factor_id)] = (cache_key, meta)
    return dict(meta)


def panel_profile(factor_id: str, sample_cols: int = PROFILE_SAMPLE_COLS) -> dict | None:
    """最新截面的分布概况（**抽样列估算**：默认 160 列，返回 `estimate=True`）。

    口径：取面板最后一个交易日，股票列里非 NaN 的值；
    `cover_pct` = 有效列 / 全部股票列；分位为该截面上的 P10 / P50 / P90。
    全表 65MB，看板只对「用户点开详情」的因子调用本函数。
    """
    path = panel_paths().get(str(factor_id))
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    cache_key = (path, stat.st_mtime_ns, stat.st_size, int(sample_cols))
    cached = _PROFILE_CACHE.get(str(factor_id))
    if cached is not None and cached[0] == cache_key:
        return dict(cached[1])

    import numpy as np
    import pyarrow.parquet as pq

    try:
        handle = pq.ParquetFile(path)
        names = [name for name in handle.schema_arrow.names if name != "__index_level_0__"]
        limit = max(8, min(int(sample_cols), len(names))) if names else 0
        step = max(1, len(names) // limit) if limit else 1
        picked = names[::step][:limit]
        # 只取股票列：parquet 的 pandas metadata 会自动把 index 列带回来（显式写列名会报「不在列里」）
        table = pq.read_table(path, columns=picked)
        frame = table.to_pandas()
    except Exception as exc:                        # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    if frame.empty:
        return {"error": "面板为空"}

    # 交易日轴不随抽样列返回（pandas metadata 里的 index 列在部分 parquet 上取不回来），
    # 直接用 footer 统计量的末日 —— 与 panel_meta 同一个真身。
    meta = panel_meta(str(factor_id)) or {}
    trade_day = str(meta.get("end") or "")
    values = frame.iloc[-1].to_numpy(dtype="float64")
    values = values[np.isfinite(values)]
    # 分母用**抽样列数**：面板的列是全历史股票（含退市），拿全列做分母会把覆盖率压到 3%
    denominator = len(picked) or 1
    if values.size == 0:
        profile = {"date": trade_day, "valid": 0, "total_cols": len(names), "cover_pct": 0.0,
                   "p10": None, "p50": None, "p90": None, "min": None, "max": None}
    else:
        p10, p50, p90 = (float(x) for x in np.percentile(values, [10, 50, 90]))
        profile = {"date": trade_day, "valid": int(values.size), "total_cols": len(names),
                   "cover_pct": round(float(values.size) / float(denominator), 4),
                   "p10": p10, "p50": p50, "p90": p90,
                   "min": float(values.min()), "max": float(values.max())}
    profile["estimate"] = len(picked) < len(names)
    profile["sample_cols"] = len(picked)
    profile["bytes"] = int(stat.st_size)
    _PROFILE_CACHE[str(factor_id)] = (cache_key, profile)
    return dict(profile)


# --------------------------------------------------------------------------- #
# 三、IC 缓存（已有原始序列 → 现场汇总）
# --------------------------------------------------------------------------- #
def ic_root() -> str:
    """IC 序列缓存根：`<data/cache>/screen/ic`（与 `screen_cache` 同一真身）。"""
    return os.path.join(scache.cache_root(), "ic")


def _cache_span(directory: str, probe: int = 3) -> list[str]:
    """抽样 `probe` 个因子 JSON，取 IC 序列的日期首末（口径区间标签，读不到返回空）。"""
    days: list[str] = []
    try:
        names = [name for name in sorted(os.listdir(directory)) if name.endswith(".json")]
    except OSError:
        return []
    for name in names[:probe]:
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            continue
        block = payload.get("series") or {}
        if not isinstance(block, Mapping):
            continue
        raw = block.get("series") if str(block.get("kind")) == "freq" else \
            (block.get("by_freq") or {}).get("daily")
        pairs = _pairs(raw)
        if pairs:
            days.extend([pairs[0][0], pairs[-1][0]])
    return [min(days), max(days)] if days else []


def ic_caches() -> dict:
    """枚举 IC 缓存口径：`[{sig, short, n_files, updated, span}]`。

    排序：覆盖因子数 desc → 目录时间 desc（默认口径取第一个）。
    `span` 是从前 3 个因子的 IC 序列里读到的**实际日期首末**（不是签名元数据——
    签名里不含区间，只能从序列本身看）。
    """
    root = ic_root()
    caches: list[dict] = []
    if os.path.isdir(root):
        for name in os.listdir(root):
            directory = os.path.join(root, name)
            if not os.path.isdir(directory):
                continue
            n_files = 0
            for entry in os.scandir(directory):
                if entry.name.endswith(".json"):
                    n_files += 1
            if n_files == 0:
                continue
            try:
                stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(directory)))
            except OSError:
                stamp = ""
            caches.append({"sig": name, "short": name[:8], "n_files": n_files,
                           "updated": stamp, "span": _cache_span(directory)})
    caches.sort(key=lambda row: row["updated"], reverse=True)
    caches.sort(key=lambda row: row["n_files"], reverse=True)
    return {
        "caches": caches,
        "default": (caches[0]["sig"] if caches else ""),
        "root": os.path.relpath(root, paths.DATA),
        "reason": "" if caches else "data/cache/screen/ic 下没有可用的 IC 缓存",
    }


def _pairs(raw: Any) -> list[tuple[str, float]]:
    """`[[日期, 值], ...]` → `[(日期, float)]`（坏值跳过）。"""
    out: list[tuple[str, float]] = []
    for item in raw or ():
        try:
            day, value = item[0], float(item[1])
        except (IndexError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            out.append((str(day), value))
    return out


def _series_of(payload: Mapping, freq: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """缓存 payload → `(该因子自身频率档的 Rank 序列, Pearson 序列)`。

    结构（写入点 `s3_single_filter/screening.py`）：
      · `kind == "freq"`：原生低频因子，只有自身一档（`series` / `series_pearson`）；
      · `kind == "daily"`：日频因子，`by_freq` / `by_freq_pearson` 里有 daily/weekly/monthly 三档。
    取档规则：**因子自身频率**（`by_freq[freq]`）；该档缺失时退回 daily（并在返回里由调用方记 skipped）。
    """
    block = payload.get("series")
    if not isinstance(block, Mapping):
        return [], []
    if str(block.get("kind")) == "freq":
        return _pairs(block.get("series")), _pairs(block.get("series_pearson"))
    by_freq = block.get("by_freq") or {}
    by_pearson = block.get("by_freq_pearson") or {}
    if not isinstance(by_freq, Mapping):
        return [], []
    key = str(freq) if str(freq) in by_freq else "daily"
    pearson = by_pearson.get(key) if isinstance(by_pearson, Mapping) else None
    return _pairs(by_freq.get(key)), _pairs(pearson)


def _by_year(pairs: Sequence[tuple[str, float]]) -> dict[str, list[tuple[str, float]]]:
    buckets: dict[str, list[tuple[str, float]]] = {}
    for day, value in pairs:
        buckets.setdefault(day[:4], []).append((day, value))
    return dict(sorted(buckets.items()))


def _nan_to_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _stats(factor_id: str, pairs: Sequence[tuple[str, float]],
           pearson: Sequence[tuple[str, float]]) -> dict:
    """`summarize_ic`（唯一实现）+ 看板需要的派生列（`win_ratio` 与 s3 同口径）。

    `n < 2` 的序列（单期 IC、逐年只剩 1 期的年份）不调 `summarize_ic`：
    标准差的分母为 0，`summarize_ic` 会抛 numpy 警告且只有「样本不足」一种结论。
    """
    if len(pairs) < 2:
        return {"ic_mean": None, "icir": None, "ic_t_nw": None, "n": len(pairs),
                "ic_pos_ratio": None, "win_ratio": None,
                "ic_mean_pearson": None,
                "start": (pairs[0][0] if pairs else None),
                "end": (pairs[-1][0] if pairs else None)}
    stats = summarize_ic([value for _, value in pairs], factor_id)
    pos = stats.get("ic_pos_ratio")
    win_ratio = None
    if pos is not None and math.isfinite(float(pos)):
        win_ratio = round(max(float(pos), 1.0 - float(pos)), 4)
    pearson_mean = None
    if pearson:
        pearson_mean = round(sum(value for _, value in pearson) / len(pearson), 6)
    return {
        "ic_mean": _nan_to_none(stats.get("ic_mean")),
        "icir": _nan_to_none(stats.get("icir")),
        "ic_t_nw": _nan_to_none(stats.get("ic_t_nw")),
        "n": int(stats.get("n") or 0),
        "ic_pos_ratio": _nan_to_none(stats.get("ic_pos_ratio")),
        "win_ratio": win_ratio,
        "ic_mean_pearson": pearson_mean,
        "start": pairs[0][0] if pairs else None,
        "end": pairs[-1][0] if pairs else None,
    }


def ic_stats(sig: str) -> dict:
    """某套缓存签名 → 全库因子的指标 + 逐年行（**只读 JSON、现场汇总，不重算 IC**）。

    返回
    ----
    `{"factors": {fid: {...}}, "yearly": [...], "meta": {...}}`；
    `meta` 里 `n_skipped`（坏 JSON / 空序列）与 `orphans`（缓存里有、声明里已下线）计数，
    避免「表里悄悄少几行」。
    """
    sig = str(sig)
    directory = os.path.join(ic_root(), sig)
    empty = {"factors": {}, "yearly": [],
             "meta": {"sig": sig, "short": sig[:8], "n_ic": 0, "n_skipped": 0, "orphans": 0,
                      "reason": f"缓存目录不存在：{os.path.relpath(directory, paths.DATA)}"}}
    if not sig or not os.path.isdir(directory):
        return empty
    try:
        stamp = os.path.getmtime(directory)
    except OSError:
        return empty
    cached = _IC_CACHE.get(sig)
    if cached is not None and cached[0] == stamp:
        return cached[1]

    frequencies = freq_map()
    factors: dict[str, dict] = {}
    yearly: list[dict] = []
    skipped = 0
    orphans = 0
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".json"):
            continue
        factor_id = name[:-len(".json")]
        if factor_id not in frequencies:
            orphans += 1
            continue
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            skipped += 1
            continue
        rank, pearson = _series_of(payload, frequencies[factor_id])
        if not rank:
            skipped += 1
            continue
        entry = _stats(factor_id, rank, pearson)
        entry["factor_id"] = factor_id
        entry["freq"] = frequencies[factor_id]
        factors[factor_id] = entry
        for year, pairs in _by_year(rank).items():
            if len(pairs) < 2:                  # 单期年份没有可估的 std，不出行
                continue
            row = _stats(factor_id, pairs, [])
            yearly.append({"factor_id": factor_id, "year": year,
                           "n": row["n"], "ic_mean": row["ic_mean"],
                           "icir": row["icir"], "ic_t_nw": row["ic_t_nw"],
                           "ic_pos_ratio": row["ic_pos_ratio"]})

    payload = {
        "factors": factors,
        "yearly": yearly,
        "meta": {"sig": sig, "short": sig[:8], "n_ic": len(factors), "n_skipped": skipped,
                 "orphans": orphans, "reason": "",
                 "updated": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stamp))},
    }
    _IC_CACHE[sig] = (stamp, payload)
    while len(_IC_CACHE) > _IC_CACHE_LIMIT:
        _IC_CACHE.pop(next(iter(_IC_CACHE)))
    return payload


def _max_mtime(root: str, pattern: str = "") -> float:
    """目录树内文件的最大 mtime（判断「数据比 IC 缓存新」用；不读文件内容）。"""
    newest = 0.0
    if not os.path.isdir(root):
        return newest
    for dirpath, _dirnames, names in os.walk(root):
        for name in names:
            if pattern and not name.endswith(pattern):
                continue
            try:
                newest = max(newest, os.path.getmtime(os.path.join(dirpath, name)))
            except OSError:
                continue
    return newest


def factor_table(line: str = "equity", sig: str = "") -> dict:
    """声明 + 面板元信息 + 指标 → 看板一行一个因子（拼装视图，不做任何计算）。

    每行带 `status`（`ok` / `no_panel` / `no_ic` / `short` / `na`）与 `years`
    （由同一条 IC 序列按自然年聚合；`nw_t` 是诊断用全样本 Newey–West t，
    `significant` 按 |t| ≥ 2 粗标，与 s3 的分档自助判定**不是同一口径**）。
    """
    line = "timing" if str(line) == "timing" else "equity"
    if not sig and line == "equity":                # 未指定口径 → 取默认（覆盖最全 + 最新）
        sig = str(ic_caches().get("default") or "")
    catalog_payload = catalog_rows(line)
    stats_payload = ic_stats(sig) if (sig and line == "equity") else {"factors": {}, "yearly": [],
                                                                     "meta": {"sig": sig, "reason": ""}}
    yearly_by_factor: dict[str, list[dict]] = {}
    for row in stats_payload["yearly"]:
        nw_t = row.get("ic_t_nw")
        yearly_by_factor.setdefault(str(row["factor_id"]), []).append({
            "year": row["year"], "n": row["n"], "ic_mean": row["ic_mean"],
            "icir": row["icir"], "nw_t": nw_t, "ic_pos_ratio": row["ic_pos_ratio"],
        })
    rows: list[dict] = []
    latest_panel_end = ""
    for row in catalog_payload["rows"]:
        item = dict(row)
        meta = panel_meta(row["factor_id"]) if row["has_panel"] else None
        item["panel"] = meta
        # 展平三列给表格直接用（明细里仍能拿到完整 panel 对象）
        item["panel_start"] = (meta or {}).get("start")
        item["panel_end"] = (meta or {}).get("end")
        item["panel_cols"] = (meta or {}).get("cols")
        if meta and meta.get("end") and str(meta["end"]) > latest_panel_end:
            latest_panel_end = str(meta["end"])
        item["ic"] = (stats_payload["factors"].get(row["factor_id"]) if line == "equity" else None)
        yearly = yearly_by_factor.get(str(row["factor_id"]), [])
        overall = (item["ic"] or {}).get("ic_mean")
        for year_row in yearly:
            value = year_row.get("ic_mean")
            year_row["same_sign"] = (overall is not None and value is not None
                                     and float(value) * float(overall) > 0)
            nw_t = year_row.get("nw_t")
            year_row["significant"] = (nw_t is not None and abs(float(nw_t)) >= 2.0)
        item["years"] = yearly
        if line == "timing":
            item["status"] = "na"
        elif not row["has_panel"]:
            item["status"] = "no_panel"
        elif item["ic"] is None:
            item["status"] = "no_ic"
        elif int(item["ic"].get("n") or 0) < 2:
            item["status"] = "short"
        else:
            item["status"] = "ok"
        rows.append(item)

    meta_out = dict(catalog_payload["summary"])
    ic_mtime = 0.0
    if sig:
        try:
            ic_mtime = os.path.getmtime(os.path.join(ic_root(), str(sig)))
        except OSError:
            ic_mtime = 0.0
    library_mtime = _max_mtime(os.path.join(_params.config_root(), "factor_library"), ".py")
    panel_mtime = _max_mtime(paths.FACTORS_DIR, ".parquet")
    newer = max(library_mtime, panel_mtime)
    stale = bool(ic_mtime and newer > ic_mtime + 1.0)
    meta_out.update({
        "line": line,
        "sig": stats_payload["meta"].get("sig", ""),
        "sig_short": stats_payload["meta"].get("short", ""),
        "n_ic": stats_payload["meta"].get("n_ic", 0),
        "n_skipped": stats_payload["meta"].get("n_skipped", 0),
        "orphans": stats_payload["meta"].get("orphans", 0),
        "ic_updated": stats_payload["meta"].get("updated", ""),
        "ic_reason": stats_payload["meta"].get("reason", ""),
        "panel_end": latest_panel_end,
        "stale": stale,
        "stale_reason": ("因子声明或因子面板比 IC 缓存新（缓存不会自动重算）" if stale else ""),
        "line_note": ("择时侧暂无全局 IC 缓存（src/timings 只有进程内缓存），本表只列因子声明与属性"
                      if line == "timing" else ""),
    })
    yearly = stats_payload["yearly"] if line == "equity" else []
    return {"rows": rows, "yearly": yearly, "meta": meta_out}


__all__ = ["PROFILE_SAMPLE_COLS", "catalog_rows", "panel_paths", "panel_meta", "panel_profile",
           "freq_map", "ic_root", "ic_caches", "ic_stats", "factor_table"]
