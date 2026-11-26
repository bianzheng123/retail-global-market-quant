# -*- coding: utf-8 -*-
"""data.sources.sina.us_index：**美股指数**日线（新浪 `US_MinKService.getDailyK`）——择时训练对象。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/sina/us_index.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/us_daily_index/spx

为什么需要它（2026-11-05 用户口径）
----------------------------------
「训练用标普500、测试用财报成分股」需要一条**真实的标普500 指数**日线：
成分等权代理（`src/benchmark/` 的 `SP500` 原语）只有 close，且是 503 只等权而非指数本身。
本模块落**真指数**（OHLCV 全），因此 high/low/vol 类择时因子（`range_pos` / `atr` / `kdj` …）
在训练侧全部可用。

数据源（实测 2026-11-05）
------------------------
新浪 jsonp 接口（URL 模板复用 `CFG["sina_us_kline_url"]`，与个股日线同一份）：

| symbol | 含义 | 行数 | 区间 |
|---|---|---|---|
| `.inx` | 标普500 指数 | 5750 | 2004-01-02 ~ 2026-11-04 |
| `.ixic` | 纳斯达克综合 | 5747 | 同上 |
| `.dji` | 道琼斯工业 | 5749 | 同上 |

`$inx` / `.SPX` / `SPX` / `^GSPC` 一律返回 `null` —— **`.inx` 是唯一可用的标普500 代码**。
项目内规范 key → 新浪 symbol 的映射真身 = `CFG["sina_us_index_symbols"]`（当前 `{"spx": ".inx"}`）。

落盘契约（`US_INDEX_DIR = data/kline/us_daily_index/`）
------------------------------------------------------
`{key}.parquet`（如 `spx.parquet`），列与美股个股日线**完全同构**（`trade_date/open/high/low/
close/vol/amount/pre_close/pct_chg/turnover_rate/adj_factor`），由
`data.contract.format_adapter.from_sina_us_daily` 归一，因此下游（`src/benchmark/`、`src/timings/`）零适配。

⚠️ 与个股日线的两处差异（台账「存储契约」章已登记）：
  1. **`amount` 只到 2021 年**：新浪指数接口 2021-06 之后 `a` 字段恒为 `"0"`（不是真实零成交额）
     → 归一为 None（实测 2022 起 0/252 有值，2021 及以前基本全有）；择时因子不用 amount，不影响；
  2. **无复权**：指数不除权除息，只有一份，没有 raw / hfq / adj_factor 之分
     （落盘 meta 的 `adjust` 写 `none`）。

⚠️ `vol` 单位 = **股**（与个股日线同一口径，不换算成「手」）；量能类因子用相对量，单位无关。

覆盖与维护
----------
- 抓取**全历史**，不按 `us_start` 截断：训练段要 2007 起的完整序列，滚动分位还需要更早的预热；
- 幂等：文件存在即跳过，`refresh=True` 重抓；单 symbol 一次请求（约 0.4s）；
- **不纳入 `data/refresh.py` 每日增量**：择时训练是低频动作，指数不是每日信号依赖。

用法（本模块是库，无命令行入口；手工取数走 `scripts/fetch.py us-index`）：

    python scripts/fetch.py us-index                  # 全部缺省指数（spx）
    python scripts/fetch.py us-index --codes spx      # 指定 key
    python scripts/fetch.py us-index --refresh        # 忽略已有文件重抓
    python scripts/fetch.py us-index --list           # 只看已落盘区间，不发请求
"""
import os
from typing import Any
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src
sys.path.insert(0, _SRC)

import time

from data.contract import format_adapter as adapter
from data.sources.sina.us_kline import fetch_sina as fetch_sina_rows   # 同一份 jsonp 抓取 + 剥壳
from data.sources.fetch_contract import FetchResult
from data.store import paths as config
from common.util.io import ensure_dir, exists, load_with_meta, save_json

#: 项目内规范 key → 新浪 symbol（真身 = `CFG["sina_us_index_symbols"]`）
SYMBOL_MAP = dict(config.CFG.get("sina_us_index_symbols") or {})

#: 落盘目录（`data/kline/us_daily_index/`）
INDEX_DIR = config.US_INDEX_DIR

#: 单只指数抓完后的休眠（与个股日线一致，温和限速）
PAUSE = float(config.CFG.get("sina_pause") or 0.3)


def _resolve_codes(codes: Any=None) -> Any:
    """`None` = 全部登记指数；否则校验每个 key 都在 `SYMBOL_MAP` 里（写错立即报错）。"""
    if not codes:
        return tuple(SYMBOL_MAP)
    out = tuple(str(code_text).strip().lower() for code_text in codes if str(code_text).strip())
    bad = [code_text for code_text in out if code_text not in SYMBOL_MAP]
    if bad:
        raise SystemExit(
            f"[us-index] 未知指数 key {bad}；可用 {sorted(SYMBOL_MAP)}"
            f"（映射真身 config.CFG['sina_us_index_symbols']）")
    return out


def index_path(key: str) -> str:
    """指数日线落盘路径：`data/kline/us_daily_index/{key}.parquet`。"""
    return os.path.join(INDEX_DIR, f"{key}.parquet")


def build_index(key: str) -> Any:
    """抓单个指数 → 契约列式 dict。返回 `(rec, err, source_first)`。

    不截断历史（训练要 2007 起，滚动分位还要更早预热）；`amount` 由 adapter 归一为 None。
    """
    sym = SYMBOL_MAP[key]
    rows = fetch_sina_rows(sym)
    if not rows:
        return None, "新浪返回 0 行", None
    rec = adapter.from_sina_us_daily(key, rows)
    if not rec.get("trade_date"):
        return None, "新浪返回 0 行（解析后为空）", None
    meta = adapter.meta_for(key, source="sina", adjust="none")
    meta["sina_symbol"] = sym
    errs = adapter.validate(rec, meta, kind="us_daily")
    if errs:
        return None, "契约校验失败: " + "; ".join(errs), None
    return rec, None, str(rec["trade_date"][0])


def fetch_index(*, codes: Any=None, refresh: Any=False, dry_run: Any=False) -> FetchResult:
    """抓美股指数日线并落盘（存在即跳过）。

    2026-11-12 起符合 `data.sources.fetch_contract` 契约：keyword-only、返回 `FetchResult`。

    `codes` 为空 = 全部登记指数；`refresh=True` 忽略已有文件；`dry_run=True` 只打印待抓清单。
    """
    keys = _resolve_codes(codes)
    todo = [key_name for key_name in keys if refresh or not exists(index_path(key_name))]
    print(f"[us-index] 指数 {len(keys)} 个（{list(keys)}），待抓 {len(todo)} 个，"
          f"目录 {INDEX_DIR}", flush=True)
    if dry_run:
        print(f"[us-index] dry-run：{todo or '（无待抓）'}", flush=True)
        return FetchResult.done("kline/us_daily_index",
                                detail={"dry_run": True, "todo": list(todo)})
    if not todo:
        print("[us-index] 全部已覆盖，无需抓取", flush=True)
        return FetchResult.done("kline/us_daily_index", skipped=len(keys))

    ensure_dir(INDEX_DIR)
    t0 = time.time()
    fails = {}
    for i, key in enumerate(todo, 1):
        sym = SYMBOL_MAP[key]
        try:
            rec, err, src_first = build_index(key)
        except Exception as e:  # noqa: BLE001  单只失败不影响其余（失败清单统一打印）
            rec, err, src_first = None, f"异常 {e}", None
        if rec is None:
            fails[key] = err
            print(f"[us-index] ✗ {key}（{sym}）{err}", flush=True)
            continue
        meta = adapter.meta_for(key, source="sina", adjust="none")
        meta.update({"sina_symbol": sym, "source_first_date": src_first,
                     "first_date": str(rec["trade_date"][0]),
                     "last_date": str(rec["trade_date"][-1])})
        save_json(rec, index_path(key), meta=meta)
        print(f"[us-index] ✓ {key}（{sym}）{len(rec['trade_date'])} 行 "
              f"{rec['trade_date'][0]}~{rec['trade_date'][-1]}"
              f"（非正价 / 缺 amount 按契约处理）", flush=True)
        if i < len(todo):
            time.sleep(PAUSE)
    print(f"[us-index] 完成：{len(todo) - len(fails)}/{len(todo)} 成功，"
          f"{time.time() - t0:.1f}s；目录 {INDEX_DIR}", flush=True)
    if fails:
        print(f"[us-index] ✗ 失败清单：{fails}", flush=True)
    return FetchResult.done("kline/us_daily_index", rows=len(todo) - len(fails),
                            failures={str(key_name): str(value) for key_name, value in fails.items()},
                            detail={"dir": INDEX_DIR})


def local_ranges(codes: Any=None) -> list:
    """已落盘指数的区间清单 `[{key, symbol, path, rows, first, last, meta}]`（不发请求）。

    给 `scripts/fetch.py us-index --list` 打印用；缺文件的项 `rows=0`。
    """
    out = []
    for key in _resolve_codes(codes):
        fp = index_path(key)
        rec, meta = (load_with_meta(fp, {}) if exists(fp) else ({}, {}))
        dates = (rec or {}).get("trade_date") or []
        out.append({"key": key, "symbol": SYMBOL_MAP.get(key), "path": fp,
                    "rows": len(dates),
                    "first": str(dates[0]) if dates else None,
                    "last": str(dates[-1]) if dates else None,
                    "meta": meta or {}})
    return out


__all__ = ["SYMBOL_MAP", "INDEX_DIR", "index_path", "build_index", "fetch_index",
           "local_ranges"]
