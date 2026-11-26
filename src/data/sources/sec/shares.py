# -*- coding: utf-8 -*-
"""SEC EDGAR 历史股本（XBRL `dei` / `us-gaap` 股本科目）→ `data/meta/us_shares.parquet`。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/sec/shares.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:meta/us_shares

## 数据是什么

每家公司**每次定期报告封面对外披露的在外股本**（shares outstanding），带两个日期：

| 字段 | 含义 | 用途 |
|---|---|---|
| `end_date` | 报告期末（股本数对应时点） | 展示/核对 |
| `filed_date` | **公告日**（该数字对外可见的那天） | **point-in-time 对齐的唯一依据** |
| `tag` | 取自哪条 XBRL 科目 | 质量分级：`dei` 最准，加权平均股本最粗 |
| `shares` | 股数（股，非千股） | × 收盘价 = 市值 |

## 科目回退链（`config/data/fetch.yaml::us_shares.tag_chain`）

1. `dei/EntityCommonStockSharesOutstanding` —— 封面页，精确；实测 600 只里 476 只（73.9% 市值）命中；
2. `us-gaap/CommonStockSharesOutstanding` —— 资产负债表期末股本（能补一部分多类股，如 GOOGL 12.294B）；
3. `us-gaap/WeightedAverageNumberOfDilutedSharesOutstanding` —— 利润表加权平均稀释股本（多类股兜底，误差 1~2%）。

**只有第 1 条完全没有记录时**才追 2/3（全市场 6500 只 × 3 科目会把 20 分钟拖成 7 小时）。
稀疏历史（如 XOM 的 dei 只有最近两年）由 `us_mv` 的 `derived` 兜底并按年计数披露。

## 为什么不用 tushare `us_daily.total_mv`

文档里确实有 `total_mv`，但本账号该接口限流 **1 次/小时**（实测原文报错），且需「美股历史日线」权限；
按这个额度拉 6500 只≈9 个月，不可用。SEC 全市场约 20 分钟（6 线程 + 8 req/s 节流）。

## 两种抓法：逐票 API vs 批量包（2026-11-12 实测后的取舍）

| 抓法 | 命令 | 请求数 | 实测耗时 | 适用 |
|---|---|---|---|---|
| 逐票 `companyconcept` | `us-shares [--all]` | 每票 1~3 次 | **SEC 单请求 1.2~1.5s**，6500 只并发 6 线程仍要 **4 小时** | 小范围补数 / 探针 |
| **批量 `companyfacts.zip`** | `us-shares --bulk` | **1 次**（1.42 GB） | 下载约 7 分钟 + 解压解析约 5 分钟 | **全市场（推荐）** |

批量包 `https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip` 含全市场所有 CIK 的
**全部 XBRL 科目历史**（解压后约 12 GB），逐个成员流式读取、只留 `tag_chain` 三条 → 一次拿全，
且能同时拿到 dei 与 us-gaap 两条链（逐票抓法为了控请求数，dei 有记录就不追 us-gaap）。

## 用法（本模块是库，无命令行；入口 `scripts/fetch.py us-shares`）

    python scripts/fetch.py us-shares --bulk          # 全市场（1.4GB 批量包，约 12 分钟，推荐）
    python scripts/fetch.py us-shares                 # 增量（已有记录的票跳过），当前抓数名单
    python scripts/fetch.py us-shares --all           # 全市场逐票 API（慢，约 4h；探针/补数用）
    python scripts/fetch.py us-shares --refresh       # 全部重抓（逐票）
    python scripts/fetch.py us-shares --codes AAPL,MSFT --limit 2 --check
"""
from __future__ import annotations

import concurrent.futures as _cf
import gzip
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from typing import Dict, Iterable, List, Optional, Sequence

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd

from common.util import params
from common.util.io import ensure_dir, load_json
from data.sources.fetch_contract import FetchResult
from data.store import paths as config

#: 参数真身（`config/data/fetch.yaml::us_shares`）
CFG = dict(params.load("data/fetch.yaml")["us_shares"])
UA = str(CFG["user_agent"])
RATE = max(1, int(CFG["rate_limit"]))
START = str(CFG["start"])
TAG_CHAIN = tuple(str(tag_item) for tag_item in CFG["tag_chain"])
PITCH = 1.0 / float(RATE)
WORKERS = int(CFG.get("workers", 6))

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CONCEPT_TPL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/{tax}/{tag}.json"
#: 批量包：全市场所有 CIK 的全部 XBRL 科目（1.42 GB zip，解压约 12 GB）；地址真身 = config/data/fetch.yaml
FACTS_URL = str(CFG.get("bulk_url") or
                "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip")

COLUMNS = ("ts_code", "cik", "taxonomy", "tag", "end_date", "filed_date", "form", "shares")


# --------------------------------------------------------------------------- #
# HTTP（SEC 要求 UA 带联系方式；gzip + 重试）
# --------------------------------------------------------------------------- #
def _get_json(url: str, retry: int = 3) -> dict:
    last = None
    for i in range(retry + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=30) as record:
                raw = record.read()
                if record.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last = e
        except Exception as e:                                    # noqa: BLE001
            last = e
        if i < retry:
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"SEC 请求失败 {url}: {last}")


_THROTTLE_LOCK = threading.Lock()
_THROTTLE_NEXT = [0.0]


def _throttle() -> None:
    """全局令牌桶：所有线程共用 `PITCH` 间隔（SEC 上限 10/s，config 取 8/s）。"""
    with _THROTTLE_LOCK:
        now = time.time()
        wait = _THROTTLE_NEXT[0] - now
        if wait > 0:
            time.sleep(wait)
            now += wait
        _THROTTLE_NEXT[0] = now + PITCH


def ticker_cik_map() -> Dict[str, str]:
    """`TICKER -> 10 位 CIK`（SEC 官方清单，约 1 万条；带点代码用 `-` 形式）。"""
    raw = _get_json(TICKERS_URL)
    return {str(record["ticker"]).upper(): str(record["cik_str"]).zfill(10) for record in raw.values()}


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def _rows_from_concept(ts_code: str, cik: str, tax_tag: str, payload: dict,
                       start: str) -> List[dict]:
    tax, tag = tax_tag.split("/", 1)
    units = (payload.get("units") or {}).get("shares") or []
    rows = []
    for u in units:
        try:
            sh = float(u["val"])
        except (TypeError, ValueError, KeyError):
            continue
        end = str(u.get("end") or "").replace("-", "")
        filed = str(u.get("filed") or "").replace("-", "")
        if not end or not filed or filed < start or sh <= 0:
            continue
        rows.append({"ts_code": ts_code, "cik": cik, "taxonomy": tax, "tag": tag,
                     "end_date": end, "filed_date": filed,
                     "form": str(u.get("form") or ""), "shares": sh})
    return rows


def _fetch_tag(ts_code: str, cik: str, tax_tag: str, start: str) -> List[dict]:
    tax, tag = tax_tag.split("/", 1)
    try:
        payload = _get_json(CONCEPT_TPL.format(cik=cik, tax=tax, tag=tag))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        raise
    _throttle()
    return _rows_from_concept(ts_code, cik, tax_tag, payload, start)


def fetch_one(ts_code: str, cik: str, *, start: str = START) -> tuple:
    """抓一只票的股本序列 `(rows, tags_used)`。

    先取 `dei`；**只有它完全没记录**才追其余科目并合并（同一 `filed_date` 以更靠前的科目为准）。
    稀疏历史不追（65 倍请求换不回来），由 `us_mv` 的 `derived` 兜底并计数。
    """
    rows = _fetch_tag(ts_code, cik, TAG_CHAIN[0], start)
    if not rows:
        seen = set()
        for tax_tag in TAG_CHAIN[1:]:
            for record in _fetch_tag(ts_code, cik, tax_tag, start):
                k = (record["filed_date"], record["end_date"])
                if k not in seen:
                    seen.add(k)
                    rows.append(record)
    tags = sorted({record["tag"] for record in rows})
    return rows, "+".join(tags)


# --------------------------------------------------------------------------- #
# 增量落盘
# --------------------------------------------------------------------------- #
def _flush(rows: List[dict], fails: List[dict], tag_stat: dict, *,
           replace: bool = False) -> None:
    """增量落盘（长任务每 500 只写一次，中断也只丢最后一批）。

    `replace=True`（批量包用）直接覆盖整表——批量一次就拿到全市场，叠加旧行只会留残渣。
    """
    if rows:
        new_df = pd.DataFrame(rows, columns=list(COLUMNS))
        old = None if replace else (
            pd.read_parquet(config.US_SHARES) if os.path.exists(config.US_SHARES) else None)
        panel_df = pd.concat([old, new_df], ignore_index=True) if old is not None and len(old) else new_df
        panel_df = panel_df.drop_duplicates(subset=["ts_code", "filed_date", "tag"], keep="last")
        ensure_dir(os.path.dirname(config.US_SHARES))
        panel_df.sort_values(["ts_code", "filed_date", "end_date"]).to_parquet(config.US_SHARES, index=False)
    if fails:
        fail_df = pd.DataFrame(fails, columns=["ts_code", "reason"])
        ensure_dir(os.path.dirname(config.US_SHARES_FAIL))
        old_f = None if replace else (
            pd.read_parquet(config.US_SHARES_FAIL) if os.path.exists(config.US_SHARES_FAIL) else None)
        if old_f is not None and len(old_f):
            fail_df = pd.concat([old_f, fail_df], ignore_index=True).drop_duplicates(subset=["ts_code"], keep="last")
        fail_df.to_parquet(config.US_SHARES_FAIL, index=False)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def universe_codes() -> List[str]:
    """**全市场清单**（`meta/us_stock_list` 的 ts_code）—— 真 PIT 的宇宙（2026-11-12 起）。"""
    rec = load_json(config.US_STOCK_LIST, None) or {}
    return [str(stock_code) for stock_code in (rec.get("ts_code") or [])]


def _default_codes() -> List[str]:
    """默认抓「美股抓数名单」里的票（`meta/us_pool_codes`；缺则退回全市场清单）。"""
    rec = load_json(config.US_POOL_CODES, None)
    if rec and rec.get("ts_code"):
        return [str(stock_code) for stock_code in rec["ts_code"]]
    return universe_codes()


def _existing_codes() -> set:
    if not os.path.exists(config.US_SHARES):
        return set()
    try:
        return set(pd.read_parquet(config.US_SHARES, columns=["ts_code"])["ts_code"].astype(str))
    except Exception:                                            # noqa: BLE001 坏文件当空
        return set()


def build_shares(*, codes: Optional[Sequence[str]] = None, start: Optional[str] = None,
                 refresh: bool = False, limit: Optional[int] = None,
                 all_codes: bool = False, workers: int = WORKERS,
                 dry_run: bool = False) -> FetchResult:
    """抓 SEC 历史股本 → `meta/us_shares.parquet`（增量：已有记录的票跳过）。

    `all_codes=True` = 用**全市场清单**（`meta/us_stock_list`，约 6500 只）当宇宙，
    这是真 PIT 的口径（`topk 600` 才真正筛人）；缺省只抓当前抓数名单。
    """
    start = str(start or START)
    want = [str(stock_code) for stock_code in (codes or (universe_codes() if all_codes else _default_codes()))]
    if limit:
        want = want[: int(limit)]
    done = set() if refresh else _existing_codes()
    todo = [stock_code for stock_code in want if stock_code not in done]
    print(f"[us-shares] 名单 {len(want)} 只（已有记录 {len(done & set(want))}，本次抓 {len(todo)}）", flush=True)
    if dry_run:
        return FetchResult.done("meta/us_shares", detail={"dry_run": True, "to_fetch": len(todo)})

    tk = ticker_cik_map()
    t0, rows, fails, tag_stat = time.time(), [], [], {}
    done_n = [0]

    def _one(code: str) -> None:
        _throttle()
        cik = tk.get(code.upper()) or tk.get(code.replace(".", "-").upper())
        if not cik:
            return code, [], "", "SEC 无 ticker→CIK 映射"
        try:
            got, tag_used = fetch_one(code, cik, start=start)
        except Exception as e:                                    # noqa: BLE001
            return code, [], "", f"抓取失败：{str(e)[:120]}"
        return code, got, tag_used, ("" if got else "三条股本科目均无记录")

    with _cf.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for code, got, tag_used, reason in ex.map(_one, todo):
            if got:
                rows.extend(got)
                tag_stat[tag_used] = tag_stat.get(tag_used, 0) + 1
            if reason:
                fails.append({"ts_code": code, "reason": reason})
            done_n[0] += 1
            i = done_n[0]
            if i % 500 == 0:
                _flush(rows, fails, tag_stat)
                rows, fails, tag_stat = [], [], {}
            if i % 100 == 0 or i == len(todo):
                print(f"  进度 {i}/{len(todo)}，失败 {len(fails)}，耗时 {time.time()-t0:.0f}s", flush=True)

    _flush(rows, fails, tag_stat)
    panel_df = pd.read_parquet(config.US_SHARES) if os.path.exists(config.US_SHARES) else pd.DataFrame(
        columns=list(COLUMNS))
    covered = int(panel_df["ts_code"].nunique()) if len(panel_df) else 0
    print(f"[us-shares] 落盘 {config.US_SHARES}：{len(panel_df)} 行 / {covered} 只；失败清单 "
          f"{config.US_SHARES_FAIL}（{len(fails)} 只为最后一批）", flush=True)
    return FetchResult.done("meta/us_shares", rows=len(panel_df),
                            detail={"path": config.US_SHARES, "codes": covered})


# --------------------------------------------------------------------------- #
# 批量包（全市场推荐）：companyfacts.zip
# --------------------------------------------------------------------------- #
def cik_ticker_map() -> Dict[str, str]:
    """`10 位 CIK -> TICKER`（ticker→CIK 的反查；同一 CIK 多 ticker 时优先无点写法）。"""
    out: Dict[str, str] = {}
    for tic, cik in ticker_cik_map().items():
        prev = out.get(cik)
        if prev is None or ("." in prev and "." not in tic):
            out[cik] = tic
    return out


def _download(url: str, dst: str, retry: int = 3, chunk: int = 1 << 20) -> str:
    """流式下载到 `dst.part` 再 rename（中断不留半截文件）；已存在且非空则直接复用。"""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"[us-shares] 复用已有批量包 {dst}（{os.path.getsize(dst)/2**20:.0f} MB）", flush=True)
        return dst
    ensure_dir(os.path.dirname(dst))
    part = dst + ".part"
    last = None
    for i in range(retry + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as response, open(part, "wb") as file_handle:
                total, got, t0 = int(record.headers.get("Content-Length") or 0), 0, time.time()
                while True:
                    chunk_bytes = record.read(chunk)
                    if not chunk_bytes:
                        break
                    file_handle.write(chunk_bytes)
                    got += len(chunk_bytes)
                    if total and got % (64 << 20) < chunk:
                        print(f"  下载 {got/2**20:.0f}/{total/2**20:.0f} MB "
                              f"（{got/2**20/max(time.time()-t0,1e-6):.1f} MB/s）", flush=True)
            os.replace(part, dst)
            return dst
        except Exception as e:                                    # noqa: BLE001
            last = e
            if i < retry:
                print(f"  下载失败（{str(e)[:80]}），{2*(i+1)}s 后重试", flush=True)
                time.sleep(2 * (i + 1))
    raise RuntimeError(f"SEC 批量包下载失败 {url}: {last}")


def _rows_from_facts(ts_code: str, cik: str, facts: dict, start: str) -> List[dict]:
    """从 `companyfacts` 的 `facts` 节点取 `tag_chain` 全部科目（同一 `(filed,end)` 保留靠前科目）。"""
    rows: List[dict] = []
    seen = set()
    for tax_tag in TAG_CHAIN:
        tax, tag = tax_tag.split("/", 1)
        node = (facts.get(tax) or {}).get(tag)
        if not node:
            continue
        for record in _rows_from_concept(ts_code, cik, tax_tag, node, start):
            k = (record["filed_date"], record["end_date"])
            if k in seen:                                         # 已有更精确科目覆盖
                continue
            seen.add(k)
            rows.append(record)
    return rows


def build_shares_bulk(*, codes: Optional[Sequence[str]] = None, start: Optional[str] = None,
                      all_codes: bool = True, dry_run: bool = False,
                      keep_zip: bool = True) -> FetchResult:
    """从 `companyfacts.zip` 一次提取全市场历史股本 → `meta/us_shares.parquet`（覆盖写入）。

    比逐票 API 快 20 倍以上（1 次下载 vs 6500 次请求），且**一次拿全 `tag_chain`**。
    `all_codes=True`（缺省）用全市场清单当宇宙；给 `codes` 则只保留这些票。
    """
    start = str(start or START)
    universe = [str(stock_code) for stock_code in (codes or universe_codes())]
    tk = ticker_cik_map()
    cik_of = {}
    for code in universe:
        cik = tk.get(code.upper()) or tk.get(code.replace(".", "-").upper())
        if cik:
            cik_of[code] = cik
    no_cik = [stock_code for stock_code in universe if stock_code not in cik_of]
    print(f"[us-shares] 批量模式：宇宙 {len(universe)} 只，可映射 CIK {len(cik_of)} 只，"
          f"无映射 {len(no_cik)} 只（记失败清单）", flush=True)
    if dry_run:
        return FetchResult.done("meta/us_shares", detail={"dry_run": True, "universe": len(universe),
                                                         "no_cik": len(no_cik)})

    zip_path = _download(FACTS_URL, config.SEC_FACTS_ZIP)
    # 同一 CIK 可能挂多个 ticker（BRK.A/BRK.B、GOOG/GOOGL 等）→ 一份 facts 要复制给全部代码，
    # 否则 dict 去重会静默丢掉其中一只（实测 6065 只 → 5442 个 CIK）。
    want: Dict[str, List[str]] = {}
    for code, cik in cik_of.items():
        want.setdefault(cik, []).append(code)
    t0 = time.time()
    rows, fails, tag_stat, hit = [], [], {}, set()
    first = [True]                                                # 首批 flush 覆盖、其余追加

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.startswith("CIK") and n.endswith(".json")]
        print(f"[us-shares] 批量包内 {len(names)} 个 CIK，按目标 {len(want)} 个 CIK / "
              f"{len(cik_of)} 只票过滤", flush=True)
        for k, name in enumerate(names, 1):
            cik = name[3:13]
            codes_of_cik = want.get(cik)
            if not codes_of_cik:
                continue
            try:
                with zf.open(name) as file_handle:
                    payload = json.load(file_handle)
            except Exception as e:                                # noqa: BLE001
                for code in codes_of_cik:
                    fails.append({"ts_code": code, "reason": f"批量包解析失败：{str(e)[:100]}"})
                continue
            facts = payload.get("facts") or {}
            for code in codes_of_cik:
                got = _rows_from_facts(code, cik, facts, start)
                if not got:
                    continue
                rows.extend(got)
                hit.add(code)
                for tg in sorted({record["tag"] for record in got}):
                    tag_stat[tg] = tag_stat.get(tg, 0) + 1
            if len(rows) >= 400000:                               # 内存与落盘节奏
                _flush(rows, fails, tag_stat, replace=first[0])
                first[0] = False
                rows, fails, tag_stat = [], [], {}
            if k % 2000 == 0:
                print(f"  扫描 {k}/{len(names)}，命中 {len(hit)} 只，耗时 {time.time()-t0:.0f}s", flush=True)

    seen_codes = hit | {fail_row["ts_code"] for fail_row in fails}
    for code in universe:
        if code not in seen_codes:
            fails.append({"ts_code": code, "reason": "批量包内无该 CIK 的股本科目记录"
                          if code in cik_of else "SEC 无 ticker→CIK 映射"})
    _flush(rows, fails, tag_stat, replace=first[0])
    if not keep_zip and os.path.exists(zip_path):
        os.remove(zip_path)

    panel_df = pd.read_parquet(config.US_SHARES)
    covered = int(panel_df["ts_code"].nunique()) if len(panel_df) else 0
    print(f"[us-shares] 落盘 {config.US_SHARES}：{len(panel_df)} 行 / {covered} 只"
          f"（宇宙 {len(universe)}，无记录 {len(universe)-covered}）；耗时 {time.time()-t0:.0f}s", flush=True)
    return FetchResult.done("meta/us_shares", rows=len(panel_df),
                            failures={fail_row["ts_code"]: fail_row["reason"] for fail_row in fails},
                            detail={"path": config.US_SHARES, "codes": covered,
                                    "universe": len(universe), "zip": zip_path})


__all__ = ["COLUMNS", "TAG_CHAIN", "build_shares", "build_shares_bulk", "universe_codes",
           "ticker_cik_map", "cik_ticker_map", "fetch_one"]
