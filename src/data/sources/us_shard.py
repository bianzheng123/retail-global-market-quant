# -*- coding: utf-8 -*-
"""data.sources.us_shard：把**美股按票目录**（`us_daily/{raw,hfq}/<code>.parquet`）里
尚未进入分片的交易日，归并进 `us_daily` 分片（`<field>/<year>.parquet` + `incremental/`）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/us_shard.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/us_daily

## 为什么需要它（2026-11-09）

这次存储换底只改了**读**：`earnings_timing` 已改用 `wide_store.load(market="us")` 读分片，
但美股抓数（`sina/us_kline.py`、`futu/us_kline.py`）仍然只写**按票文件**。
两边一对不上，美股分片的 `last_day` 就永远停在换底那天（实测 20261105），
10 小时后 timer 跑出来的仍是旧信号——**这不是"没上线"，是"上线了但数据不动"**。

本模块补的就是这一条断链：按票目录 → 分片。方向刻意选成「抓数不动、旁边加归并」，
因为两条抓数源（sina / futu）各自独立演进，改它们等于把两种数据源的行为都绑进来。

## 口径

| 分片表 | 来源 | 说明 |
|---|---|---|
| `raw_open/raw_close/raw_pre_close/raw_vol/raw_amount` | `US_RAW_DIR/<code>.parquet` 同名同名列 | 不复权 |
| `adj_factor` | **同一份 raw 按票文件里的日频 `adj_factor` 列** | `US_ADJ_DIR/` 是除权**事件**表（`ex_div_date/split_ratio/...`），不是日频序列，不能直接当宽表源 |
| `hfq_open/high/low/close` | `US_HFQ_DIR/<code>.parquet` 同名同名列 | 后复权 |

只写 `[分片 last_day + 1, 按票目录最新交易日]` 这个窗口（缺省最多 `lookback` 个交易日），
按自然年分组调用 `wide_store.append_wide`（它自带「内容全等 → skip」「行数变少 → 拒绝」），
因此**重复执行是幂等的、稳态零写**。
"""
import os
from typing import Dict, List, Optional

import pandas as pd

from data.sources.fetch_contract import FetchResult
from data.store import paths as config, wide_store, wide_meta
from common.util.io import read_panel

#: 分片表 → (配置常量名, 按票文件里的列名)
FIELD_SOURCE = {
    "raw_open": ("US_RAW_DIR", "open"),
    "raw_close": ("US_RAW_DIR", "close"),
    "raw_pre_close": ("US_RAW_DIR", "pre_close"),
    "raw_vol": ("US_RAW_DIR", "vol"),
    "raw_amount": ("US_RAW_DIR", "amount"),
    "adj_factor": ("US_RAW_DIR", "adj_factor"),
    "hfq_open": ("US_HFQ_DIR", "open"),
    "hfq_high": ("US_HFQ_DIR", "high"),
    "hfq_low": ("US_HFQ_DIR", "low"),
    "hfq_close": ("US_HFQ_DIR", "close"),
}

#: 判定「按票目录最新交易日」时抽样的文件数（美股各票交易日几乎一致，抽样足够，
#: 全量扫 1645 个文件只是为了取个日期，不值得）
SAMPLE_FOR_LATEST = 60


def _percode_codes(dirpath: str) -> List[str]:
    try:
        return sorted(file_name[:-len(".parquet")] for file_name in os.listdir(dirpath)
                      if file_name.endswith(".parquet"))
    except OSError:
        return []


def _latest_day(dirpath: str, codes: List[str]) -> str:
    """按票目录里的最新交易日（抽样 `SAMPLE_FOR_LATEST` 个文件取最大值）。"""
    latest = ""
    for code in codes[:SAMPLE_FOR_LATEST]:
        try:
            panel_df = read_panel(os.path.join(dirpath, f"{code}.parquet"), columns=["trade_date"])
        except Exception:                       # noqa: BLE001  单票坏掉不影响判定
            continue
        if panel_df is None or not len(panel_df):
            continue
        latest = max(latest, str(panel_df["trade_date"].max()))
    return latest


def _window(days: Optional[List[str]], last_day: str, percode_latest: str,
            lookback: int) -> List[str]:
    """要同步的交易日：显式 `days` 优先；否则取 `(last_day, percode_latest]` 的尾部若干天。"""
    if days:
        return sorted({str(day_text) for day_text in days})
    cand = _candidate_days(last_day, percode_latest)
    return cand[-max(1, int(lookback)):] if cand else []


def _candidate_days(last_day: str, percode_latest: str) -> List[str]:
    """`(last_day, percode_latest]` 区间内的候选日。

    美股没有本地交易日历（`trade_cal` 是 A 股），所以这里**不猜日历**：
    直接以按票文件里出现的日期为准（先扫 `trade_date` 列求并集要读全量文件，
    代价过高）。做法是取「首末之间的自然日」作为候选，再由后续「该日是否真有数据」
    的自然过滤把非交易日剔除（没有数据的自然日不会进入任何表）。
    """
    from datetime import date, timedelta

    if not last_day or not percode_latest:
        return []
    try:
        d0 = date(int(last_day[:4]), int(last_day[4:6]), int(last_day[6:8]))
        d1 = date(int(percode_latest[:4]), int(percode_latest[4:6]), int(percode_latest[6:8]))
    except ValueError:
        return []
    out = []
    cur = d0 + timedelta(days=1)
    while cur <= d1:
        out.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return out


def _frames_for(window: List[str], *, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """按票目录 → `{分片表: 日×票 截面}`（只保留 `window` 内的行）。"""
    want = set(window)
    raw_dir = config.US_RAW_DIR
    hfq_dir = config.US_HFQ_DIR
    codes = sorted(set(_percode_codes(raw_dir)) | set(_percode_codes(hfq_dir)))
    acc: Dict[str, Dict[str, Dict[str, float]]] = {name: {} for name in FIELD_SOURCE}
    for i, code in enumerate(codes):
        for name, (attr, col) in FIELD_SOURCE.items():
            path = os.path.join(getattr(config, attr), f"{code}.parquet")
            if not os.path.exists(path):
                continue
            try:
                panel_df = read_panel(path, columns=["trade_date", col])
            except Exception:                   # noqa: BLE001
                continue
            if panel_df is None or not len(panel_df):
                continue
            days = panel_df["trade_date"].astype(str)
            keep = days.isin(want)
            if not keep.any():
                continue
            sub = panel_df.loc[keep]
            for day_text, value in zip(days[keep], sub[col].tolist()):
                if value is None or (isinstance(value, float) and value != value):
                    continue
                acc[name].setdefault(str(day_text), {})[code] = float(value)
        if verbose and (i + 1) % 500 == 0:
            print(f"  [us-shard] 读按票 {i+1}/{len(codes)}", flush=True)
    frames = {}
    for name, rows in acc.items():
        if not rows:
            continue
        panel_df = pd.DataFrame.from_dict(rows, orient="index")
        panel_df.index = panel_df.index.astype(str)
        frames[name] = panel_df.sort_index()
    return frames


def sync_us_shards(*, days: Optional[List[str]] = None, lookback: int = 10,
                   market: str = "us", dry_run: bool = False,
                   verbose: bool = True) -> FetchResult:
    """把美股按票目录里「分片尚未覆盖的交易日」归并进 `us_daily` 分片。

    `detail["tables"]` = `{表名: append|skip|shrink_rejected|no_data}`；
    **任一表写入抛异常即向上传播**（调用方让该步/该策略失败，不允许「用旧数据出信号」）。
    2026-11-12 起符合 `data.sources.fetch_contract` 契约：keyword-only、返回 `FetchResult`。
    """
    raw_codes = _percode_codes(config.US_RAW_DIR)
    if not raw_codes:
        print("[us-shard] ⚠️ 美股按票目录为空，跳过同步", flush=True)
        return FetchResult.done("kline/us_daily", detail={"tables": {}})
    index_pos = wide_meta.read_field_index(market, "raw_close")
    last_day = str(index_pos.get("last_day") or "")
    percode_latest = _latest_day(config.US_HFQ_DIR, _percode_codes(config.US_HFQ_DIR)) \
        or _latest_day(config.US_RAW_DIR, raw_codes)
    window = _window(days, last_day, percode_latest, lookback)
    if not window:
        if verbose:
            print(f"[us-shard] 分片末日 {last_day or '(空)'} 已追平按票最新 {percode_latest or '?'}，"
                  f"无需同步", flush=True)
        return FetchResult.done("kline/us_daily",
                                detail={"tables": {name: "skip" for name in FIELD_SOURCE}})

    if verbose:
        print(f"[us-shard] 同步窗口 {window[0]}~{window[-1]}（{len(window)} 天）"
              f"｜分片末日 {last_day or '(空)'}｜按票最新 {percode_latest}", flush=True)
    frames = _frames_for(window, verbose=verbose)
    if not frames:
        print("[us-shard] ⚠️ 窗口内按票文件没有数据（数据源未发布？）", flush=True)
        return FetchResult.done("kline/us_daily",
                                detail={"tables": {name: "no_data" for name in FIELD_SOURCE}})
    if dry_run:
        for name, panel_df in frames.items():
            print(f"  [us-shard][dry-run] {name}: {panel_df.shape}", flush=True)
        return FetchResult.done("kline/us_daily",
                                detail={"tables": {name: "dry_run" for name in frames}})

    out: Dict[str, str] = {}
    with wide_store.use_market(market):
        for name, panel_df in frames.items():
            # `append_wide` 只接受同一年份 → 按年分组（12 月末到 1 月初的回填必须走到这里）
            years = sorted({day_text[:4] for day_text in panel_df.index})
            results = []
            for year_text in years:
                sub = panel_df.loc[[day_text for day_text in panel_df.index if day_text[:4] == year_text]]
                results.append(wide_store.append_wide(name, sub, reason="us_sync",
                                                       verbose=False))
            out[name] = "append" if "append" in results else results[0]
        for name in FIELD_SOURCE:
            out.setdefault(name, "no_data")
    if verbose:
        n_app = sum(1 for value in out.values() if value == "append")
        print(f"[us-shard] 完成：{n_app} 张表追加 / {len(out)-n_app} 张跳过或未变"
              f"｜分片末日 {wide_meta.read_field_index(market, 'raw_close').get('last_day')}",
              flush=True)
    return FetchResult.done("kline/us_daily", rows=len(out),
                            detail={"tables": out, "window": [window[0], window[-1]]})


__all__ = ["FIELD_SOURCE", "SAMPLE_FOR_LATEST", "sync_us_shards"]
