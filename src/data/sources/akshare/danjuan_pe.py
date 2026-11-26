# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/akshare/danjuan_pe.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/hk_index_valuation

fetch_danjuan_pe：**港股指数 PE-TTM（周频）**（蛋卷基金 / 韭圈儿同源口径）。

## 为什么需要它

港股指数择时的核心输入是「PE-TTM 的滚动分位」。恒生官方只发**最近 13 个月**的月度静态 PE，
不足以做 5 年分位；蛋卷（`danjuanfunds.com/djapi/index_eva/pe_history`）给的是长期序列，
研究侧（原 `research/{恒生指数,恒生科技}估值择时策略/`，2026-11-18 已删除；结论见 `research/keep/研究台账.md`）用的就是它，
本模块与它**同源同口径**。

## 口径（三条，缺一不可）

| 项 | 口径 |
|---|---|
| 代码 | **必须带 `HK` 前缀**：`HKHSI` / `HKHSTECH`（裸 `HSI` 返回空） |
| 频率 | **周频（每周一）**：HSI 2016-11-16 起、HSTECH 2020-07-27（指数发布日）起 |
| 观测日 | 落盘的 `trade_date` = **观测日**（不是对齐后的交易日）。分位必须按观测数算，见 `timings/expr/primitives.py::pe_pct` |

⚠️ 该序列是**第三方派生 PE-TTM**，与恒生官方月度静态 PE 差 2 倍 PE 上下，两者**不可混说、不可拼接**
（`index_spec.py::NOTES::hsi` 已写明）。

## 落盘

| 路径 | 内容 |
|---|---|
| `data/kline/hk_index_valuation/hsi.parquet` | `trade_date / pe_ttm`（周频） |
| `data/kline/hk_index_valuation/hstech.parquet` | 同上 |

用法（库模块，无 CLI；手工补数走 `scripts/fetch.py hk-index-pe`）：

    python scripts/fetch.py hk-index-pe                     # 两条都抓，存在即跳过
    python scripts/fetch.py hk-index-pe --refresh            # 全量重抓
"""
from __future__ import annotations

import os
import sys
from typing import Dict, Optional

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

from data.sources.fetch_contract import FetchResult  # noqa: E402
from data.store import paths as config  # noqa: E402
from common.util.io import load_any, save_any  # noqa: E402

#: 指数 key → 蛋卷代码（**HK 前缀不能省**，裸代码返回空序列）
DANJUAN_CODES: Dict[str, str] = {"hsi": "HKHSI", "hstech": "HKHSTECH"}

_URL = "https://danjuanfunds.com/djapi/index_eva/pe_history/{code}?day=all"
_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120 Safari/537.36"),
    "Referer": "https://danjuanfunds.com/",
}


def _path(key: str) -> str:
    return os.path.join(config.HK_INDEX_VALUATION_DIR, f"{key}.parquet")


def fetch_danjuan_pe(*, codes: Optional[object] = None, refresh: bool = False) -> FetchResult:
    """抓港股指数 PE-TTM 周频序列（每指数一个 parquet）。

    `codes` 接受指数 key（`hsi` / `hstech`）或蛋卷代码（`HKHSI`），缺省两条都抓。
    """
    import requests                                   # akshare 的传递依赖，非新增第三方

    if codes is None:
        wanted = list(DANJUAN_CODES)
    else:
        raw = codes if isinstance(codes, (list, tuple, set)) else str(codes).replace(",", " ").split()
        by_danjuan = {v.upper(): k for k, v in DANJUAN_CODES.items()}
        wanted = []
        for item in raw:
            text = str(item).strip()
            if not text:
                continue
            key = text.lower() if text.lower() in DANJUAN_CODES else by_danjuan.get(text.upper(), "")
            if not key:
                raise SystemExit(f"[hk-index-pe] 未知代码 {text!r}；可选 {sorted(DANJUAN_CODES)} "
                                 f"或其蛋卷代码 {sorted(DANJUAN_CODES.values())}")
            if key not in wanted:
                wanted.append(key)

    os.makedirs(config.HK_INDEX_VALUATION_DIR, exist_ok=True)
    failures: list = []
    rows_total = 0
    for key in wanted:
        path = _path(key)
        if not refresh:
            have = load_any(path, as_frame=True)
            if have is not None and len(have):
                print(f"[hk-index-pe] 已存在 {path}（{len(have)} 点）；要重抓请加 --refresh", flush=True)
                rows_total += len(have)
                continue
        code = DANJUAN_CODES[key]
        resp = requests.get(_URL.format(code=code), headers=_HEADERS, timeout=30)
        resp.raise_for_status()
        payload = (resp.json() or {}).get("data") or {}
        points = payload.get("index_eva_pe_growths") or []
        if not points:
            failures.append(f"{code}: 无 PE 序列")
            print(f"[hk-index-pe] ⚠️ 蛋卷 {code} 无 PE 序列（代码必须带 HK 前缀）", flush=True)
            continue
        frame = pd.DataFrame(points)
        frame["trade_date"] = (pd.to_datetime(frame["ts"], unit="ms", utc=True)
                               .dt.tz_convert("Asia/Shanghai").dt.strftime("%Y%m%d"))
        frame["pe_ttm"] = pd.to_numeric(frame.get("pe"), errors="coerce")
        frame = (frame[["trade_date", "pe_ttm"]].dropna()
                 .drop_duplicates("trade_date", keep="last").sort_values("trade_date")
                 .reset_index(drop=True))
        save_any(frame, path,
                 meta={"source": "danjuanfunds.com/djapi/index_eva/pe_history",
                       "code": code,
                       "unit": "倍（PE-TTM）；周频（每周一）",
                       "note": "trade_date = 观测日，未对齐交易日；分位须按观测数算"})
        rows_total += len(frame)
        print(f"[hk-index-pe] -> {path}（{len(frame)} 点 "
              f"{frame['trade_date'].iloc[0]}~{frame['trade_date'].iloc[-1]}）", flush=True)
    if failures and not rows_total:
        return FetchResult.failed("valuation/hk_index_pe_ttm", "; ".join(failures))
    return FetchResult.done("valuation/hk_index_pe_ttm", rows=rows_total,
                            detail={"failures": failures} if failures else {})


__all__ = ["DANJUAN_CODES", "fetch_danjuan_pe"]
