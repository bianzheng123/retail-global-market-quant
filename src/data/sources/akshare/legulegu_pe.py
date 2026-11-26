# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/akshare/legulegu_pe.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/hk_index_valuation

fetch_legulegu_pe：**恒生指数月度静态 PE + 月度股息率（1973-05 起）**（乐咕乐股）。

## 为什么需要它

恒指「36 年超长样本」档（`experiment/keep/择时-港股-指数择时/恒指36年静态PE`）用的是月度静态 PE：
蛋卷 TTM 只到 2016-11，撑不起超长样本；恒生官方 xlsx 只给最近 13 个月，只能做口径校验。
乐咕 `api/stockdata/hs?indexCode=HSI` 是唯一能拿到 1973 年起的序列，且实测与恒生官方
12 个月末值 **12/12 完全相等**（研究侧已核；原 `research/恒生指数估值择时策略/` 2026-11-18 已删除，结论见 `research/keep/研究台账.md`「恒生指数估值择时策略」条）。

## 口径

| 项 | 口径 |
|---|---|
| 频率 | **月度**（月末加权平均**静态** PE，与 TTM 口径不同，**不可混说**） |
| 覆盖 | PE 1973-05 起；股息率（`dvRatio`）1997-12 起 |
| `indexCode` | 只有 `HSI` 有序列；`HSTECH` 返回空（已实测）→ 恒科没有超长样本 |
| 缺失表示 | 该站把「缺失」写成 `0.0`（恒指股息率从未为 0）→ 落盘时把 ≤0 一律转 `NaN` |

## 落盘

| 路径 | 内容 |
|---|---|
| `data/kline/hk_index_valuation/hsi_monthly_static.parquet` | `trade_date / pe / dy`（月度；`dy` 单位 %） |

用法（库模块，无 CLI；手工补数走 `scripts/fetch.py hk-index-pe --monthly`）：

    python scripts/fetch.py hk-index-pe --monthly
    python scripts/fetch.py hk-index-pe --monthly --refresh
"""
from __future__ import annotations

import os
import sys
from typing import Optional

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

from data.sources.fetch_contract import FetchResult  # noqa: E402
from data.store import paths as config  # noqa: E402
from common.util.io import load_any, save_any  # noqa: E402

#: 唯一有序列的指数（`indexCode=HSTECH` 返回空，2026-11 实测）
LEGULEGU_INDEX = "HSI"
_URL = "https://legulegu.com/api/stockdata/hs"
_REFERER = "https://legulegu.com/stockdata/market/hk/dv/hsi"
_PATH_NAME = "hsi_monthly_static.parquet"


def _path() -> str:
    return os.path.join(config.HK_INDEX_VALUATION_DIR, _PATH_NAME)


def fetch_legulegu_pe(*, refresh: bool = False) -> FetchResult:
    """抓恒指月度静态 PE + 股息率 → `hk_index_valuation/hsi_monthly_static.parquet`。

    token 由 akshare 的 `get_token_lg()` 现算（= `md5(当天日期)`），CSRF 取不到时退化只带 token。
    """
    path = _path()
    if not refresh:
        have = load_any(path, as_frame=True)
        if have is not None and len(have):
            print(f"[hk-index-pe] 已存在 {path}（{len(have)} 点）；要重抓请加 --refresh", flush=True)
            return FetchResult.done("valuation/hk_index_pe_monthly", rows=len(have),
                                    skipped=1, detail={"path": path})

    from akshare.stock.valuation.stock_a_indicator import get_token_lg
    from akshare.utils import http as ak_http

    params = {"token": get_token_lg(), "indexCode": LEGULEGU_INDEX}
    kwargs: dict = {}
    try:                                              # CSRF 取不到时退化（实测仅需 token 也能过）
        from akshare.stock.valuation.stock_a_indicator import get_cookie_csrf
        kwargs = get_cookie_csrf(url=_REFERER)
    except Exception as exc:                          # noqa: BLE001
        print(f"[hk-index-pe] ⚠️ 乐咕 CSRF 获取失败（{type(exc).__name__}），仅带 token 重试", flush=True)
    resp = ak_http.get(_URL, params=params, **kwargs)
    payload = resp.json()
    if not isinstance(payload, list) or not payload:
        return FetchResult.failed(
            "valuation/hk_index_pe_monthly",
            f"乐咕 {LEGULEGU_INDEX} 月度 PE 为空（该站只有 HSI 有 PE 序列）")
    frame = pd.DataFrame(payload)
    frame["trade_date"] = (pd.to_datetime(frame["date"], utc=True)
                           .dt.tz_convert("Asia/Shanghai").dt.strftime("%Y%m%d"))
    frame["pe"] = pd.to_numeric(frame["pe"], errors="coerce")
    # `dvRatio` = 月度股息率（%）；该站把缺失写成 0 → ≤0 一律视为缺失（恒指股息率从未为 0）
    frame["dy"] = pd.to_numeric(frame.get("dvRatio"), errors="coerce").where(lambda s: s > 0)
    frame = (frame[["trade_date", "pe", "dy"]].dropna(subset=["pe"])
             .drop_duplicates("trade_date", keep="last").sort_values("trade_date")
             .reset_index(drop=True))
    os.makedirs(config.HK_INDEX_VALUATION_DIR, exist_ok=True)
    save_any(frame, path,
             meta={"source": "legulegu.com/api/stockdata/hs",
                   "index_code": LEGULEGU_INDEX,
                   "unit": "PE = 月末加权平均静态 PE（倍）；dy = 月度股息率（%）",
                   "note": "月度；与蛋卷周频 PE-TTM 口径不同、不可混说；dy 的 0 值已转 NaN"})
    dy_ok = frame.dropna(subset=["dy"])
    print(f"[hk-index-pe] -> {path}（{len(frame)} 点 {frame['trade_date'].iloc[0]}~"
          f"{frame['trade_date'].iloc[-1]}；股息率 {len(dy_ok)} 点"
          f"{'，' + dy_ok['trade_date'].iloc[0] + ' 起' if len(dy_ok) else ''}）", flush=True)
    return FetchResult.done("valuation/hk_index_pe_monthly", rows=len(frame),
                            detail={"path": path, "dy_rows": int(len(dy_ok))})


def load_hsi_monthly_static() -> Optional[pd.DataFrame]:
    """读已落盘的恒指月度静态 PE（`trade_date/pe/dy`）；缺文件返回 None。"""
    return load_any(_path(), as_frame=True)


__all__ = ["LEGULEGU_INDEX", "fetch_legulegu_pe", "load_hsi_monthly_static"]
