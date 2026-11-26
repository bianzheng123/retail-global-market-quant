# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/akshare/hk_index.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/hk_index_daily

fetch_hk_index_daily：**港股指数日线**（恒生指数 HSI / 恒生科技 HSTECH）。

## 为什么需要它

`experiment/keep/择时-港股-指数择时/*` 五档要拿港股指数当 `method: index` 的持仓与择时对象，
而项目原有港股数据只有**个股**（`futu.hk_kline` → `data/kline/hk_daily/`），没有指数。
研究侧（原 `research/{恒生指数,恒生科技}估值择时策略/`，2026-11-18 已删除；结论见 `research/keep/研究台账.md`）用的是东财
`akshare.stock_hk_index_daily_em`，本模块与它**同源同口径**，保证读数可逐位复现。

## 口径

| 项 | 口径 |
|---|---|
| 数据源 | akshare `stock_hk_index_daily_em(symbol=...)`（东财港股指数页） |
| 代码 | `HSI`（恒生指数）、`HSTECH`（恒生科技）—— 直接是东财的 symbol，不是 ts_code |
| 落盘列 | `trade_date / open / high / low / close`（**只有 OHLC**：实测 2026-11-18 东财该接口列 = `date/open/high/low/latest`，**不提供成交量/成交额**；需要成交额请另接新浪 `stock_hk_index_daily_sina`） |
| 日期 | `YYYYMMDD` 字符串，升序、去重 |
| 收盘裁剪 | 丢掉 `> latest_closed_day("hk")` 的行（当日未收盘 bar 不进库；与 `predict` 的 live_bar 互补） |
| 复权 | 指数不复权（指数本身不除权） |

⚠️ 东财该接口的列名是 `date/open/high/low/latest`（`latest` = 收盘；**没有成交量/成交额列**），
解析时按位置+名字双保险；列名变更会明确报错并打印实际列名。

## 落盘

| 路径 | 内容 |
|---|---|
| `data/kline/hk_index_daily/{HSI,HSTECH}.parquet` | 日频 OHLC（无成交额） |

用法（库模块，无 CLI；手工补数走 `scripts/fetch.py hk-index`）：

    python scripts/fetch.py hk-index                          # HSI + HSTECH，存在即跳过
    python scripts/fetch.py hk-index --codes HSI --refresh     # 只重抓恒指
"""
from __future__ import annotations

import os
import sys
from typing import Optional

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

from data.sources.fetch_contract import FetchResult, norm_codes  # noqa: E402
from data.store import paths as config  # noqa: E402
from common.util.io import load_any, save_any  # noqa: E402

#: 默认抓这两条（与 `config/benchmark/official_index.yaml` 的 hsi / hstech 一一对应）
DEFAULT_CODES = ("HSI", "HSTECH")

#: 东财原始列名 → 落盘列名（`latest` 是「收盘」，`value` 是成交额，不同版本叫法不同）
_COLUMN_ALIASES = {
    "date": "trade_date",
    "open": "open",
    "high": "high",
    "low": "low",
    "latest": "close",
    "close": "close",
    "value": "amount",
    "amount": "amount",
}


def _normalize(frame: pd.DataFrame, *, drop_unclosed: bool = True) -> pd.DataFrame:
    """东财原始表 → `trade_date/open/high/low/close/amount`（升序、去重、按开关裁未收盘当日）。"""
    cols = {str(c).strip().lower(): c for c in frame.columns}
    mapped = {}
    for alias, target in _COLUMN_ALIASES.items():
        if alias in cols and target not in mapped:
            mapped[target] = cols[alias]
    if "trade_date" not in mapped or "close" not in mapped:
        raise SystemExit(
            f"[hk-index] 东财 `stock_hk_index_daily_em` 字段变了：实际列 {list(frame.columns)}；"
            f"至少需要 date + latest/close（改 `_COLUMN_ALIASES`）")
    out = frame[[mapped[k] for k in ("trade_date", "open", "high", "low", "close")
                 if k in mapped] + ([mapped["amount"]] if "amount" in mapped else [])].copy()
    out.columns = [k for k in ("trade_date", "open", "high", "low", "close") if k in mapped] + \
                  (["amount"] if "amount" in mapped else [])
    out["trade_date"] = (out["trade_date"].astype(str)
                         .str.replace("-", "", regex=False).str[:8])
    for column_name in out.columns:
        if column_name != "trade_date":
            out[column_name] = pd.to_numeric(out[column_name], errors="coerce")
    out = out.dropna(subset=["close"])
    out = out.drop_duplicates("trade_date", keep="last").sort_values("trade_date")
    # 裁掉当日未收盘 bar：> 最近一个已收盘交易日 的行一律不入库（开关见 fetch.yaml::hk_index）
    if drop_unclosed:
        try:
            from data.freshness.session import latest_closed_day
            closed = latest_closed_day("hk")
        except Exception:                                 # 日历不可用时不裁（reindex 会再过滤一层）
            closed = ""
        if closed:
            out = out[out["trade_date"] <= closed]
    return out.reset_index(drop=True)


def fetch_hk_index_daily(*, codes: Optional[object] = None,
                         refresh: bool = False) -> FetchResult:
    """抓港股指数日线 → `data/kline/hk_index_daily/{code}.parquet`（每指数一个文件）。

    存在即跳过（`refresh=True` 才重抓）；单条失败进 `failures`，不中断另一条。
    """
    from common.util import params as _params          # 真身：config/data/fetch.yaml::hk_index
    _cfg = dict((_params.load("data/fetch.yaml") or {}).get("hk_index") or {})
    wanted = norm_codes(codes) or tuple(_cfg.get("codes") or DEFAULT_CODES)
    drop_unclosed = bool(int(_cfg.get("drop_unclosed_bar", 1)))
    os.makedirs(config.HK_INDEX_DIR, exist_ok=True)
    failures: list = []
    rows_total = 0
    for code in wanted:
        path = os.path.join(config.HK_INDEX_DIR, f"{code}.parquet")
        if not refresh:
            have = load_any(path, as_frame=True)
            if have is not None and len(have):
                print(f"[hk-index] 已存在 {path}（{len(have)} 行）；要重抓请加 --refresh", flush=True)
                rows_total += len(have)
                continue
        import akshare as ak                           # 延迟 import：只有本模块需要
        try:
            raw = ak.stock_hk_index_daily_em(symbol=code)
        except Exception as exc:                       # 网络/页面变更：记失败，继续下一条
            failures.append(f"{code}: {exc}")
            print(f"[hk-index] ⚠️ {code} 抓取失败：{exc}", flush=True)
            continue
        if raw is None or not len(raw):
            failures.append(f"{code}: 接口返回空")
            print(f"[hk-index] ⚠️ {code} 接口返回空（网络或东财页面变更）", flush=True)
            continue
        wide = _normalize(raw, drop_unclosed=drop_unclosed)
        if wide.empty:
            failures.append(f"{code}: 归一后为空")
            print(f"[hk-index] ⚠️ {code} 归一后为空（列名或日期格式变更）", flush=True)
            continue
        save_any(wide, path,
                 meta={"source": "akshare stock_hk_index_daily_em",
                       "symbol": code,
                       "unit": "点位（OHLC；东财该接口无成交量/成交额）",
                       "note": "已剔除 > latest_closed_day('hk') 的未收盘当日 bar"})
        rows_total += len(wide)
        print(f"[hk-index] -> {path}（{len(wide)} 行 "
              f"{wide['trade_date'].iloc[0]}~{wide['trade_date'].iloc[-1]}）", flush=True)
    if failures and not rows_total:
        return FetchResult.failed("kline/hk_index_daily", "; ".join(failures))
    return FetchResult.done("kline/hk_index_daily", rows=rows_total,
                            detail={"failures": failures} if failures else {})


__all__ = ["DEFAULT_CODES", "fetch_hk_index_daily"]
