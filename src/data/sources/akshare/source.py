# -*- coding: utf-8 -*-
"""data/sources/akshare/source：**Akshare 源**（信用利差 / 美债收益率 / 美股日线最后一档）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/akshare/source.py

| 数据集 id | 抓什么 | 现有入口 |
|---|---|---|
| `credit/credit_spread` | 信用利差（AAA 中短票） | `akshare/credit.py::fetch_credit` |
| `rates/us_treasury` | 美债收益率（以 10Y 为主） | `akshare/us_treasury.py::fetch_us_treasury` |
| `kline/us_daily` | 美股日线**最后一档备源**（细粒度，无整批落盘入口） | `akshare/us_kline.py` |
"""
from __future__ import annotations

from data.sources.source_base import DataSource, FetchOutcome


class AkshareSource(DataSource):
    """Akshare 源：信用利差 + 美债收益率（+ 美股日线最后一档备源）。"""

    key = "akshare"

    DATASET_METHODS = {
        "credit/credit_spread": "credit",
        "rates/us_treasury": "us_treasury",
        # 2026-11-18：港股指数三件套（日线 / 周频 PE-TTM / 月度静态 PE）
        "kline/hk_index_daily": "hk_index",
        "valuation/hk_index_pe_ttm": "danjuan_pe",
        "valuation/hk_index_pe_monthly": "legulegu_pe",
    }

    def hk_index(self, *, codes: tuple[str, ...] | None = None, start: str | None = None,
                 end: str | None = None, refresh: bool = False) -> FetchOutcome:
        """**港股指数日线**（`kline/hk_index_daily`）：HSI / HSTECH 的 OHLC + 港元成交额。"""
        return self._entry("kline/hk_index_daily", codes=codes, start=start, end=end,
                           refresh=refresh)

    def danjuan_pe(self, *, codes: tuple[str, ...] | None = None, start: str | None = None,
                   end: str | None = None, refresh: bool = False) -> FetchOutcome:
        """**港股指数 PE-TTM 周频**（`valuation/hk_index_pe_ttm`）：蛋卷 HKHSI / HKHSTECH。"""
        return self._entry("valuation/hk_index_pe_ttm", codes=codes, start=start, end=end,
                           refresh=refresh)

    def legulegu_pe(self, *, codes: tuple[str, ...] | None = None, start: str | None = None,
                    end: str | None = None, refresh: bool = False) -> FetchOutcome:
        """**恒指月度静态 PE + 股息率**（`valuation/hk_index_pe_monthly`）：乐咕，1973-05 起。"""
        return self._entry("valuation/hk_index_pe_monthly", codes=codes, start=start, end=end,
                           refresh=refresh)

    def credit(self, *, start: str | None = None, end: str | None = None,
               refresh: bool = False) -> FetchOutcome:
        """**信用利差**（`credit/credit_spread`）：中债曲线算出的 AAA 中短票利差。"""
        return self._entry("credit/credit_spread", start=start, end=end, refresh=refresh)

    def us_treasury(self, *, start: str | None = None, end: str | None = None,
                    refresh: bool = False) -> FetchOutcome:
        """**美债收益率**（`rates/us_treasury`）：10Y 为主的期限结构。"""
        return self._entry("rates/us_treasury", start=start, end=end, refresh=refresh)

    def us_kline(self, *, codes: tuple[str, ...] | None = None, start: str | None = None,
                 end: str | None = None, refresh: bool = False) -> FetchOutcome:
        """**美股日线**（`kline/us_daily` 最后一档备源，细粒度，不独立落盘）。

        该条目没有整批落盘入口：仅在 `us_kline_router` 的前两档都失败时被逐票调用。
        """
        raise NotImplementedError(
            "akshare 美股日线是最后一档细粒度备源（无整批落盘入口）："
            "请走 kline/us_daily 的路由入口（data.sources.us_kline_router.fetch_kline）")

    def _client(self) -> object:
        """Akshare 客户端：HTTP 直连（无 token）；返回模块本身便于统一 `_client()` 口径。"""
        if self._client_cache is None:
            from data.sources.akshare import credit

            self._client_cache = credit
        return self._client_cache


__all__ = ["AkshareSource"]
