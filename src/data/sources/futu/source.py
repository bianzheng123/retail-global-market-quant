# -*- coding: utf-8 -*-
"""data/sources/futu/source：**Futu 源**（港美日线首选 + 名单 / 财报 / 实时报价）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/futu/source.py

| 数据集 id | 抓什么 | 现有入口 |
|---|---|---|
| `kline/hk_daily` | 港股日线 | `futu/hk_kline.py::fetch_hk_kline` |
| `kline/us_daily` | 美股日线（首选源，5 分钟聚合成日线） | `futu/us_kline.py::fetch_us_kline` |
| `meta/hk_stock_list` | 港股名单 | `futu/hk_stock_list.py::fetch_hk_stock_list` |
| `meta/us_stock_list` | 美股名单 | `futu/us_stock_list.py::fetch_us_stock_list` |
| `meta/us_pool_codes` | 美股候选池 | `futu/us_pool.py::build_pool_codes` |
| `fundamental/us_earnings` | 美股财报日历 | `futu/us_earnings.py::fetch_earnings` |
| `realtime/index_quote` | 指数实时报价（覆盖写） | `futu/index_quote.py::fetch_quote` |
"""
from __future__ import annotations

from data.sources.source_base import DataSource, FetchOutcome


class FutuSource(DataSource):
    """Futu 源：港股 / 美股日线与名单、美股财报、A 股 1 分钟线、指数实时报价（**8 个数据集**）。"""

    key = "futu"

    DATASET_METHODS = {
        "kline/hk_daily": "hk_kline",
        "kline/us_daily": "us_kline",
        "meta/hk_stock_list": "hk_stock_list",
        "meta/us_stock_list": "us_stock_list",
        "meta/us_pool_codes": "us_pool",
        "fundamental/us_earnings": "us_earnings",
        "realtime/index_quote": "index_quote",
    }

    def hk_kline(self, *, codes: tuple[str, ...] | None = None, start: str | None = None,
                 end: str | None = None, refresh: bool = False, limit: int | None = None,
                 dry_run: bool = False) -> FetchOutcome:
        """**港股日线**（`kline/hk_daily`）：复权前后价格 + 成交额。"""
        return self._entry("kline/hk_daily", codes=codes, start=start, end=end,
                           refresh=refresh, limit=limit, dry_run=dry_run)

    def us_kline(self, *, codes: tuple[str, ...] | None = None, start: str | None = None,
                 end: str | None = None, refresh: bool = False, limit: int | None = None,
                 dry_run: bool = False) -> FetchOutcome:
        """**美股日线**（`kline/us_daily` 首选源）：5 分钟原始数据聚合成日线。"""
        return self._entry("kline/us_daily", codes=codes, start=start, end=end,
                           refresh=refresh, limit=limit, dry_run=dry_run)
    def hk_stock_list(self, *, refresh: bool = False) -> FetchOutcome:
        """**港股名单**（`meta/hk_stock_list`）。"""
        return self._entry("meta/hk_stock_list", refresh=refresh)

    def us_stock_list(self, *, refresh: bool = False) -> FetchOutcome:
        """**美股名单**（`meta/us_stock_list`）。"""
        return self._entry("meta/us_stock_list", refresh=refresh)

    def us_pool(self, *, refresh: bool = False) -> FetchOutcome:
        """**美股候选池**（`meta/us_pool_codes`）：财报趋势线的候选域。"""
        return self._entry("meta/us_pool_codes", refresh=refresh)

    def us_earnings(self, *, refresh: bool = False, start: str | None = None) -> FetchOutcome:
        """**美股财报日历**（`fundamental/us_earnings`）：报告日 / 预期 / 实际。"""
        return self._entry("fundamental/us_earnings", refresh=refresh, start=start)

    def index_quote(self, *, codes: tuple[str, ...] | None = None) -> FetchOutcome:
        """**指数实时报价**（`realtime/index_quote`，覆盖写）。"""
        return self._entry("realtime/index_quote", codes=codes)

    def _client(self) -> object:
        """Futu 客户端：OpenD 网关句柄（`futu/*.py` 内的连接装配，懒建复用）。"""
        if self._client_cache is None:
            from data.sources.futu import hk_kline

            self._client_cache = hk_kline
        return self._client_cache


__all__ = ["FutuSource"]
