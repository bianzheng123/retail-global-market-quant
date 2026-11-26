# -*- coding: utf-8 -*-
"""data/sources/sina/source：**新浪源**（美股日线备源 + 美股指数）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/sina/source.py

| 数据集 id | 抓什么 | 现有入口 |
|---|---|---|
| `kline/us_daily` | 美股日线（备源） | `sina/us_kline.py::fetch_kline` |
| `kline/us_daily_index` | 美股指数日线（对照基准序列） | `sina/us_index.py::fetch_index` |
"""
from __future__ import annotations

from data.sources.source_base import DataSource, FetchOutcome


class SinaSource(DataSource):
    """新浪源：美股日线备源 + 美股指数（**2 个数据集**）。"""

    key = "sina"

    DATASET_METHODS = {
        "kline/us_daily": "us_kline",
        "kline/us_daily_index": "us_index",
    }

    def us_kline(self, *, codes: tuple[str, ...] | None = None, start: str | None = None,
                 end: str | None = None, refresh: bool = False, limit: int | None = None,
                 dry_run: bool = False) -> FetchOutcome:
        """**美股日线**（`kline/us_daily` 备源）：按票分页抓取后落盘。"""
        return self._entry("kline/us_daily", codes=codes, start=start, end=end,
                           refresh=refresh, limit=limit, dry_run=dry_run)

    def us_index(self, *, codes: tuple[str, ...] | None = None, refresh: bool = False,
                 dry_run: bool = False) -> FetchOutcome:
        """**美股指数日线**（`kline/us_daily_index`）：对照基准序列。"""
        return self._entry("kline/us_daily_index", codes=codes, refresh=refresh, dry_run=dry_run)

    def _client(self) -> object:
        """新浪客户端：HTTP 直连（无持久连接、无 token）；返回模块本身便于统一 `_client()` 口径。"""
        if self._client_cache is None:
            from data.sources.sina import us_kline

            self._client_cache = us_kline
        return self._client_cache


__all__ = ["SinaSource"]
