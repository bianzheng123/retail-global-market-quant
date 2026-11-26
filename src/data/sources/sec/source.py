# -*- coding: utf-8 -*-
"""data/sources/sec/source：**SEC 源**（美股流通股本）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/sec/source.py

| 数据集 id | 抓什么 | 现有入口 |
|---|---|---|
| `meta/us_shares` | 美股流通股本（按公告日生效） | `sec/shares.py::build_shares` |
"""
from __future__ import annotations

from data.sources.source_base import DataSource, FetchOutcome


class SecSource(DataSource):
    """SEC 源：美股流通股本（`meta/us_shares`，EDGAR XBRL，按 `filed_date` 生效）。"""

    key = "sec"

    DATASET_METHODS = {
        "meta/us_shares": "us_shares",
    }

    def us_shares(self, *, codes: tuple[str, ...] | None = None, refresh: bool = False,
                  limit: int | None = None, dry_run: bool = False) -> FetchOutcome:
        """**美股流通股本**（`meta/us_shares`）：按票抓 shares outstanding。"""
        return self._entry("meta/us_shares", codes=codes, refresh=refresh,
                           limit=limit, dry_run=dry_run)

    def _client(self) -> object:
        """SEC 客户端：`companyfacts.zip` 批量包缓存（`data/cache/sec/`），懒建复用。"""
        if self._client_cache is None:
            from data.sources.sec import shares

            self._client_cache = shares
        return self._client_cache


__all__ = ["SecSource"]
