# -*- coding: utf-8 -*-
"""benchmark.official.fetch：官方指数的**补数入口**（subprocess 调既有脚本，不新写下载实现）。

| 市场 | 入口 | 说明 |
|---|---|---|
| A 股 | `python scripts/fetch.py index --task daily --codes <ts_code>` | tushare `index_daily`，存在即跳过 |
| 美股 | `python scripts/fetch.py us-index --codes <key>` | 新浪日线（`data/sources/sina/us_index.py`） |

执行器（超时 / 日志 / 环境开关）在 `benchmark/auto_fetch.py::run_fetch_cmd`，这里只声明命令与
「按候选代码顺序探测」的策略。
"""
from __future__ import annotations

from typing import Callable, Sequence

from benchmark.auto_fetch import run_fetch_cmd

#: A 股指数日线补数入口（`src/` 无命令行，入口只有根 train.py / scripts/）
FETCH_INDEX_CMD = ("scripts/fetch.py", "index", "--task", "daily")
#: 美股**指数**日线补数（择时训练对象 spx 等）
FETCH_US_INDEX_CMD = ("scripts/fetch.py", "us-index")


def official_fetcher(candidates: Sequence[str]) -> Callable[[], bool]:
    """A 股官方指数补数器：按候选顺序逐个试 `scripts/fetch.py index --task daily --codes <code>`。"""

    def _fetch() -> bool:
        for code in candidates:
            if run_fetch_cmd([*FETCH_INDEX_CMD, "--codes", str(code)],
                             what=f"指数日线 {code}"):
                return True
        return False

    return _fetch


def fetch_us_index(key: str = "spx") -> bool:
    """美股**指数**日线补数：`scripts/fetch.py us-index --codes <key>`（存在即跳过）。"""
    return run_fetch_cmd([*FETCH_US_INDEX_CMD, "--codes", str(key)], what=f"美股指数 {key}")


def us_index_fetcher(key: str) -> Callable[[], bool]:
    """`IndexDataSource.fetcher` 需要的零参形态（与 `official_fetcher` 同构）。"""

    def _fetch() -> bool:
        return fetch_us_index(key)

    return _fetch


__all__ = ["FETCH_INDEX_CMD", "FETCH_US_INDEX_CMD", "fetch_us_index",
           "official_fetcher", "us_index_fetcher"]
