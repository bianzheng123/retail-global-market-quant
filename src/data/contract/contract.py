# -*- coding: utf-8 -*-
"""data/contract/contract：**存储契约**（源格式归一 + 板块口径 + 完整性自检）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/contract/contract.py

三件事各有实现来源，本类只做**统一入口**：
`format_adapter.py`（列名 / 单位 / 复权口径）、`board.py`（代码 → 市场 → 板块）、
`integrity_check.py`（列名 / 单位 / 主键 / 区间覆盖）。
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from data.contract import board as board_mod
from data.contract import format_adapter as adapter


class Contract:
    """存储契约：**源格式归一 + 板块口径 + 完整性自检**。

    职责
    ----
    ① 归一：任何源的数据落盘前都转成契约列（`ts_code` / `vol` 手 / `amount` 千元）
       （→ `format_adapter.py::from_*`）
    ② 板块口径：代码 → 市场 → 板块的唯一判定（→ `board.py::board_of` / `boards_of_market`）
    ③ 自检：列名 / 单位 / 主键 / 区间覆盖（→ `integrity_check.py`）

    输入输出
        `normalize(source, rows)` → 契约列的数据；`board_of(code)` → 板块短名；
        自检见 `Freshness.check`（同一份判据，不在两处各写一遍）。

    谁调用它
        `Sources.fetch()`（落盘前归一）、`RawDataCollector`（板块范围）、`Freshness.check`（校验）。

    明确不做什么
        不下载、不存盘（`Store`）、不做业务计算（板块只判口径，不选股）。
    """

    #: 源短名 → 归一函数（键是本类认的 `source`，不是模块名）
    _ADAPTERS = {
        "baostock_daily": adapter.from_baostock_daily,
        "baostock_min": adapter.from_baostock_min,
        "futu_min": adapter.from_futu_min,
        "futu_snapshot": adapter.from_futu_snapshot,
        "index_daily": adapter.from_index_daily,
        "index_dailybasic": adapter.from_index_dailybasic,
    }

    def normalize(self, source: str, rows: Any) -> Any:
        """把某源的行数据转成契约列（列名 / 单位 / 复权口径统一）。

        输入：`source` = 源短名（`baostock_daily` / `baostock_min` / `futu_min` /
        `futu_snapshot` / `index_daily` / `index_dailybasic`）；
        `rows` = 该源的行数据，或 `(ts_code, rows)` 二元组（多数归一函数需要代码）。
        输出：契约列的数据（与 `data/contract/format_adapter.py` 的返回一致）。
        禁止：未知源不得静默透传（口径没归一就落盘 = 数据契约破了）。
        """
        key = str(source or "").strip().lower()
        fn: Callable[..., Any] | None = self._ADAPTERS.get(key)
        if fn is None:
            raise ValueError(f"未知源 {source!r}；可选 {sorted(self._ADAPTERS)}")
        if isinstance(rows, tuple) and len(rows) == 2 and isinstance(rows[0], str):
            return fn(*rows)
        return fn(rows)

    def board_of(self, code: str) -> str:
        """代码 → 全局板块名（`cn_main` / `cn_gem` / … / `us_all`）。

        输入：`code` = 带后缀的代码（`600519.SH`）或裸代码（`AAPL`）。
        输出：全局板块名；判不出（未知后缀等）返回空串，不得静默归入某个板块。
        """
        return str(board_mod.board_of(code) or "")

    def __str__(self) -> str:
        """一行可读摘要：契约列数 · 市场数 · 板块数。"""
        cols = len(getattr(adapter, "FIELDS_BAOSTOCK_DAILY", ()) or ())
        markets = [market_name for market_name in ("cn", "hk", "us") if board_mod.boards_of_market(market_name)]
        boards = {b for market_name in markets for b in board_mod.boards_of_market(market_name)}
        return f"契约 · {cols} 列 · 市场 {len(markets)} · 板块 {len(boards)}"

    def _adapters(self) -> Mapping[str, Callable[..., Any]]:
        """本类支持的归一函数表（只读；键即 `normalize()` 认的 `source`）。"""
        return dict(self._ADAPTERS)


__all__ = ["Contract"]
