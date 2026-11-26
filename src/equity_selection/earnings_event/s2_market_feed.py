# -*- coding: utf-8 -*-
"""equity_selection/earnings_event/s2_market_feed：**行情读取**（财报线的第 2 步）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/earnings_event/s2_market_feed.py

这一步只做一件事：
**把这一批标的的行情面板读进来**（开高低收 / 成交额 / 市值），不筛股、不排期、不算信号。
实现唯一真身在数据层 `data/store/market_feed.py`（`load_panels` / `load_market`）。
"""
from __future__ import annotations

from typing import Any, Mapping

from common.error.errors import ConfigError


class MarketFeed:
    """行情读取：**按范围读面板**（财报线的输入来源）。

    职责
    ----
    ① 收范围：`codes`（标的）/ `start` / `end` / `market`（`cn` / `us`）与可选 `fields`；
    ② 读面板：调 `data.store.market_feed.load_panels`（分市场口径、缓存与列名归一都在底层）；
    ③ 交产物：`{"panels", "codes", "start", "end"}`。

    输入输出
        构造入参 `params` 即默认范围；`load(scope)` 的 `scope` 覆盖它（同键优先）。

    谁调用它
        `EarningsStrategy.fit()`（行情 → 排期 → 进出场）；线上 `Inference` 只读当日那一段。

    明确不做什么
        不筛股（`signals`）、不排期（`ScheduleStage`）、不算进出场（`EntryExitStage`）、不落盘。
    """

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        """`params` = 默认范围（`codes` / `start` / `end` / `market` / `fields`）。"""
        self._params = dict(params or {})

    def load(self, scope: Any = None) -> Any:
        """读一批标的的行情面板。

        输入：`scope` 覆盖构造期默认值；必须能取到 `codes` / `start` / `end`。
        输出：`{"panels", "codes", "start", "end"}`。
        禁止：在这里改标的范围（范围由配置与池决定）、静默忽略缺失的 `start`。
        """
        from data.store import market_feed

        scope_cfg = {**self._params, **dict(scope or {})}
        codes = [str(code_text) for code_text in (scope_cfg.get("codes") or ())]
        start, end = str(scope_cfg.get("start") or ""), str(scope_cfg.get("end") or "")
        if not codes or not start or not end:
            raise ConfigError(
                "[MarketFeed] 需要 codes / start / end（范围由配置与候选池给出，不在本类猜）")
        panels = market_data.load_panels(codes, start, end,
                                         fields=scope_cfg.get("fields"),
                                         verbose=bool(scope_cfg.get("verbose", True)),
                                         market=str(scope_cfg.get("market") or "us"))
        return {"panels": panels, "codes": tuple(codes), "start": start, "end": end}

    def __str__(self) -> str:
        """一行可读摘要：市场 · 标的数 · 区间。"""
        return (f"MarketFeed · {self._params.get('market') or 'us'} · "
                f"{len(self._params.get('codes') or ())} 只 · "
                f"{self._params.get('start') or '—'}~{self._params.get('end') or '—'}")


__all__ = ["MarketFeed"]
