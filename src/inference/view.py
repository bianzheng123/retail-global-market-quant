# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: inference/view.py

inference.view：**线上侧**把 `DataContext` 包成策略唯一输入 `structs.strategy::View`。

## 为什么要有这一层

`DataContext`（第 2 步产物）带着缓存与截断逻辑，是「怎么读」；策略只该看到
「今天是哪天、有哪些交易日、数据在哪」（`View`）。本模块做的就是这一层适配：
**把线上数据源翻译成契约，而不是让策略认识 `DataContext`。**

`reader` 字段保留 `DataContext` 本身：策略若需要宽表切片可以「有就用」，
但它不属契约语义，策略不得假设它是某个具体类型（回测侧给的是 `None`）。

## 明确不做

- 不抓数、不校验新鲜度（那是 `s1_fetch` / `s4_position`）
- 不改 `asof` 语义：`asof` 非空时 `days` 必须已截断（`DataContext` 的访问器负责）
"""
from __future__ import annotations

from typing import Any, List

from structs.strategy.view import View

__all__ = ["view_of"]


def view_of(ctx: Any, *, asof: str = "", root: str = "") -> View:
    """`DataContext` → `View`（交易日轴按 `ctx` 已截断的结果原样取）。

    `ctx` 必须提供 `markets` 与 `trade_days(market, start, end)`；其余能力通过 `reader` 传给策略。
    """
    markets = tuple(getattr(ctx, "markets", ()) or ())
    days: List[str] = []
    for market in markets:
        try:
            days.extend(str(day) for day in (ctx.trade_days(market) or ()))
        except Exception:                                   # noqa: BLE001  单个市场失败不连坐
            continue
    if not days:
        days = [str(day) for day in (getattr(ctx, "wide_days", ()) or ())]
    return View.of(asof=str(asof or getattr(ctx, "asof", "") or ""),
                   days=days, root=str(root or getattr(ctx, "root", "") or ""),
                   reader=ctx)
