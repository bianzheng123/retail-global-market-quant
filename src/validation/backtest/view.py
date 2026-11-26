# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md「策略契约与跨线接口」章 · 统一输入（`validation/` 不在锚点扫描域，用章名定位）

backtest.view：**回测侧**的 `View` 构造器（`asof` 缺省 = 不截断，给全量交易日轴）。

只做一件事：把「数据根目录 + 交易日轴 + （可选）截止日」装成
`structs.strategy::View`。**中立域**：不 import 任何策略包（红线 3），
策略实例由调用方注入。

与线上侧（`inference/view.py`）的区别只有一处：线上 `reader` 是 `DataContext`，
回测给 `None`——历史数据由策略自己的 Source 从 `root` 读（读缓存/缺则现算）。
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

from structs.strategy.view import View

__all__ = ["view_of"]


def view_of(trade_days: Iterable[str], *, root: str = "", asof: str = "",
            reader: Optional[Any] = None) -> View:
    """构造回测视图；`asof` 非空时把交易日轴截断到该日（含）。

    截断规则与线上一致：`day <= asof`，**不向前预留**（预热窗由调用方给足起点，
    由调用方给足预热窗口）。
    """
    days = [str(day) for day in (trade_days or ())]
    if asof:
        days = [day for day in days if day <= str(asof)]
    return View.of(asof=str(asof or ""), days=days, root=str(root or ""), reader=reader)
