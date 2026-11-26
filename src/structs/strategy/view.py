# -*- coding: utf-8 -*-
"""
structs/strategy/view：**策略唯一的输入契约**（`asof` + 交易日轴 + 数据根目录）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: structs/strategy/view.py

## 为什么只有三个字段

2026-11-20 用户口径：**输入只有一种**——「今天是哪天、有哪些交易日、数据在哪」。
因子面板、涨停图谱、事件表、分钟线这些差别**不属于输入契约**，它们由策略内部的数据访问
组件自管（读缓存 / 缺则现算 / 新鲜度 / 按 `asof` 截断）。

因此本类**刻意不提供** `wide()` / `panel()` / `factor()` 之类的业务方法：
一旦契约层认识「因子」，多因子线的数据格式就会绑架另外三条线，
`DataContext` + `run_live` 各写一遍取数的老问题就会重新长出来。

## 谁造它

| 驱动器 | 怎么造 |
|---|---|
| 回测（`validation/backtest`） | `View(asof="", days=全量交易日, root=数据根)` —— 空 `asof` = 不截断 |
| 线上（`inference`） | `View(asof=<信号日>, days=截断后的交易日, root=数据根)` |

策略只读这三个字段；**不许假设它们之外还有别的东西**。

## 依赖

只依赖标准库（本包整层如此：不 import pandas / numpy）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Tuple

__all__ = ["View"]


@dataclass(frozen=True)
class View:
    """一次策略运行的**全部输入**（除了策略自己的参数）。

    `asof`：信号日（`YYYYMMDD`）。**空串 = 不截断**（回测全段用；线上永远非空）。
    `days`：已按 `asof` 截断的交易日轴（升序；回测给全量）。
    `root`：数据根目录（策略据此读宽表/面板/事件表；由驱动器注入，不在策略里拼死路径）。
    `reader`：驱动器注入的**只读数据访问器**（线上是 `DataContext`，回测可给 `None`）。
        为什么留这个口子：宽表加载有缓存与截断逻辑，让策略自己再实现一遍就会分叉；
        但它**不属契约语义**——策略只能「有就用」，不能假设它是某个具体类型。
    """

    asof: str = ""
    days: Tuple[str, ...] = ()
    root: str = ""
    reader: Optional[Any] = None

    # ------------------------------------------------------------------ #
    @classmethod
    def of(cls, *, asof: str = "", days: Iterable[str] = (), root: str = "",
           reader: Optional[Any] = None) -> "View":
        """构造（统一做两件小事：`days` 升序去重、`asof` 归一成字符串）。"""
        axis = tuple(sorted({str(day) for day in (days or ()) if str(day)}))
        return cls(asof=str(asof or ""), days=axis, root=str(root or ""), reader=reader)

    @property
    def last(self) -> str:
        """视图内最后一个交易日（线上驱动的「信号日」= 这里；空视图给空串）。"""
        return self.days[-1] if self.days else ""

    def describe(self) -> str:
        """一行摘要（日志用）：`asof=… · N 日 · root=…`。"""
        return (f"asof={self.asof or '(全段)'} · {len(self.days)} 日 · "
                f"{self.days[0] if self.days else '-'}~{self.last or '-'}")
