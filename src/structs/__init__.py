# -*- coding: utf-8 -*-
"""structs：**结构契约层**。

## 这一层放什么

只放「跨域的结构与契约」——描述一个对象**是什么**，不描述**怎么算**：

| 子包 | 放什么 | 谁依赖它 |
|---|---|---|
| `structs/strategy/` | 策略抽象：`Strategy`（一组参数）/ `StockSelectionStrategy` / `StrategyManager`（多组参数）/ `Selection` / `StrategyOutput` / `StrategyEquitySelectionSpec` | `validation`（切分与回测只认契约）、三条选股线、`timings`、`inference` |

## 依赖方向（单向，最底层）

```text
structs  ←  validation / equity_selection / timings  ←  inference
```

- 本层**只依赖标准库**：不 import 任何策略包，也不 import `validation.backtest`（`Backtesting`）、
  `validation.tuning`（`Tuning`）、`validation.split`（`DataSplitter`）；
- 反过来，`validation` 与三条策略线单向依赖本层——契约放在被依赖的一方，
  验证域才能在不认识任何具体策略的前提下调用它们。

## 不放在这里的东西

| 概念 | 正确位置 | 理由 |
|---|---|---|
| 逐组回测读数 `Backtesting.evaluate` | `validation/backtest/` | 评估域实现 |
| 定稿规则 `Tuning.pick` | `validation/tuning/` | 调参域实现 |
| 网格形态判定 `grid_detect.is_grid` | `validation/tuning/` | 只吃参数字典，不认识策略对象 |
| 单资产择时的具体档位 | `timings/{multifactor,levels,dual_ma,none}/` | 策略实现，依赖本层的 `Strategy` |
"""
from __future__ import annotations

__all__: tuple[str, ...] = ()
