# -*- coding: utf-8 -*-
"""structs.strategy：**策略抽象层**。

## 两层抽象（参数粒度是唯一判据）

| 类型 | 是什么 | 文件 |
|---|---|---|
| `Strategy` | **一组确定参数**（调参期是候选，生产期是模型）；`params` / `fit` / `inference` / `describe` | `strategy.py` |
| `StockSelectionStrategy` | 选股侧单策略（额外要求 `selection` 投影持仓） | `strategy.py` |
| `StrategyManager` | **多组参数的管理者**；`prepare` 一次装配 + `train` 只展开候选 | `strategy_manager.py` |

## 不在这两个文件里的东西（避免误放回来）

| 概念 | 正确位置 | 理由 |
|---|---|---|
| 网格判定（单组 / 多组形态） | `validation.tuning.grid_detect.is_grid` | 只吃参数字典，不认识策略对象 |
| 逐组 fit / 逐组回测 / 定稿 | 策略线步骤编排 + `validation.tuning` | 三步都是公开接口，可单独重跑 |
| 逐组读数 | `validation.backtest.Backtesting.evaluate` | 评估域唯一入口 |
| 定稿规则 | `validation.tuning.Tuning.pick` + `SelectSpec` | 调参域；禁止在测试段挑档 |
| 落盘 | `validation.experiment_folder` + `validation.summary` | 路径统一由 `ExperimentFolder` 管 |

## 依赖方向

本包只依赖标准库；**不 import 任何策略包**、不 import `Backtesting` / `Tuning` / `DataSplitter`。
`validation`（切分 / 回测 / 调参）与三条策略域（`equity_selection/*`、`timings/*`）单向依赖本包。
"""
from .strategy import (
    Selection,
    StockSelectionStrategy,
    Strategy,
    StrategyOutput,
    check_strategy,
)
from .strategy_manager import StrategyManager
from .view import View

__all__ = [
    "Selection",
    "StockSelectionStrategy",
    "Strategy",
    "StrategyManager",
    "StrategyOutput",
    "View",
    "check_strategy",
]
