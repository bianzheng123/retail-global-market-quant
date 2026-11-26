# -*- coding: utf-8 -*-
"""validation.tuning：**回测协调器**（划分 / 预热归属 / 折循环 / 选参），与市场、因子、策略无关。

## 职责（用户 2026-11-11 决议，只做这四件事）

| # | 职责 | 模块 |
|---|---|---|
| ① | **数据集划分**（全项目唯一一处）+ 折清单派生 | `split_plan.py` |
| ② | **预热归属**（数值由策略给，规则由本层执行） | `split_plan.py` |
| ③ | **折循环**：逐折执行、断点续跑、失败隔离、样本外拼接 | `loop.py` |
| ④ | **选参**：候选空间展开 + 按指标选优 | `select.py` |

三段行为契约在 `method.py`：`fit_train` / `select_valid` / `evaluate_test`。
具体策略（`equity_selection.multifactor` / `equity_selection.earnings_event`）只实现这三个钩子 + 数据装配
（`prepare` / `fold_data`）+ 日历（`calendar`），**不再自带折循环与划分逻辑**。

## 一段最小实现

```python
from validation.tuning import SegmentMethod, WfoContext, loop

class MyMethod(SegmentMethod):
    name = "my"
    def calendar(self):   return trade_days          # 策略提供
    def fit_train(self, train):  ...                 # 只读 train
    def select_valid(self, fitted, valid): ...       # 只在候选里挑
    def evaluate_test(self, chosen, test): ...       # 只评估一次，返回 FoldResult

results, fails = loop.run_folds(MyMethod(), WfoContext(out_dir="...", spec=fold_spec, schema="my1"))
```

## 分层红线

本包（含 `plan/method/loop/select`）**不得 import** `equity_selection.multifactor.*` / `data.*` /
`timings.*` / `equity_selection.earnings_event.*` / `index.*`，也不得 import `validation.backtest.portfolio` / `facade`；只允许调 `validation.backtest` 的
`BacktestEngine` 与 `metrics`。日历、行情、因子、基准全部由策略域注入。

## 与 `validation.wfo` 的关系

`wfo/` 是**底层执行骨架**（`FoldSpec` 折几何 / `windows` 折划分 / `runner` 折串行 /
`protocol` 折产物契约 / `report` 样本外汇总）；本包是**对外协调层**：
划分统一走 `split_plan`，折循环统一走 `loop`，业务方不再直接碰 `split.py` 或 `windows.window`。
"""
from validation.tuning import grid_detect, loop, method, rank_rule, select, split_plan  # noqa: F401
from validation.tuning.method import (  # noqa: F401
    DEFAULT_BEHAVIORS, FoldOutcome, SegmentBehavior, SegmentMethod,
)
from validation.tuning.split_plan import (  # noqa: F401
    TRAIN, EVAL, SEGMENT_NAMES, Segment, SegmentPlan,
    by_months, by_ratio, by_years, confirm, days_of, describe_of, eff_days_of,
    fold_plan, fold_plans, summary_of,
)
from validation.tuning.select import (  # noqa: F401
    MAX_CANDIDATES, RankPolicy, Pick, by_prefix, expand_space, metrics_of, pick,
)
from validation.tuning.grid_detect import Expander, is_grid  # noqa: F401
from validation.wfo.protocol import FoldResult, FoldWindow, WfoContext  # noqa: F401

__all__ = [
    # 协调器
    "split_plan", "method", "loop", "select", "grid_detect",
    # 网格判定（纯判定：参数字典 → 是否出现数组）
    "is_grid", "Expander",
    # 定稿排序白名单（4 键；与 `select.RANK_KEYS`(6 键) 同名不同义，只导出模块不导出符号）
    "rank_rule",
    # 划分
    "TRAIN", "EVAL", "SEGMENT_NAMES",
    "Segment", "SegmentPlan",
    "by_ratio", "by_months", "by_years", "confirm", "fold_plan", "fold_plans",
    "summary_of", "describe_of", "days_of", "eff_days_of",
    # 两段契约
    "SegmentMethod", "SegmentBehavior", "DEFAULT_BEHAVIORS", "FoldOutcome",
    # 选参
    "RankPolicy", "Pick", "expand_space", "pick", "metrics_of", "by_prefix",
    "MAX_CANDIDATES",
    # 折循环用的对象（re-export 方便策略域一次 import）
    "FoldResult", "FoldWindow", "WfoContext",
]
