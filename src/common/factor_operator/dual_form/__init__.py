# -*- coding: utf-8 -*-
"""common.factor_operator.dual_form：**统一因子库的装载层与双形态适配层**（中立层）。

| 模块 | 职责 |
|---|---|
| `decl` | 一个因子的声明契约：`FactorDecl` + `EquitySpec` + `TimingSpec` |
| `catalog` | 装载 `config/factor_library/**`（`.py` 模块）、校验、三视图、`panel_plan()` |
| `capability` | AST 扫描公式体，判定「列内可算 / 纯截面」（fail-closed），供校验脚本与新增双形态因子时使用 |
| `single_asset` | 单标的行情 → T×1 面板字典，让面板公式可直接在单标的复用 |

词表（数据集 / 频率 / 子类 / 昂贵面板判定）在基础层 `common.vocab`，`decl` 与 `catalog` 直接 import 它。

依赖方向：`common` **不 import 任何策略线**；`equity_selection` / `timings` 只单向 import 本层。
"""
from __future__ import annotations

from common.factor_operator.dual_form import capability, catalog, decl, single_asset
from common.factor_operator.dual_form.catalog import (
    Entry, PanelPlan, describe, dual_ids, entry, equity_ids, equity_view, has, ids, load,
    needs_industry, needs_size, panel_plan, preprocess_snapshot, reset_cache, timing_ids,
    timing_only_ids, timing_view,
)
from common.factor_operator.dual_form.decl import EquitySpec, FactorDecl, TimingSpec

__all__ = [
    "Entry", "EquitySpec", "FactorDecl", "PanelPlan", "TimingSpec", "capability", "catalog",
    "decl", "describe", "dual_ids", "entry", "equity_ids", "equity_view", "has", "ids",
    "load", "needs_industry", "needs_size", "panel_plan", "preprocess_snapshot",
    "reset_cache", "single_asset", "timing_ids", "timing_only_ids", "timing_view",
]
