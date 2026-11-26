# -*- coding: utf-8 -*-
"""timings.strategies.three_stage：**三段式择时**（独立档，与多因子择时零耦合）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/three_stage/three_stage.py

- `ThreeStageTiming`：`TimingStrategy` 薄包装（`signal: three_stage`，由 `timing_spec.SIGNALS` 分派）；
- `ThreeStageSignal`：状态机与全部规则（底部锁定 / 顶部锁定 / MA 趋势锚）。

策略出处：华福证券《微盘股择时：有效识别顶部风险，26 底部机遇的增强策略》。
"""
from timings.strategies.three_stage.three_stage import (  # noqa: F401
    ATR_MODES, MIN_DATA_COVERAGE, ThreeStageSignal, ThreeStageTiming,
)

__all__ = ["ATR_MODES", "MIN_DATA_COVERAGE", "ThreeStageSignal", "ThreeStageTiming"]
