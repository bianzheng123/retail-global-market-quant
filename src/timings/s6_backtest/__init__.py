# -*- coding: utf-8 -*-
"""timings.s6_backtest：**回测辅助件与分段绩效**（对应选股 s6，2026-11-11 由 s7 前移）。

`runner.py` 是**辅助件集合**（`scan_rows` / `train_window` / `run_folds`；「方案 → 仓位」的
零件已上移到 `timings.s5_composite.position_plan`），编排在 `index/study.py::run_index_strategy`；
`metrics.py` 分段绩效 9 列（指标本身薄包装 `validation.metrics.PerformanceMetrics`）。
**本文件不 re-export 任何符号**：调用方直接 import 上面的具体模块。
"""
