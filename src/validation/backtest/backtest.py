# -*- coding: utf-8 -*-
"""validation/backtest/backtest：**回测**（持仓目标 → 净值与指标）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/backtest/backtest.py

回测的唯一实现在 `engine.py`（`BacktestEngine`：行情张量只装配一次 + `IterationCalendar`
决定哪些交易日调仓 + `run` / `run_batch`），本类只立「评估域入口」这层契约：
**一次评估一次调用**，行情与成交口径由构造期注入、不在每次评估里重建。
"""
from __future__ import annotations

from typing import Any

from common.error.errors import ConfigError


class Backtesting:
    """**回测**：把一组持仓目标跑成净值与指标（超额、回撤、换手）。

    职责
    ----
    ① 接收持仓目标（`Selection` 的逐期持仓，或等价映射）与可选的择时仓位序列
    ② 调唯一回测实现（`BacktestEngine.run` / `run_batch`）推进成交与组合记账
    ③ 返回回测结果（曲线 / 指标 / 成交与换手读数），供报告与定稿使用

    输入输出
        `evaluate(targets)` → `BacktestResult`（单组）或 `[BacktestResult]`（多组同批）。
        `targets` 为序列时走 `run_batch`（共享行情，不重复上卡）。

    谁调用它
        策略线步骤编排的逐组取读数、三条策略线的 WFO / 网格、`DataSplitter` 的测试段评估。

    明确不做什么
        不选股（`Strategy.selection`）、不择时（`TimingStrategy`，仓位序列由外部传入）、
        不算报告（`rendering`）、不定稿（`Tuning.pick`）、不落盘（`ExperimentFolder`）。

    必须同对象
        `ExecutionModel` + 内核记账必须同一次推进：成交口径只构造一次，
        拆开会出现「按 A 口径成交、按 B 口径记账」。
    """

    def __init__(self, engine: Any) -> None:
        """`engine` = `validation.backtest.engine.BacktestEngine`（行情已装配）。"""
        if engine is None:
            raise ConfigError("[Backtesting] 需要 BacktestEngine（行情张量必须构造期装配一次）")
        self._engine = engine
        # 成交口径与行情同源、只构造一次：多组回测共用同一份（拆开就会出现「按 A 定价、按 B 记账」）
        from validation.backtest.execution_model import ExecutionModel

        self._execution = ExecutionModel(getattr(engine, "market", None),
                                         getattr(engine, "spec", None))

    def evaluate(self, targets: Any) -> Any:
        """跑一次回测。

        输入：`targets` = 持仓目标（映射）或目标序列（多组同批）；
        可选项（`position_series` / `exit_hints` / `start`）由调用方直接传给底层实现的那次调用。
        输出：`BacktestResult` 或 `[BacktestResult]`。
        禁止：在这里重选股、改持仓数、重算权重（回测只做「按目标成交」）。
        """
        if isinstance(targets, (list, tuple)):
            return self._engine.run_batch(list(targets))
        return self._engine.run(targets)

    def __str__(self) -> str:
        """一行可读摘要：迭代单位 · 是否开杠杆 · 成交价口径。"""
        unit = str(getattr(self._engine, "unit", "") or "day")
        spec = getattr(self._engine, "spec", None)
        lev = bool(getattr(spec, "allow_leverage", False))
        fill = str(getattr(spec, "fill_at", "") or "next_open")
        return (f"Backtesting · 迭代 {unit} · 杠杆 {'开' if lev else '关'} · 成交 {fill}"
                f" · {self._execution}")


__all__ = ["Backtesting"]
