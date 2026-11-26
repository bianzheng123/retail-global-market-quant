# -*- coding: utf-8 -*-
"""**冻结快照**：2026-11-07 之前选股侧装配的实现（`TargetBuilder`），仅供等价性对拍。

## 为什么在 `test/` 里

原来的 `src/backtest/assembly.py` 是选股侧兼容壳：`TargetBuilder` 委托 `Portfolio`，
`build_targets` / `run_factor_backtest` 保留旧签名。2026-11-11 核实：**生产代码零调用**
（`stage.py` 直接 `Portfolio` + `Backtest`），只剩 `test/validation/test_portfolio.py`
用它做「合并成一个类不改变历史数字」的逐位对拍。因此整模块退役，只把被对拍用到的
`TargetBuilder` 冻结到这里——它不再是产品代码，**新代码请直接用
`validation.backtest.portfolio.Portfolio` + `validation.backtest.facade.Backtest`**。

## 它为什么仍然可信

`TargetBuilder` 的 `universe()` / `weights()` / `build()` 全部委托给 `Portfolio` 的同一套
`CrossSectionSelector` / `WeightScheme` / `trailing_vol` / `delisted_by`，所以对拍失败
只可能来自 `Portfolio` 的行为变化（这正是对拍要抓的），而不是这里的薄壳自己算错。

本文件不以 `test_` 开头，`test/run_all.py` 的递归收集不会把它当用例。
"""
from __future__ import annotations

from typing import Dict

from validation.backtest.engine import BacktestInput
from validation.backtest.portfolio import Portfolio


class TargetBuilder:
    """**薄壳**（2026-11-07）：选股链已上提为 `validation.backtest.portfolio.Portfolio`。

    `universe()` / `weights()` / `build()` 全部委托给 `Portfolio`
    （同一个 `CrossSectionSelector` / `WeightScheme` / `trailing_vol` / `delisted_by`），
    因此与 `Portfolio.run()` **逐位等价**。

    `hold_buffer`（排名缓冲带）：`buffer = 1.0` 时结果恒等于「直接取前 top_n」；
    `buffer > 1` 时老票只要不掉出前 `K = ceil(buffer × top_n)` 名就不卖。
    """

    def __init__(self, panels, ret_panel, pools, trade_days, top_n, exec_signal,
                 holding_weight: str = "equal", mv_loader=None, hw_params=None,
                 delist_map=None, hold_buffer: float = 1.0) -> None:
        self.trade_days = list(trade_days)
        self.top_n = int(top_n)
        self.exec_signal = dict(exec_signal or {})
        self.hold_buffer = float(hold_buffer if hold_buffer is not None else 1.0)
        self._pf = Portfolio(
            "TargetBuilder", mode="composite", trade_days=self.trade_days,
            exec_signal=self.exec_signal, holding_weight=holding_weight,
            pools=pools, delist_map=delist_map, panels=panels, ret_panel=ret_panel,
            top_n=self.top_n, hold_buffer=hold_buffer, hw_params=hw_params,
            mv_loader=mv_loader)

    def _pick(self, ranked: list) -> list:
        """按 `hold_buffer` 从完整降序名单里选出本期 top_n（委托 `Portfolio._pick`，无状态）。"""
        return self._pf._pick(ranked)  # noqa: SLF001  薄壳：状态在 Portfolio 实例上

    def universe(self) -> Dict[str, set]:
        """逐日成分股（委托 `Portfolio.universe()`）。"""
        return self._pf.universe()

    def weights(self) -> Dict[str, Dict[str, float]]:
        """逐步目标权重（委托 `Portfolio.weights()`；每次调用从零重跑状态机，幂等）。"""
        return self._pf.weights()

    def build(self) -> BacktestInput:
        """逐日成分股 + 逐步权重 → `BacktestInput`（回测框架的唯一输入）。"""
        return self._pf.run()
