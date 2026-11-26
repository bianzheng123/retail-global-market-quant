# -*- coding: utf-8 -*-
"""validation/backtest/timing：**择时仓位**（与选股相乘的那一半）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/backtest/timing.py

## 为什么在评估域

择时与选股**互不干涉**：策略只回答「持有什么」（`structs/strategy::Selection`），
择时只回答「仓位多少」（本类），两者在**回测与推理**里相乘。所以它既不是策略的产物，
也不该定义在策略文件里；放在评估域，谁组合谁持有它的定义。

## 时点口径（与前视相关，不可改）

* `positions[t]` 必须是 **t 日开盘可执行**的仓位 —— `shift(1)` 在
  `timings/timing_signal.py::TimingStrategy.inference()` 里**只做一次**，
  本类不再位移（再移一次等于把仓位推迟一天）；
* `dates` 与 `positions` 等长、日期升序；无择时（满仓持有）时全为 `1.0`。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Timing:
    """逐交易日的目标总仓位（`0~1`，可含现金等价物）。

    职责
    ----
    ① 承载「每天允许投多少比例到股票」这一条序列，供回测与推理相乘
    ② 与选股结果解耦：同一份择时序列可以配任何一组持仓

    输入输出
        `dates` / `positions` 等长且日期升序；空序列 = 没有择时信息（调用方按满仓处理）。

    谁调用它
        `Backtesting.evaluate`（持仓 × 仓位）、`Inference.inference`（线上目标仓位）。

    明确不做什么
        不做位移（`shift(1)` 在 `TimingStrategy.inference()` 里做一次）、不选股、不算净值。
    """

    #: 交易日序列（`YYYYMMDD`，升序）
    dates: tuple[str, ...] = ()
    #: 与 `dates` 等长的目标总仓位（`0~1`；t 日开盘可执行）
    positions: tuple[float, ...] = ()

    def __str__(self) -> str:
        """一行可读摘要：期数 · 仓位均值 · 区间。"""
        n = len(self.positions)
        if not n or not self.dates:
            return "Timing · 空（按满仓处理）"
        avg = sum(self.positions) / n
        return f"Timing · {n} 期 · 仓位均值 {avg:.2f} · {self.dates[0]}~{self.dates[-1]}"


__all__ = ["Timing"]
