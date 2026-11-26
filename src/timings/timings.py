# -*- coding: utf-8 -*-
"""timings/timings：**择时管理器**（多档择时的装配与展开）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/timings.py

两个方法的分工与选股管理器一致：
`prepare()` **一次装配**（交易日轴 / 日收益 / 分位矩阵，各档共用），
`train()` **只产出各档对象**——不拟合、不回测、不定档（拟合 / 回测 / 定档由择时线逐档编排与 `validation` 完成）。

档位从哪来：`config.strategy_timings.resolve()`（分派唯一入口在 `timing_spec.py`），
本类不按 `signal` 分支，也不认识具体档位类。
"""
from __future__ import annotations

from typing import Any

from common.error.errors import ConfigError
from structs.strategy.strategy_manager import StrategyManager


class TimingManager(StrategyManager):
    """多档择时管理器：**prepare 一次装配 + train 只产出各档**。

    职责
    ----
    ① `prepare(sample, view)`：装配共享输入（交易日轴 / 市场侧日收益 / 分位矩阵），各档共用一次；
    ② `train(sample, view)`：按 `strategy_timings` 逐档解析成 `TimingStrategy`（顺序同 `items`）。

    输入输出
        构造入参 = 配置视图 + 实验目录；`prepare()` → 共享输入（`ctx`）；
        `train()` → `tuple[TimingStrategy, ...]`。

    谁调用它
        `strategy_timings.resolve()` 与择时线的逐档编排（`prepare` → `train`）。

    明确不做什么
        不拟合（逐档 `fit` 由择时线编排驱动）、不回测、不排序定档、不写报告；
        分派不在这里（一律 `strategy_timings.resolve()`）。

    必须同对象
        共享输入只装配一次、各档共用：每档自己重算分位矩阵会让「多档横向比」失去可比性。
    """

    domain = "timing"
    frame = "timings"

    def __init__(self, config: Any, folder: Any = None) -> None:
        """只记配置与实验目录；装配留给 `prepare()`。"""
        if config is None:
            raise ConfigError("[TimingManager] 需要配置视图（含 strategy_timings 块）")
        self.config = config
        self.folder = folder
        self._prepared: Any = None

    def prepare(self, sample: Any, view: Any) -> Any:
        """装配共享输入（交易日轴 / 日收益 / 分位矩阵），返回它供各档复用。

        输入：`sample` / `view` = 本段样本与视图（装配口径由配置侧决定）。
        输出：共享输入（`ctx`）。
        禁止：每档各装一次（分位矩阵是全链路最贵的一步）。
        """
        builder = getattr(self.config, "prepare_inputs", None)
        prepared = builder(sample, view) if callable(builder) else getattr(
            self.config, "inputs", None)
        if prepared is None:
            prepared = sample
        self._prepared = prepared
        return prepared

    def train(self, sample: Any, view: Any) -> tuple[Any, ...]:
        """按 `strategy_timings` 逐档解析成择时对象（**只产出对象**，不拟合不定档）。"""
        spec = getattr(self.config, "strategy_timings", None)
        if spec is None:
            raise ConfigError("[TimingManager] 配置缺 strategy_timings 块")
        resolved = spec.resolve(folder=self.folder)
        if not resolved:
            raise ConfigError("[TimingManager] strategy_timings 没有解析出任何档位")
        return tuple(resolved)

    def __str__(self) -> str:
        """一行可读摘要：是否已装配 · 实验目录。"""
        state = "已装配" if self._prepared is not None else "未装配"
        return f"TimingManager · {state} · {str(self.folder or '—')}"


__all__ = ["TimingManager"]
