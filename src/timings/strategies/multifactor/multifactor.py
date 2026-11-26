# -*- coding: utf-8 -*-
"""timings/strategies/multifactor/multifactor：**因子合成择时**（合成档的一档 = 一组因子参数）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/multifactor/multifactor.py

本类是因子合成档的 `TimingStrategy` 实现：`fit()` 学因子与权重、`inference()` 出总仓位、
`score()` 出 0~1 信号（可选能力，登记在 `timing_signal.OPTIONAL_METHODS`）。
"""
from __future__ import annotations

from typing import Any, Mapping

from timings.strategies.multifactor.composite_stage import TimingCompositeConfig, TimingCompositeStage
from timings.timing_signal import TimingStrategy
from validation.backtest.timing import Timing


class MultifactorTiming(TimingStrategy):
    """因子合成择时：**多因子 → 合成信号 → 分档仓位**（一档择时 = 一组因子参数）。

    职责
    ----
    ① `fit()`：只在训练段定出信号对象（权重只活在本对象上）；
    ② `inference()`：用已拟合的信号对象在测试段 / 线上出总仓位（`Timing`，已 `shift(1)`）；
    ③ `score()`：出 0~1 连续信号（评价 IC / 分位单调性；**可选能力**）。

    输入输出
        `params` 至少含 `ctx`（管理器装配的共享输入）；`inference()` → `Timing`。

    谁调用它
        `timing_spec.TimingItemSpec.resolve()`（`signal: composite`）、`TimingManager.train()`、
        择时线逐档编排（`fit` → 回测 → 定稿）。

    明确不做什么
        不选股、不回测、不定稿、不二次 `shift(1)`。

    必须同对象
        权重在 `fit()` 学、在 `inference()` 用：跨档共享会让「多档横向比」变成「互相偷看」。
    """

    name = "multifactor"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (1, "preprocess", "择时因子预处理（分位 / 中性化）"),
        (2, "single_filter", "IC / 稳定性 / 覆盖"),
        (3, "group_filter", "共线 / 选取"),
        (4, "composite", "定权 + 合成 → 仓位"),
    )

    def __init__(self, config: Any, params: Mapping[str, Any], folder: Any = None) -> None:
        super().__init__(config, params, folder)
        self._stage = TimingCompositeStage()
        self._fitted: Any = None

    @property
    def params(self) -> Mapping[str, Any]:
        """本档参数（因子清单 / 权重 / 分档 / 分位窗口；只读副本）。"""
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "MultifactorTiming":
        """按本组参数定出信号对象（训练段学权重；测试段只前向）。"""
        composite_cfg = TimingCompositeConfig(params={**dict(self._params or {}), "ctx": sample})
        self._fitted = self._stage._signal(composite_cfg)
        return self

    def inference(self, sample: Any, view: Any) -> Timing:
        """用已拟合的信号对象出总仓位序列。"""
        if self._fitted is None:
            self.fit(sample, None)
        from timings.timing_signal import _to_timing

        composite_cfg = TimingCompositeConfig(params={**dict(self._params or {}), "ctx": sample,
                                            "signal": self._fitted})
        return _to_timing(self._stage.composite(composite_cfg), sample)

    def score(self, sample: Any) -> Any:
        """出 0~1 连续信号（可选能力：IC / 分位单调性评价用）。"""
        if self._fitted is None:
            self.fit(sample, None)
        composite_cfg = TimingCompositeConfig(params={**dict(self._params or {}), "ctx": sample,
                                            "signal": self._fitted})
        return self._stage.score(composite_cfg)

    def __str__(self) -> str:
        """一行可读摘要：档名 · 步骤数 · 因子数。"""
        n = len((self._params or {}).get("factors") or ())
        return f"multifactor·{self.label or '-'}·{len(self.STEPS)} 步 / {n} 个因子"


__all__ = ["MultifactorTiming"]
