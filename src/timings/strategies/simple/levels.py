# -*- coding: utf-8 -*-
"""timings/strategies/simple/levels：**多档布尔择时**（阈值把信号切成 N 档，各档给不同仓位）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/simple/levels.py

实现是 `timings/s5_composite/signals.py::LevelsTiming`（`position_series(ctx)` 出每期仓位，已在末位
`shift(1)`）；本类把它装进 `TimingStrategy` 契约：`fit` 学阈值 / `inference` 出 `Timing`。
"""
from __future__ import annotations

from typing import Any

from timings.timing_signal import TimingStrategy
from validation.backtest.timing import Timing


class LevelsTiming(TimingStrategy):
    """多档布尔择时：**信号分档 → 各档仓位**（一档择时 = 一组阈值参数）。

    职责
    ----
    ① `fit()`：按本组参数建出信号对象（阈值档从 `params["levels"]` 来，缺省走配置档）；
    ② `inference()`：用已拟合的信号对象在**测试段 / 线上**出总仓位序列（→ `Timing`）。

    输入输出
        `sample` = 管理器装配好的信号上下文（`SingleAssetTiming` 用的那个 ctx）；
        `inference()` → `Timing`（期次 → 0~1，**已 `shift(1)`**，本类不再位移）。

    谁调用它
        `timing_spec.TimingItemSpec.resolve()`（`signal: levels`）、`TimingManager.train()`。

    明确不做什么
        不选股、不回测、不定稿；不在这里二次 `shift(1)`（位移只在信号实现里做一次）。

    必须同对象
        阈值在 `fit()` 学、在 `inference()` 用，只活在本对象上。
    """

    name = "levels"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (1, "learn", "学阈值档（levels / rule_learn）"),
        (2, "position", "按档给仓位（末位 shift(1)）"),
    )

    def __init__(self, config: Any, params: Any, folder: Any = None) -> None:
        super().__init__(config, params, folder)
        self._signal: Any = None

    @property
    def params(self) -> Any:
        """本档参数：阈值档表 / 规则学习参数（只读副本）。"""
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "LevelsTiming":
        """按本组参数建出信号对象（阈值全从 `params` / 配置来，不在此处给缺省数字）。"""
        from timings.s5_composite import signals

        params_dict = dict(self._params or {})
        self._signal = signals.LevelsTiming(
            levels=params_dict.get("levels"), rule_learn=params_dict.get("rule_learn"),
            norm_window=params_dict.get("norm_window"))
        return self

    def inference(self, sample: Any, view: Any) -> Timing:
        """用已拟合的信号对象出总仓位序列（`sample` 即信号上下文）。"""
        if self._signal is None:
            raise RuntimeError("[LevelsTiming] 先 fit()：阈值尚未学习")
        series = self._signal.position_series(sample)
        from timings.timing_signal import _to_timing  # 共用「信号序列 → Timing」的收尾

        return _to_timing(series, sample)

    def __str__(self) -> str:
        """一行可读摘要：档名 · 档数。"""
        levels = (self._params or {}).get("levels") or ()
        return f"levels·{self.label or '-'}·{len(levels)} 档"


__all__ = ["LevelsTiming"]
