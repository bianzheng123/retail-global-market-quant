# -*- coding: utf-8 -*-
"""timings/strategies/simple/dual_ma：**双均线择时**（快慢均线交叉 → 满仓 / 空仓）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/simple/dual_ma.py

实现是 `timings/s5_composite/signals.py::DualMaTiming`（`position_series(ctx)` 出每期仓位，已在末位
`shift(1)`）；本类把它装进 `TimingStrategy` 契约。五个参数（快线 / 慢线 / 价格口径…）**全由配置给**，
没有可学的东西，所以 `fit()` 只造对象。
"""
from __future__ import annotations

import inspect
from typing import Any

from timings.timing_signal import TimingStrategy
from validation.backtest.timing import Timing


class DualMaTiming(TimingStrategy):
    """双均线择时：**快慢均线交叉**决定总仓位（一档择时 = 一组均线参数）。

    职责
    ----
    ① `fit()`：按本组参数建出信号对象（参数全从配置来，无可学内容 → 直接返回自身）；
    ② `inference()`：用已建好的信号对象在**测试段 / 线上**出总仓位序列（→ `Timing`）。

    输入输出
        `sample` = 管理器装配好的信号上下文；`inference()` → `Timing`（**已 `shift(1)`**）。

    谁调用它
        `timing_spec.TimingItemSpec.resolve()`（`signal: dual_ma`）、`TimingManager.train()`。

    明确不做什么
        不选股、不回测、不定稿；不二次 `shift(1)`；不在这里给均线缺省值（那在配置里）。
    """

    name = "dual_ma"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (1, "build", "按配置建均线信号（快线 / 慢线 / 价格口径）"),
        (2, "position", "交叉给仓位（末位 shift(1)）"),
    )

    def __init__(self, config: Any, params: Any, folder: Any = None) -> None:
        super().__init__(config, params, folder)
        self._signal: Any = None

    @property
    def params(self) -> Any:
        """本档参数：均线参数（只读副本）。"""
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "DualMaTiming":
        """按本组参数建出信号对象（无可学参数，直接返回自身）。"""
        from timings.s5_composite import signals

        params_dict = dict(self._params or {})
        sig_params = inspect.signature(signals.DualMaTiming.__init__).parameters
        kwargs = {key_name: value for key_name, value in params_dict.items() if key_name in sig_params and key_name != "self"}
        self._signal = signals.DualMaTiming(**kwargs)
        return self

    def inference(self, sample: Any, view: Any) -> Timing:
        """用已建好的信号对象出总仓位序列。"""
        if self._signal is None:
            raise RuntimeError("[DualMaTiming] 先 fit()：信号对象还没建出来")
        from timings.timing_signal import _to_timing

        return _to_timing(self._signal.position_series(sample), sample)

    def __str__(self) -> str:
        """一行可读摘要：档名 · 参数个数。"""
        return f"dual_ma·{self.label or '-'}·{len(self._params or {})} 个参数"


__all__ = ["DualMaTiming"]
