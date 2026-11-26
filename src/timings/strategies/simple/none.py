# -*- coding: utf-8 -*-
"""timings/strategies/simple/none：**不择时（满仓对照）**。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/simple/none.py

`enabled: false` / `signal: null` 的档位在 `timings/s5_composite/variants.py::expand_timings`
里被压成一个 `{"label": "none"}` 变体；本类是该档的 `TimingStrategy` 实现（满仓）。
"""
from __future__ import annotations

from typing import Any

from timings.timing_signal import TimingStrategy
from validation.backtest.timing import Timing


class NoTiming(TimingStrategy):
    """不择时：**全期总仓位恒为 1.0**，作为扫描表里的基准行（对照「择时到底有没有用」）。

    职责
    ----
    ① `fit()`：无参数可学 → 直接返回自身（空拟合）；
    ② `inference()`：交易日轴全给 1.0 → **总仓位**（常量序列位移后不变，但仍走同一条收尾口径）。

    输入输出
        `params`：`{"signal": "none"}`（不择时档的唯一参数，保证「一组参数非空」的契约）；
        `inference()` → `Timing`（期次 → 1.0）。

    谁调用它
        `timing_spec.TimingItemSpec.resolve()`（`enabled: false` 或 `signal: null` 时构造）；
        与其他档一样由逐档编排驱动：`fit()` → `Backtesting.evaluate()`——没有特殊分支。

    明确不做什么
        不读因子、不看行情、不做回测、不做位移以外的任何处理。
    """

    name = "none"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (1, "hold", "全期满仓（1.0）：不择时对照基线"),
    )

    @property
    def params(self) -> Any:
        """本档参数：`{"signal": "none"}`（不择时档没有可调参数）。"""
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "NoTiming":
        """无参数可学 → 直接返回自身（空拟合）。"""
        return self

    def inference(self, sample: Any, view: Any) -> Timing:
        """交易日轴全给 1.0 → `Timing`（总仓位）。

        输入：`view` 优先用测试段（`view.test.days`），无段视图时退回 `sample` 的交易日轴。
        输出：`Timing`（期次 → 1.0）。
        禁止：读行情、读因子、二次位移。
        """
        days = _days_of(view) or _days_of(sample)
        return Timing(dates=tuple(days), positions=tuple(1.0 for _ in days))

    def __str__(self) -> str:
        """一行可读摘要：「不择时 · 全期满仓」。"""
        return "none·不择时 · 全期满仓（1.0）"


def _days_of(window_obj: Any) -> list:
    """从段视图 / 共享输入里取交易日轴（`days` / `test.days` 两种形态都认）。"""
    if window_obj is None:
        return []
    seg = getattr(window_obj, "test", None)
    days = getattr(seg, "days", None) if seg is not None else None
    if days is None:
        days = getattr(window_obj, "days", None)
    return [str(day_text) for day_text in (days or ())]


__all__ = ["NoTiming"]
