# -*- coding: utf-8 -*-
"""timings/strategies/multifactor/composite_stage：**定权 + 合成**（择时因子合成档第 ⑤ 步）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/multifactor/composite_stage.py

「一个过程 = 一个
Stage + 一个 Config」：`TimingCompositeStage.composite(config)` 出仓位、`.score(config)` 出 0~1 信号。

实现唯一真身在 `timings/s5_composite/signals.py::CompositeTiming`
（`position_series(ctx)` 出仓位、`score_series(ctx)` 出连续得分）；本类只做过程入口，
参数按构造签名过滤后交给它。
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Mapping

from common.error.errors import ConfigError


@dataclass
class TimingCompositeConfig:
    """定权与合成的参数与进度。

    职责
    ----
    ① 参数：`ctx`（共享输入）+ 信号参数（因子清单 / 权重 / 分档 / 分位窗口）；也可直接给 `signal` 复用
    ② 进度：`steps=("signal","position")` 的完成状态（断点续跑读它）

    输入输出
        `params`：`{ctx, factors?, weights?, levels?, norm_window?, signal?}`；
        `progress()` → `{done, pending, next}`。

    谁调用它
        `MultifactorTiming.fit()/inference()/score()`。

    明确不做什么
        不筛因子（③④ 两个 Stage）、不回测、不定稿；参数与阈值只从配置来。
    """

    params: Mapping[str, Any] = field(default_factory=dict)
    steps: tuple[str, ...] = ("signal", "position")
    outputs: tuple[str, ...] = ()
    done: tuple[str, ...] = ()

    def progress(self) -> Mapping[str, Any]:
        """返回 `{done, pending, next}`。"""
        done = tuple(step_item for step_item in self.steps if step_item in tuple(self.done))
        pending = tuple(step_item for step_item in self.steps if step_item not in done)
        return {"done": done, "pending": pending, "next": (pending[0] if pending else "")}


class TimingCompositeStage:
    """**定权 + 合成**：把入选因子合成成一条信号，再按档位给仓位。

    职责
    ----
    ① `composite()`：`CompositeTiming.position_series(ctx)` → 每期总仓位（已 `shift(1)`）；
    ② `score()`：`CompositeTiming.score_series(ctx)` → 0~1 连续得分（评价 IC / 分位单调性用）。

    谁调用它
        `MultifactorTiming`（一档择时的 ⑤）。

    明确不做什么
        不二次 `shift(1)`、不改权重口径（`weights.py`）、不落盘。

    必须同对象
        信号对象在 `fit()` 建、在 `inference()` 用：权重只活在那一档上。
    """

    def _signal(self, config: TimingCompositeConfig) -> Any:
        """按参数建出信号对象（参数按 `CompositeTiming.__init__` 签名过滤）。"""
        from timings.s5_composite import signals

        params_dict = dict(config.params or {})
        cached = params_dict.get("signal")
        if cached is not None:
            return cached
        if params_dict.get("ctx") is None:
            raise ConfigError("[TimingCompositeStage] params 缺 ctx（由 TimingManager.prepare 装配）")
        sig = inspect.signature(signals.CompositeTiming.__init__).parameters
        kwargs = {k: value for k, value in params_dict.items() if k in sig and k not in ("self", "ctx")}
        return signals.CompositeTiming(**kwargs)

    def composite(self, config: TimingCompositeConfig) -> Any:
        """出每期总仓位（→ `{档名: 序列}`，由 `_to_timing` 收敛成 `Timing`）。"""
        signal = self._signal(config)
        return signal.position_series(dict(config.params or {})["ctx"])

    def score(self, config: TimingCompositeConfig) -> Any:
        """出 0~1 连续信号（可选能力；布尔档没有这个方法）。"""
        signal = self._signal(config)
        return signal.score_series(dict(config.params or {})["ctx"])

    def __str__(self) -> str:
        """一行可读摘要：步骤数与顺序。"""
        return "TimingCompositeStage · " + " → ".join(TimingCompositeConfig().steps)


__all__ = ["TimingCompositeConfig", "TimingCompositeStage"]
