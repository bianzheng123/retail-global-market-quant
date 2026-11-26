# -*- coding: utf-8 -*-
"""timings/strategies/multifactor/single_filter_stage：**单因子筛选**（择时的因子合成档第 ③ 步）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/multifactor/single_filter_stage.py

「一个过程 = 一个 Stage + 一个 Config」：
`TimingSingleFilterStage.single_filter(config)` 就是这一步。实现唯一真身在 `timings/s3_single_filter.screening::apply_single_filter`；
本类只做**过程入口 + 进度记账**，不复制算法。
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Mapping

from common.error.errors import ConfigError


@dataclass
class TimingSingleFilterConfig:
    """单因子筛选的参数与进度。

    职责
    ----
    ① 参数：`ctx`（管理器装配的共享输入）+ 本步需要的产物（`frame` / `matrix` / 阈值档）
    ② 进度：`steps=('ic', 'stability', 'coverage')` 的完成状态（断点续跑读它）

    输入输出
        `params`：`{ctx, frame?, matrix?, ...}`；`progress()` → `{done, pending, next}`。

    谁调用它
        `MultifactorTiming.fit()`（择时合成档的因子筛选链）。

    明确不做什么
        不选股、不回测、不定稿；阈值只从根 `config/timings/*.yaml` 来。
    """

    params: Mapping[str, Any] = field(default_factory=dict)
    steps: tuple[str, ...] = ('ic', 'stability', 'coverage')
    outputs: tuple[str, ...] = ()
    done: tuple[str, ...] = ()

    def progress(self) -> Mapping[str, Any]:
        """返回 `{done, pending, next}`。"""
        done = tuple(step_item for step_item in self.steps if step_item in tuple(self.done))
        pending = tuple(step_item for step_item in self.steps if step_item not in done)
        return {"done": done, "pending": pending, "next": (pending[0] if pending else "")}


class TimingSingleFilterStage:
    """单因子筛选：**单因子筛选**。

    职责
    ----
    ① 取共享输入：`config.params["ctx"]`（`TimingManager.prepare` 装配一次、各档共用）；
    ② 调唯一实现：`timings.s3_single_filter.screening.apply_single_filter`（参数按构造签名过滤，不多塞）；
    ③ 交回本步产物与中间态。

    谁调用它
        `MultifactorTiming.fit()`。

    明确不做什么
        不装配数据（`TimingManager`）、不算仓位（`signals.py`）、不回测。
    """

    def single_filter(self, config: TimingSingleFilterConfig) -> Mapping[str, Any]:
        """执行本步骤并交回产物。

        输入：`config.params` 必须含 `ctx`（共享输入）与 `frame` / `matrix`（前序产物）。
        输出：`{"frame", "steps"}`（`frame` = 本步更新后的因子表）。
        禁止：改阈值、跳过失败记账、在这里重算前序产物。
        """
        from timings.s3_single_filter.screening import apply_single_filter

        params_dict = dict(config.params or {})
        ctx = params_dict.get("ctx")
        if ctx is None:
            raise ConfigError("[TimingSingleFilterStage] params 缺 ctx（由 TimingManager.prepare 装配）")
        frame = params_dict.get("frame")
        if frame is None:
            raise ConfigError("[TimingSingleFilterStage] params 缺 frame（前序步骤的产物）")
        kwargs = {k: value for k, value in params_dict.items() if k in inspect.signature(apply_single_filter).parameters}
        kwargs.pop("frame", None)
        out = apply_single_filter(frame, **kwargs)
        return {"frame": out, "steps": tuple(config.steps)}

    def __str__(self) -> str:
        """一行可读摘要：步骤数与顺序。"""
        return "TimingSingleFilterStage · " + " → ".join(TimingSingleFilterConfig().steps)


__all__ = ["TimingSingleFilterConfig", "TimingSingleFilterStage"]
