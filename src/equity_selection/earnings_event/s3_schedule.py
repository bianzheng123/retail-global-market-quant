# -*- coding: utf-8 -*-
"""equity_selection/earnings_event/s3_schedule：**排期**（财报事件 → 可执行交易日）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/earnings_event/s3_schedule.py

「一个过程 = 一个
Stage + 一个 Config」：`ScheduleStage.schedule(config)` 就是这一步。

实现唯一真身在 `signals.py`（`find_breakouts` 找突破事件、`build_schedule` 把事件对齐到交易日）；
本类只按 `steps=("filter","align","schedule")` 的顺序调用并交回结果。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from common.error.errors import ConfigError


@dataclass
class ScheduleConfig:
    """排期阶段的参数与进度。

    职责
    ----
    ① 参数：行情面板（`close_df` / `ma_df` / `high_df` / `open_df`）、交易日轴、突破事件、参数档
    ② 进度：`steps=("filter","align","schedule")` 的完成状态（断点续跑读它）

    输入输出
        `params`：`{close_df, ma_df, trade_days, breakouts, params, ...}`；
        `progress()` → `{done, pending, next}`。

    谁调用它
        `EarningsStrategy.fit()`（行情之后、进出场之前）。

    明确不做什么
        不读行情（`MarketFeed`）、不算进出场（`EntryExitStage`）、不回测、不落盘。
    """

    params: Mapping[str, Any] = field(default_factory=dict)
    steps: tuple[str, ...] = ("filter", "align", "schedule")
    outputs: tuple[str, ...] = ()
    done: tuple[str, ...] = ()

    def progress(self) -> Mapping[str, Any]:
        """返回 `{done, pending, next}`。"""
        done = tuple(step_item for step_item in self.steps if step_item in tuple(self.done))
        pending = tuple(step_item for step_item in self.steps if step_item not in done)
        return {"done": done, "pending": pending, "next": (pending[0] if pending else "")}


class ScheduleStage:
    """**排期**：把「财报后突破」这类事件对齐成可执行的交易日。

    职责
    ----
    ① 取共享输入：`config.params` 里的行情面板与参数档；
    ② 调唯一实现：`signals.build_schedule`（内部已含 filter / align 两个语义）；
    ③ 交回：`{"schedule", "breakouts", "steps"}`。

    谁调用它
        `EarningsStrategy.fit()`。

    明确不做什么
        不读行情、不算指标、不改参数档（参数全从配置来）。

    必须同对象
        事件与排期必须同一次调用产出：拆开会出现「按 A 找突破、按 B 排期」。
    """

    def schedule(self, config: ScheduleConfig) -> Any:
        """按 `steps` 顺序做排期，返回排期结果。

        输入：`config.params` 必须含 `close_df` / `ma_df` / `trade_days` / `breakouts` / `params`。
        输出：`{"schedule", "breakouts", "steps"}`。
        禁止：在这里改突破判定口径（在 `signals.find_breakouts`）、跳过失败记账。
        """
        from equity_selection.earnings_event import signals

        params_dict = dict(config.params or {})
        need = [k for k in ("close_df", "ma_df", "trade_days", "breakouts", "params") if k not in params_dict]
        if need:
            raise ConfigError(f"[ScheduleStage] params 缺 {need}（行情与参数由前序步骤给出）")
        schedule = signals.build_schedule(params_dict["close_df"], params_dict["ma_df"], params_dict["trade_days"],
                                          params_dict["breakouts"], params_dict["params"],
                                          start_c=params_dict.get("start_c"), open_df=params_dict.get("open_df"))
        return {"schedule": schedule, "breakouts": params_dict["breakouts"], "steps": tuple(config.steps)}

    def __str__(self) -> str:
        """一行可读摘要：步骤数与顺序。"""
        return "ScheduleStage · " + " → ".join(ScheduleConfig().steps)


__all__ = ["ScheduleConfig", "ScheduleStage"]
