# -*- coding: utf-8 -*-
"""equity_selection/earnings_event/s4_entry_exit：**进出场**（趋势闸门 + 归因）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/earnings_event/s4_entry_exit.py

「一个过程 = 一个
Stage + 一个 Config」：`EntryExitStage.entry_exit(config)` 就是这一步。

实现唯一真身在 `trend.py`（`trend_above` 入场闸门 / `trend_weak` 出场信号）与
`attribution.py`（`attach_metrics` 给逐笔交易打归因）；本类按
`steps=("entry","hold","exit","attribute")` 调度，并如实交回每一步是否真的执行过。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from common.error.errors import ConfigError


@dataclass
class EntryExitConfig:
    """进出场阶段的参数与进度。

    职责
    ----
    ① 参数：入场 / 出场参数档（`adx_min` / `require_ma` / `days` / `votes`）与面板（`adx` / `slope` / `close_df` / `ma_df`）
    ② 进度：`steps=("entry","hold","exit","attribute")` 的完成状态

    输入输出
        `params`：`{entry?, exit?, trades?, adx?, slope?, close_df?, ma_df?, open_df?, trade_days?}`；
        `progress()` → `{done, pending, next}`。

    谁调用它
        `EarningsStrategy.fit()`（排期之后）。

    明确不做什么
        不排期（`ScheduleStage`）、不改参数档（阈值真身在根 `config/`）、不回测、不写报告。
    """

    params: Mapping[str, Any] = field(default_factory=dict)
    steps: tuple[str, ...] = ("entry", "hold", "exit", "attribute")
    outputs: tuple[str, ...] = ()
    done: tuple[str, ...] = ()

    def progress(self) -> Mapping[str, Any]:
        """返回 `{done, pending, next}`。"""
        done = tuple(step_item for step_item in self.steps if step_item in tuple(self.done))
        pending = tuple(step_item for step_item in self.steps if step_item not in done)
        return {"done": done, "pending": pending, "next": (pending[0] if pending else "")}


class EntryExitStage:
    """**进出场**：入场闸门（ADX + 斜率 [+ 均线]）→ 持仓 → 出场（走弱）→ 归因。

    职责
    ----
    ① 入场：`trend.trend_above(...)`（`entry` 参数档）；
    ② 出场：`trend.trend_weak(...)`（`exit` 参数档）；
    ③ 归因：`attribution.attach_metrics(...)`（只有给了 `trades` 才算这一步）。

    输入输出
        `entry_exit(config)` → `{"entry", "exit", "attribution", "steps"}`；
        未执行的步骤为 `None` 且**不出现在 `steps` 里**（不在结果里谎称算过）。

    谁调用它
        `EarningsStrategy.fit()`；报告只读 `attribution`。

    明确不做什么
        不读行情、不排期、不改参数档；参数全从配置来（阈值真身在根 `config/`）。

    必须同对象
        同一次调用里 `entry` / `exit` 用同一份面板：拆开会出现「入场按 A 的 ADX、出场按 B 的斜率」。
    """

    def entry_exit(self, config: EntryExitConfig) -> Any:
        """按 `steps` 顺序算入场 / 出场 / 归因。

        输入：`config.params` 至少含 `entry` 或 `exit` 之一（否则无从计算），以及对应面板。
        输出：`{"entry", "exit", "attribution", "steps"}`。
        禁止：在这里改阈值、把没算的步骤当已算（`steps` 必须如实）。
        """
        from equity_selection.earnings_event import attribution, trend

        params_dict = dict(config.params or {})
        entry_cfg = dict(params_dict.get("entry") or {})
        exit_cfg = dict(params_dict.get("exit") or {})
        if not entry_cfg and not exit_cfg:
            raise ConfigError("[EntryExitStage] params 里 entry / exit 至少要有一个")

        out: dict[str, Any] = {"entry": None, "exit": None, "attribution": None}
        done: list[str] = []

        if entry_cfg:
            out["entry"] = trend.trend_above(
                params_dict.get("adx"), params_dict.get("slope"),
                adx_min=float(entry_cfg.get("adx_min") or 0.0),
                close_df=params_dict.get("close_df"), ma_df=params_dict.get("ma_df"),
                require_ma=bool(entry_cfg.get("require_ma", False)))
            done.extend(["entry", "hold"])

        if exit_cfg:
            out["exit"] = trend.trend_weak(
                params_dict.get("adx"), params_dict.get("slope"),
                adx_min=float(exit_cfg.get("adx_min") or 0.0),
                votes=params_dict.get("votes"), out_votes=params_dict.get("out_votes"),
                days=int(exit_cfg.get("days") or 1))
            done.append("exit")

        trades = params_dict.get("trades")
        if trades is not None:
            out["attribution"] = attribution.attach_metrics(
                trades, params_dict.get("close_df"), params_dict.get("open_df"), params_dict.get("ma_df"),
                params_dict.get("trade_days"), params_dict.get("params") or {})
            done.append("attribute")

        out["steps"] = tuple(done)
        return out

    def __str__(self) -> str:
        """一行可读摘要：步骤数与顺序。"""
        return "EntryExitStage · " + " → ".join(EntryExitConfig().steps)


__all__ = ["EntryExitConfig", "EntryExitStage"]
