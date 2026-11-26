# -*- coding: utf-8 -*-
"""equity_selection/earnings_event/earnings_event：**财报线策略与管理器**。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/earnings_event/earnings_event.py

* `EarningsStrategy(StockSelectionStrategy)`：**一组确定口径** = 三个过程走一遍
  （`market_feed` → `schedule` → `entry_exit`），拟合结果只活在自己身上；
  `selection()` 把排期产出的**目标持仓明细**（`{执行日: {code: 1/N}}`）投影成逐期 `Selection`。
* `EarningsManager(StrategyManager)`：`prepare()` 一次装配，`train()` **只展开候选**——
  不拟合、不回测、不定稿（拟合 / 回测 / 定稿由步骤编排与 `validation` 完成）。

持仓投影的口径（**与回测同一份**）
--------------------------------
`signals.build_schedule()` 的 `targets` 只在「持仓集合变化的日子」给出；回测按它换仓，
所以 `selection()` 做的是**同样的事**：按交易日推进、遇 target 日更新持仓、其余日沿用。
这样「回测持仓」与「线上/评估持仓」是同一份数据流，不存在两套投影。
"""
from __future__ import annotations

from typing import Any, Mapping

from common.error.errors import ConfigError
from equity_selection.earnings_event.s3_schedule import ScheduleConfig, ScheduleStage
from equity_selection.earnings_event.s4_entry_exit import EntryExitConfig, EntryExitStage
from equity_selection.earnings_event.s2_market_feed import MarketFeed
from structs.strategy.strategy import Selection, StockSelectionStrategy
from structs.strategy.strategy_manager import StrategyManager


class EarningsStrategy(StockSelectionStrategy):
    """财报事件驱动：**事件 → 排期 → 进出场 → 持仓**。

    职责
    ----
    ① `fit()`：按 `STEPS` 顺序跑三个过程（行情 / 排期 / 进出场），拟合结果挂回自身；
    ② `inference()` / `selection()`：把排期产出的目标持仓投影成逐期 `Selection`；
    ③ `params()`：本组口径快照（`events` / `rank` / `confirm` 三段）。

    输入输出
        `params` 至少含 `events`（事件源与观察窗口）；`fit()` 返回自身；
        `inference()` → `Selection`。

    谁调用它
        `TrainSpec.resolve_strategy(domain="stock_selection")`（`method: earnings_trend`）、
        步骤编排逐组 `fit` 与 `validation.tuning` 的逐组评估、线上 `Inference`。

    明确不做什么
        不建池、不抓数（`RawDataCollector` 在入口做）、不回测、不定稿、不写报告。

    必须同对象
        一组口径从 `fit()` 到 `selection()` 必须是同一个对象：排期结果只活在它自己身上。
    """

    name = "earnings_trend"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (2, "market_feed", "装配行情与事件表（s2_market_feed.py）"),
        (3, "schedule", "按本组口径排期（s3_schedule.py）"),
        (4, "entry_exit", "进出场与止损归因（s4_entry_exit.py）"),
    )

    @property
    def params(self) -> Mapping[str, Any]:
        """本组口径快照：`events` / `rank` / `confirm`（只读副本）。"""
        return dict(self._params)

    def __init__(self, config: Any, params: Mapping[str, Any], folder: Any = None) -> None:
        """绑定配置与参数；缺 `events` 在这里失败（不等到排期中途）。"""
        super().__init__(config, params, folder)
        if not (self._params.get("events") or self._params.get("start")):
            raise ConfigError(
                "[EarningsStrategy] params 缺 events（事件源/观察窗口）与行情范围，"
                "至少要有 events 或 start/end")
        self._targets: dict = {}
        self._trade_days: tuple[str, ...] = ()
        self._detail: dict = {}

    def fit(self, sample: Any, view: Any) -> "EarningsStrategy":
        """按 `STEPS` 顺序跑行情 → 排期 → 进出场，拟合结果挂回自身。"""
        params_dict = dict(self._params or {})

        # ② 行情：样本里已带 panels 就不再抓（评估链路由管理器装配，线上由 Infeference 抓）
        panels = params_dict.get("panels")
        if panels is None:
            scope = {key_name: params_dict.get(key_name) for key_name in ("codes", "start", "end", "market", "fields")}
            panels = MarketFeed(params_dict).load(scope)["panels"]

        sched_params = dict(params_dict.get("schedule") or {})
        sched_params.setdefault("params", params_dict.get("confirm") or params_dict.get("params") or {})
        out = ScheduleStage().schedule(ScheduleConfig(params={
            "close_df": params_dict.get("close_df") or panels.get("close"),
            "ma_df": params_dict.get("ma_df"),
            "trade_days": params_dict.get("trade_days"),
            "breakouts": params_dict.get("breakouts"),
            **sched_params}))
        schedule = dict(out.get("schedule") or {})
        self._targets = dict(schedule.get("targets") or {})
        self._detail = schedule
        self._trade_days = tuple(str(day_text) for day_text in (params_dict.get("trade_days") or ()))

        # ④ 进出场（给了参数档才算；没给就跳过，不伪造）
        ee = dict(params_dict.get("entry_exit") or {})
        if ee.get("entry") or ee.get("exit"):
            EntryExitStage().entry_exit(EntryExitConfig(params={
                **ee, "adx": params_dict.get("adx"), "slope": params_dict.get("slope"),
                "close_df": params_dict.get("close_df") or panels.get("close"),
                "ma_df": params_dict.get("ma_df")}))
        return self

    def inference(self, sample: Any, view: Any) -> Selection:
        """排期结果 → 逐期持仓（与回测同一份 `targets`）。"""
        return self.selection(sample, view)

    def selection(self, sample: Any, view: Any) -> Selection:
        """把「只在变化日给出」的 `targets` 投影成**逐日**持仓。

        输入：`view.test.days`（本段交易日；缺省用排期覆盖的交易日）。
        输出：`Selection(dates, holdings)`，每日持仓 = 当日最新一次 target（升序推进）。
        禁止：只取最后一天的持仓当全期、按未来 target 回填历史（都是前视）。
        """
        if not self._targets:
            self.fit(sample, view)
        days = _days_of(view) or self._trade_days or tuple(sorted(self._targets))
        holdings: dict[str, tuple] = {}
        current: dict = {}
        ordered = sorted(self._targets)
        for day in days:
            for t_day in ordered:
                if str(t_day) <= str(day):
                    current = dict(self._targets[t_day] or {})
                else:
                    break
            holdings[str(day)] = tuple((str(code_text), float(w)) for code_text, w in current.items())
        return Selection(dates=tuple(str(day_text) for day_text in days), holdings=holdings)

    def __str__(self) -> str:
        """一行可读摘要：档名 · 目标变化日数 · 交易日数。"""
        return (f"earnings_trend·{self.label or '-'}"
                f"·变化日 {len(self._targets)} · 交易日 {len(self._trade_days)}")


class EarningsManager(StrategyManager):
    """财报线管理器：**prepare 一次装配 + train 只展开候选**。

    职责
    ----
    ① `prepare(sample, view)`：装配共享输入（行情 / 事件表 / 池），多组共用一次；
    ② `train(sample, view)`：按本组口径展开候选（**不拟合、不回测、不定稿**）。

    谁调用它
        `TrainSpec.resolve_manager(domain="stock_selection")`、步骤编排的逐组路径。

    明确不做什么
        不拟合（逐组 `fit` 由步骤编排驱动）、不回测、不排序、不写报告。
    """

    name = "earnings_manager"
    domain = "stock_selection"
    frame = "earnings_event"

    def __init__(self, config: Any, folder: Any = None) -> None:
        """只记配置与实验目录；装配留给 `prepare()`。"""
        if config is None:
            raise ConfigError("[EarningsManager] 需要配置视图（prepare 之后才能 train）")
        self.config = config
        self.folder = folder
        self._prepared: Any = None

    def prepare(self, sample: Any, view: Any) -> Any:
        """装配共享输入（行情 / 事件表 / 候选域），返回它供各组复用。"""
        builder = getattr(self.config, "prepare_inputs", None)
        prepared = builder() if callable(builder) else getattr(self.config, "inputs", None)
        if prepared is None:
            prepared = sample
        self._prepared = prepared
        return prepared

    def train(self, sample: Any, view: Any) -> tuple[EarningsStrategy, ...]:
        """按本组口径展开候选（只造对象，不拟合、不回测）。"""
        expanded = _expand(self.config, self._prepared)
        if not expanded:
            raise ConfigError("[EarningsManager] 没有展开出任何候选（检查 para.events 的取值）")
        return tuple(EarningsStrategy(config=self.config, params=params_dict, folder=self.folder)
                     for params_dict in expanded)

    def __str__(self) -> str:
        """一行可读摘要：是否已装配 · 实验目录。"""
        return (f"EarningsManager · {'已装配' if self._prepared is not None else '未装配'}"
                f" · {str(self.folder or '—')}")


def _days_of(view: Any) -> tuple[str, ...]:
    """本段交易日：`view.test.days`；取不到返回空（由排期交易日兜底）。"""
    seg = getattr(view, "test", None)
    return tuple(str(day_text) for day_text in (getattr(seg, "days", ()) or ()))


def _expand(config: Any, prepared: Any) -> list:
    """候选展开：配置给了 `expand()` 就用它，否则用 `para.events` 原样一组。"""
    expand = getattr(config, "expand", None)
    if callable(expand):
        out = list(expand())
        return [dict(item) if isinstance(item, Mapping) else {"events": item} for item in out]
    para = getattr(config, "para", None) or config
    events = getattr(para, "events", None)
    if events is None:
        return []
    base = {"events": events}
    if prepared is not None:
        base["prepared"] = prepared
    return [base]


__all__ = ["EarningsStrategy", "EarningsManager"]
