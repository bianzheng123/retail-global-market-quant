# -*- coding: utf-8 -*-
"""equity_selection/earnings_event/earnings_config：**财报线的配置块**（`para` 下的子块）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/earnings_event/earnings_config.py

阈值一律不在这里：它们只在根 `config/` 里。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Mapping

from common.util.spec_base import SpecBlock, convert_nested


@dataclass(frozen=True)
class PubTypePolicySpec(SpecBlock):
    """`para.events.pub_type_policy`：盘前/盘后公布 → 观察起点偏移。"""

    before: Annotated[str | None, "盘前公布：same_day（当天可观察）/ next_day"] = None
    after: Annotated[str | None, "盘后公布：next_day（次一交易日起观察）"] = None
    unknown: Annotated[str | None, "公布时段未知：保守取 next_day"] = None


@dataclass(frozen=True)
class EventsSpec(SpecBlock):
    """`para.events`（earnings_trend）：事件源 + 时间锚点 + 盘前盘后口径。"""

    source: Annotated[str | None, "事件源：earnings_us / earnings_cn（对应落盘数据契约）"] = None
    anchor: Annotated[str | None, "时间锚点：earn_date（所有 signal 天数以它为第 0 天）"] = None
    pub_g_filter: Annotated[str | None,
                            "公布时段筛选：all（不筛）/ after（只盘后）/ before（只盘前）/ after_unknown"] = None
    pub_type_policy: Annotated[PubTypePolicySpec | None, "盘前/盘后公布 → 观察起点偏移"] = None

    _CONVERTERS: ClassVar[Mapping[str, Any]] = {
        "pub_type_policy": convert_nested(PubTypePolicySpec)}


@dataclass(frozen=True)
class RankSpec(SpecBlock):
    """`para.rank`（earnings_trend）：同日多信号争槽位的排序。"""

    by: Annotated[str | None, "none / aog / slope / ma_premium / djia / mid_cap"] = None


@dataclass(frozen=True)
class ConfirmTrendSpec(SpecBlock):
    """`para.confirm.trend`（earnings_trend）：趋势确认参数（`signal_mode: trend` 时生效）。"""

    adx_min: Annotated[float | None, "ADX(14) 阈值（0 = 不看 ADX）"] = None
    slope_ma: Annotated[int | None, "斜率用的均线周期"] = None
    slope_lookback: Annotated[int | None, "斜率回看天数"] = None
    require_close_above_ma: Annotated[bool | None, "是否再要求收盘站上 ma_window 均线"] = None
    momentum_days: Annotated[int | None, "动量确认回看天数（0 = 关闭）"] = None
    near_high_days: Annotated[int | None, "距高点确认回看天数（0 = 关闭）"] = None
    near_high_max: Annotated[float | None, "距高点允许回撤上限（小数）"] = None
    long_ma: Annotated[int | None, "长均线周期（0 = 关闭）"] = None
    slope_mas: Annotated[list[int] | None, "多均线斜率投票的均线周期列表"] = None
    slope_votes: Annotated[int | None, "多均线斜率入场票数门槛"] = None
    slope_exit_votes: Annotated[int | None, "多均线斜率离场票数门槛"] = None
    touch_intraday: Annotated[bool | None, "是否允许盘中触及即确认"] = None
    slope_weak_days: Annotated[int | None, "斜率连续 N 日为负才离场"] = None











@dataclass(frozen=True)
class ConfirmSpec(SpecBlock):
    """`para.confirm`（earnings_trend）：事件后的价格确认口径。"""

    signal_mode: Annotated[str | None, "ma_break（均线穿透）/ trend（趋势因子确认）"] = None
    rule: Annotated[str | None,
                   "close_above_ma / cross_above_ma / golden_cross / gap_golden_cross"] = None
    ma_window: Annotated[int | None, "均线周期（同时是 stop_loss.mode=ma_break 的均线真身）"] = None
    ma_fast: Annotated[int | None, "金叉快线周期（仅 golden_cross / gap_golden_cross）"] = None
    observe_window: Annotated[int | None, "观察窗口（交易日）：超时即放弃本次事件"] = None
    vol_ratio_min: Annotated[float | None, "量能过滤下限（0 = 不看；A 股 hfq 无 vol 必须为 0）"] = None
    trend: Annotated[ConfirmTrendSpec | None, "趋势确认参数（signal_mode=trend 时生效）"] = None

    _CONVERTERS: ClassVar[Mapping[str, Any]] = {"trend": convert_nested(ConfirmTrendSpec)}


@dataclass(frozen=True)
class CashSpec(SpecBlock):
    """`para.cash`（earnings_trend）：**选股阶段**空闲资金停在哪（≠ 择时总仓位）。"""

    park_in: Annotated[str | None, "none（现金）/ 基准原语名（该原语成员等权指数）"] = None
    cost_on_switch: Annotated[bool | None, "资金进出停泊资产是否计一次换手成本"] = None


@dataclass(frozen=True)
class PyramidSpec(SpecBlock):
    """`para.pyramid`（earnings_trend）：金字塔加仓（只回测执行）。"""

    enabled: Annotated[bool | None, "开关"] = None
    steps: Annotated[int | None, "最多加几档（1~5）"] = None
    step_days: Annotated[int | None, "每持有 N 个交易日且仍在均线上方才升一档"] = None
    step_weight: Annotated[float | list[float] | None, "每档放大倍数（标量=等幅 / 列表=逐档）"] = None
    keep_lv: Annotated[bool | None, "是否保留已升档位（不回退）"] = None
    min_profit: Annotated[float | None, "加仓门槛：只给浮盈达到该比例的仓位加杠杆（0=不要求）"] = None
    max_gross: Annotated[float | None, "总仓位硬封顶（0 = 不封顶）"] = None

class EarningsConfig:
    """财报线的**配置视图**：把 `para` 下的子块聚成一个对象，并给出网格展开入口。

    职责
    ----
    ① `load()`：返回该线的 `EarningsParaSpec`（缺省给空块对象，调用方不会撞 `AttributeError`）；
    ② `expand()`：按 `grid_spec.expand_block` 把 `events` 块展开成候选组（多组 = 走管理器）；
    ③ `__str__`：一行摘要（事件源 · 排序口径 · 候选组数）。

    输入输出
        构造入参 = 配置视图（`strategy_equity_selection.para` 或整份 `TrainSpec` 的配置对象均可，只按属性读）。

    谁调用它
        `EarningsStrategy`（读参数）与 `EarningsManager`（展开候选）。

    明确不做什么
        不读行情、不拟合、不回测、不写报告；阈值仍只在根 `config/`。
    """

    #: 本线参与网格展开的块（顺序即展开顺序）
    GRID_BLOCKS: ClassVar[tuple[str, ...]] = ("strategy_equity_selection.para.events",)

    def __init__(self, para: Any = None) -> None:
        self._para = para

    def load(self) -> "EarningsParaSpec":
        """返回该线的 `para` 子块对象（已有则原样用，缺省给空块）。"""
        if isinstance(self._para, EarningsParaSpec):
            return self._para
        raw = getattr(self._para, "para", None) or self._para
        if isinstance(raw, Mapping):
            return EarningsParaSpec.from_mapping(dict(raw))
        return EarningsParaSpec()

    def expand(self) -> Any:
        """按 `grid_spec` 的口径展开候选组（`events` 块里的数组 = 网格维）。"""
        from equity_selection.config import grid_spec

        spec = self.load()
        events = getattr(spec, "events", None)
        event_cfg = dict(events) if hasattr(events, "keys") and events is not None else {}
        if not event_cfg:
            return [spec]
        blocks = grid_spec.expand_block(event_cfg, "strategy_equity_selection.para.events")
        return [spec, *blocks] if len(blocks) > 1 else [spec]

    def __str__(self) -> str:
        """一行可读摘要：事件源 · 排序口径 · 候选组数。"""
        spec = self.load()
        events = getattr(spec, "events", None)
        rank = getattr(spec, "rank", None)
        return (f"EarningsConfig · 源 {getattr(events, 'source', None) or '—'}"
                f" · 排序 {getattr(rank, 'by', None) or '—'}"
                f" · 候选 {len(self.expand())} 组")


@dataclass(frozen=True)
class EarningsParaSpec(SpecBlock):
    """`strategy_equity_selection.para` 的**财报子集**（字段名契约，模板反射与构造期默认值）。

    职责
    ----
    ① 声明财报线在 `para` 下允许出现的键；
    ② 缺块 / 写 null 一律得到**空块对象**（调用方不会在 `para.events.source` 上撞 `AttributeError`）。

    谁调用它
        `EarningsConfig.load()`、`EarningsStrategy`（构造时按属性读 `para.*`）、`check_train_template.py`。

    明确不做什么
        不做语义校验（在财报线自己的消费处）、不含阈值。
    """

    events: Annotated[EventsSpec, "事件源 / 锚点 / 公布时段策略"] = field(default_factory=EventsSpec)
    rank: Annotated[RankSpec, "候选排序口径"] = field(default_factory=RankSpec)
    confirm: Annotated[ConfirmSpec, "确认（趋势 / 多日）"] = field(default_factory=ConfirmSpec)
    cash: Annotated[CashSpec, "现金腿"] = field(default_factory=CashSpec)
    pyramid: Annotated[PyramidSpec, "加仓"] = field(default_factory=PyramidSpec)

    _CONVERTERS: ClassVar[Mapping[str, Any]] = {
        "events": convert_nested(EventsSpec),
        "rank": convert_nested(RankSpec),
        "confirm": convert_nested(ConfirmSpec),
        "cash": convert_nested(CashSpec),
        "pyramid": convert_nested(PyramidSpec),
    }


__all__ = ["EarningsConfig", "EarningsParaSpec", "PubTypePolicySpec", "EventsSpec", "RankSpec",
           "ConfirmTrendSpec", "ConfirmSpec", "CashSpec", "PyramidSpec"]
