# -*- coding: utf-8 -*-
"""structs/strategy/strategy_spec：**策略公共块**（三条选股线共用）。

`stop_loss` 在回测域（`validation/backtest/backtest_spec.py`）；`para` 是一个大字段，
策略细节由各选股线自行校验。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Mapping


@dataclass(frozen=True)
class StrategyEquitySelectionSpec:
    """`strategy_equity_selection`：**三条选股线共用的策略块**（不含任何方法私有字段）。

    职责
    ----
    ① 声明「选股要什么」：`method` + 调仓频率 + 持仓数 + 持仓权重 + 仓位上限 + 排名缓冲带
    ② 承载方法私有字段容器 `para`：一整块 `Mapping`，由分派到的策略类自己解析成
       `MultifactorParaSpec` / `EarningsParaSpec` / `IndexParaSpec` 并校验
    ③ 承载定稿规则 `select`（读 `validation/tuning/select_spec.py::SelectSpec`）

    输入输出
        `para` 只读不猜：本类**不校验**其中的键，也不注入缺省（那是策略类的活）。

    谁调用它
        `equity_selection/config/config_contract.py::TrainSpec`（作为 `strategy_equity_selection` 块）；
        `MultifactorStrategy` / `EarningsStrategy` / `IndexStrategy` 的 `__init__` 按需读取
        （对应的管理器读同一块的数组形态，用于展开候选）。

    明确不做什么
        不含方法私有字段（`preprocess` / `single_filter` / `group_filter` / `composite` /
        `events` / `confirm` / `cash` / `pyramid` / `index`… 全在各自的 `*ParaSpec`）；
        不含止损（`stop_loss` 属回测执行口径，见 `validation/backtest/backtest_spec.py`）；
        **不引用任何策略包**（否则 `structs/strategy` 反向依赖三条线，破坏分层）。

    字段表
    ----
    | 字段 | 语义 |
    |---|---|
    | `method` | 方法名，唯一开关：`multifactor` / `earnings_trend` / `index` |
    | `rebalance_frequency` | 调仓频率（`daily` / `weekly` / `biweekly` / `monthly`） |
    | `n_holdings` | 持仓数（池内打分前 N） |
    | `holding_weight` | 持仓权重（`equal` / `inverse_market_cap` / `vol_inverse`） |
    | `position_cap` | 单票仓位上限（只在回测侧生效） |
    | `hold_buffer` | 排名缓冲带倍数（只在回测侧生效） |
    | `select` | 定稿规则（`Tuning.pick` 按它从候选组里挑一组交付） |
    | `para` | 方法私有字段容器（交策略类解析） |
    """

    method: Annotated[str | None, '策略方法名：multifactor / earnings_trend / index（工厂据此分派）'] = None
    rebalance_frequency: Annotated[str | float | list | None, '调仓频率：daily / weekly / biweekly / monthly；写数组=网格'] = None
    n_holdings: Annotated[int | list[int] | None, '持仓数（池里打分最高的前 N 只；池本身不截断）'] = None
    holding_weight: Annotated[str | list[str] | None, '持仓权重：equal / inverse_market_cap / vol_inverse'] = None
    position_cap: Annotated[float | list[float] | None, '仓位上限 (0,1]；null=不限（只在回测侧生效）'] = None
    hold_buffer: Annotated[float | list[float] | None, '排名缓冲带倍数（≥1.0；1.0=关闭=每期重选前 N）'] = None
    select: Annotated[Any | None, '定稿规则（validation/tuning/select_spec.py::SelectSpec）；null=用代码缺省'] = None
    para: Annotated[Mapping[str, Any], '方法私有字段容器（整个大字段交策略类解析校验）'] = ...


__all__ = ["StrategyEquitySelectionSpec"]
