# -*- coding: utf-8 -*-
"""validation.backtest.params：回测**常量唯一真身**（不写死数字，全部读 config）。

为什么单独成模块（2026-11-07 解耦）：`backtest_spec.py` 与 `portfolio.py`（经 facade）都需要杠杆/目标/退市常量，
此前散在 `engine.py` 与 `backtest_spec.py` 两处各自 `load()` 一次；本模块把它们收拢，做到
「一个 yaml 只被读一次、一个常量只有一个定义」。
2026-11-12：原「回测参数」单文件按职责拆成两份——
**引擎常量** `engine.yaml`（本模块主体）+ **达标门槛** `targets.yaml`。对外导出的 8 个常量一个不变。

**本模块只装载与归一，不做业务校验**：
  · 校验归 `BacktestSpec.__post_init__`（构造时一次性失败）；
  · 需求侧来源仍是 `docs/03_策略研究/需求与约束.md`——改这里之前先改它。

| 常量 | 来源文件::键 | 消费方 |
|---|---|---|
| `TRADING_DAYS_PER_YEAR` | `engine.yaml::trading_days_per_year` | `metrics` / `aggregate` |
| `DEFAULT_CAPITAL` | `engine.yaml::defaults.capital` | `facade` / 调用方 |
| `MIN_EXCESS` / `MDD_LIMIT` | `targets.yaml::targets.*` | 判定器（`s6_backtest` / `s7_report`） |
| `DELIST_RECOVERY` | `engine.yaml::delist_recovery` | `delist` / `spec` |
| `MARGIN_RATE_BY_MARKET` / `margin_rate_for()` | `engine.yaml::leverage.margin_rate`（按市场分档） | `spec` / 财报线 `event_run` / `cost.resolve_margin_rate` |
| `MAX_LEVERAGE` / `NO_TRADE_BAND` | `engine.yaml::leverage.*` | `spec` |
"""
from __future__ import annotations

from typing import Dict

from common.util import params as _params

__all__ = ["TRADING_DAYS_PER_YEAR", "DEFAULT_CAPITAL", "MIN_EXCESS", "MDD_LIMIT",
           "DELIST_RECOVERY", "MARGIN_RATE_BY_MARKET", "margin_rate_for",
           "MAX_LEVERAGE", "NO_TRADE_BAND"]

#: 引擎常量（交易日 / 本金 / 退市 / 杠杆 / 持仓权重）
_ENGINE = _params.load("validation/backtest/engine.yaml")
#: 达标门槛（超额 / 回撤双硬门槛）
_TARGETS = _params.load("validation/backtest/targets.yaml")["targets"]

#: 年化换算用的交易日数（绩效 / 波动 / 换手年化统一口径）
TRADING_DAYS_PER_YEAR = float(_ENGINE["trading_days_per_year"])

#: 起始本金（`portfolio.nav` 从 1.0 起复利，本金只用于「整手/最低佣金」类口径）
DEFAULT_CAPITAL = float(_ENGINE["defaults"]["capital"])

#: 达标门槛（训练段口径，2026-11-03 需求变更）：超额年化下限 / 最大回撤下限
MIN_EXCESS = float(_TARGETS["min_excess"])
MDD_LIMIT = float(_TARGETS["mdd_limit"])

#: 退市回收率：0.0 = 退市即归零（用户决议 2026-10-31，最保守口径）
DELIST_RECOVERY = float(_ENGINE["delist_recovery"])

#: 杠杆与交易摩擦（`spec.BacktestSpec` 的缺省值来源）
#: 融资年化利率**按市场分档**（2026-11-13）：A 股 8% / 美股 7.8%（富途小额美元孖展保守值）。
#: 它是**固定常量**——实验 `backtest.margin_rate` 已注销（实验写即未知字段）。
MARGIN_RATE_BY_MARKET: Dict[str, float] = {
    str(key_name): float(value) for key_name, value in dict(_ENGINE["leverage"]["margin_rate"]).items()
}
MAX_LEVERAGE = float(_ENGINE["leverage"]["max_leverage"])
NO_TRADE_BAND = float(_ENGINE["leverage"]["no_trade_band"])


def margin_rate_for(market: str = "cn") -> float:
    """按市场取融资年化利率（`cn` 8% / `us` 7.8%，真身 `engine.yaml::leverage.margin_rate`）。

    未知市场直接 `SystemExit` 并列出可选市场——不静默回落 A 股值（美股用 8% 会高估成本）。
    """
    #: 市场别名：财报线用 `a_share`（`stock_candidates.market`），回测/建池侧用 `cn`
    _ALIAS = {"cn": "cn", "a_share": "cn", "ashare": "cn", "us": "us"}
    raw = str(market or "").strip().lower()
    key = _ALIAS.get(raw, raw)
    if key in MARGIN_RATE_BY_MARKET:
        return float(MARGIN_RATE_BY_MARKET[key])
    raise SystemExit(f"[backtest.params] leverage.margin_rate 没有市场 {market!r} 的档位："
                     f"可选 {sorted(MARGIN_RATE_BY_MARKET)}（真身 "
                     f"config/validation/backtest/engine.yaml）")
