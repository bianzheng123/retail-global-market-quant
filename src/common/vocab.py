# -*- coding: utf-8 -*-
"""common.vocab：**因子库词表唯一真身**（基础层叶子模块，纯标准库、导入期零副作用）。

装了三组词表，选股线（`equity_selection.multifactor.factors.enums`）与中立层
（`common.factor_operator.dual_form.decl` / `catalog`）都从这里取：

* `INPUT_DATASETS`：因子依赖的数据集 token（`FactorDecl.inputs` 的合法取值）；
* `FREQS` / `DEFAULT_FREQ`：因子原生观测频率（`FactorDecl.freq` 的合法取值）；
* `FACTOR_CATEGORIES`：选股子类词表（`FactorDecl.category` 的合法取值）；
* `CAPITAL_INPUT_DATASETS` / `FINANCIAL_INPUT_DATASETS`：决定是否构建昂贵面板的
  数据集集合（`catalog.panel_plan()` 用它出 `needs_capital` / `needs_financial`）。

## 为什么放在 `common/` 根而非子包

`common.factor_operator` 的 `__init__` 会拉起全部算子（含 torch / triton），
而策略层的 `factors/enums.py` 在 `factors/__init__.py` 的很早阶段被导入；
词表落在 `common.factor_operator.dual_form` 会让那条导入链反向成环。
本模块只依赖 `typing`，两侧都能安全 import。

选股专属、择时线不用的表（`FREQ_DAYS` / `FREQ_RANK` / `FACTOR_KINDS` /
`KIND_LABEL` / `CATEGORY_LABEL` / `CATEGORY_TO_KIND`）留在
`equity_selection/multifactor/factors/enums.py`。
"""
from __future__ import annotations

from typing import FrozenSet, Tuple

# ============================================================================= #
# 一、数据集词表（`FactorDecl.inputs` 的合法取值；数据集级，不细到列）
# ============================================================================= #
#: 与 `docs/01_运维/数据_数据集清单_目录级.md` 的数据集一一对应（看台账即知缺口在哪）
INPUT_DATASETS: Tuple[str, ...] = (
    "kline",          # 日线行情（复权后 OHLCV / 成交额 / 换手率）
    "daily_basic",    # 每日指标（total_mv / circ_mv / pb / pe / dv_ttm / turnover_rate）
    "fina_indicator", # 财务指标（roe / roa / 毛利率 / 周转率 / yoy）
    "income",         # 利润表
    "balancesheet",   # 资产负债表
    "cashflow",       # 现金流量表
    "index_300",      # 沪深300 指数日线（市场收益）
    "hk_hold",        # 北向持股（本项目仅有港股段，A 股缺失）
    "stock_basic",    # 股票列表 / 上市日
    # 2026-11-05 资金行为（`tushare/capital_flow.py` 三件套）
    "margin_detail",  # 个股融资融券明细（融资余额 / 融券余额 / 买入偿还额）
    "moneyflow",      # 个股资金流向（小/中/大/特大单买卖额、净流入）
    "holder_num",     # 股东户数（季报披露，点-in-time）
)

#: 需要构建 capital 面板的数据集（不建可省约 400 秒）
CAPITAL_INPUT_DATASETS: FrozenSet[str] = frozenset({"margin_detail", "moneyflow", "holder_num"})

#: 需要构建财务点-in-time 面板的数据集（全市场上下文约 12.6GB）
FINANCIAL_INPUT_DATASETS: FrozenSet[str] = frozenset(
    {"income", "fina_indicator", "balancesheet", "cashflow"})


# ============================================================================= #
# 二、观测频率词表（`FactorDecl.freq` 的合法取值）
# ============================================================================= #
FREQS: Tuple[str, ...] = ("daily", "weekly", "monthly", "quarterly")
DEFAULT_FREQ = "daily"


# ============================================================================= #
# 三、选股子类词表（`FactorDecl.category` 的合法取值）
# ============================================================================= #
#: 子类（比大类细一档；一个因子只登记一个子类，大类由 `enums.CATEGORY_TO_KIND` 推出）
FACTOR_CATEGORIES: Tuple[str, ...] = (
    # 规模 / 价值
    "size", "value", "price_level",
    # 质量 / 成长 / 投资（2026-11-05 新增 investment：Fama-French CMA 族的截面代理）
    "quality", "leverage", "accrual", "growth", "investment",
    # 动量族
    "momentum", "ma_deviation", "pattern", "signal",
    # 反转
    "reversal",
    # 波动率与风险
    "volatility", "idio_risk", "beta", "drawdown",
    # 流动性
    "liquidity", "microstructure", "vol_price",
    # 行为（原「资金面 flow/northbound」两子类随大类一并删除；
    # 2026-11-05 起「宏观 macro_beta」子类随宏观大类一并删除，宏观只留择时侧）
    "calendar", "behavior_bias",
)


__all__ = [
    "CAPITAL_INPUT_DATASETS", "DEFAULT_FREQ",
    "FACTOR_CATEGORIES", "FINANCIAL_INPUT_DATASETS", "FREQS", "INPUT_DATASETS",
]
