# -*- coding: utf-8 -*-
"""timings.factors：**择时因子库**（唯一注册面，2026-11-04 由 `timings/s1_candidates/candidate_pool.py` 拆包）。

## 目录（一个类别一个文件）

| 文件 | 类别 | 因子 | 数据依赖 |
|---|---|---|---|
| `trend.py` | 趋势 | `ma_dev` / `ma_slope` / `macd` / `dmi` / `adx` / `boll_pos` / `channel_breakout` | close 或 high+low+close |
| `momentum.py` | 动量振荡 | `momentum` / `long_momentum` / `rsi` / `kdj` / `williams_r` / `cci` | close 或 high+low+close |
| `volatility.py` | 波动率（独立） | `vol` / `vol_forecast` / `atr` / `boll_width` / `downside_vol` | close 或 high+low+close |
| `position.py` | 位置回撤 | `range_pos` / `drawdown` / `nav_dd` | high/low/close 或 nav |
| `volume.py` | 量能资金 | `obv` / `mfi` / `volume_ratio` / `pv_corr` | close+vol 或 high/low/close+vol |
| `breadth.py` | 市场宽度 | `adv_dec_ratio` / `above_ma_ratio` / `new_high_low` / `breadth_delta` / `breadth_health` | breadth |
| `valuation.py` | 估值情绪 | `index_pe_ttm` / `index_pb` / `index_turnover` | valuation |
| `rates.py` | 利率曲线 | `term_spread` / `gov_10y_mom` / `cn_us_spread_mom` | credit |
| `macro.py` | 宏观状态 | `macro_score` + 8 个 `macro_*` | macro |
| `seasonality.py` | 季节日历 | `days_to_month_end` / `pre_holiday` | close（仅交易日索引） |

## 用法（与拆分前完全一致，外部零改动）

```python
from timings import FACTOR_REGISTRY, FACTOR_NAMES, compute, get_factor, check_params
from timings.factors import by_category, live_compatible, category_of

compute("rsi", ctx, {"window": 14})        # 原始值已按 direction 统一成「越大越看多」
by_category()["volatility"]                # 报告/文档按类别列清单
live_compatible(spec)                      # 该因子能否只靠当日一根 bar 算出（盘中可算）
```

## 三段结构

* `factor_registry.py`：契约与机器（`FactorSpec`、`NEEDS` 词表、`register` / `compute` / `check_params`）；
* 类别文件：只写纯函数 + 一行 `@register(...)`；
* 本文件：导入全部类别模块（触发注册）→ 冻结 `FACTOR_REGISTRY` → 导出唯一门面。

**新增因子只改一个类别文件**，不需要动本文件、不需要动筛选/合成/信号任何一层。
重名、参数重复、`needs` 不在词表里都会在 import 阶段直接失败。
"""
from __future__ import annotations

from typing import Mapping

from timings.factors import factor_registry
from timings.config.params import min_periods_of  # noqa: F401
from timings.factors.factor_registry import (  # noqa: F401
    CATEGORIES, FACTOR_PREDICT_DAYS, MARKETS, NEEDS, PRICE_NEEDS, STORE_NEEDS, FactorSpec,
    by_category, category_of, check_params, compute, describe, get_factor, instance_label,
    live_compatible, register,
)

# 从因子库配置装载注册表（唯一真身 `config/factor_library/**/*.py`）：
# 因子口径（函数体、参数、方向、依赖、预处理）全在配置里，本层只做契约与分派。
factor_registry.load_from_catalog()

#: 冻结后的注册表（只读；`name -> FactorSpec`）
FACTOR_REGISTRY: Mapping[str, FactorSpec] = factor_registry.freeze()
#: 全部因子名（日志/报错文案用，顺序 = 注册顺序）
FACTOR_NAMES = tuple(FACTOR_REGISTRY)

__all__ = [
    "CATEGORIES", "FACTOR_NAMES", "FACTOR_PREDICT_DAYS", "FACTOR_REGISTRY", "FactorSpec",
    "MARKETS",
    "NEEDS", "PRICE_NEEDS", "STORE_NEEDS",
    "by_category", "category_of", "check_params", "compute", "describe", "get_factor",
    "instance_label", "live_compatible", "min_periods_of", "register",
]
