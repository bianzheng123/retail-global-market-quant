# -*- coding: utf-8 -*-
"""common.factor_operator.s3_single_filter：**第 3 步 · 单因子筛选**的共用算子（中立层）。

对应两条策略线各自的 `s3_single_filter`——选股是「每日跨股票截面」，择时是「单序列跨期」，
**判据同一套、数据维度不同**，所以数学核放在这里、维度适配留在各域。

```
①IC 门槛（ic.py）→ ②稳定性（stability.py）→ ③分层单调（各域自留）→ ④换手（turnover.py）
                                                        ↘ 覆盖拆账（coverage.py）
```

| 模块 | 职责 | 谁在用 |
|---|---|---|
| `ic.py` | `summarize_ic`：IC 序列 → 统计量（唯一入口，底层 `common.factor_operator.ic_engine`） | 选股 `s3_single_filter/ic_screen.py`、择时 `s3_single_filter/ic.py` |
| `stability.py` | 三种切法（行情段 / 自然年 / 滚动窗）+ 编排器 `evaluate_stability` | 两域 `s3_single_filter/stability.py` |
| `turnover.py` | 信号 AR1 / 组合换手 / `apply_tradability_gate` | 两域换手门槛、选股 `s5_composite` 的 `ic_net` 定权 |
| `coverage.py` | 覆盖率拆账（alphalens `max_loss` 口径） | 选股 `s3_single_filter/{stage,workers}.py` |

**不在本包**：判定的「壳」——`freq_stats`（读选股 `strategy_config` 的 `ic_criteria(freq)`）、
`ic_gate`（读择时 `gates.yaml` 的 `by_predict_days`）、`stratify_groups`/`quantile_stats`
（截面 GPU 分组 vs 时序分组）都留在各自域，因为它们的阈值来源与数据形态本来就不同。

**边界（硬约束）**：只允许依赖 `numpy` / `pandas` / `scipy` / `common.util`；**禁止 import 任何策略包**
（`equity_selection.*` / `timings` / `predict`）。机械校验：`scripts/smoke.py` 第 19 项。

文档：`docs/02_开发infra/模块_策略框架与择时.md` 第 3 阶段（选股应用方式）+ `docs/03_策略研究/训练_指数择时.md` 第 10 节（择时应用方式）。
"""
from __future__ import annotations

from common.factor_operator.s3_single_filter.coverage import (  # noqa: F401
    CoverageLoss, GapSpan, apply_coverage_gate, coverage_loss, gap_positions,
)
from common.factor_operator.s3_single_filter.ic import (  # noqa: F401
    COMPARATORS, IC_CONDITIONS, judge_ic, summarize_ic,
)
from common.factor_operator.s3_single_filter.stability import (  # noqa: F401
    FixedRegime, MarketNavRegime, RegimeSplitter, build_regimes_hysteresis,
    evaluate_stability, screen_stability, stability_by_regime, stability_by_roll,
    stability_by_year,
)
from common.factor_operator.s3_single_filter.turnover import (  # noqa: F401
    DAYS_PER_PERIOD, TURNOVER_SIDES, aggregate_tradability, apply_tradability_gate,
    panel_ar1, position_turnover, signal_ar1, topq_portfolio_turnover,
)

__all__ = [
    # ic
    "summarize_ic", "judge_ic", "IC_CONDITIONS", "COMPARATORS",
    # stability
    "build_regimes_hysteresis", "screen_stability", "RegimeSplitter",
    "FixedRegime", "MarketNavRegime",
    "evaluate_stability", "stability_by_regime", "stability_by_year", "stability_by_roll",
    # turnover
    "panel_ar1", "signal_ar1", "position_turnover", "TURNOVER_SIDES",
    "topq_portfolio_turnover", "aggregate_tradability",
    "apply_tradability_gate", "DAYS_PER_PERIOD",
    # coverage
    "coverage_loss", "CoverageLoss", "gap_positions", "GapSpan", "apply_coverage_gate",
]
