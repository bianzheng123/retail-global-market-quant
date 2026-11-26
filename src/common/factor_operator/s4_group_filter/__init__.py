# -*- coding: utf-8 -*-
"""common.factor_operator.s4_group_filter：**第 4 步 · 组内筛选（多因子取舍）**的共用算子（中立层）。

对应两条策略线各自的 `s4_group_filter`——选股是「逐日截面相关 + 整套面板贪心」，择时是
「整段序列相关阵 + 单序列贪心」，**判定语义同一套、矩阵形态不同**。

```
⑤相关去重（collinearity.py）→ ⑥Fama–MacBeth 筛选（fama_macbeth_filter.py）→ ⑦折外确认（folds.py）
```

| 模块 | 职责 | 谁在用 |
|---|---|---|
| `collinearity.py` | 相关去重（abs(ICIR) 降序贪心）+ VIF/条件数 | 两域 `s4_group_filter`、选股 `s5_composite`（`recent_dates`） |
| `fama_macbeth_filter.py` | 残差正交（`residualize*`）+ 弥散比 + **FMB 增量筛选**（`fama_macbeth_select`） | 两域 `s4_group_filter`、选股 `s5_composite/fit.py` |
| `folds.py` | 自然年滚动折 `year_folds` + 折外确认（`confirm_factors`） | 择时 `s4_group_filter` |

**口径差异（不许合并）**：
- 共线：选股走**逐日截面**（`xsec_corr_mean` / `xsec_vif`），择时走**整段相关阵**（`matrix.corr()`
  后进同一 `factor_corr_filter` / `apply_vif`）；
- 增量：选股走**逐期截面** FMB（`period_lambda_batch` → λ 的 NW-t），择时走**整段时序**
  多元回归系数 NW-t；两者共用残差正交与弥散度护栏，但统计量不同；
- 折外确认：2026-11-16 起**选股侧已无此步**，只剩择时 `year_folds` 上的年折同向占比。

**边界（硬约束）**：只允许依赖 `numpy` / `pandas` / `scipy` / `common.util`；**禁止 import 任何策略包**。
`ic_engine` / `criteria` / `kernels` 是**跨步基础件**，留在上一层（本包向上依赖它们，不反向）。

文档：`docs/02_开发infra/模块_策略框架与择时.md` 第 4 阶段（选股应用方式）+ `docs/03_策略研究/训练_指数择时.md` 第 10 节（择时应用方式）。
"""
from __future__ import annotations

from common.factor_operator.s4_group_filter.collinearity import (  # noqa: F401
    apply_vif, eigen_cond, factor_corr_filter, recent_dates, vif_from_corr,
    xsec_corr_mean, xsec_corr_mean_rows, xsec_vif, xsec_vif_rows,
)
from common.factor_operator.s4_group_filter.folds import (  # noqa: F401
    MIN_TEST_DAYS, confirm_factors, confirm_year_ratio,
    folds_to_index, year_folds,
)
from common.factor_operator.s4_group_filter.fama_macbeth_filter import (  # noqa: F401
    RESID_BATCH, fama_macbeth_select, period_lambda_joint, residual_dispersion_ratio,
    residualize, residualize_multi, residualize_multi_batch, zscore_masked,
)

__all__ = [
    # collinearity
    "recent_dates", "xsec_corr_mean_rows", "xsec_corr_mean",
    "xsec_vif_rows", "xsec_vif", "eigen_cond",
    "factor_corr_filter", "apply_vif", "vif_from_corr",
    # fama-macbeth filter
    "zscore_masked", "residualize", "residualize_multi", "residualize_multi_batch",
    "residual_dispersion_ratio", "fama_macbeth_select", "period_lambda_joint", "RESID_BATCH",
    # folds
    "year_folds", "folds_to_index", "confirm_factors",
    "confirm_year_ratio", "MIN_TEST_DAYS",
]
