# -*- coding: utf-8 -*-
"""common.factor_operator.s2_preprocess：**第 2 步 · 预处理归一化**的共用算子（中立层）。

两条线在这一步的口径**不同维度**，所以本包只统一「入口 + 文件位置」，公式各自独立：

```
normalize(axis="xsec", method="zscore")   选股：同日跨资产可比（Series 单截面 / DataFrame 逐行）
normalize(axis="ts",   method="rank_pct") 择时：同序列跨期可比（rolling(w).rank(pct=True)）
winsorize_rows                            选股：逐日截面 MAD 去极值
size_neutral_rows                         选股：逐日截面对 lnmv 回归取残差
industry_neutral_rows                     选股：逐日截面按行业组内去均值取残差
```

**阈值不进本层**：`window` / `min_periods` / 去极值 `k` / 中性化 `min_n` 一律由调用方传
（分别读 `config/timings/gates.yaml` 与 `train.yaml`）。这是 `common` 层「不读配置」的硬边界。

**边界（硬约束）**：只允许依赖 `numpy` / `pandas` / `scipy` / `common.util`；禁止 import 任何策略包。
"""
from __future__ import annotations

from common.factor_operator.s2_preprocess.normalize import (  # noqa: F401
    MAD_TO_SIGMA, NORMALIZE_AXES, NORMALIZE_METHODS, cross_zscore, industry_neutral_rows,
    normalize, size_neutral_rows, winsorize_rows, zscore_rows,
)

__all__ = [
    "NORMALIZE_AXES", "NORMALIZE_METHODS", "MAD_TO_SIGMA",
    "normalize", "cross_zscore", "zscore_rows",
    "winsorize_rows", "size_neutral_rows", "industry_neutral_rows",
]
