# -*- coding: utf-8 -*-
"""common.factor_operator.s5_composite：**第 5 步 · 加权合成 / 定权**的共用算子（中立层）。

对应两条策略线各自的 `s5_composite`——选股是「面板 × 因子权重 → 每股打分」，择时是
「分位矩阵 × 因子权重 → 每日仓位值」，**归一语义同一套、数据形态与负权重语义不同**。

| 函数 | 谁在用 | 说明 |
|---|---|---|
| `normalize_weights` | 两域所有定权方案 | `Σ|w|=1` 归一；全 0 → 全 0（调用方决定是否退等权） |
| `ic_style_weights` | 选股 `ic_net` | `sign(IC)·|ICIR|/(1+λ·T)`；λ=0 即纯按 |ICIR| 比例加权 |
| `shrink_cov` | 选股 `erc` / `max_ir` / `bl`、两域 `max_icir` | 收缩协方差（Ledoit-Wolf / diagonal / none） |
| `max_icir_weights` | 两域 `max_icir` | `w ∝ Σ̂⁻¹μ`（IC 序列协方差），`Σ|w|=1`、符号自带 |
| `weighted_composite(mode=...)` | 选股 `composite_score`（`stream`）/ 择时 `combine_scores`（`axis`） | 两种形态**刻意不合并**，见下 |

## 两种合成形态为什么不能合并

| | `mode="stream"`（选股） | `mode="axis"`（择时） |
|---|---|---|
| 输入 | `(z_panel, w)` 可迭代（生成器） | `DataFrame` + `{label: w}` |
| 负权重 | **直接乘负数**（`w·z`） | **翻分位** `1−pct` 再按 `|w|` 加权 |
| 求和 | 逐项 `add` 流式累加（内存 O(1) 面板） | `mul(...).sum(axis=1)` 行求和 |
| 缺失 | `renormalize`（按有效权重归一）/ `zero` | 当日按可用权重归一 |

负权重两种语义**结果不同**：`signed` 让合成值可跌破 0；`flip` 把反向因子翻到对侧，
合成值恒在 `[0,1]`（择时的仓位值必须有界）。求和路径也不同（流式 `add` vs 行 `sum`
的浮点累加顺序不同），共用一条路会改最后几位。**所以只共用「Σ|w| 分母」的语义，
不共用算式**——`mode`/`neg_weight` 不接受非法组合，误用会当场报错。

## 不合并的档位（伪重复，已核实）

* 选股的 `erc` / `anchor` / `inverse_vol` / `experience` / `max_ir` / `bl` 六档是选股专属
  （需要因子收益协方差或优化器），择时没有对应物，不上提。
* `max_icir` 两域共用**同一份** `max_icir_weights`；差别只在输入面板的构造
  （选股 = 每期截面 Rank IC 序列，择时 = 滚动窗口时序 IC 序列），由各自域注入。

**边界（硬约束）**：只允许依赖 `numpy` / `pandas` / `scipy` / `common.util`；禁止 import 任何策略包。

文档：`docs/02_开发infra/模块_策略框架与择时.md` 第 5 阶段（选股应用方式）+ `docs/03_策略研究/训练_指数择时.md` 第 10 节（择时应用方式）。
"""
from __future__ import annotations

from common.factor_operator.s5_composite.compose import (  # noqa: F401
    COMPOSITE_MODES, NEG_WEIGHT_MODES, ic_style_weights, normalize_weights,
    weighted_composite,
)
from common.factor_operator.s5_composite.ic_cov import (  # noqa: F401
    MISSING_MODES, SHRINKAGE_METHODS, em_fill, max_icir_weights, shrink_cov,
)

__all__ = [
    "normalize_weights", "ic_style_weights", "weighted_composite",
    "COMPOSITE_MODES", "NEG_WEIGHT_MODES",
    "MISSING_MODES", "SHRINKAGE_METHODS", "em_fill", "shrink_cov", "max_icir_weights",
]
