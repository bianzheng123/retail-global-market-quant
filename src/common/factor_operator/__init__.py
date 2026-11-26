# -*- coding: utf-8 -*-
"""factor_operator：**因子筛选算子中立层**（选股与择时共用的纯函数库）。

2026-11-04 用户决议：把「IC 统计 / 稳定性 / 换手可交易性 / 共线 / Fama–MacBeth 检验（FMB） / 年折」
从选股包里上提到本层，让**多因子选股**与**指数择时**单向调用同一份实现，
消除 `timings → equity_selection.multifactor` 的横向依赖（中立的择时框架被事件策略复用，
不应反过来依赖另一条策略线）。

2026-11-13 用户决议：**按链路步骤组织**（与两域 `s1~s7` 目录同名），一层目录 = 一步；
跨步共用的数学核留顶层做**跨步基础件**。

```
common/factor_operator/
├── ic_engine.py          跨步基础件：IC 数学唯一实现（张量层 / NW-t / 汇总）
├── criteria.py           跨步基础件：交易日 → 观测期数的纯折算
├── kernels/              跨步基础件：Triton 热核（rank / stability）
├── s2_preprocess/        归一化（截面 zscore / 时序滚动分位）+ MAD 去极值 + 市值中性
├── s3_single_filter/     ①IC ②稳定性 ④换手 + 覆盖拆账
├── s4_group_filter/      ⑤共线 ⑥Fama–MacBeth 检验（FMB）
└── s5_composite/         定权（IC 族）+ 加权合成（两种形态分派）
```

## 边界（硬约束）

* 只允许依赖 `numpy` / `pandas` / `scipy` / `common.util`（`common.util.gpu` / `common.util.io`）；
* **禁止 import 任何策略包**：`equity_selection.*` / `timings` / `predict`。
  机械校验：`scripts/smoke.py` 第 19 项的 `common.factor_operator` 边界检查。
* 本层**只放数学**，不放「读阈值」的判定壳：`freq_stats` / `ic_gate`
  （读各域 config 的 IC 门槛判断）留在各自域；`stratify_groups`（截面 GPU 分组）与
  `quantile_stats`（时序分组）维度不同，也各留一域。
* **口径差异一律显式参数化，不合并**：双边/单边换手、holdout/年折确认、截面/时序分组。

## 模块

| 步骤 | 模块 | 职责 |
|---|---|---|
| 基础 | `ic_engine.py` | IC 数学唯一实现：张量层 `_rank_axis1_t` / `_nansum0` / `_ic_t`、`run_ic_vectorized`、`summarize_values`、`significance_test`（分档判定） |
| 基础 | `hac.py` | **HAC 推断唯一实现**：`nw_lag_auto` / `bartlett_weights` / `nw_t`（标量）/ `ols_hac_t`（多元）——三处消费方共用一份公式 |
| 基础 | `mbb.py` | **小样本判定唯一实现**：无截距 AR(1) 取残差 + 移动块重抽样 + 块均值检验（含 p / CI / 块长敏感性） |
| 基础 | `criteria.py` | `seg_min_rows` / `year_min_rows`（交易日 → 观测期数的纯折算） |
| 基础 | `kernels/rank.py` | 并列平均名次 Triton 热核 |
| 基础 | `kernels/stability.py` | 稳定性判定的批量张量核（原 `stability_kernels.py`） |
| s3 | `s3_single_filter/ic.py` | `summarize_ic`（IC 序列 → 统计量的唯一入口） |
| s3 | `s3_single_filter/stability.py` | 三种切法 + 编排器 `evaluate_stability`；旧入口 `screen_stability` 留作过渡 |
| s3 | `s3_single_filter/turnover.py` | 信号 AR1 / 组合换手 / `apply_tradability_gate` |
| s3 | `s3_single_filter/coverage.py` | 覆盖率拆账 + 缺口定位（`coverage_loss` / `gap_positions` / 补抓后残余判死 `apply_coverage_gate`） |
| s4 | `s4_group_filter/collinearity.py` | 相关去重（基底首锚 + abs(ICIR) 降序贪心）+ VIF |
| s4 | `s4_group_filter/fama_macbeth_filter.py` | 残差正交 + 弥散比 + Fama–MacBeth 筛选 |
| s4 | `s4_group_filter/folds.py` | 自然年滚动折 `year_folds` + 折外确认（holdout / 年折占比） |
| s2 | `s2_preprocess/normalize.py` | `normalize(axis=xsec|ts)` / `winsorize_rows` / `size_neutral_rows` / `cross_zscore` / `zscore_rows` |
| s5 | `s5_composite/compose.py` | `normalize_weights` / `ic_style_weights` / `weighted_composite`（`stream`=选股、`axis`=择时） |

文档：`docs/02_开发infra/源码架构与契约.md`「中立层」表；选股侧函数说明见 `docs/02_开发infra/模块_执行总览与选股链路.md`
第 3/4 阶段小节（那两节讲的是**应用方式**，算法真身在本层）；择时侧见第 10 节。
"""
from common.factor_operator.criteria import DEFAULT_PREDICT_DAYS, seg_min_rows, year_min_rows  # noqa: F401
from common.factor_operator.s2_preprocess import (  # noqa: F401
    MAD_TO_SIGMA, NORMALIZE_AXES, NORMALIZE_METHODS, cross_zscore, normalize,
    size_neutral_rows, winsorize_rows, zscore_rows,
)
from common.factor_operator.hac import (  # noqa: F401
    bartlett_weights, nw_lag_auto, nw_t, ols_hac_t,
)
from common.factor_operator.ic_engine import (  # noqa: F401
    _ic_t, _nansum0, _rank_axis1, _rank_axis1_t, run_ic_vectorized,
    split_series, summarize, summarize_segments, summarize_values, walk_forward,
)
from common.factor_operator.s3_single_filter import (  # noqa: F401
    CoverageLoss, DAYS_PER_PERIOD, FixedRegime, GapSpan, MarketNavRegime,
    RegimeSplitter, aggregate_tradability, apply_coverage_gate,
    apply_tradability_gate, build_regimes_hysteresis, coverage_loss,
    evaluate_stability, gap_positions, panel_ar1, screen_stability,
    stability_by_regime, stability_by_roll, stability_by_year, summarize_ic,
    topq_portfolio_turnover,
)
from common.factor_operator.s5_composite import (  # noqa: F401
    COMPOSITE_MODES, NEG_WEIGHT_MODES, ic_style_weights, normalize_weights,
    weighted_composite,
)
from common.factor_operator.s4_group_filter import (  # noqa: F401
    MIN_TEST_DAYS, RESID_BATCH, apply_vif, confirm_factors,
    eigen_cond, factor_corr_filter, folds_to_index, fama_macbeth_select,
    recent_dates, residual_dispersion_ratio, residualize, residualize_multi,
    residualize_multi_batch, xsec_corr_mean, xsec_corr_mean_rows, xsec_vif,
    xsec_vif_rows, year_folds, zscore_masked,
)

__all__ = [
    # hac（HAC 推断唯一实现）
    "nw_lag_auto", "bartlett_weights", "nw_t", "ols_hac_t",
    # ic_engine
    "run_ic_vectorized", "summarize_values", "summarize", "split_series",
    "summarize_segments", "walk_forward",
    # ic / criteria
    "summarize_ic", "seg_min_rows", "year_min_rows", "DEFAULT_PREDICT_DAYS",
    # stability
    "build_regimes_hysteresis", "screen_stability", "RegimeSplitter",
    "FixedRegime", "MarketNavRegime",
    "evaluate_stability", "stability_by_regime", "stability_by_year", "stability_by_roll",
    # turnover
    "panel_ar1", "topq_portfolio_turnover",
    "aggregate_tradability", "apply_tradability_gate", "DAYS_PER_PERIOD",
    # collinearity
    "recent_dates", "xsec_corr_mean_rows", "xsec_corr_mean",
    "xsec_vif_rows", "xsec_vif", "eigen_cond",
    "factor_corr_filter", "apply_vif",
    # fama-macbeth filter
    "zscore_masked", "residualize", "residualize_multi", "residualize_multi_batch",
    "residual_dispersion_ratio", "fama_macbeth_select", "RESID_BATCH",
    # folds
    "year_folds", "folds_to_index", "confirm_factors", "MIN_TEST_DAYS",
    # coverage
    "coverage_loss", "CoverageLoss", "gap_positions", "GapSpan", "apply_coverage_gate",
    # s2 normalize
    "normalize", "cross_zscore", "zscore_rows", "winsorize_rows", "size_neutral_rows",
    "NORMALIZE_AXES", "NORMALIZE_METHODS", "MAD_TO_SIGMA",
    # s5 compose
    "normalize_weights", "ic_style_weights", "weighted_composite",
    "COMPOSITE_MODES", "NEG_WEIGHT_MODES",
]
