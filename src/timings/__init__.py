# -*- coding: utf-8 -*-
"""timings：**中立择时框架**（因子择时，与选股正交，被两条策略线共同调用）。

沿革：顶层 `src/factor_timing/` → 2026-11-01 并入选股包 → 2026-11-02 上提为中立层 →
**2026-11-03 由「规则式择时器」重构为「因子择时」** →
**2026-11-04 按选股包同构重排为 s1~s8 阶段目录** →
**2026-11-11 压成 s1~s7**（原 `s6_timing/` 并入 `s5_composite/`：因子组合完直接产出仓位，
回测与报告各前移一位——`src/timings` 整包就是择时，内部不再单列一步「择时」）。

## 阶段目录（与选股包一一对应，7 步）

| 阶段 | 目录 | 职责 |
|---|---|---|
| s1 | `factors/` | **因子库（独立包）**：`base.py` 契约 + 14 个类别文件（trend/momentum/volatility/position/volume/breadth/structure/crowding/futures/credit/rates/valuation/macro/seasonality，共 67 个因子；2026-11-19 起「与选股侧同名但口径不同」的 12 个改带 `_ts`/`_wilder` 等后缀消歧，双形态因子的公式在 `common/factor_operator/factors/`） |
| s1 | `s1_candidates/` | 候选池展开 `pool.py`（`__init__` 仅 re-export 因子符号） |
| s2 | `s2_preprocess/` | 数据入口 `context.py` / 装配 `data.py` / 滚动分位 `normalize.py` / 分位矩阵 `matrix.py` |
| s3 | `s3_single_filter/` | 基础统计 + ①IC ②稳定性 ③分层 ④换手（`stats/ic/stability/stratify/turnover/stage`） |
| s4 | `s4_group_filter/` | ⑤共线 ⑥增量 ⑦折外 + 七步漏斗汇总（`collinearity/fama_macbeth_filter/confirm/stage`） |
| s5 | `s5_composite/` | **定权 → 合成 → 仓位**：权重三档 `weights.py` + 档位原语 `variants.py`（+ `needs_factor_screen` 判定）+ 信号落地 `signals.py`（`composite` / `levels` / **`dual_ma`** / `expr`，唯一 `shift(1)`）/ `rules.py` / `levels.py` / `expr.py` + 方案 `plan.py`（`direct_pos` 支持直接给仓位的信号） |
| 装配 | `registry.py` | **策略唯一登记表**（2026-11-19）：配置键 → 包装类 / 实现类，表内只有字符串路径，运行期 `importlib` 惰性解析（`SIGNALS` 与旧 `SIGNAL_REGISTRY` 双轨已合并到这一处） |
| 策略层 | `strategies/` | **六档策略归三个包**：`multifactor/`（composite）、`simple/`（none / levels / dual_ma / expr）、`three_stage/`；**只准依赖共享层、彼此零 import**（`smoke.py` 机械校验）；三段式的状态机实现全在 `strategies/three_stage/`，其余四档的算法仍在共享信号层 `s5_composite/signals.py` |
| s6 | `s6_backtest/` | 编排回测 `runner.py` + 分段绩效 `metrics.py` |
| s7 | `s7_report/` | HTML 报告 `report.py` + 产物命名 `artifacts.py` |

编排在 `index/study.py::run_index_strategy`（`method: index`，唯一入口；原根 `timings.py`
预研入口已于 2026-11-11 下线）；`config/` 只装阈值与常量（`params.py` / `spec.py` / `sets.py`）；
跨阶段公共数学在 `s3_single_filter/evaluate.py`、`factors/volatility.py` 与 `config/params.py`。

## 依赖方向（硬约束）

* `s1` / `s2` / `s5` 只依赖包内前序阶段 + `data` / `common.util`；
* `s3` / `s4` 允许 import 中立层 `common.factor_operator`（IC 统计 / 稳定性 / 换手 / 共线 / 增量 / 年折），
  **不得 import `equity_selection.multifactor`**；
* `s6` 允许 `backtest`（绩效薄包装），`s7` 允许 `rendering.html`；`s6 → s5` 单向合法
  （回测消费 `s5.plan` 产出的仓位）；
* `timings/__init__.py` **绝不 import** `scan` / `s6_backtest` / `s7_report`：回测链路会 import 本包，
  过早导入会形成 `timings → scan → s6 → backtest → timings` 的循环。因此门面类
  `SingleAssetTiming`（在 `timings/asset.py`，会拉 s6/s7）**按需惰性加载**（PEP 562 `__getattr__`）：
  `from timings import SingleAssetTiming` 仍可用，但 `import timings` 本身不触发 s6/s7。
"""
from typing import Any
from timings.factors import (  # noqa: F401
    FACTOR_NAMES, FACTOR_REGISTRY, FactorSpec, check_params, compute, describe, get_factor,
    instance_label,
)
from timings.registry import DISABLED, KEYS, SIGNAL_REGISTRY  # noqa: F401
from timings.s2_preprocess.timing_context import MACRO_LAGS, TimingContext  # noqa: F401
from timings.config.params import min_periods_of  # noqa: F401
from timings.s2_preprocess.normalize import rolling_pct  # noqa: F401
from timings.s5_composite.variants import (  # noqa: F401
    cap_label, cartesian, clip_position, expand_timings, signal_of_label,
    timing_params, timing_position, variant_label,
)
from timings.s5_composite.expr import (  # noqa: F401
    describe_dnf, dnf_summary, eval_dnf, implies, parse as parse_expr, to_condition,
)
from timings.s5_composite.levels import (  # noqa: F401
    Level, describe_levels, eval_levels, levels_summary, parse_levels, to_params,
)
from timings.s5_composite.rules import (  # noqa: F401
    SIGMOID_KEYS, Bucket, apply_buckets, apply_sigmoid, describe_buckets, describe_sigmoid,
    parse_buckets, parse_sigmoid,
)
from timings.s5_composite.signals import (  # noqa: F401
    CompositeTiming, DualMaTiming, LevelsTiming, TimingSignal, build_signal,
    combine_scores, positions_from_series, positions_from_value,
)

__all__ = [
    "MACRO_LAGS", "TimingContext",
    "FACTOR_NAMES", "FACTOR_REGISTRY", "FactorSpec", "check_params", "compute", "describe",
    "get_factor", "instance_label", "min_periods_of", "rolling_pct",
    "Bucket", "SIGMOID_KEYS", "apply_buckets", "apply_sigmoid", "describe_buckets",
    "describe_sigmoid", "parse_buckets", "parse_sigmoid",
    "SIGNAL_REGISTRY", "KEYS", "DISABLED",
    "CompositeTiming", "DualMaTiming", "LevelsTiming", "TimingSignal", "build_signal",
    "combine_scores", "positions_from_series", "positions_from_value",
    "cap_label", "cartesian", "clip_position", "expand_timings", "signal_of_label",
    "timing_params", "timing_position", "variant_label",
    "Level", "describe_dnf", "describe_levels", "dnf_summary", "eval_dnf", "eval_levels",
    "implies", "levels_summary", "parse_expr", "parse_levels", "to_condition", "to_params",
    # 门面类（惰性加载，见上方依赖方向说明）
    "SingleAssetTiming", "STEPS", "STAGES", "ASSET_KINDS", "normalize_asset",
]

#: 惰性导出的名字 → 所在模块（PEP 562：`import timings` 不触发 s6/s7 的导入）
_LAZY = {
    "SingleAssetTiming": "timings.asset",
    "STEPS": "timings.asset",
    "STAGES": "timings.asset",
    "ASSET_KINDS": "timings.asset",
    "normalize_asset": "timings.asset",
}


def __getattr__(name: str) -> Any:
    """按需加载门面类（避开 `timings → s6_backtest → … → timings` 的循环）。"""
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(mod), name)


def __dir__() -> list:
    return sorted(list(globals()) + list(_LAZY))
