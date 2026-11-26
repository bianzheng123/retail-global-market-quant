# -*- coding: utf-8 -*-
"""timings.s5_composite.signals：**信号落地**——多因子合成（`CompositeTiming`）/ 多档位规则（`LevelsTiming`）+ 注册表 + 唯一 `shift(1)`。

**库模块**（无可执行入口）：被 `s5_composite/position_plan.py` / `s6_backtest/` / `predict/` / `timings` import，
不在文档锚点扫描范围内（`scripts/smoke.py::_ANCHOR_SKIP`）。

## 三段式（2026-11-03 重构，旧 4 个规则式择时器已删除）

    因子（factors.py）→ 滚动分位（normalize.py）→ 分档（rules.py）→ 仓位（本模块）

`CompositeTiming` 做三件事：把 YAML 参数校验成可执行配置、串起上面三段、在**唯一一处**
`shift(1)`。

## 三个信号（2026-11-12 起）

| signal | 类 | 信号来源 | 需要因子池/七步筛选 |
|---|---|---|---|
| `composite` | `CompositeTiming` | **多**因子分位加权合成 → sigmoid → 分档 | 是 |
| `levels` | `LevelsTiming` | 多档位布尔规则（与/或/非），规则可训练窗内学出 | 否（学习形态另需候选） |
| `dual_ma` | `DualMaTiming` | **最简双均线**：收盘快线 vs 慢线，快线在上→`above_pos`，否则→`below_pos` | **否** |
| `three_stage` | `ThreeStageSignal`（实现位于 `timings/strategies/three_stage/`） | **三段式择时**：MA 趋势锚 + 底部拐点（普通/危机，锁定 20 日）+ 顶部扩散衰减（锁定空仓 10 日） | **否**（`registry.py` 只登记一行，逻辑零复用） |

**`signal: factor`（单因子 `FactorTiming`）已于 2026-11-04 删除**：单因子只是「`composite`
只写一个因子」的特例，不值得维护两套口径。老配置启动即报错并给出迁移写法。

**`dual_ma` 的沿革（2026-11-12）**：旧版规则式 `dual_ma` 于 2026-11-03 随「择时统一收敛到因子口径」
删除，当时的迁移写法是 `composite + factors: [ma_dev_ts]`。本轮按用户要求恢复为独立模型，
两者口径**并不等价**：`composite + ma_dev_ts` 先把 `(ma_fast−ma_slow)/ma_slow` 换成滚动分位、
再在 0.5 分位处分档（近似零点穿越）；`dual_ma` 直接比较两条均线本身，不经过任何分位。

`positions_from_value` 是仓位收尾的唯一实现（仓位值 → 分档 → 重索引 → 唯一一次 `shift(1)`
→ 兜底仓位）；`score_series(ctx)` 给分档前的 0~1 信号（评价 IC / 分位单调性用）。

`composite` 的额外两步（2026-11-04 用户口径）：

* **权重**：`weight_scheme = equal / fixed / max_icir`，后两者由编排层在**训练窗内**
  学出权重后注入（`weights={实例label: w}`）；信号类内部不碰未来收益；
* **sigmoid**：`{k, center}` → `1/(1+exp(-k×(score−center)))`，把合成信号压成 0~1 的
  **仓位值**，再由 `buckets` 分档（阈值作用在仓位值上，0.5 = 四舍五入取整）。
  不写 `sigmoid` = 恒等映射（`train.yaml` 老配置数值逐位不变）。

## 防前视（硬契约，与全项目一致）

`position_series[t]` = 「**t 日开盘可执行的仓位**」，只能由 **t−1 及之前**的信息决定：

* 因子层与自己算的滚动窗口右端含 `t`（t 日收盘可得），**不再内部位移**；
* 本模块在最后统一 `shift(1)` 一次，于是 `pos[t]` 用的是 `pct[t−1]`。

历史教训：旧 `dual_ma` 曾漏掉这一位移，等于「用今天收盘决定今天是否持仓」，
把任何均线策略都测成「快线越短越好」（`dual_ma(2,10)` 年化虚高 48pp）。

## 预热与缺数据

因子/分位样本不足、或线上缺基准日线 → 该日仓位取 `default_pos`（**绝不返回 NaN 仓位**）。
`default_pos` 是显式配置项，不是代码缺省：写 1.0 = 数据缺失时维持满仓，写 0.0 = 缺失即空仓。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
import pandas as pd

from timings import factors as _factors
from timings.config import sets as _sets
from timings.s2_preprocess import normalize as _normalize
# 配置键 → 信号实现类的唯一表（`timings/registry.py`，表内只有字符串路径：
# 本模块不 import 任何策略包，三段式的实现由 registry 在调用期惰性加载）。
from timings.registry import SIGNAL_REGISTRY
from timings.s5_composite import levels as _levels_mod
from timings.s5_composite import rules as _rules
from timings.s5_composite import weights as _weights
from common.factor_operator.s5_composite.compose import weighted_composite
from common.util import params as _params

# 2026-11-03 起 composite 的全部参数真身 = `train.yaml` / `timings.yaml` 的
# `strategy_timings.items[i].params`（config 侧不再提供缺省）；缺参统一由 `_need` 报错。
# 2026-11-04 起框架常量（annualize / min_periods）在 `config/timings/gates.yaml` 第二段，
# 本模块不再需要读整份参数表。


def _need(raw_dict: Any, key: Any, cast: Any) -> Any:
    """取择时参数：**缺键即报错**（2026-11-03 字段互斥，代码不留缺省）。

    真身 = `train.yaml` 的 `strategy_timings.items[i].params`（每个实验逐档写全）。
    """
    if key not in raw_dict or raw_dict[key] is None:
        raise SystemExit(
            f"[timings] 缺择时参数 {key}：真身 = train.yaml 的 "
            "`strategy_timings.items[i].params`（config 不再提供缺省）")
    return cast(raw_dict[key])


class TimingSignal(Protocol):
    """择时信号协议：产出 {date: position(0..1)}。"""
    name: str

    def position_series(self, ctx: Any) -> dict:
        ...

    def score_series(self, ctx: Any) -> Any:
        """分档前的 0~1 信号（`pd.Series`，index=交易日）：评价 IC / 分位单调性用。"""
        ...


def positions_from_series(value: Any, default_pos: float, trade_days: Any, *,
                          hold_days: int = 1) -> dict:
    """**仓位收尾的唯一实现**：仓位值序列 →（可选）最小持有期 → 重索引 →（唯一一次）`shift(1)` → 兜底仓位。

    位移语义（与 `timings/__init__.py` 的硬契约一致）：`pos[t]` = t 日开盘可执行的仓位，
    只能由 t−1 及之前的信息决定；因子层与分位层的窗口右端含 t（t 日收盘可得），
    因此这里统一 `shift(1)` 一次。**全项目持仓链路的位移只此一处。**

    两条链路共用本函数：
    * 老路径 `composite`：`positions_from_value`（先 `apply_buckets` 分档，再进来；`hold_days` 缺省 1 = 原样）；
    * 新路径 `levels`：多档位布尔规则直接给出仓位值（0~1），不经分档。

    `hold_days`（2026-11-07 新增，缺省 1 = 逐位不变）在**位移之前**做最小持有期平滑
    （`levels.apply_min_hold`）：多档 + 日频判定会反复跳档，实测年均单边换手 22.6 倍、
    成本约 4.5%/年。把它放在这里而不是调用方，是为了让「换手刹车」只有一处实现，
    且对 `composite` 老路径完全无影响（不传该参数即旧行为）。
    """
    tds = [str(trade_date) for trade_date in trade_days]
    pos = pd.Series(value, dtype="float64").reindex(pd.Index(tds))
    if int(hold_days) > 1:
        pos = _levels_mod.apply_min_hold(pos, int(hold_days))
    lag = pos.shift(1)
    lag = lag.fillna(float(default_pos))
    vals = lag.to_numpy(dtype="float64")
    return {raw_dict: float(value) for raw_dict, value in zip(tds, vals)}


def positions_from_value(value: Any, buckets: Any, default_pos: float, trade_days: Any) -> dict:
    """老路径收尾（**语义一行未变**）：仓位值 → `apply_buckets` 分档 → `positions_from_series`。

    `value` 是 `pd.Series`（index=交易日，0~1 的**仓位值**：合成信号已过 sigmoid），
    NaN = 样本不足 / 缺数据。2026-11-04 起分档阈值作用在**仓位值**上，不再是分位值——
    这样「sigmoid → buckets 四舍五入取整」与「分位 → 三档」共用同一条收尾路径。
    """
    pos = _rules.apply_buckets(value, buckets, default_pos)
    return positions_from_series(pos, default_pos, trade_days)




def combine_scores(matrix: pd.DataFrame, weights: Any) -> pd.Series:
    """**加权合成的唯一实现**：分位矩阵 × 权重 → 0~1 合成信号（缺数据的因子当日按可用权重归一）。

    `matrix`：index=交易日、columns=因子实例 label（值 0~1 = 滚动分位）；
    `weights`：`{label: w}`，**负数 = 反向使用**（先把该因子的分位翻转成 `1−pct`，再按 `|w|` 加权）。

    为什么负权重走「翻分位」而不是「乘负数」：分位是 0~1 的**单向刻度**（越大越看多），
    直接乘负会让合成值掉到 0 以下，再除以 Σw 时符号会被「权重和」而不是「权重绝对值」决定
    ——首版就因此把 IC 加权的合成信号整体翻了符号（`Σw < 0` 时 `num/Σw` 反转）。
    翻分位后：合成 = `Σ|w_i|·x'_i / Σ|w_i|` ∈ [0,1]，权重全正时与旧口径**逐位一致**。

    当日全部因子缺数（或可用权重和为 0）→ NaN（由 `default_pos` 兜底）。
    `CompositeTiming.score_series` 与预研链路（`timings/s6_backtest/scan.py` 直接用分位矩阵
    合成，避免逐折重算因子）**共用这一处数学**，不各写一套加权平均。

    **实现位置（2026-11-13）**：算式在
    `common.factor_operator.s5_composite.compose.weighted_composite(mode="axis")`；
    选股的 `composite_score` 是同一个入口的 `mode="stream"`（那边负权重**直接乘负数**、
    流式累加，与这里的「翻分位 + 行求和」结果不同，刻意不合并）。
    """
    return weighted_composite(matrix, weights, mode="axis")


class CompositeTiming:
    """**多因子合成择时**：`N 个因子 → 滚动分位 → 加权合成 → sigmoid → buckets → 仓位`。

    ## 链路（2026-11-04 用户口径）

    ```
    每个因子 compute()（方向已统一「越大越看多」） → rolling_pct(norm_window)
      → 按权重加权平均（只对当日有效因子归一）         # score_series，0~1
      → sigmoid(k, center)                          # position_value，仍是 0~1 的「仓位值」
      → buckets 分档（阈值作用在仓位值上；0.5 = 四舍五入取整）
      → shift(1) 一次                               # 唯一位移点
    ```

    * 缺数据的因子当日不参与加权（否则一个因子缺数会把整条信号拖成 `default_pos`）；
      全部缺数 → NaN → `default_pos`；
    * `sigmoid` 不写 = **恒等映射**（`train.yaml` 老配置的数值逐位不变）；
    * `weight_scheme` 非 `equal` 时必须由运行期注入 `weights`（训练窗内学出来的），
      信号类**内部不碰未来收益**，因此线上推理永远不会误用学习型权重。

    ## 参数（`strategy_timings.items[i].params`）

    | 参数 | 含义 |
    |---|---|
    | `factors` | `[{factor, factor_params, weight}]`；`weight` 缺省 1.0。**预研链路下可不写**（由筛选结果注入）；写了就必须是完整清单 |
    | `screen` | `{candidates, norm_window}` 择时因子池（2026-11-11）：**训练窗内七步筛选 → 等权冻结**成 `factors`。与 `factors` 互斥；`weight_scheme` 只能是 `equal`。见 `timings/s5_composite/pool_screen.py` |
    | `norm_window` | 滚动分位窗口（交易日） |
    | `weight_scheme` | `equal`（缺省）/ `fixed` / `max_icir` |
    | `sigmoid` | `{k, center}`；不写 = 恒等 |
    | `linear` | `{cap_lo}`；`pos = cap_lo + (1−cap_lo)×分位`，**连续减仓**；不写 = 恒等 |
    | `buckets` | 分档规则（有序、首个匹配、末条兜底），阈值作用在 sigmoid/linear 之后的仓位值上；**与 `linear` 二选一** |
    | `default_pos` | 缺数据时的仓位（0~1） |
    | `weights` | **运行期注入**（`{实例label: 权重}`），不是 YAML 字段 |

    ## 例子（预研链路，因子清单由筛选给出）

    ```yaml
    - enabled: true
      signal: composite
      params:
        norm_window: 252
        weight_scheme: [equal, fixed, max_icir]
        sigmoid: {k: [4, 8], center: 0.5}
        buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}]   # = sigmoid 输出 ≥0.5 满仓，否则空仓
        default_pos: 1.0
    ```

    ⚠️ `range_pos` 依赖 high/low，只能用于**有 OHLCV 的官方指数**；自建小市值指数/ETF
    只有 close，用它会在因子层当场报错并列出可用因子。
    """

    name = "composite"

    #: 因子清单里每一项允许的键（`weight` / `norm` 可省，缺省 1.0 / pct）
    _ITEM_KEYS = ("factor", "factor_params", "weight", "norm")
    #: 归一化通道：`pct` = 滚动分位（缺省，历史行为逐位不变）；
    #: `raw` = 直接用因子原值（**只给已归一化到 0~1 的规则型因子用**，如 ma_abs / vol_abs）
    NORMS = ("pct", "raw")
    #: 合成方式（当前只有一种；留枚举是为了将来加 vote 时配置写法不变）
    COMBINES = ("weighted_mean",)

    def __init__(self, factors: list = None, norm_window: int = None,
                 buckets: list = None, default_pos: float = None,
                 weight_scheme: str = None, sigmoid: dict = None,
                 linear: dict = None, weights: dict = None, combine: str = None,
                 screen: dict = None) -> Any:
        _d = {}     # 配置侧无缺省：所有参数必须由调用方（timing.yaml）显式给
        # 择时因子池（2026-11-11）：`params.screen` 是「怎么筛」，不是「筛出了什么」。
        # 构造期只做声明性校验（不读盘、不看未来），真正筛选在
        # `timings.s5_composite.pool_screen.freeze_composite`（训练窗内）完成。
        screen = screen if screen is not None else None
        if screen is not None:
            if not isinstance(screen, Mapping):
                raise SystemExit(
                    f"[timings] params.screen 必须是映射 {{candidates, norm_window}}，"
                    f"收到 {type(screen).__name__}")
            extra = [k for k in screen if k not in ("candidates", "norm_window")]
            if extra:
                raise SystemExit(
                    f"[timings] params.screen 出现未知键 {extra}；只允许 ['candidates', 'norm_window']"
                    "（七步门槛真身 config/timings/gates.yaml）")
            if not screen.get("candidates"):
                raise SystemExit(
                    "[timings] params.screen.candidates 必填，例如 [set:all]"
                    "（引用 config/timings/sets.yaml 的择时因子库）")
            if factors:
                raise SystemExit(
                    "[timings] params.screen（因子池+七步筛选）与 params.factors（手写清单）互斥：\n"
                    "  · 要筛选 → 删掉 factors，只写 screen；\n"
                    "  · 要固定清单 → 删掉 screen，把因子与权重写死在 factors")
            factors = []
        else:
            factors = factors if factors is not None else _need(_d, "factors", list)
        self.screen = None if screen is None else dict(screen)
        norm_window = norm_window if norm_window is not None else _need(_d, "norm_window", int)
        # buckets 与 linear 二选一：linear 输出连续仓位，buckets 输出离散档位
        buckets = buckets if buckets is not None else _d.get("buckets")
        linear = linear if linear is not None else _d.get("linear")
        if buckets and linear:
            raise SystemExit(
                "[timings] params.buckets 与 params.linear 二选一：\n"
                "  · 要离散档位（如 <0.10 空仓）→ 写 buckets，不写 linear；\n"
                "  · 要连续减仓（每恶化一分位按固定斜率降仓）→ 写 linear: {cap_lo: 0.3}，不写 buckets")
        if not buckets and not linear:
            raise SystemExit(
                "[timings] composite 必须给 buckets 或 linear 之一（仓位映射不能为空）")
        default_pos = (default_pos if default_pos is not None
                       else _need(_d, "default_pos", float))
        # 可选键（缺省 = 老行为：等权 + 恒等映射），配置写了就校验
        weight_scheme = str(weight_scheme if weight_scheme is not None
                            else (_d.get("weight_scheme") or "equal")).strip().lower()
        if weight_scheme not in _weights.WEIGHT_SCHEMES:
            raise SystemExit(
                f"[timings] composite 的 weight_scheme={weight_scheme!r} 不可用"
                f"（可选 {list(_weights.WEIGHT_SCHEMES)}）")
        sigmoid = sigmoid if sigmoid is not None else _d.get("sigmoid")
        combine = str(combine if combine is not None else (_d.get("combine") or "weighted_mean"))
        if combine not in self.COMBINES:
            raise SystemExit(
                f"[timings] composite 的 combine={combine!r} 不可用（可选 {list(self.COMBINES)}）；"
                "加权平均即 `weighted_mean`，权重写在 factors[i].weight")

        self.parts = []
        for i, item in enumerate(list(factors or [])):
            where = f"params.factors[{i}]"
            if not isinstance(item, dict):
                raise SystemExit(
                    f"[timings] {where} 必须是映射 {{factor, factor_params, weight, norm}}，"
                    f"收到 {type(item).__name__}")
            extra = [k for k in item if k not in self._ITEM_KEYS]
            if extra:
                raise SystemExit(
                    f"[timings] {where} 出现未知键 {extra}；只接受 {list(self._ITEM_KEYS)}")
            fname = item.get("factor")
            if not fname:
                raise SystemExit(f"[timings] {where}.factor 必填（可选 {list(_factors.FACTOR_NAMES)}）")
            spec = _factors.get_factor(fname)
            fparams = _factors.check_params(spec, item.get("factor_params") or {})
            w = item.get("weight", 1.0)
            if isinstance(w, bool) or not isinstance(w, (int, float)):
                raise SystemExit(f"[timings] {where}.weight 必须是数值，收到 {w!r}")
            w = float(w)
            if not np.isfinite(w) or abs(w) < 1e-12:
                raise SystemExit(
                    f"[timings] {where}.weight={w!r} 无效：必须是非零有限数"
                    "（等权写 1.0；反向使用写负数）")
            # 归一化通道：真身 = `config/factor_library/**.yaml::timing.preprocess.norm.enabled`
            # （2026-11-19 起不再由实验/交付物决定）：enabled=true → pct（滚动分位），
            # false → raw（因子原值，只给已归一化到 0~1 的规则型因子）。
            # 交付物若写了 `norm`，只允许作为**快照**且必须与库一致，否则报错（口径唯一真身）。
            lib_norm = "pct" if _sets.preprocess_of(spec.name)["norm"]["enabled"] else "raw"
            declared = item.get("norm")
            norm = lib_norm if declared is None else str(declared).strip().lower()
            if norm not in self.NORMS:
                raise SystemExit(
                    f"[timings] {where}.norm={norm!r} 非法（可选 {list(self.NORMS)}）")
            if norm != lib_norm:
                raise SystemExit(
                    f"[timings] {where}.norm={norm!r} 与因子库口径 {lib_norm!r} 不一致：\n"
                    f"  norm 的真身 = config/factor_library/<子类>.yaml::timing.preprocess.norm.enabled\n"
                    f"  交付物里的 norm 只是快照，改了库就要重出交付物")
            if norm == "raw" and w < 0:
                raise SystemExit(
                    f"[timings] {where}: norm=raw 的因子不要写负权重（收到 {w}）——\n"
                    "  `combine_scores` 对负权重做 1−pct 翻转，对 0/1 信号等于把语义翻反；\n"
                    "  要反向请换因子或改 buckets（raw 因子应自带「越大越看多」的方向）")
            self.parts.append((spec, fparams, w, norm))
        if not self.parts and self.screen is None:
            raise SystemExit(
                "[timings] composite 的 params.factors 为空：多因子合成至少要写 1 个因子"
                "（单因子请写 signal: composite + factors 只放一个因子）")
        self.factors = [pos_value[0].name for pos_value in self.parts]

        if int(norm_window) < 2:
            raise ValueError(f"composite: norm_window({norm_window}) 必须 ≥ 2")
        self.norm_window = int(norm_window)
        self.buckets = _rules.parse_buckets(buckets) if buckets else None
        self.linear = _rules.parse_linear(linear)
        dp = float(default_pos)
        if not (0.0 <= dp <= 1.0):
            raise SystemExit(
                f"[timings] params.default_pos={default_pos} 越界：只能落在 [0, 1]"
                "（不使用杠杆）。缺数据时想维持满仓写 1.0")
        self.default_pos = dp
        self.combine = combine
        self.weight_scheme = weight_scheme
        if self.screen is not None and weight_scheme != "equal":
            raise SystemExit(
                f"[timings] params.screen 的 weight_scheme 只能是 equal（当前 {weight_scheme!r}）：\n"
                "  因子池只回答「选哪些因子」，权重一律等权；要学 max_icir "
                "请走预研链路 `python timings.py --config <timings.yaml>`，"
                "或在定稿后把权重写死在 params.factors[i].weight")
        self.sigmoid = _rules.parse_sigmoid(sigmoid)
        # 运行期注入的权重（键 = 因子实例 label，见 `factors.instance_label`）
        self.weights = None if weights is None else {str(k): float(value) for k, value in weights.items()}
        if self.weight_scheme != "equal" and self.weights is None:
            raise SystemExit(
                f"[timings] weight_scheme={self.weight_scheme!r} 的权重必须从训练窗学出来，"
                "只能由预研链路（`python timings.py --config <timings.yaml>`）逐折注入；\n"
                "  `train.yaml` 请用 weight_scheme: equal，或把定稿权重写死进 "
                "factors[i].weight")
        if self.weights is not None:
            expect = [self._label(spec, fparams) for spec, fparams, _, _ in self.parts]
            missing = [k for k in expect if k not in self.weights]
            if missing:
                raise SystemExit(
                    f"[timings] 注入的权重缺 {missing}；权重键必须与因子实例 label 逐一对应"
                    f"（期望 {expect}）")

    def _label(self, spec: Any, fparams: Any) -> str:
        """因子实例 label（拼法真身 `timings.factors.instance_label`，与筛选/权重表共用）。"""
        return _factors.instance_label(spec.name, fparams, self.norm_window)

    def _weight_of(self, spec: Any, fparams: Any, fallback: float) -> float:
        if self.weights is None:
            return float(fallback)
        return float(self.weights[self._label(spec, fparams)])

    # ---- 描述（日志 / 结果表 / 报告统一用这一处）----
    def describe(self) -> str:
        if not self.parts:
            # 因子池档在「训练窗内筛选」之前没有因子清单——描述里必须说清这一点，
            # 否则日志里会出现一个空的多因子合成，看起来像配置漏写。
            tail = (f" · 候选池 {self.screen.get('candidates')}"
                    if self.screen is not None else "")
            return (f"多因子合成（**因子池未冻结**）{tail}"
                    f" · 分位窗口 {self.norm_window} · 权重 {self.weight_scheme}"
                    " · 训练窗内七步筛选后等权（见 timings/s5_composite/pool_screen.py）")
        # `self.parts` 的元素是 4 元组 `(spec, fparams, weight, norm)`（2026-11-06 起每个因子
        # 自带归一通道 `pct` / `raw`）；此处必须解包 4 项，否则 ValueError: too many values to unpack。
        parts = " + ".join(
            f"{_factors.describe(spec.name, fparams)}×"
            f"{self._weight_of(spec, fparams, w):+g}"
            + ("" if norm in (None, "pct") else f"[{norm}]")
            for spec, fparams, w, norm in self.parts)
        if self.buckets is None:
            tail = _rules.describe_linear(self.linear)
        else:
            tail = _rules.describe_buckets(self.buckets, self.default_pos)
        return (f"多因子合成({len(self.parts)} 个)：{parts}"
                f" · 分位窗口 {self.norm_window} · 权重 {self.weight_scheme}"
                f" · {_rules.describe_sigmoid(self.sigmoid)} · {tail}")

    # ---- 信号：多因子加权平均（向量化，无逐日循环）----
    def score_series(self, ctx: Any) -> Any:
        """分档前的 0~1 合成信号（`pd.Series`，index=交易日）；全缺数当天为 NaN。

        每个因子按自己的 `norm` 走通道（2026-11-06）：`pct` = `rolling_pct(norm_window)`
        （缺省，历史行为逐位不变）/ `raw` = 因子原值（必须是 0~1 的规则型因子）。
        """
        if not self.parts:
            raise SystemExit(
                "[timings] 该择时档是「择时因子池 + 七步筛选」（params.screen），但因子清单**未冻结**：\n"
                "  · 训练/回测：`timings.s5_composite.pool_screen.freeze_composite` 在训练窗内筛完后\n"
                "    会把入选因子写进 params.factors（等权）再求值——走到这里说明调用方绕过了它；\n"
                "  · 线上：`predict.yaml` 只允许存冻结后的 factors。请重新训练定稿，"
                "不要直接把 train.yaml 的 screen 块交给推理端（线上没有训练窗，复筛即前视）。")
        tds = pd.Index([str(trade_date) for trade_date in ctx.trade_days])
        cols, weights = {}, {}
        for i, (spec, fparams, w, norm) in enumerate(self.parts):
            raw = _factors.compute(spec.name, ctx, fparams)
            if norm == "raw":
                value = pd.Series(raw, dtype="float64")
                finite = value.dropna()
                if len(finite) and (float(finite.min()) < -1e-12
                                    or float(finite.max()) > 1.0 + 1e-12):
                    raise SystemExit(
                        f"[timings] factors[{i}] {spec.name} 用 norm=raw，但取值超出 [0,1]"
                        f"（min={float(finite.min()):.4g} / max={float(finite.max()):.4g}）：\n"
                        "  raw 只用于「已归一化到 0~1 的规则型因子」（ma_abs / vol_abs 之类）；"
                        "连续因子请去掉 norm 走 pct")
            else:
                value = _normalize.apply_preprocess(raw, _sets.preprocess_of(spec.name))
            key = f"f{i}"
            cols[key] = pd.Series(value, dtype="float64").reindex(tds)
            weights[key] = self._weight_of(spec, fparams, w)
        if not cols:
            return pd.Series(np.nan, index=tds, dtype="float64")
        return combine_scores(pd.DataFrame(cols, index=tds), weights)

    def position_value(self, ctx: Any) -> Any:
        """进入收尾的仓位值 = `linear(sigmoid(合成信号))`（两者缺省均为恒等）。

        * `sigmoid` 在前：把分位压成 S 形仓位值；
        * `linear` 在后：`cap_lo + (1−cap_lo)×x`，得到**连续**仓位；
        * 两者都不写 → 恒等；`buckets` 若存在则在 `position_series` 里再分档
          （`linear` 与 `buckets` 互斥，构造期已拦）。
        """
        pos = _rules.apply_sigmoid(self.score_series(ctx), self.sigmoid)
        return _rules.apply_linear(pos, self.linear)

    def position_series(self, ctx: Any) -> dict:
        if self.buckets is None:
            # 连续仓位：不走分档，直接进唯一的收尾实现（含唯一一次 shift(1)）
            return positions_from_series(self.position_value(ctx), self.default_pos,
                                         ctx.trade_days)
        return positions_from_value(self.position_value(ctx), self.buckets,
                                    self.default_pos, ctx.trade_days)


class LevelsTiming:
    """**多档位布尔规则择时**（`signal: levels`，2026-11-07 新增）。

    ```
    每个档位 = 一个与/或/非表达式（`cmp` 把因子分位阈值化成 0/1）
      → 逐日「首个命中优先」取该档仓位
      → positions_from_series（唯一 shift(1) + default_pos）
    ```

    ## 参数（`strategy_timings.items[i].params`）

    | 参数 | 含义 |
    |---|---|
    | `norm_window` | 滚动分位窗口（与候选池窗口一致；`basis: value` 的叶子不用它） |
    | `default_pos` | 缺数据日的仓位（`expr` 里任一档为 NaN 时该日 NaN → 落这里） |
    | `levels` | **冻结档位**（学出后粘回来的写法）：`[{pos, of}, …, {pos}]` |
    | `rule_learn` | **学习档位**：`{levels: [0.0, 0.5, 1.0], literal_grid: {cmp, thresholds}}` |

    `levels` 与 `rule_learn` **互斥且必须二选一**。学习型不在这里求值：
    学习必须在训练窗内做（`s5_composite/rule_learn.py`，由 `s6_backtest/scan.py` 逐折调用），
    再以 `levels` 形态注入——这样线上推理永远不会误用学习结果。

    ## 为什么没有 sigmoid / buckets

    档位表已经**直接给出仓位**（`pos ∈ [0,1]`），再过 sigmoid 或分档只会把语义搅浑。
    老路径 `composite` 的分档链路一行未改。
    """

    name = "levels"

    def __init__(self, levels: list = None, rule_learn: dict = None,
                 norm_window: int = None, default_pos: float = None) -> Any:
        _d: dict = {}
        norm_window = norm_window if norm_window is not None else _need(_d, "norm_window", int)
        default_pos = default_pos if default_pos is not None else _need(_d, "default_pos", float)
        if int(norm_window) < 2:
            raise SystemExit(f"[timings] levels: norm_window({norm_window}) 必须 ≥ 2"
                             "（单点窗口的滚动分位恒为 1，信号会永远满仓）")
        dp = float(default_pos)
        if not (0.0 <= dp <= 1.0):
            raise SystemExit(f"[timings] levels: default_pos={default_pos} 越界，只能落在 [0, 1]")
        if (levels is None) == (rule_learn is None):
            raise SystemExit(
                "[timings] levels 档位必须**二选一**：\n"
                "  · 冻结写法 `params.levels: [{pos: 0.0, of: {...}}, {pos: 1.0}]`（学出后粘回来）\n"
                "  · 学习写法 `params.rule_learn: {levels: [0.0, 0.5, 1.0], literal_grid: {...}}`"
                "（只在预研链路 `timings.py` 里逐折学）")
        self.norm_window = int(norm_window)
        self.default_pos = dp
        # 最小持有天数：**不是 YAML 参数**（属「参与判定的阈值」，真身只在
        # `config/timings/gates.yaml::s5_rule_learn.min_hold_days`）。放在构造期读，
        # 预研链路与 `train.yaml` 交付链路因此同源，且不必给 `LevelsTiming` 加形参
        # （加形参会触发 `check_train_template` 的签名反射比对、逼两份模板加键）。
        self.hold_days = _hold_days_of_gates()
        self.rule_cfg = None
        if levels is not None:
            self.levels = _levels_mod.parse_levels(levels, where="params.levels",
                                                   norm_window=self.norm_window)
        else:
            self._check_rule_cfg(rule_learn)
            self.rule_cfg = dict(rule_learn)
            self.levels = None

    @staticmethod
    def _check_rule_cfg(raw: Any) -> None:
        """校验学习块（必填键恰好齐全 + 可选键白名单；具体搜索在 `rule_learn.learn_levels` 里做）。"""
        allowed = _RULE_LEARN_ITEM_KEYS
        if not isinstance(raw, dict):
            raise SystemExit(f"[timings] levels: rule_learn 必须是映射，收到 {type(raw).__name__}")
        extra = [k for k in raw if k not in allowed]
        # 只对**必填**键报缺：`candidates` 属可选，老配置（预研 timings.yaml）不能因为少它就报错
        missing = [k for k in _RULE_LEARN_REQUIRED_KEYS if k not in raw]
        if extra or missing:
            raise SystemExit(
                "[timings] levels: params.rule_learn 键不合法："
                + (f"缺 {missing}；" if missing else "") + (f"多了 {extra}；" if extra else "")
                + f"必填 {list(_RULE_LEARN_REQUIRED_KEYS)}、可选 {list(_RULE_LEARN_OPTIONAL_KEYS)}。\n"
                "  写法：`rule_learn: {levels: [0.0, 0.5, 1.0], "
                "literal_grid: {cmp: [lt], thresholds: [0.05, 0.10]}, "
                "candidates: [{factor: boll_pos, factor_params: {window: 20, k: 2.0}}]}`\n"
                "  · `candidates` 在预研链路可省（用 factors.candidates）；"
                "交付链路（train.yaml）必须写。")
        positions = [float(pos_value) for pos_value in raw["levels"]]
        if any(b <= a for a, b in zip(positions, positions[1:])):
            raise SystemExit(f"[timings] levels: rule_learn.levels 必须严格递增"
                             f"（最严重档仓位最低）：{positions}")

    def _columns(self, ctx: Any) -> dict:
        """按字面量重算因子分位（线上/交付链路；与老路径 `compute + rolling_pct` 同源）。"""
        cols = {}
        for lv in self.levels:
            if lv.dnf is None:
                continue
            for term in lv.dnf:
                for lit in term:
                    if lit.label in cols:
                        continue
                    if not lit.factor:
                        raise SystemExit(
                            f"[timings] levels: 字面量 {lit.label!r} 缺因子信息，无法计算；"
                            "手写档位时请用 `{op: cmp, of: {op: factor, factor: ...}}` 形态")
                    raw = _factors.compute(lit.factor, ctx, lit.params())
                    cols[lit.label] = (
                        _normalize.apply_preprocess(raw, _sets.preprocess_of(lit.factor))
                        if lit.basis == "pct" else raw)
        return cols

    def describe(self) -> str:
        if self.levels is None:
            pos = self.rule_cfg.get("levels")
            return (f"多档规则（学习型，逐折在训练窗内学出）：仓位档 {pos}"
                    f" · 阈值网格 {self.rule_cfg.get('literal_grid')}"
                    f" · 缺值→{self.default_pos:.0%}")
        return (f"多档规则（{len(self.levels)} 档）：{_levels_mod.describe_levels(self.levels)}"
                f" · 分位窗口 {self.norm_window}"
                f" · 最小持有 {self.hold_days} 日")

    def score_series(self, ctx: Any) -> Any:
        """档位仓位值（0~1，NaN = 缺数据无法判定）；`levels` 语义下它**就是**仓位值。"""
        if self.levels is None:
            raise SystemExit(
                "[timings] levels 是学习型档位（`params.rule_learn`），不能直接求值：\n"
                "  学习必须在训练窗内做（`s5_composite/rule_learn.py`，由 "
                "`timings.py` 预研链路逐折调用），学出的档位会以 `params.levels` 形态注入。\n"
                "  线上/交付请用冻结写法：`params.levels: [{pos, of}, …, {pos}]`")
        return _levels_mod.eval_levels(self.levels, self._columns(ctx),
                                       [str(trade_date) for trade_date in ctx.trade_days])

    def position_value(self, ctx: Any) -> Any:
        """进入收尾的仓位值 = 档位仓位（无 sigmoid）。"""
        return self.score_series(ctx)

    def position_series(self, ctx: Any) -> dict:
        return positions_from_series(self.position_value(ctx), self.default_pos, ctx.trade_days,
                                     hold_days=self.hold_days)


class DualMaTiming:
    """**最简双均线择时**（`signal: dual_ma`，2026-11-12 新增）。

    ```
    收盘价 → MA(fast) / MA(slow)
      → MA(fast) > MA(slow) ? above_pos : below_pos    # 仓位值，∈ [0,1]
      → positions_from_series（唯一 shift(1) + default_pos 兜底）
    ```

    ## 与 `composite + ma_dev_ts` 的区别（**不等价**，别互相替换）

    `ma_dev_ts` 因子先把 `(ma_fast − ma_slow)/ma_slow` 换成 `norm_window` 日滚动分位，再由
    `buckets` 在 0.5 分位处分档——「近似零点穿越」。本类**不经过任何分位/归一化**，
    直接比较两条均线的原始值，语义就是教科书上的「金叉做多、死叉离场」。
    收益：省掉 `norm_window`、分位矩阵与七步筛选；代价：无法像分位那样自适应历史分布位置。

    ## 参数（`strategy_timings.items[i].params`，**全部必填，代码不留缺省**）

    | 参数 | 含义 |
    |---|---|
    | `fast` | 快线窗口（交易日，≥2） |
    | `slow` | 慢线窗口（交易日，必须 > `fast`） |
    | `above_pos` | 快线在慢线上方时的仓位（0~1） |
    | `below_pos` | 快线在慢线下方时的仓位（0~1） |
    | `default_pos` | 预热期（均线未形成）/ 缺数据时的仓位（0~1） |

    任一参数写数组 → 由 `variants.expand_params` 展开成网格多档（如 `fast: [5, 20]`）。

    ## 预热口径

    均线的最小样本数走 `timings.config.params.min_periods_of(window)`
    （真身 `config/timings/gates.yaml::min_periods`，与因子层 `ma_dev_ts` / `ma_abs` 同一份），
    因此预热期比「满窗口」更短；窗口未形成期间两线不可比 → 该日 NaN → 落 `default_pos`。

    ## 防前视

    与全项目一致：本类只产出「t 日收盘可得的仓位值」，位移唯一发生在
    `positions_from_series`（`pos[t]` 由 `value[t−1]` 决定）。**绝不在类内再 shift**。
    """

    name = "dual_ma"

    def __init__(self, fast: int = None, slow: int = None,
                 above_pos: float = None, below_pos: float = None,
                 default_pos: float = None) -> Any:
        _d: dict = {}                     # 配置侧无缺省：五个参数必须由调用方显式给
        self.fast = int(fast if fast is not None else _need(_d, "fast", int))
        self.slow = int(slow if slow is not None else _need(_d, "slow", int))
        if self.fast < 2 or self.slow < 2:
            raise SystemExit(
                f"[timings] dual_ma: fast({self.fast}) / slow({self.slow}) 必须 ≥ 2"
                "（单点均线没有平滑意义）")
        if self.slow <= self.fast:
            raise SystemExit(
                f"[timings] dual_ma: slow({self.slow}) 必须大于 fast({self.fast})"
                "（慢线才是长周期均线）")
        self.above_pos = _position_of(
            above_pos if above_pos is not None else _need(_d, "above_pos", float), "above_pos")
        self.below_pos = _position_of(
            below_pos if below_pos is not None else _need(_d, "below_pos", float), "below_pos")
        self.default_pos = _position_of(
            default_pos if default_pos is not None else _need(_d, "default_pos", float),
            "default_pos")
        # 均线最小样本数（真身 config/timings/gates.yaml::min_periods，与因子层同源）
        from timings.config.params import min_periods_of
        self.min_periods_fast = int(min_periods_of(self.fast))
        self.min_periods_slow = int(min_periods_of(self.slow))

    # ---- 描述（日志 / 结果表 / 报告统一用这一处）----
    def describe(self) -> str:
        return (f"双均线({self.fast}/{self.slow})：快线在上→{self.above_pos:.0%}"
                f"、快线在下→{self.below_pos:.0%}"
                f" · 预热/缺数据→{self.default_pos:.0%}"
                f" · 均线最小样本 {self.min_periods_fast}/{self.min_periods_slow} 日")

    # ---- 信号：两条均线比大小（向量化，无逐日循环）----
    def score_series(self, ctx: Any) -> Any:
        """仓位值（0~1，`pd.Series`，index=交易日）；均线未形成 / 收盘缺失 → NaN。"""
        tds = pd.Index([str(trade_date) for trade_date in ctx.trade_days])
        close = pd.Series(ctx.col("close"), dtype="float64").reindex(tds)
        ma_f = close.rolling(self.fast, min_periods=self.min_periods_fast).mean()
        ma_s = close.rolling(self.slow, min_periods=self.min_periods_slow).mean()
        both = ma_f.notna() & ma_s.notna()
        value = pd.Series(np.where(ma_f.to_numpy() > ma_s.to_numpy(),
                                   self.above_pos, self.below_pos),
                          index=tds, dtype="float64")
        return value.where(both)

    def position_value(self, ctx: Any) -> Any:
        """进入收尾的仓位值 = 均线比较结果（无 sigmoid / 无分档）。"""
        return self.score_series(ctx)

    def position_series(self, ctx: Any) -> dict:
        return positions_from_series(self.position_value(ctx), self.default_pos, ctx.trade_days)


def _position_of(value: Any, where: str) -> float:
    """仓位参数校验：必须落在 [0, 1]（本项目不用杠杆，也不允许负仓位）。"""
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"[timings] dual_ma: {where}={value!r} 不是数值") from None
    if not (0.0 <= value <= 1.0):
        raise SystemExit(
            f"[timings] dual_ma: {where}={value} 越界，只能落在 [0, 1]（不使用杠杆、不做空）")
    return value


def _hold_days_of_gates() -> int:
    """最小持有天数（仓位变化后锁定几天）：真身 `config/timings/gates.yaml::s5_rule_learn`。

    为什么从 config 读而不做成 YAML 参数：它是**参与仓位判定的阈值**（红线 3：阈值只写
    `config/<包名>/*.yaml`），且交付链路（`variants.timing_position`）与预研链路必须同源。
    读不到则报错——不静默退回 1（那等于换手刹车悄悄失效）。
    """
    from timings.config import params as _gate_params
    gates = _gate_params.load_gates().get("s5_rule_learn") or {}
    if "min_hold_days" not in gates:
        raise SystemExit(
            "[timings] config/timings/gates.yaml 的 `s5_rule_learn` 缺 `min_hold_days`："
            "多档位择时的换手刹车是判定阈值，必须有真身（不再有代码缺省）")
    n = int(gates["min_hold_days"])
    if n < 1:
        raise SystemExit(f"[timings] s5_rule_learn.min_hold_days={n} 非法：必须 ≥ 1（1 = 不锁）")
    return n


#: `params.rule_learn` **必填**键（候选空间写这里；准入门槛在 `config/timings/gates.yaml`）
_RULE_LEARN_REQUIRED_KEYS = ("levels", "literal_grid")
#: `params.rule_learn` **可选**键：
#: `candidates`（2026-11-07）= 学习用的**时序因子池**（内联 `[{factor, factor_params}]`）。
#:   · 预研链路（`timings.yaml`）可省——那时用 `factors.candidates`；
#:   · 交付链路（`train.yaml` / `train.py`）**必须写**：选股因子池 ≠ 择时因子池，
#:     而且 `timing_bench` 常常是 close-only 的自建指数，不能从选股池推出来。
_RULE_LEARN_OPTIONAL_KEYS = ("candidates",)
#: 允许出现的全部键（报错文案用）
_RULE_LEARN_ITEM_KEYS = _RULE_LEARN_REQUIRED_KEYS + _RULE_LEARN_OPTIONAL_KEYS

class ExprSignal:
    """**表达式择时**（`signal: expr`，2026-11-18 新增）：一条受限表达式全权决定仓位。

    与 `DualMaTiming` / `LevelsTiming` 同一层（本文件），区别只在「规则从哪来」：

    | 类 | 规则来源 | 表达能力 |
    |---|---|---|
    | `LevelsTiming` | 布尔表达式 + 逐档仓位 | **无记忆**（当期阈值分档） |
    | `DualMaTiming` | 两条均线比大小 | 无记忆、单条件 |
    | 本类 | `vars`（含 `lag` 滞后）/ `derived` / `expr` | 锁存、计数、连续缩放、比大小 |

    求值与语法边界在 `timings/expr/`（AST 白名单，不用 `eval`）；本类只做两件事：
    ① 构造期校验（编译一次表达式）；② `position_series(ctx)` 出仓位并交给
    `positions_from_series`（全项目唯一 `shift(1)`）。

    ## 参数（`strategy_timings.items[i].params`，前三个必填、`derived` 可空）

    | 参数 | 含义 |
    |---|---|
    | `vars` | 变量声明 `{名字: {primitive: ma|realized_vol|new_week|pe_pct|lag, …}}`；`lag` 必给 `of` 与 `fill` |
    | `derived` | 派生量 `{名字: 表达式}`（按 YAML 顺序求值，可空 `{}`） |
    | `expr` | 最终仓位表达式（0~1，**允许连续值**） |
    | `default_pos` | 预热 / 缺数据 / NaN 时的仓位（0~1） |

    ## 防前视

    原语窗口右端含 `t`（t 日收盘可得）；`lag` 只允许 1 期且 `fill` 必填；
    位移只发生在 `positions_from_series`（`pos[t]` 由 `value[t−1]` 决定）。本类不二次位移。
    """

    name = "expr"

    def __init__(self, vars: Any = None, derived: Any = None, expr: Any = None,
                 default_pos: Any = None) -> None:
        if vars is None or expr is None or default_pos is None:
            raise SystemExit(
                "[timings] expr：`vars` / `expr` / `default_pos` 三个必填（`derived` 可空写 {}）")
        self.params_map = {"vars": dict(vars or {}), "derived": dict(derived or {}),
                           "expr": str(expr), "default_pos": float(default_pos)}
        self.default_pos = _position_of(self.params_map["default_pos"], "default_pos")
        from timings.expr.evaluate import validate_params   # 装载期校验（编译一次，非法即报错）
        validate_params(self.params_map, where="signal: expr")

    def describe(self) -> str:
        from timings.expr.evaluate import describe_params
        return describe_params(self.params_map)

    def position_value(self, ctx: Any) -> Any:
        """仓位值（0~1，`pd.Series`，index=交易日；**未位移**）。"""
        from timings.expr.evaluate import build_position
        value, self._last_meta = build_position(self.params_map, ctx, where="signal: expr")
        return value

    def position_series(self, ctx: Any) -> dict:
        return positions_from_series(self.position_value(ctx), self.default_pos, ctx.trade_days)



#: 择时器注册表 = `timings/registry.py`（配置键 → 实现类；表里只有字符串路径）。
#: 本模块只提供 `build_signal` 这个「查表 + 构造」出口，不再自己维护第二张映射。


def build_signal(signal: str, params: dict = None) -> TimingSignal:
    """按名构造择时器；未知名与未知参数直接报错。"""
    params = dict(params or {})
    key = str(signal).strip()
    cls = SIGNAL_REGISTRY.get(key)
    if cls is None:
        raise SystemExit(
            f"[timings] 未知择时器 {signal!r}，可选 {sorted(SIGNAL_REGISTRY)}")
    return cls(**params)


__all__ = [
    "TimingSignal", "CompositeTiming", "LevelsTiming", "DualMaTiming", "ExprSignal",
    "SIGNAL_REGISTRY", "build_signal",
    "combine_scores", "positions_from_series", "positions_from_value",
]
