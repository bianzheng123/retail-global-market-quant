# -*- coding: utf-8 -*-
"""timings.s5_composite.position_plan：**方案 → 仓位**（定权合成之后直接落地，含唯一一次 `shift(1)`）。

**库模块**（无可执行入口）：被 `timings.s6_backtest.scan`（扫描/逐折）与
`timings.s5_composite.variants`（交付链路）import，不在文档锚点扫描范围内
（`scripts/smoke.py::_ANCHOR_SKIP`）。

## 为什么在 s5 而不是单独一步

`s5_composite` 的职责是「把入选因子变成一个可执行的方案」：定权 → 加权合成得分 →
仓位映射（sigmoid / linear / 分档）→ 位移。合成得分本身不是可执行产物，
**仓位才是**，所以两者同属一步；回测（`s6_backtest`）从这里直接拿 `Plan` 里的
`pos` / `ret`，中间不再有「择时」这一层（`src/timings` 整包就是择时）。

| 零件 | 作用 |
|---|---|
| `Data` | 一次研究里不变的市场侧输入（交易日 / 指数日收益 / 未来收益 / 成本） |
| `Plan` | 一个可执行方案：入选因子 + 权重 + sigmoid + 分档 + 得分/仓位/日收益 |
| `learn_signal()` | 训练窗学权重 → 加权合成得分 → 仓位（`Plan.ret` 已扣成本） |
| `apply_positions()` | 仓位收尾：sigmoid → buckets → **唯一一次 `shift(1)`** → 日收益 |
| `baseline_plan()` | 不择时基线（一直满仓、零成本） |

## 防前视（硬契约）

仓位序列的点-in-time 由 `timings.s5_composite.signals.positions_from_series` 的唯一
`shift(1)` 保证；因子层与分位层的窗口右端含 t（t 日收盘可得），因此**全项目持仓链路的
位移只此一处**。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from timings.config.study_types import TimingStudySpec
from timings.factors import instance_label
from timings.s3_single_filter import evaluate as ev
from timings.s5_composite import levels as LV
from timings.s5_composite import rule_learn as RL
from timings.s5_composite import rules as R
from timings.s5_composite import weights as W
# 训练窗尾部截断（防未来收益跨进测试窗）的唯一实现：2026-11-11 起在 s5_composite/pool_screen，
# 预研链路与交付链路的择时因子池（`params.screen`）共用同一处规则。
from timings.s5_composite.pool_screen import fold_fit_days
from timings.s5_composite.signals import (
    CompositeTiming, combine_scores, positions_from_series, positions_from_value,
)

#: 扫描表 / 报告里的基线名（固定串：报告与 WFO 表都按它对齐）
BASELINE_LABEL = "买入持有"


def _series(values: Any) -> pd.Series:
    """dict / Series → 日期索引（str）升序的 Series。"""
    curve_series = pd.Series(values, dtype="float64")
    curve_series.index = curve_series.index.astype(str)
    return curve_series.sort_index()


def _state_series(values: Any) -> pd.Series:
    """同 `_series`，但保留 **object**（状态记号是字符串，不能被强转成 float）。"""
    curve_series = pd.Series(values, dtype="object")
    curve_series.index = curve_series.index.astype(str)
    return curve_series.sort_index()


@dataclass(frozen=True)
class Data:
    """一次研究里**不变的**市场侧输入（交易日 / 指数日收益 / 未来收益 / 成本）。

    `fwd` = **执行口径**的未来收益（`common.rebalance_days`，用于定权与方案评估）；
    `fwd_by_h` = `{predict_days: 未来收益}`，筛选阶段按**因子自己声明的 predict_days** 取
    （日频 5 / 月频 20 / 季频 60），两者不能混用。
    """

    days: list = field(repr=False)
    rets: pd.Series = field(repr=False)
    fwd: pd.Series = field(repr=False)
    fwd_by_h: dict = field(default_factory=dict, repr=False)
    cost_rate: float = 0.0
    #: 择时对象的收盘价（`signal: dual_ma` 这类**价格规则**模型唯一需要的东西；
    #: 因子类方案只用分位矩阵，不看它。由编排层从 `TimingTarget.frames` 注入）
    close: pd.Series = field(default=None, repr=False)
    #: 择时对象的**完整量价宽表**（open/high/low/close/vol/amount）：`signal: three_stage`
    #: 的 ATR 与「前 N 日最高价」需要 high/low，只有 close 时退化口径（`atr_mode: c2c`）。
    #: 同样由编排层从 `TimingTarget.frames` 注入；None = 只有 close 的降级帧。
    frames: pd.DataFrame = field(default=None, repr=False)
    #: 指数估值 `{列名: {日期: 值}}`（`signal: expr` 的 `pe_pct` 原语要用；
    #: 由编排层从 `TimingTarget.valuation` 注入；`{}` = 该载体没有估值数据）。
    valuation: dict = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class Plan:
    """一个**可执行的方案**：入选因子 + 权重 + sigmoid + 分档 → 得分 / 仓位 / 日收益。

    `score` 是合成得分（加权平均 0~1），`value` 是仓位映射（sigmoid / linear）之后的
    仓位值（扫描表的 IC / 分位统计看的是它），`pos` / `ret` 是最终仓位与日收益。
    """

    label: str
    scheme: str
    norm_window: int
    sigmoid: dict | None
    buckets: tuple
    default_pos: float
    labels: tuple
    weights: dict
    describe: str
    score: pd.Series = field(repr=False)
    value: pd.Series | None = field(default=None, repr=False)
    pos: pd.Series | None = field(default=None, repr=False)
    ret: pd.Series | None = field(default=None, repr=False)
    #: `signal: levels` 的档位表（`None` = 老路径 composite；末尾追加字段，位置参数不受影响）
    levels: tuple | None = None
    #: 学习型档位的逐档统计（`rules_folds.csv` 的行来源；冻结档位为 None）
    rule_stats: pd.DataFrame | None = field(default=None, repr=False)
    #: 最小持有天数（`signal: levels` 专用；1 = 不锁，老路径 composite 恒为 1 → 逐位不变）
    hold_days: int = 1
    #: `params.linear`（连续仓位映射 `{cap_lo}`；None = 不做线性映射）
    linear: dict | None = None
    #: 方案**直接给出仓位值**（`signal: dual_ma` 等价格/规则模型）：
    #: 不过 sigmoid / linear / buckets，直接进 `positions_from_series`（与 `levels` 同一收尾）。
    #: 老路径（composite 合成 → 仓位映射）恒为 False，数值逐位不变。
    direct_pos: bool = False
    #: 逐日**仓位状态记号**（`signal: three_stage` 专用，2026-11-17）：`anchor_above` / `anchor_mid` /
    #: `anchor_below` / `bottom_lock` / `top_lock`。与 `pos` **同点位**（同样 `shift(1)` 一次），
    #: 供 `positions_<label>.csv` 与季度归因回答「这个空仓日被哪一层打的」。其它档为 None。
    state: pd.Series | None = field(default=None, repr=False)


def _composite_timing(variant: Any, instances_by_label: Any, labels: Any, weights: Any) -> Any:
    """按变体参数 + 入选因子 + 权重构造 `CompositeTiming`（只做构造/校验/describe）。"""
    params_dict = dict(variant["params"])
    nw = params_dict.get("norm_window")
    if nw is None:
        raise SystemExit(
            f"[timings] 方案 {variant['label']} 缺 params.norm_window："
            "多因子合成必须写滚动分位窗口（可写数组做网格）")
    factors = [{"factor": instances_by_label[factor_label].factor,
                "factor_params": dict(instances_by_label[factor_label].params),
                "weight": 1.0} for factor_label in labels]
    return CompositeTiming(
        factors=factors, norm_window=int(nw), buckets=params_dict.get("buckets"),
        default_pos=params_dict.get("default_pos"), weight_scheme=params_dict.get("weight_scheme"),
        sigmoid=params_dict.get("sigmoid"), linear=params_dict.get("linear"),
        weights={factor_label: weights[factor_label] for factor_label in labels})


def learn_signal(spec: TimingStudySpec, market_data: Data, variant: Any, instances_by_label: Any,
                 frame: pd.DataFrame, matrix: pd.DataFrame, train_days: Any) -> "Plan | None":
    """**s5**：训练窗内按 scheme 学权重 → 加权合成得分 → 仓位。

    返回 `None` 表示「该分位窗口没有入选因子」，调用方跳过这个方案。
    """
    if str(variant.get("signal")) == "levels":
        # 多档位布尔规则（2026-11-07）：与/或/非 + 学出的档位，**不看 frame.passed**
        # （线性 IC/单调对尾部规则没有意义，`择时_低频风控` 已实测会被全剔）
        return _levels_plan(spec, market_data, variant, instances_by_label, matrix, train_days)
    if str(variant.get("signal")) == "dual_ma":
        # 最简双均线（2026-11-12）：直接在收盘价上算两条均线，不碰因子池/分位矩阵/筛选。
        # 规则是**固定**的（没有训练窗内要学的参数），逐折 evaluate 即真实样本外。
        return _dual_ma_plan(market_data, variant)
    if str(variant.get("signal")) == "three_stage":
        # 三段式择时（2026-11-17）：独立规则档，同样不碰因子池/分位矩阵/七步筛选。
        return _three_stage_plan(market_data, variant)
    if str(variant.get("signal")) == "expr":
        # 表达式择时（2026-11-18）：规则全在配置里（vars/derived/expr），无学习、无分位矩阵。
        return _expr_plan(market_data, variant)

    params_dict = dict(variant["params"])
    nw = int(params_dict.get("norm_window") or 0)
    scheme = str(params_dict.get("weight_scheme") or "equal").strip().lower()
    if not nw:
        raise SystemExit(
            f"[timings] 方案 {variant['label']} 缺 params.norm_window（分位窗口必填）")

    fixed = params_dict.get("factors")
    if fixed:
        # **固定因子清单**（2026-11-05，低频极端风控用）：跳过七步筛选，按配置权重直出信号。
        # 为什么允许跳过：极端分位规则的价值在尾部、不在全区间线性 IC，走筛必被剔光。
        # 为什么只允许 fixed / equal：清单是自己点的因子，没有「训练窗筛选结果」可用来学 IC/ICIR，
        # 用未筛选的 frame 去学权重等于把噪声当信号（`max_icir` 在此直接报错）。
        if scheme not in ("fixed", "equal"):
            raise SystemExit(
                f"[timings] 方案 {variant['label']} 写了固定 factors，weight_scheme 只能是 "
                f"fixed / equal（当前 {scheme!r}）：固定清单没有培训窗筛选结果可学权重")
        keys = [instance_label(item["factor"], dict(item.get("factor_params") or {}), nw)
                for item in fixed]
        missing = [factor_label for factor_label in keys if factor_label not in matrix.columns]
        if missing:
            raise SystemExit(
                f"[timings] 方案 {variant['label']} 的固定清单实例不在候选池展开结果里：{missing}\n"
                "  清单只能引用 `factors.candidates` 里已声明的 (factor, factor_params)")
        base = {factor_label: float(item.get("weight", 1.0)) for factor_label, item in zip(keys, fixed)}
        weight_map = W.learn_weights("fixed", matrix[keys], market_data.fwd, train_days, keys,
                            rebalance_days=int(spec.gates["common"]["rebalance_days"]),
                            base=base)
        print(f"[timings] 方案 {variant['label']} 使用**固定因子清单**（跳过七步筛选）："
              + ", ".join(f"{factor_label}×{weight_map[factor_label]:+.3f}" for factor_label in keys), flush=True)
        sig = _composite_timing(variant, instances_by_label, keys, weight_map)
        return Plan(label=variant["label"], scheme=scheme, norm_window=nw,
                    sigmoid=sig.sigmoid, buckets=sig.buckets, default_pos=sig.default_pos,
                    labels=tuple(keys), weights=weight_map, describe=sig.describe(), linear=sig.linear,
                    score=combine_scores(matrix[keys], weight_map))

    keys_all = ([frame_row["实例"] for _, frame_row in frame.iterrows() if frame_row["passed"]]
                if not frame.empty else [])
    keys = [factor_label for factor_label in keys_all if instances_by_label[factor_label].norm_window == nw]
    if not keys:
        return None
    ic_panel = None
    min_obs = 30
    if scheme == "max_icir":
        # 逐实例滚动 IC 序列（窗口与筛选第 1 步同源），只取训练窗；min_obs 用同一把尺子
        from timings.config import params as T_PARAMS
        ic_window = int(spec.gates["common"]["ic_window"])
        min_obs = T_PARAMS.min_periods_of(ic_window)
        ic_panel = pd.DataFrame({
            factor_label: ev.ic_series(matrix[factor_label], market_data.fwd, window=ic_window)
            for factor_label in keys})
        ic_panel = ic_panel.loc[ic_panel.index.isin([str(day) for day in train_days])]
    weight_map = W.learn_weights(scheme, matrix[keys], market_data.fwd, train_days, keys,
                        rebalance_days=int(spec.gates["common"]["rebalance_days"]),
                        ic_panel=ic_panel, min_obs=min_obs)
    sig = _composite_timing(variant, instances_by_label, keys, weight_map)
    return Plan(label=variant["label"], scheme=scheme, norm_window=nw,
                sigmoid=sig.sigmoid, buckets=sig.buckets, default_pos=sig.default_pos,
                labels=tuple(keys), weights=weight_map, describe=sig.describe(), linear=sig.linear,
                score=combine_scores(matrix[keys], weight_map))


def _levels_plan(spec: TimingStudySpec, market_data: Data, variant: Any, instances_by_label: Any,
                 matrix: pd.DataFrame, train_days: Any) -> Plan:
    """`signal: levels` → Plan（学习型在**训练窗**内学，冻结型直接用配置档位）。

    学习只用 `train_days`（调用方已把训练窗尾部按 `rebalance_days` 截断，未来收益
    不跨进测试窗）；求值用**全轴**分位矩阵（点-in-time，无前视）。
    """
    params_dict = dict(variant["params"])
    nw = int(params_dict.get("norm_window") or 0)
    if not nw:
        raise SystemExit(f"[timings] 方案 {variant['label']} 缺 params.norm_window")
    default_pos = float(params_dict["default_pos"])
    rule = params_dict.get("rule_learn")
    rebalance_days = int(spec.gates["common"]["rebalance_days"])
    if rule:
        fit_days, fit_h = fold_fit_days(train_days, spec.instances, rebalance_days)
        levels, stats = RL.learn_levels(
            matrix, market_data.fwd, fit_days,
            level_positions=list(rule["levels"]),
            grid=rule.get("literal_grid"),
            gates=spec.gates["s5_rule_learn"],
            forward_days=fit_h,
            instances=instances_by_label)
        scheme = "levels_learn"
    else:
        levels = LV.parse_levels(params_dict["levels"], where=variant["label"], norm_window=nw)
        stats, scheme = None, "levels"
    value = LV.eval_levels(levels, matrix, market_data.days)
    labels = sorted({lit.label for lv in levels if lv.dnf for term in lv.dnf for lit in term})
    # 最小持有天数走 config（真身 `s5_rule_learn.min_hold_days`），与线上
    # `LevelsTiming` 构造期读的是同一处 —— 不在这里另写一份数字。
    hold = int(spec.gates["s5_rule_learn"]["min_hold_days"])
    return Plan(label=variant["label"], scheme=scheme, norm_window=nw, sigmoid=None,
                buckets=(), default_pos=default_pos, labels=tuple(labels), weights={},
                describe=LV.describe_levels(levels) + f" · 最小持有 {hold} 日",
                score=value, value=value, levels=levels, rule_stats=stats, hold_days=hold)


def _dual_ma_plan(market_data: Data, variant: Any) -> Plan:
    """`signal: dual_ma` → Plan（**无学习**：均线规则是固定的，逐折只做评估）。

    价格取自 `Data.close`（编排层从 `TimingTarget.frames` 注入）：双均线只需要收盘价，
    因此这里不碰分位矩阵、不带 `norm_window`，`labels` 为空（扫描表不出 IC / 分位组）。
    """
    params_dict = dict(variant["params"])
    if market_data.close is None or not len(market_data.close):
        raise SystemExit(
            "[timings] dual_ma 方案需要择时对象的收盘价，但 `Data.close` 为空：\n"
            "  正常由 `timings/asset.py::_step2_preprocess` 从 `target.frames['close']` 注入；\n"
            "  手写调用 `learn_signal` 时请补 `Data(..., close=<收盘价 Series>)`")
    from timings import build_signal
    from timings.s2_preprocess.timing_context import TimingContext

    sig = build_signal("dual_ma", params_dict)
    tds = pd.Index([str(trade_date) for trade_date in market_data.days])
    close = pd.Series(market_data.close, dtype="float64").reindex(tds)
    ctx = TimingContext([str(trade_date) for trade_date in market_data.days],
                        bench_frames=pd.DataFrame({"close": close}, index=tds))
    value = _series(sig.score_series(ctx))
    return Plan(label=variant["label"], scheme="dual_ma", norm_window=0, sigmoid=None,
                buckets=(), default_pos=float(sig.default_pos), labels=(), weights={},
                describe=sig.describe(), score=value, value=value, direct_pos=True)


def _three_stage_plan(market_data: Data, variant: Any) -> Plan:
    """`signal: three_stage` → Plan（**无学习**：研报规则是固定的，逐折只做评估）。

    需要的输入与 `dual_ma` 同源但更宽：载体量价宽表（close 必需；high/low 供 ATR 与前 N 日
    最高价），外加 `TimingContext` 默认从磁盘读的宽度三列（`above_ma15` / `flow_breadth` /
    `main_net_ratio`）与 `index_close(peer)` 的大端指数。

    为什么这里不接收分位矩阵：三段式**不经过任何分位归一**，`norm_window=0`、`labels=()`，
    扫描表不出 IC / 分位组（与 `dual_ma` 同口径）。
    """
    params_dict = dict(variant["params"])
    if market_data.close is None or not len(market_data.close):
        raise SystemExit(
            "[timings] three_stage 方案需要择时对象的收盘价，但 `Data.close` 为空：\n"
            "  正常由 `timings/asset.py::_step2_preprocess` 从 `target.frames['close']` 注入；\n"
            "  手写调用 `learn_signal` 时请补 `Data(..., close=<收盘价 Series>)`")
    from timings import build_signal
    from timings.s2_preprocess.timing_context import TimingContext

    sig = build_signal("three_stage", params_dict)
    tds = pd.Index([str(trade_date) for trade_date in market_data.days])
    frames = market_data.frames
    if frames is None or not len(frames):
        # 退化：只有 close（ATR 用 c2c、价格确认退化为收盘最高），缺列时信号自己告警
        frames = pd.DataFrame(
            {"close": pd.Series(market_data.close, dtype="float64").reindex(tds)}, index=tds)
    else:
        frames = pd.DataFrame(frames)
        frames.index = [str(trade_date) for trade_date in frames.index]
        frames = frames.reindex(tds)
    ctx = TimingContext([str(trade_date) for trade_date in market_data.days],
                        bench_frames=frames)
    # 仓位与状态**同一次遍历**产出：滞回带的「带内保持」依赖上一期状态，
    # 分两次算可能漂移，`pos` 与 `state` 就不再指向同一个决策。
    raw_value, state = sig.position_and_state(ctx)
    value = _series(raw_value)
    return Plan(label=variant["label"], scheme="three_stage", norm_window=0, sigmoid=None,
                buckets=(), default_pos=float(sig.default_pos), labels=(), weights={},
                describe=sig.describe(), score=value, value=value, direct_pos=True,
                state=_state_series(state))


def _expr_plan(market_data: Data, variant: Any) -> Plan:
    """`signal: expr` → Plan（**无学习**：表达式是固定的，逐折只做评估）。

    与 `dual_ma` / `three_stage` 同口径：`norm_window=0`、`labels=()`（扫描表不出 IC / 分位组）、
    `direct_pos=True`（表达式直接给仓位值，不再经 sigmoid / buckets）。

    与它们唯一的差别是**多两样输入**：
      · `market_data.frames`：量价宽表（`close` 必需，`ma` / `realized_vol` 用 close）；
      · `market_data.valuation`：指数估值（`pe_pct` 原语按**观测数/自然年窗**在原始观测上算分位，
        所以必须拿到整列，不能只拿当日点值）。
    """
    params_dict = dict(variant["params"])
    if market_data.close is None or not len(market_data.close):
        raise SystemExit(
            "[timings] expr 方案需要择时对象的收盘价，但 `Data.close` 为空：\n"
            "  正常由 `timings/asset.py::_step2_preprocess` 从 `target.frames['close']` 注入；\n"
            "  手写调用 `learn_signal` 时请补 `Data(..., close=<收盘价 Series>)`")
    from timings import build_signal
    from timings.s2_preprocess.timing_context import TimingContext

    sig = build_signal("expr", params_dict)
    tds = pd.Index([str(trade_date) for trade_date in market_data.days])
    frames = market_data.frames
    if frames is None or not len(frames):
        frames = pd.DataFrame(
            {"close": pd.Series(market_data.close, dtype="float64").reindex(tds)}, index=tds)
    else:
        frames = pd.DataFrame(frames)
        frames.index = [str(trade_date) for trade_date in frames.index]
        frames = frames.reindex(tds)
    ctx = TimingContext([str(trade_date) for trade_date in market_data.days],
                        bench_frames=frames, valuation=dict(market_data.valuation or {}))
    value = _series(sig.position_value(ctx))
    return Plan(label=variant["label"], scheme="expr", norm_window=0, sigmoid=None,
                buckets=(), default_pos=float(sig.default_pos), labels=(), weights={},
                describe=sig.describe(), score=value, value=value, direct_pos=True)


def apply_positions(plan: Plan, market_data: Data) -> Plan:
    """**仓位收尾**：sigmoid → buckets → 仓位（唯一一次 `shift(1)`）→ 扣成本的日收益。

    `levels` 方案不过 sigmoid / buckets（档位表已直接给出仓位值）、`dual_ma` 同样
    （均线比较已直接给出仓位值），两者都走同一个 `positions_from_series`——
    **全项目只有这一处 `shift(1)`**。
    """
    if plan.levels is not None or plan.direct_pos:
        value = plan.value if plan.value is not None else plan.score
        pos = _series(positions_from_series(value, plan.default_pos, market_data.days,
                                            hold_days=int(plan.hold_days or 1)))
    else:
        value = R.apply_linear(R.apply_sigmoid(plan.score, plan.sigmoid), plan.linear)
        if plan.buckets:
            pos = _series(positions_from_value(value, plan.buckets, plan.default_pos, market_data.days))
        else:   # linear 连续仓位：不过分档
            pos = _series(positions_from_series(value, plan.default_pos, market_data.days))
    timing_returns = _series(ev.timing_returns(pos, market_data.rets, market_data.cost_rate))
    # 状态记号与仓位**同点位**（`pos[t]` 由 `value[t−1]` 决定，`state[t]` 也必须是 t−1 的决策），
    # 否则归因会把「今天的仓位」配到「明天的原因」。首日没有 t−1 → 空串。
    state = None
    if plan.state is not None:
        state_index = pd.Index([str(trade_date) for trade_date in market_data.days])
        state = _state_series(plan.state.reindex(state_index).shift(1).fillna(""))
    return replace(plan, value=value, pos=pos, ret=timing_returns, state=state)


def baseline_plan(market_data: Data) -> Plan:
    """不择时基线：一直满仓、零成本（对照「什么都不做」）。"""
    pos = _series(pd.Series(1.0, index=pd.Index([str(trade_date) for trade_date in market_data.days]), dtype="float64"))
    timing_returns = _series(ev.timing_returns(pos, market_data.rets, 0.0))
    return Plan(BASELINE_LABEL, "none", 0, None, (), 1.0, (), {}, "不择时（一直满仓）",
                score=pos, value=pos, pos=pos, ret=timing_returns)


__all__ = [
    "BASELINE_LABEL", "Data", "Plan", "apply_positions", "baseline_plan", "learn_signal",
]
