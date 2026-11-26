# -*- coding: utf-8 -*-
"""timings.config.params：**择时阈值 + 框架常量 + 配置侧小工具**（零依赖，`factors` 也可安全 import）。

阈值真身 `config/timings/gates.yaml`。

结构（与选股 `config/equity_selection/multifactor/train.yaml` 同构，2026-11-04 用户决议）：

```
common:                       # 跨阶段共用（rebalance_days / ic_window）
s3_single_filter:             # 单因子筛查阶段
  step1_ic / step2_stability / step3_stratify / step4_tradability
s4_group_filter:              # 组合筛查阶段
  step1_collinearity / step2_fama_macbeth
annualize / min_periods       # 二段框架常量
```

**硬契约**：每块键集必须**恰好**等于这里的 schema（缺键 = 静默用错口径，
多键 = 拼错不生效，两种都 `SystemExit`）；顶层未登记键（含旧平铺写法）一律报错，
**不做任何迁移提示或双结构兼容**。

为什么 `n_groups` 不在 `common`（2026-11-04 用户裁决）：它只服务第 3 步单调性，
报告分位表只是复用同一组数，不构成「跨步骤共用」→ 归 `step3_stratify`。
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Mapping

from common.util import params as _params

#: 参数表真身（阈值唯一来源；实验 `timings.yaml` 不得写阈值）
PARAMS_FILE = "timings/gates.yaml"

#: 日频 → 年化的缩放因子（`config/timings/gates.yaml` 第二段框架常量；A 股取 252）
ANNUALIZE = float(_params.load(PARAMS_FILE)["annualize"])

#: 滚动窗口最小样本口径（`config/timings/gates.yaml::min_periods`）
_MINP = _params.load(PARAMS_FILE)["min_periods"]
_MINP_RATIO = float(_MINP["ratio"])
_MINP_FLOOR = int(_MINP["floor"])


def min_periods_of(window: int) -> int:
    """滚动窗口的最小样本数 = `max(floor, ceil(window × ratio))`（真身 config，非硬编码）。

    窗口 < 2 直接报错：单点窗口的「滚动分位」恒为 1.0，会让信号永远满仓。
    ⚠️ 与选股侧同名函数 `equity_selection/multifactor/config/strategy_config.py::min_periods_of(freq)`
    是两件事（那边是「每期样本数门槛」），不要互相替换。
    """
    window_value = int(window)
    if window_value < 2:
        raise ValueError(f"滚动窗口必须 ≥ 2（收到 {window}）")
    return max(_MINP_FLOOR, int(math.ceil(window_value * _MINP_RATIO)))


def cartesian(params: dict) -> List[Dict]:
    """把 dict 里「列表值」展开成多份 dict（笛卡尔积）；标量保持固定。

    `s1_candidates.pool`（因子类型 × 参数 × 分位窗口）与 `s5_composite.variants`（择时档位参数）
    共用；放在配置侧是因为它是「配置展开」而不是任何阶段的算法。
    """
    if not params:
        return [{}]
    keys = list(params)
    values = [param_value if isinstance(param_value, (list, tuple)) else [param_value] for param_value in (params[k] for k in keys)]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]

#: 顶层跨阶段共用项（只有被两步以上消费且同值的才放这里）
#: `rebalance_days` = 执行周期（仓位多久调一次），与因子自己的 `predict_days` 是两个概念。
COMMON_KEYS = ("rebalance_days", "ic_window")

#: 第 3 阶段（单因子筛查）→ 各步骤的**精确键集**
#: 2026-11-05：`step1_ic` 删 `overlap_adjust` / `min_eff_n`（判定改为按独立观测数，
#: 不再需要「重叠校正开关」与「n/h 折算门槛」）；`step3_stratify` 增 `min_group_obs`。
#: 2026-11-05（同日，第二处）：`step1_ic` 改为**按预测期分档**（`by_predict_days`；
#: 原 `common.nw_max_lag` 已于 2026-11-16 下线，NW 滞后阶改自动），
#: 因为同一套 IC 门槛对不同频率意味着完全不同的严格度（实测 h=5 档 75/78 通过、
#: h=20 档仅 9/63 通过）。档位键是因子自己的 `predict_days`
#: （不是执行周期 `common.rebalance_days`）。
S3_STEP_KEYS = {
    "step1_ic": ("t_alpha", "small_sample", "by_predict_days"),
    # 2026-11-07 与选股侧同构：顶层两个判定标准 + 三种切法各一个子块
    "step2_stability": ("stability_nw_t", "insignificant_ratio_max",
                        "regime", "yearly", "roll"),
    "step3_stratify": ("n_groups", "min_mono", "min_group_obs"),
    "step4_tradability": ("ar1_min", "turnover_pct_max"),
}

#: 第 2 步三种切法的子块键集（择时侧**值是单值**，不按频率档映射：
#: 择时各档取值相同，且 `years=[]` 不判年；选股侧才需要按档差异化）
S3_STEP2_REGIME_KEYS = ("min_seg_days", "min_seg_periods", "reverse_ratio_max",
                        "min_n", "min_same_sign_ratio")
S3_STEP2_YEARLY_KEYS = ("min_rows", "reverse_ratio_max", "min_year_pos_ratio")
S3_STEP2_ROLL_KEYS = ("roll_window", "roll_min_periods", "fail_streak")

#: `step1_ic` 的结构：四档各自的**按频率取值**门槛（`common` 子块已于 2026-11-16 下线，
#: NW 滞后阶改由 `ic_engine.nw_lag_auto` 按序列期数现算，不再是配置项）。
#: **不含 `t_alpha`**（2026-11-18 用户决议）：显著性判据只由样本量决定，已提到
#: `step1_ic.t_alpha: {large_n, small_n}` 一处，见 `IC_T_ALPHA_KEYS`。
IC_PREDICT_DAYS_KEYS = ("ic_spearman_abs", "icir_abs", "pos_min", "min_n")

#: 显著性判据的二分块（与选股侧 `step1_ic.t_alpha` **必须同键集**）：
#: `large_n` = n>=n_cut 的 t 临界值（直接比 |NW-t|）；`small_n` = n<n_cut 的自助 p 阈值。
#: ⚠️ 两值单位不同，解析后一律改名为 `crit_large` / `alpha_small` 再下传。
#: 本文件是**零依赖**模块（只 import `common.util.params`），不能反向 import 选股包，
#: 因此这里独立声明一份；两域同源由 `test/config/test_params.py` 断言
#: `tp.IC_T_ALPHA_KEYS == sc.T_ALPHA_KEYS` 来守（改一侧不改另一侧会红）。
IC_T_ALPHA_KEYS = ("large_n", "small_n")

#: 小样本分档块（2026-11-18 新增，与选股侧 `step1_ic.small_sample` 同义、同键集）：
#: `n >= n_cut` 走 Newey-West + 正态分位；`n < n_cut` 走AR 残差块均值（MBB，不做 studentization） + 自助分位。
#: 择时的 n = `iloc[::h]` 抽稀后的**独立观测数**（h=20 档约 48~60、h=60 档约 16~20）
#: 因此 h=20/60 两档会切到 bootstrap——这是用户 2026-11-18 决议「按样本量分档」的直接后果。
IC_SMALL_SAMPLE_KEYS = ("n_cut", "min_n", "n_boot", "block_len", "seed")
#: 必须齐全的四档（= `timings.factors.factor_registry.FACTOR_PREDICT_DAYS`）：缺档即报错，不静默回退
IC_PREDICT_DAYS = (1, 5, 20, 60)

#: 第 4 阶段（组合筛查）→ 各步骤的**精确键集**
S4_STEP_KEYS = {
    "step1_collinearity": ("corr_threshold", "seed_factor", "seed_corr_threshold",
                           "vif_threshold"),
    "step2_fama_macbeth": ("min_inc_t", "min_resid_ratio", "min_n", "nw_max_lag"),
}

#: 阶段键（含各自步骤）
STAGE_KEYS = {"s3_single_filter": S3_STEP_KEYS, "s4_group_filter": S4_STEP_KEYS}

#: 二段框架常量（跨实验恒定，训练与线上共用）
CONST_KEYS = ("annualize", "min_periods")
MIN_PERIODS_KEYS = ("ratio", "floor")

#: 第 5 阶段（布尔规则学习）→ 精确键集（2026-11-07 新增）
#: 服务 `signal: levels`：`s5_composite/rule_learn.py` 的搜索空间与事件准入门槛。
#: `label_quantiles` 是**先验**（哪一档该空仓由它决定），长度必须 = `max_levels − 1`。
RULE_LEARN_KEYS = ("search", "max_levels", "max_leaves", "max_terms", "max_literals",
                   "min_events", "min_events_per_level", "min_excess_win_rate",
                   "min_event_rate", "max_event_rate", "max_trigger_ratio",
                   "min_hold_days", "label_quantiles")

#: `s5_rule_learn.search` 的取值域
#: 目前只有穷尽枚举（`exhaustive_terms`）：在「字面量空间 × 项长上限」内评估**全部**
#: 合取项（事件数单调剪枝后仍不漏）。贪心路径留作将来大空间下的对照，尚未实现——
#: 留这个键是为了「口径写在配置里」而不是以后偷偷换算法。
RULE_LEARN_SEARCHES = ("exhaustive_terms",)

#: 顶层允许键（多键即报错）
TOP_KEYS = ("common", *STAGE_KEYS, "s5_rule_learn", *CONST_KEYS)

def _parse_step1_ic(body: Mapping, *, where: str) -> dict:
    """`step1_ic` 的 `by_predict_days` 四档结构 → 规范化 dict。

    `by_predict_days` 必须**恰好**覆盖 `IC_PREDICT_DAYS`（1/5/20/60）：缺一档，
    该频率的候选因子就会在取档时失败（早失败优于静默套用别的档的阈值）。
    """
    if "common" in body:
        raise SystemExit(
            f"[timings] {where}.common 已下线（2026-11-16）：Newey-West 滞后阶改由书 p65 "
            f"式(2.65) `J = ⌊4×(T/100)^(2/9)⌋` 按序列期数自动算，本块不再有 common 子块")
    raw_h = body["by_predict_days"]
    if not isinstance(raw_h, Mapping):
        raise SystemExit(
            f"[timings] {where}.by_predict_days 必须是映射"
            f"（档位键 = 因子 predict_days：{list(IC_PREDICT_DAYS)}）")
    norm: Dict[int, object] = {}
    for k, param_value in raw_h.items():
        try:
            h = int(k)
        except (TypeError, ValueError):
            raise SystemExit(
                f"[timings] {where}.by_predict_days 的档位键必须是整数（收到 {k!r}）") from None
        if h in norm:
            raise SystemExit(f"[timings] {where}.by_predict_days 档位键重复：{h}")
        norm[h] = _params.require_keys(
            param_value, IC_PREDICT_DAYS_KEYS, where=f"{where}.by_predict_days[{h}]")
    missing = [h for h in IC_PREDICT_DAYS if h not in norm]
    extra = sorted(h for h in norm if h not in IC_PREDICT_DAYS)
    if missing or extra:
        raise SystemExit(
            f"[timings] {where}.by_predict_days 必须恰好包含 {list(IC_PREDICT_DAYS)} 四档"
            f"（缺 {missing}；多 {extra}）。档位 = 因子声明的 predict_days"
            "（`factors/factor_base.py::FACTOR_PREDICT_DAYS`）")
    small = _params.require_keys(
        dict(body.get("small_sample") or {}), IC_SMALL_SAMPLE_KEYS,
        where=f"{where}.small_sample")
    small = {key: int(value) for key, value in small.items()}
    if small["n_cut"] < 8 or small["min_n"] < 4 or small["n_boot"] < 99:
        raise SystemExit(
            f"[timings] {where}.small_sample 越界（{small}）："
            f"要求 n_cut≥8 / min_n≥4 / n_boot≥99")
    if small["block_len"] < 0 or small["seed"] < 0:
        raise SystemExit(f"[timings] {where}.small_sample 越界（{small}）：block_len / seed 必须 ≥ 0")
    t_alpha = _params.require_keys(
        dict(body.get("t_alpha") or {}), IC_T_ALPHA_KEYS, where=f"{where}.t_alpha")
    t_alpha = {key: float(value) for key, value in t_alpha.items()}
    if t_alpha["large_n"] <= 0:
        raise SystemExit(
            f"[timings] {where}.t_alpha.large_n={t_alpha['large_n']} 非法："
            f"它是 n>=n_cut 分支的 **t 临界值**，必须为正")
    if not (0.0 < t_alpha["small_n"] < 1.0):
        raise SystemExit(
            f"[timings] {where}.t_alpha.small_n={t_alpha['small_n']} 非法："
            f"它是 n<n_cut 分支的 **名义水平**，必须落在 (0,1)")
    return {"t_alpha": t_alpha, "small_sample": small,
            "by_predict_days": {h: norm[h] for h in IC_PREDICT_DAYS}}


def ic_criteria(step1: Mapping, predict_days: int) -> dict:
    """取某 `predict_days` 档的 IC 门槛（**不含** NW 滞后阶：已改自动）。

    这是 `s3_single_filter/ic.py::ic_gate` 的唯一取档入口——不要在别处再拼一套
    「按 predict_days 选门槛」的逻辑。档缺失 → `SystemExit`（档位必须覆盖全部预测期）。

    返回值额外带 `small_sample`，且**已合并本步的显著性判据**
    （`crit_large` / `alpha_small`，由 `step1_ic.t_alpha` 二分块解析而来）：`ic_gate` 把它
    原样喂给 `summarize_ic(..., small_sample=...)`，由 `ic_engine.significance_test` 决定用
    NW 还是 AR 残差块均值（MBB）——「哪档用哪个统计量」只在这一处决定。
    """
    blk = dict(step1 or {})
    by = {int(k): dict(param_value) for k, param_value in (blk.get("by_predict_days") or {}).items()}
    h = int(predict_days)
    crit = by.get(h)
    if crit is None:
        raise SystemExit(
            f"[timings] step1_ic 缺 predict_days={h} 档（现有 {sorted(by)}）；"
            "档位必须覆盖因子声明的全部预测期（1/5/20/60）")
    out = dict(crit)
    ta = dict(blk.get("t_alpha") or {})
    out["small_sample"] = {**dict(blk.get("small_sample") or {}),
                           "crit_large": float(ta["large_n"]),
                           "alpha_small": float(ta["small_n"])}
    return out


def _parse_rule_learn(body: Mapping) -> dict:
    """校验 `s5_rule_learn`（布尔规则学习的搜索空间 + 事件准入门槛）。

    返回值全部转成 Python 原生类型（int/float/list），下游直接消费，不回头读 YAML。
    为什么这些数字不写进 `.py`：它们**参与判定**（哪个与项能进档、能开几档），
    写死在代码里等于「同一份代码换个实验就偷偷变口径」。
    """
    where = f"{PARAMS_FILE}::s5_rule_learn"
    mode = str(body["search"]).strip().lower()
    if mode not in RULE_LEARN_SEARCHES:
        raise SystemExit(f"[timings] {where}.search={body['search']!r} 非法；"
                         f"只允许 {list(RULE_LEARN_SEARCHES)}")
    out = {"search": mode}
    for k in ("max_levels", "max_leaves", "max_terms", "max_literals",
              "min_events", "min_events_per_level"):
        try:
            out[k] = int(body[k])
        except (TypeError, ValueError):
            raise SystemExit(f"[timings] {where}.{k} 必须是整数（收到 {body[k]!r}）") from None
    for k in ("min_excess_win_rate", "min_event_rate", "max_event_rate",
              "max_trigger_ratio"):
        try:
            out[k] = float(body[k])
        except (TypeError, ValueError):
            raise SystemExit(f"[timings] {where}.{k} 必须是数值（收到 {body[k]!r}）") from None
    try:
        out["min_hold_days"] = int(body["min_hold_days"])
    except (TypeError, ValueError):
        raise SystemExit(f"[timings] {where}.min_hold_days 必须是整数"
                         f"（收到 {body['min_hold_days']!r}）") from None
    raw_q = body["label_quantiles"]
    if not isinstance(raw_q, (list, tuple)) or not raw_q:
        raise SystemExit(f"[timings] {where}.label_quantiles 必须是非空列表"
                         f"（长度 = max_levels − 1）；收到 {raw_q!r}")
    try:
        out["label_quantiles"] = [float(q) for q in raw_q]
    except (TypeError, ValueError):
        raise SystemExit(f"[timings] {where}.label_quantiles 必须是数值列表") from None

    if out["max_levels"] < 2:
        raise SystemExit(f"[timings] {where}.max_levels={out['max_levels']} 必须 ≥ 2"
                         "（至少要有一个条件档 + 一个兜底档）")
    if out["max_leaves"] < 1 or out["max_terms"] < 1 or out["max_literals"] < 2:
        raise SystemExit(f"[timings] {where}: max_leaves / max_terms 必须 ≥ 1，max_literals 必须 ≥ 2")
    if out["min_events"] < 1:
        raise SystemExit(f"[timings] {where}.min_events 必须 ≥ 1（0 等于不设门槛）")
    if out["min_events_per_level"] < out["min_events"]:
        raise SystemExit(f"[timings] {where}.min_events_per_level="
                         f"{out['min_events_per_level']} 必须 ≥ min_events={out['min_events']}"
                         "（它是在多档判定上额外收紧，逻辑上不可能更松）")
    if not (0.0 <= out["min_excess_win_rate"] <= 1.0):
        raise SystemExit(f"[timings] {where}.min_excess_win_rate 必须落在 [0, 1]")
    if not (0.0 < out["min_event_rate"] < out["max_event_rate"] <= 1.0):
        raise SystemExit(f"[timings] {where}: 触发率门槛必须满足 "
                         f"0 < min_event_rate({out['min_event_rate']}) "
                         f"< max_event_rate({out['max_event_rate']}) ≤ 1")
    # 暴露口径（2026-11-07 新增）：触发**日**占比上限。与 event_rate（去重叠 episode 密度）
    # 是两个量，别互相替代——一段连续空仓 = 1 个 episode，却是几百个触发日。
    if not (0.0 < out["max_trigger_ratio"] <= 1.0):
        raise SystemExit(f"[timings] {where}.max_trigger_ratio="
                         f"{out['max_trigger_ratio']} 必须落在 (0, 1]"
                         "（1 = 不设上限，但那等于放弃暴露约束）")
    if out["max_trigger_ratio"] > out["max_event_rate"] * 10:
        print(f"[timings] ⚠️ {where}: max_trigger_ratio({out['max_trigger_ratio']}) "
              f"远大于 max_event_rate({out['max_event_rate']})——确认这是有意的："
              "两者分别管「暴露」与「独立事件密度」", flush=True)
    if out["min_hold_days"] < 1:
        raise SystemExit(f"[timings] {where}.min_hold_days={out['min_hold_days']} 必须 ≥ 1"
                         "（1 = 不设最小持有期）")
    n_expected = out["max_levels"] - 1
    if len(out["label_quantiles"]) != n_expected:
        raise SystemExit(
            f"[timings] {where}.label_quantiles 长度 {len(out['label_quantiles'])} "
            f"≠ max_levels − 1 = {n_expected}：每个条件档对应一个严重度分位")
    prev = 0.0
    for q in out["label_quantiles"]:
        if not (0.0 < q < 0.5):
            raise SystemExit(f"[timings] {where}.label_quantiles 的每个值必须落在 (0, 0.5)"
                             f"（收到 {q}）：它划的是「最差多少比例」，不是整段区间")
        if q <= prev:
            raise SystemExit(f"[timings] {where}.label_quantiles 必须严格递增"
                             f"（{out['label_quantiles']}）：第 i 档是「前 i 个分位的并集」")
        prev = q
    return out


def load_gates() -> dict:
    """读 `config/timings/gates.yaml` → 门槛 dict（逐块精确键集 + 取值范围校验）。

    返回结构（与文件两段一一对应）：
      `gates["common"]` / `gates["s3_single_filter"][step1_ic…step4_tradability]` /
      `gates["s4_group_filter"][step1_collinearity…step2_fama_macbeth]` /
      `gates["annualize"]` / `gates["min_periods"]`。

    顶层出现任何未登记键（含旧平铺写法 `step1_ic` / `min_obs` 之类）一律 `SystemExit`：
    同一事实只允许一处真源、一种写法，不做迁移提示。
    """
    raw = _params.load(PARAMS_FILE)

    extra = [k for k in raw if k not in TOP_KEYS]
    if extra:
        raise SystemExit(
            f"[timings] {PARAMS_FILE} 出现未知顶层键 {extra}；只允许 {list(TOP_KEYS)}"
            "（一段阈值：common + s3_single_filter + s4_group_filter；二段常量：annualize / min_periods）")

    # 旧键友好提示（改名不兼容：静默容忍会让配置长期漂在旧口径上）
    if "horizon" in (raw.get("common") or {}):
        raise SystemExit(
            f"[timings] {PARAMS_FILE}::common.horizon 已改名为 common.rebalance_days"
            "（执行周期，单位交易日），请修改配置文件")
    _s1_raw = ((raw.get("s3_single_filter") or {}).get("step1_ic") or {})
    if "by_horizon" in _s1_raw:
        raise SystemExit(
            f"[timings] {PARAMS_FILE}::s3_single_filter.step1_ic.by_horizon 已改名为 "
            "by_predict_days（档位键 = 因子自己的预测期），请修改配置文件")

    gates: Dict[str, object] = {
        "common": _params.require_keys(raw["common"], COMMON_KEYS,
                                      where=f"{PARAMS_FILE}::common"),
    }
    for stage, step_keys in STAGE_KEYS.items():
        block = _params.require_keys(raw[stage], step_keys.keys(),
                                     where=f"{PARAMS_FILE}::{stage}")
        steps = {}
        for step, keys in step_keys.items():
            where = f"{PARAMS_FILE}::{stage}.{step}"
            body = _params.require_keys(block[step], keys, where=where)
            # `step1_ic` 是两层结构（common + by_predict_days），单独展开
            steps[step] = _parse_step1_ic(body, where=where) if step == "step1_ic" else body
            if step == "step2_stability":
                # 三种切法子块：键集恰好相等（嵌套块 `require_keys` 不校验数值，这里同样不做）
                for _sub, _keys in (("regime", S3_STEP2_REGIME_KEYS),
                                    ("yearly", S3_STEP2_YEARLY_KEYS),
                                    ("roll", S3_STEP2_ROLL_KEYS)):
                    steps[step][_sub] = _params.require_keys(
                        body[_sub], _keys,
                        where=f"{where}.{_sub}")
        gates[stage] = steps
    gates["s5_rule_learn"] = _parse_rule_learn(
        _params.require_keys(raw["s5_rule_learn"], RULE_LEARN_KEYS,
                             where=f"{PARAMS_FILE}::s5_rule_learn"))
    gates["annualize"] = float(raw["annualize"])
    gates["min_periods"] = _params.require_keys(
        raw["min_periods"], MIN_PERIODS_KEYS, where=f"{PARAMS_FILE}::min_periods")

    common = gates["common"]
    if int(common["rebalance_days"]) < 1:
        raise SystemExit(
            f"[timings] {PARAMS_FILE}: common.rebalance_days={common['rebalance_days']} 必须 ≥ 1")
    if int(common["ic_window"]) < 20:
        raise SystemExit(
            f"[timings] {PARAMS_FILE}: common.ic_window={common['ic_window']} 必须 ≥ 20")
    s1 = gates["s3_single_filter"]["step1_ic"]
    for h in IC_PREDICT_DAYS:
        crit = s1["by_predict_days"][h]
        where = f"{PARAMS_FILE}: s3_single_filter.step1_ic.by_predict_days[{h}]"
        if not (0.0 <= float(crit["ic_spearman_abs"]) <= 1.0) or float(crit["icir_abs"]) < 0:
            raise SystemExit(f"[timings] {where}: ic_spearman_abs / icir_abs 越界")
        if not (0.5 <= float(crit["pos_min"]) <= 1.0):
            raise SystemExit(f"[timings] {where}: pos_min={crit['pos_min']} 越界（应在 [0.5, 1]）")
        if int(crit["min_n"]) < 20:
            raise SystemExit(f"[timings] {where}: min_n 太小（< 20 个独立观测）")
    s3 = gates["s3_single_filter"]["step3_stratify"]
    if int(s3["n_groups"]) < 2:
        raise SystemExit(
            f"[timings] {PARAMS_FILE}: s3_single_filter.step3_stratify.n_groups="
            f"{s3['n_groups']} 必须 ≥ 2")
    if int(s3["min_group_obs"]) < 2:
        raise SystemExit(
            f"[timings] {PARAMS_FILE}: s3_single_filter.step3_stratify.min_group_obs="
            f"{s3['min_group_obs']} 必须 ≥ 2（每组至少 2 个独立观测才谈得上均值）")
    return gates


__all__ = [
    "ANNUALIZE", "COMMON_KEYS", "CONST_KEYS", "IC_PREDICT_DAYS",
    "IC_PREDICT_DAYS_KEYS", "IC_SMALL_SAMPLE_KEYS", "IC_T_ALPHA_KEYS",
    "MIN_PERIODS_KEYS", "PARAMS_FILE",
    "RULE_LEARN_KEYS", "RULE_LEARN_SEARCHES",
    "S3_STEP_KEYS", "S4_STEP_KEYS", "STAGE_KEYS", "TOP_KEYS", "cartesian",
    "ic_criteria", "load_gates", "min_periods_of",
]
