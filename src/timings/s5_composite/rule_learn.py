# -*- coding: utf-8 -*-
"""timings.rule_learn：**布尔规则学习器**（与/或/非 + 多档位仓位）。

**库模块**（无可执行入口）：被 `timings/s6_backtest/scan.py` 在**训练窗内**逐折调用；
不在文档锚点扫描范围内（`scripts/smoke.py::_ANCHOR_SKIP`）。

## 它到底在学什么（先说清边界）

| 对象 | 谁能决定 | 本模块 |
|---|---|---|
| 档位与仓位（`0 / 0.5 / 1.0`） | **先验配置**（`params.rule_learn.levels`） | 只消费，不学 |
| 严重度标签（哪一档该空仓） | **先验配置**（`s5_rule_learn.label_quantiles`） | 只消费，不学 |
| 每个因子的阈值、以及与/或结构 | **数据**（训练窗） | ✅ 学这个 |

为什么档位与标签必须是先验：布尔函数只输出 0/1，「哪个收益分位该配多少仓」是
**统计选择**而不是逻辑推理，任何"自动学出来"的说法都在偷偷替用户做偏好假设。

## 两级完备（本模块的核心承诺）

1. **构件级完备**：在「字面量空间 × `max_leaves`」内**穷尽枚举全部合取项**——
   `C(L,1) + C(L,2) + … + C(L,max_leaves)`；先按 `min_events` 做**单调剪枝**
   （任一合取项的事件数 ≤ 其单字面量事件的交集，故子集不达标的超集必然不达标），
   剪枝后仍**不漏**。这一步不是贪心，可以诚实地说「没有漏掉简单规则」。
2. **组合级**：合格项上逐档做集合覆盖（每档 `max_terms` 项），**从最严重档开始**，
   下一档 = 上一档条件 **OR** 新增项 → **构造性保证嵌套**（`C_i ⇒ C_{i+1}`），
   不会出现「轻条件成立、重条件不成立，仓位却更低」的自相矛盾。

**它做不到**：遍历"所有布尔表达式"。n 个字面量上的布尔函数有 `2^(2^n)` 个，任何算法都不可能枚举；
限制到 DNF 也只有「项数 × 项长」双重受限的子集才可穷尽。所以这里的口径是
「**构件完备 + 覆盖近似**」，而不是"全局最优布尔函数"。

## 准入用事件统计，不用 IC

尾部规则的 IC 接近 0、分层更无单调性（`择时_低频风控` 实测：`ma_dev` 系阈值规则走七步筛选
必被 ①IC/③单调 剔光）。所以准入判据换成 `extreme.mask_event_stats`（entry 模式去重叠）：

* `n_events ≥ min_events`（独立事件数，不是天数）；
* `event_rate ∈ [min_event_rate, max_event_rate]`（独立事件**密度**）；
* `trigger_ratio ≤ max_trigger_ratio`（**暴露**：触发日占比。2026-11-07 补——只卡 `event_rate`
  会放进「事件极少但常年触发」的规则：一段连续 200 天空仓 = 1 个 episode（`event_rate` 0.2%）
  却是 200 个触发日（`trigger_ratio` 16%）；首次实跑就是这样把平均仓位压到 0.42、β 掉到 0.42）；
* `excess_win_rate ≥ min_excess_win_rate`（触发日后 `h` 日下跌占比相对全样本的超额）。

## 多重检验

穷尽枚举意味着「试了很多条取最好」，因此必须披露：产物里记 `评估项数` / `合格项数`，
逐折重学（WFO）才是定稿依据——单折学出来的"最优规则"没有统计意义。
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from timings.s3_single_filter import extreme as _extreme
from timings.s5_composite import expr as _expr
from timings.s5_composite import levels as _levels

#: `literal_grid` 允许的键（候选空间属实验配置；准入门槛属 `config/timings/gates.yaml`）
GRID_KEYS = ("cmp", "thresholds")

#: 置换组合数上限（超过就直接报错，要求缩小网格——静默截断会让"完备"变成谎言）
MAX_COMBOS = 2_000_000

#: 统计表列（`rules_folds.csv` 的逐档行）
STAT_COLUMNS = ("档位", "仓位", "条件", "或项数", "字面量数", "触发事件",
                "event_rate", "trigger_ratio", "excess_win_rate", "payoff",
                "评估项数", "合格项数", "status")


def _err(msg: str) -> SystemExit:
    return SystemExit(f"[timings] rule_learn: {msg}")


# --------------------------------------------------------------------------- #
# 一、候选字面量矩阵（因子 × 阈值网格 → 0/1/NaN）
# --------------------------------------------------------------------------- #
def _grid_of(grid: Optional[Mapping]) -> Tuple[List[str], List[float]]:
    """解析 `literal_grid` → `(cmp 列表, 阈值列表)`（确定性排序，缺省一个 `lt`）。

    键名是 `thresholds` 而不是 `value`：模板与 `config/**` 的叶子键名全局互斥
    （`check_train_template.check_exclusivity` 按**键名**比对，`value` 太通用，
    会与 `config/equity_selection/multifactor/train.yaml` 里的 `value` 撞车）。
    """
    g = dict(grid or {})
    extra = [key_name for key_name in g if key_name not in GRID_KEYS]
    if extra:
        raise _err(f"params.rule_learn.literal_grid 出现未知键 {extra}；只接受 {list(GRID_KEYS)}"
                   "（阈值档写 value 列表，比较符写 cmp 列表）")
    raw_cmp = g.get("cmp", "lt")
    cmps = [raw_cmp] if isinstance(raw_cmp, str) else list(raw_cmp)
    cmps = [str(cmp_op).strip().lower() for cmp_op in cmps]
    bad = [cmp_op for cmp_op in cmps if cmp_op not in _expr.CMP_OPS]
    if bad:
        raise _err(f"literal_grid.cmp 含未知比较符 {bad}；只允许 {list(_expr.CMP_OPS)}")
    raw_val = g.get("thresholds")
    if raw_val is None:
        raise _err("缺 params.rule_learn.literal_grid.thresholds：至少要给一个阈值"
                   "（如 [0.10, 0.30]）")
    vals = [raw_val] if isinstance(raw_val, (int, float)) else list(raw_val)
    try:
        vals = sorted({float(threshold_value) for threshold_value in vals})
    except (TypeError, ValueError):
        raise _err(f"literal_grid.thresholds 必须是数值列表，收到 {raw_val!r}") from None
    if not vals or not np.all(np.isfinite(vals)):
        raise _err(f"literal_grid.thresholds 必须是有限数值列表，收到 {raw_val!r}")
    return cmps, vals


def literal_matrix(matrix: pd.DataFrame, grid: Optional[Mapping], *,
                   limits: Optional[Mapping] = None,
                   days: Optional[Sequence] = None,
                   instances: Optional[Mapping] = None) -> Tuple[np.ndarray, List[_expr.Literal]]:
    """分位矩阵 × 阈值网格 → `(mask[T×L], literals[L])`，`mask ∈ {0, 1, NaN}`。

    一次构建、全程复用（学习器只做掩码运算，**不重算因子**）。
    `instances`（`{label: FactorInstance}`）用来补齐字面量的 `factor / params_key`，
    这样学出来的规则才能冻结回 `params.levels`；不传就只能回测、不能冻结。
    """
    lim = _expr._limits(limits)
    day_text = [str(day_item) for day_item in (days if days is not None else matrix.index)]
    labels = sorted(str(cmp_op) for cmp_op in matrix.columns)
    if not labels:
        raise _err("分位矩阵没有列（`factors.candidates` 展开为空？）")
    cmps, vals = _grid_of(grid)
    plan = [(lab, cmp_op, threshold_value) for lab in labels for cmp_op in cmps for threshold_value in vals]
    if len(plan) > int(lim["max_literals"]):
        raise _err(f"字面量 {len(plan)} 个超过 max_literals={lim['max_literals']}"
                   "（因子数 × 阈值档数）；请缩小 `literal_grid.thresholds` 或减少候选因子\n"
                   "  —— 静默截断会让「穷尽」变成谎言，所以这里直接失败")
    sub = matrix.reindex(index=pd.Index(day_text), columns=labels)
    value_matrix = sub.to_numpy(dtype="float64")
    cols: List[np.ndarray] = []
    lits: List[_expr.Literal] = []
    for j, lab in enumerate(labels):
        col = value_matrix[:, j]
        finite = np.isfinite(col)
        for cmp_op in cmps:
            for threshold_value in vals:
                with np.errstate(invalid="ignore"):
                    term_mask = (_expr._CMP_FN[cmp_op](col, threshold_value)).astype("float64")
                term_mask[~finite] = np.nan
                cols.append(term_mask)
                inst = (instances or {}).get(lab)
                pkey = (tuple(sorted((str(key_name), param_value) for key_name, param_value in inst.params.items()))
                        if inst is not None else ())
                lits.append(_expr.Literal(label=lab, cmp=cmp_op, value=float(threshold_value), neg=False, basis="pct",
                                          factor=(str(inst.factor) if inst is not None else ""),
                                          params_key=pkey))
    return np.vstack(cols).T if cols else np.zeros((len(day_text), 0), dtype="float64"), lits


# --------------------------------------------------------------------------- #
# 二、逐项评估（事件口径）与准入判定
# --------------------------------------------------------------------------- #
def _term_mask(combo: Sequence[int], pos: np.ndarray, nan: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """一个合取项 → (0/1/NaN 掩码, True 掩码)；Kleene：任一 False → False，否则有 NaN → NaN。"""
    true = pos[:, combo[0]].copy()
    unknown = nan[:, combo[0]].copy()
    for j in combo[1:]:
        true &= pos[:, j]
        unknown |= nan[:, j]
    unknown &= ~true
    mask = np.where(true, 1.0, np.where(unknown, np.nan, 0.0))
    return mask.astype("float64"), true


def _admissible(stats: Mapping, gates: Mapping) -> Optional[str]:
    """准入判定：返回 `None` = 合格，否则返回淘汰原因（用于日志与 `status` 列）。

    四条（逐条 AND；缺一条就会放进一类坏规则）：

    1. `n_events ≥ min_events` —— 独立事件数（防单次巧合定规则）；
    2. `event_rate ∈ [min_event_rate, max_event_rate]` —— 独立事件**密度**（去重叠 episode 口径）；
    3. `trigger_ratio ≤ max_trigger_ratio` —— **暴露**上限（2026-11-07 新增）。
       为什么必须单列：一段连续 200 天的空仓 = 1 个 episode（`event_rate` 0.2%），
       却是 200 个触发日（`trigger_ratio` 16%）。只卡 ② 会放进「事件极少但常年触发」的规则：
       2026-11-07 首次实跑就是这样把平均仓位压到 0.42、β 掉到 0.42 的。
    4. `excess_win_rate ≥ min_excess_win_rate` —— 方向正确性（触发日未来收益更差）。
    """
    min_ev = int(gates["min_events"])
    if int(stats.get("n_events") or 0) < min_ev:
        return f"事件数 {stats.get('n_events')} < min_events={min_ev}"
    er = stats.get("event_rate")
    if er is None or not (float(gates["min_event_rate"]) <= float(er) <= float(gates["max_event_rate"])):
        return (f"触发率 {er if er is None else f'{float(er):.4f}'} 越界 "
                f"[{gates['min_event_rate']}, {gates['max_event_rate']}]")
    tr = stats.get("trigger_ratio")
    cap = float(gates.get("max_trigger_ratio") or 1.0)
    if tr is not None and float(tr) > cap:
        return f"触发日占比 {float(tr):.4f} > max_trigger_ratio={cap:g}（暴露过高）"
    exc = stats.get("excess_win_rate")
    if exc is None or float(exc) < float(gates["min_excess_win_rate"]):
        return (f"超额胜率 {exc if exc is None else f'{float(exc):+.3f}'} "
                f"< min_excess_win_rate={gates['min_excess_win_rate']}")
    return None


def _combos(n_lit: int, max_leaves: int) -> List[Tuple[int, ...]]:
    """全部候选合取项（大小 1..`max_leaves`），组合数超限直接报错。"""
    total = sum(_n_choose_k(n_lit, key_name) for key_name in range(1, int(max_leaves) + 1))
    if total > MAX_COMBOS:
        raise _err(f"候选合取项 {total} 个超过上限 {MAX_COMBOS}（字面量 {n_lit} × 项长 "
                   f"{max_leaves}）；请缩小 `literal_grid` / `max_leaves`，"
                   "或先在候选池里只保留少量因子")
    out: List[Tuple[int, ...]] = []
    for key_name in range(1, int(max_leaves) + 1):
        out.extend(itertools.combinations(range(n_lit), key_name))
    return out


def _n_choose_k(n: int, key_name: int) -> int:
    if key_name < 0 or n < 0 or key_name > n:
        return 0
    out = 1
    for i in range(min(key_name, n - key_name)):
        out = out * (n - i) // (i + 1)
    return out


# --------------------------------------------------------------------------- #
# 三、主入口：逐档学习
# --------------------------------------------------------------------------- #
def learn_levels(matrix: pd.DataFrame, fwd: Any, days: Sequence, *,
                 level_positions: Sequence[float],
                 grid: Optional[Mapping],
                 gates: Mapping,
                 forward_days: int,
                 instances: Optional[Mapping] = None) -> Tuple[tuple, pd.DataFrame]:
    """在**训练窗**内学出 `levels`（多档布尔规则 → 仓位）。

    参数
    ----
    matrix : 分位矩阵（`s2_preprocess.matrix.score_matrix`，index=交易日、columns=实例 label）
    fwd    : 执行口径未来收益（`evaluate.forward_return(close, rebalance_days)`）
    days   : **训练窗**交易日（调用方负责尾部截断 `rebalance_days`，本模块不再截）
    level_positions : 各档仓位，长度必须 = `len(label_quantiles) + 1`（末位是兜底档）
    grid   : `params.rule_learn.literal_grid`（`{cmp: [...], thresholds: [...]}`）
    gates  : `load_gates()["s5_rule_learn"]`
    forward_days : 未来收益窗口（= `common.rebalance_days`），同时决定事件去重叠间隔
    instances : `{label: FactorInstance}`，仅用于 `levels.to_params` 的冻结（可选）

    返回 `(levels, stats_frame)`：`levels` 末位恒为无条件兜底档；
    `stats_frame` 逐档一行（含淘汰原因），供 `rules_folds.csv` 与报告。
    """
    if str(gates.get("search")) != "exhaustive_terms":
        raise _err(f"未知 search={gates.get('search')!r}；只实现了 exhaustive_terms")
    positions = [float(position_value) for position_value in level_positions]
    qs = [float(q) for q in gates["label_quantiles"]]
    if len(positions) != len(qs) + 1:
        raise _err(f"level_positions 长度 {len(positions)} 与 label_quantiles 长度 {len(qs)} 不匹配："
                   f"必须恰好多一个兜底档（收到 {positions}）")
    if any(not (0.0 <= position_value <= 1.0) for position_value in positions):
        raise _err(f"level_positions 必须落在 [0, 1]（收到 {positions}）")
    if any(b <= a for a, b in zip(positions, positions[1:])):
        raise _err(f"level_positions 必须严格递增（最严重档仓位最低）：{positions}")

    lim = {key_name: gates[key_name] for key_name in ("max_leaves", "max_terms", "max_literals", "max_levels")}
    day_text = [str(day_item) for day_item in days]
    h = max(int(forward_days), 1)
    min_ev = int(gates["min_events"])

    fwd_series = pd.Series(fwd, dtype="float64")
    fwd_series.index = fwd_series.index.astype(str)
    yv = fwd_series.reindex(pd.Index(day_text)).to_numpy(dtype="float64")
    valid = np.isfinite(yv)
    if int(valid.sum()) < max(30, 3 * min_ev):
        raise _err(f"训练窗有效样本只有 {int(valid.sum())} 天（< {max(30, 3 * min_ev)}）："
                   "样本太少，任何事件统计都不可信；请扩大训练窗或换更高的执行频率")

    M, lits = literal_matrix(matrix, grid, limits=lim, days=day_text, instances=instances)
    support = (M == 1.0).sum(axis=0)
    keep = np.flatnonzero(support >= min_ev)          # 单调剪枝：支持度不足的项及其超集必不达标
    rows: List[Dict[str, object]] = []
    fallback = _levels.Level(pos=positions[-1], dnf=None)
    if keep.size == 0:
        print(f"[timings] ⚠️ 规则学习：没有字面量能在训练窗触发 ≥{min_ev} 天"
              "（可能是因子池太小或阈值太极端）→ 退化为「一直满仓」的兜底档", flush=True)
        return (fallback,), _frame([_row("兜底", positions[-1], "其余", None, 0, 0, None, 0, 0, "无合格项")])

    literals = [lits[i] for i in keep]
    pos = (M[:, keep] == 1.0)
    nan = np.isnan(M[:, keep])
    lit_index = {lit: j for j, lit in enumerate(literals)}
    combos = _combos(len(literals), int(lim["max_leaves"]))

    # ---- 一次性评估全部合取项（这一步就是"穷尽"）----
    cands: List[Tuple[Tuple[int, ...], np.ndarray, Dict[str, object]]] = []
    for combo in combos:
        mask, true = _term_mask(combo, pos, nan)
        st = _extreme.mask_event_stats(mask, yv, forward_days=h, min_events=min_ev, side="bottom")
        if _admissible(st, gates) is None:
            cands.append((combo, true, st))
    print(f"[timings] 规则学习：字面量 {len(literals)} 个（剪枝前 {len(lits)}）、"
          f"候选合取项 {len(combos)} 个、合格 {len(cands)} 个（训练窗 {len(day_text)} 日，"
          f"未来 {h} 日/执行周期）", flush=True)
    if not cands:
        print("[timings] ⚠️ 规则学习：没有任何合取项通过事件准入门槛 → 退化为兜底档"
              "（不是因子无效，而是尾部事件太少/信号不够极端）", flush=True)
        return (fallback,), _frame([_row("兜底", positions[-1], "其余", None, 0, 0,
                                        None, len(combos), 0, "无合格项")])

    covered = np.zeros(len(day_text), dtype=bool)
    levels: List[_levels.Level] = []
    prev_dnf: tuple = ()
    for i, q in enumerate(qs):
        pos_i = positions[i]
        positives = (yv <= q) & valid
        cov_before = covered.copy()
        residual = positives & ~covered
        if int(residual.sum()) < int(gates["min_events_per_level"]):
            rows.append(_row(i, pos_i, None, prev_dnf, 0, 0, None, len(combos), len(cands),
                             f"跳过：残差正例 {int(residual.sum())} < min_events_per_level="
                             f"{gates['min_events_per_level']}"))
            covered = cov_before
            continue
        chosen: List[Tuple[Tuple[int, ...], np.ndarray, Dict[str, object]]] = []
        dnf = prev_dnf
        st_lv = None
        stop_why = "没有能覆盖残差正例的合格项"
        for _t in range(int(lim["max_terms"])):
            best = None
            for combo, true, st in cands:
                new_cov = int((true & residual).sum())
                if new_cov <= 0:
                    continue
                score = (new_cov, float(st.get("excess_win_rate") or 0.0), -len(combo))
                if best is None or score > best[0]:
                    best = (score, combo, true, st)
            if best is None:
                break
            # **先试再加**：整档（上一档累积 + 试加的这一项）必须自己过一遍事件准入。
            # 单看条款各自合格不够——并集会把「胜率」稀释（实测 3 项并起来从 +0.12 掉到
            # +0.088），整档就会变成「一类一触发就空仓、平均下来却没有优势」。
            trial = _expr.simplify(list(dnf) + [frozenset(literals[j] for j in best[1])])
            st_try = _level_stats(trial, pos, nan, lit_index, yv, h, gates)
            why = _admissible(st_try, gates)
            if why is not None:
                stop_why = f"再追加一项会让整档不合格（{why}）"
                break
            chosen.append((best[1], best[2], best[3]))
            dnf, st_lv = trial, st_try
            covered |= best[2]
            residual = positives & ~covered
            if int(residual.sum()) < 1:
                break
        if not chosen:
            rows.append(_row(i, pos_i, None, prev_dnf, 0, 0, None, len(combos), len(cands),
                             f"跳过：{stop_why}"))
            covered = cov_before
            continue
        prev_dnf = dnf
        levels.append(_levels.Level(pos=pos_i, dnf=dnf))
        rows.append(_row(i, pos_i, dnf, prev_dnf, len(chosen), len(dnf), st_lv,
                         len(combos), len(cands), "入选"))

    levels.append(fallback)
    rows.append(_row("兜底", positions[-1], None, prev_dnf, 0, 0, None, len(combos), len(cands), "兜底"))
    out = _frame(rows)
    print(f"[timings] 规则学习：{_levels.describe_levels(tuple(levels))}", flush=True)
    if instances is None:
        print("[timings] ⚠️ 未传 instances：本次规则只能用于回测，无法冻结回 `params.levels`",
              flush=True)
    return tuple(levels), out


def _level_stats(dnf: Any, pos: np.ndarray, nan: np.ndarray, lit_index: Mapping,
                 yv: np.ndarray, h: int, gates: Mapping) -> Dict[str, object]:
    """整档 DNF 的事件统计（并集：True 覆盖任一 True，NaN 仅在「没有任何 True」时传播）。"""
    union_true = np.zeros(pos.shape[0], dtype=bool)
    union_nan = np.zeros(pos.shape[0], dtype=bool)
    for term in dnf:
        term_mask, true = _term_mask([lit_index[lit] for lit in term], pos, nan)
        union_true |= true
        union_nan |= np.isnan(term_mask)
    union_nan &= ~union_true
    mask = np.where(union_true, 1.0, np.where(union_nan, np.nan, 0.0)).astype("float64")
    return _extreme.mask_event_stats(mask, yv, forward_days=h,
                                     min_events=int(gates["min_events_per_level"]),
                                     side="bottom")


def _row(row_index: Any, pos: Any, dnf: Any, prev_dnf: Any, n_chosen: Any, n_terms: Any, stats: Any, n_combos: Any, n_cands: Any, status: Any) -> Dict:
    """一行统计（`dnf=None` 表示兜底档/被跳过，条件列展示上一档的累积条件）。"""
    st = stats or {}
    cond = _expr.describe_dnf(prev_dnf) if prev_dnf else "—"
    return {
        "档位": row_index,
        "仓位": float(pos),
        "条件": cond,
        "或项数": int(n_terms),
        "字面量数": int(len({lit for dnf_term in (prev_dnf or ()) for lit in dnf_term})),
        "触发事件": st.get("n_events"),
        "event_rate": st.get("event_rate"),
        "trigger_ratio": st.get("trigger_ratio"),
        "excess_win_rate": st.get("excess_win_rate"),
        "payoff": st.get("payoff"),
        "评估项数": int(n_combos),
        "合格项数": int(n_cands),
        "status": status,
    }


def _frame(rows: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(STAT_COLUMNS))


def to_params(levels: Sequence[_levels.Level]) -> list:
    """`levels` → 可直接粘回 `params.levels` 的配置（冻结闭环，供定稿与复现）。"""
    return _levels.to_params(levels)


__all__ = [
    "GRID_KEYS", "MAX_COMBOS", "STAT_COLUMNS", "learn_levels", "literal_matrix", "to_params",
]
