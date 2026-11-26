# -*- coding: utf-8 -*-
"""common.factor_operator.s3_single_filter.stability：**稳定性判定**（三种切法 + 一个编排器）——中立层。

2026-11-07 重构（用户决议）：把原来「一个函数里循环三遍」的 `screen_stability`
拆成**三种切法各自一个纯算子** + 一个编排器：

| 切法 | 函数 | 怎么切 | 判据 |
|---|---|---|---|
| 行情段 | `stability_by_regime` | 池等权净值的滞回状态机 → bull / bear | 反号段占比 > `reverse_ratio_max` → hard；不显著段占比 > `insignificant_ratio_max` → soft |
| 自然年 | `stability_by_year` | IC 索引前 4 位 → 每个自然年 | 同上（年维度） |
| 滚动窗 | `stability_by_roll` | 滑动均值（只看符号） | 连续 `fail_streak` 窗与全样本反号 → hard |

拆分的目的：①结构解耦（每块可独立验收、可单独调用）；②实际提速来自
`stability_kernels`（批量矩阵核，GPU），而不是多进程。

## 判定语义（与重构前逐位一致的两条底线）

* `full_sign = sign(全样本 IC 均值)`，反向因子（均值为负）也一致对待；
* `hard` 与 `soft` **语义不等价**：方向反了才有 hard；「方向对但统计不显著」只按占比容忍。

## 2026-11-07 口径变更（与旧版**不**等价，需 A/B）

旧版是「任一段/任一年反号即淘汰」（一票否决）。一票否决在观测数少的档上不是变严而是失效：
真有效因子（ICIR=0.3）每段 4 期时单次反号概率 27.4%，12 段里至少反号一次 = 97.9%
→ 季频通过率约 2%。因此改为**按档的占比上限**：

| 档 | `reverse_ratio_max` | `insignificant_ratio_max` |
|---|---|---|
| daily | 0.0（= 旧口径，段 n≈238 反号概率 ≈0） | 0.25（旧值） |
| weekly | 0.1 | 0.50 |
| monthly | 0.3 | 0.60 |
| quarterly | 0.5 | 0.45 |

`reverse_ratio_max = 0.0` 时：`反号段数 / 段数 > 0` ⟺ 至少一段反号 → 与旧版严格等价，
所以日频结论保持不变。
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from common.factor_operator.kernels import stability as k
from common.factor_operator.criteria import seg_min_rows, year_min_rows

# --------------------------------------------------------------------------- #
# 回归状态机（原样保留：分段口径不属本次重构范围）
# --------------------------------------------------------------------------- #
def build_regimes_hysteresis(nav: Any, trade_days: Any, bear_dd: Any=-0.20, bull_up: Any=0.20) -> Any:
    """按净值划分牛/熊/震荡，用**带滞回的状态机**防止在 ±阈值 边界反复翻转。

    状态机（与原 experiment/微盘多因子/script/screen_stability.py 一致）：
      初始 shock；任态下距运行峰值回撤 ≤ bear_dd → bear，谷底重置为当前值；
      bear 中自谷底反弹 ≥ bull_up → bull，峰值重置为当前值；
      bull 中回撤 ≤ bear_dd → bear（重置谷底）；shock 中反弹 ≥ bull_up → bull；
      其余维持原状态。
    连续同类标签合并成段，返回 [(label, start, end), ...]（label ∈ bull/bear/shock）。

    注意：状态机**没有回到 shock 的分支**，因此 shock 只可能出现在序列开头
    （长期横盘会被并入 bull 或 bear）。

    nav  : 净值 Series（index 与 trade_days 对齐）
    """
    vals = np.asarray(nav, dtype=float)
    labels = []
    state = "shock"
    peak = vals[0] if len(vals) and np.isfinite(vals[0]) else np.nan
    trough = peak
    for point_value in vals:
        if not np.isfinite(point_value):
            labels.append("na")
            continue
        peak = point_value if not np.isfinite(peak) else max(peak, point_value)
        trough = point_value if not np.isfinite(trough) else min(trough, point_value)
        dd = point_value / peak - 1.0
        up = point_value / trough - 1.0
        if state != "bear" and dd <= bear_dd:
            state, trough = "bear", point_value
        elif state == "bear" and up >= bull_up:
            state, peak = "bull", point_value
        elif state == "bull" and dd <= bear_dd:
            state, trough = "bear", point_value
        elif state == "shock" and up >= bull_up:
            state, peak = "bull", point_value
        labels.append(state)
    segs = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            segs.append((labels[start], trade_days[start], trade_days[i - 1]))
            start = i
    return [(regime_label, start_idx, end_idx) for regime_label, start_idx, end_idx in segs if regime_label != "na"]


# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #
def _matrix(ic: pd.DataFrame, ids: Sequence[str]) -> Any:
    """→ `(mat: T×F float64, cols: list[str])`（缺失因子列不出现）。"""
    cols = [str(factor_id) for factor_id in ids if str(factor_id) in ic.columns]
    if not cols:
        return np.zeros((len(ic), 0), dtype=np.float64), []
    mat = ic[cols].to_numpy(dtype=np.float64)
    return mat, cols


def _full_sign(mat: np.ndarray) -> np.ndarray:
    """全样本方向：`mean > 0 → +1`，否则 −1（全 NaN 时 nan>0 为 False → −1，与旧实现一致）。"""
    if mat.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    finite = np.isfinite(mat)
    valid_count = finite.sum(axis=0)
    tot = np.where(finite, mat, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(valid_count > 0, tot / np.maximum(valid_count, 1), np.nan)
    return np.where(mean > 0, 1.0, -1.0)


def _finite_mean(mat: np.ndarray) -> np.ndarray:
    finite = np.isfinite(mat)
    valid_count = finite.sum(axis=0)
    tot = np.where(finite, mat, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid_count > 0, tot / np.maximum(valid_count, 1), np.nan)


def _ratio(numerator: int, denominator: int) -> float:
    return (numerator / denominator) if denominator else 0.0


def _pct(item_value: float) -> str:
    return f"{item_value:.0%}"


# --------------------------------------------------------------------------- #
# 切法一：行情段
# --------------------------------------------------------------------------- #
def _exempt_structural(verdict: dict, ids: Sequence[str],
                       structural_kinds: Mapping | None = None) -> dict:
    """**结构性因子豁免**（2026-11-22）：池的定义性暴露不参与 alpha 稳定性判据。

    为什么：`small_cap_total_mv` 是小市值池的定义性因子（池按 `circ_mv<25亿` 建），
    它的作用跟住该资产的 beta，不是提供 alpha。「不显著时段占比」「反号年份占比」
    衡量的都是 **alpha 的时序稳定性**，用它要求结构性暴露属同一类指标错配
    （研究 61/67 已记录同源问题：ICIR 门槛也曾挡住它）。

    实测后果：`fold202012` 里市值因子在 s3 第 1 步已被放行，却被第 2 步以
    「不显著时段占比 40%>25%（2/5）」淘汰 ⇒ 流水线仍然选不到它。

    做法：把结构性因子从 `hard` / `soft` 里移出，其余因子不受影响。
    """
    from common.factor_operator.s3_single_filter.ic import is_structural_kind
    _kinds = structural_kinds or {}
    structural = [str(fid) for fid in ids if is_structural_kind(_kinds.get(fid))]
    for fid in structural:
        verdict.get("hard", {}).pop(fid, None)
        verdict.get("soft", {}).pop(fid, None)
    if structural:
        verdict["structural_exempt"] = structural
    return verdict


def stability_by_regime(ic: pd.DataFrame, ids: Sequence[str], regimes: Sequence[Sequence[str]],
                        params: Mapping) -> dict:
    """行情段维度的稳定性判定。

    params: `{min_seg_days, min_seg_periods, predict_days, nw_t,
              reverse_ratio_max, insignificant_ratio_max}`
    """
    days = [str(day_text) for day_text in ic.index]
    mat, cols = _matrix(ic, ids)
    nw_t = float(params.get("nw_t", 2.0))
    rev_max = float(params.get("reverse_ratio_max", 0.0))
    insig_max = float(params.get("insignificant_ratio_max", 0.25))
    min_rows = seg_min_rows(params)

    rows, skips = [], []
    n_tested, n_same, n_rev, n_insig = {}, {}, {}, {}
    hard, soft = {}, {}
    if not regimes or not cols:
        return _exempt_structural(
            {"rows": rows, "skips": skips, "hard": hard, "soft": soft,
             "n_tested": n_tested, "n_same": n_same, "n_reverse": n_rev,
             "n_insig": n_insig, "cols": cols}, list(ids),
        params.get("structural_kinds"))

    mask = k.seg_matrix(regimes, days)
    seg_idx = k.seg_of_day(regimes, days)
    stats = k.seg_stats(mat, mask, seg_idx)
    n_arr, mean_arr, t_arr = stats["n"], stats["mean"], stats["nw_t"]
    sign = _full_sign(mat)
    segs = [(str(regime_label), str(start_idx), str(end_idx)) for regime_label, start_idx, end_idx in regimes]

    for j, fid in enumerate(cols):
        n_tested[fid] = 0
        n_same[fid] = 0
        n_rev[fid] = 0
        n_insig[fid] = 0
        rev_labs = []
        for start_idx, (regime_label, st, ed) in enumerate(segs):
            ni = int(n_arr[start_idx, j])
            if ni < min_rows:
                skips.append({"factor_id": fid, "regime": regime_label, "start": st, "end": ed,
                              "n": ni, "threshold": int(min_rows),
                              "reason": f"有效IC {ni} < 门槛 {int(min_rows)}"})
                continue
            ic_mean_value, tt = float(mean_arr[start_idx, j]), float(t_arr[start_idx, j])
            same = (ic_mean_value * sign[j]) > 0
            sig = abs(tt) >= nw_t                       # NaN → False（与旧实现一致）
            n_tested[fid] += 1
            rows.append({"factor_id": fid, "regime": regime_label, "start": st, "end": ed,
                         "n": ni, "ic_mean": round(ic_mean_value, 6), "nw_t": round(tt, 3),
                         "same_sign": bool(same), "significant": bool(sig)})
            if not sig:
                # 注意：旧实现这里是**独立 if**（不是 elif）——「不显著段」统计的是
                # **所有** |t| < nw_t 的段，**含方向相反的段**。改成「仅同向」会让
                # 不显著占比整体变小（实测 weak_insig 从 0.8 掉到 0.4），违背等价性。
                n_insig[fid] += 1
            if same:
                n_same[fid] += 1
            else:
                n_rev[fid] += 1
                rev_labs.append(f"{regime_label}({st[:6]}~{ed[:6]})")
        n_reg = n_tested[fid]
        r_rev = _ratio(n_rev[fid], n_reg)
        r_ins = _ratio(n_insig[fid], n_reg)
        if n_reg and r_rev > rev_max:
            hard[fid] = [f"反号行情段占比 {_pct(r_rev)}（{n_rev[fid]}/{n_reg}）"
                         f"> 上限 {_pct(rev_max)}：" + "、".join(rev_labs)]
        if n_reg and r_ins > insig_max:
            soft[fid] = [f"不显著时段占比{_pct(r_ins)}>容忍{_pct(insig_max)}"
                         f"（{n_insig[fid]}/{n_reg}）"]
    return _exempt_structural(
        {"rows": rows, "skips": skips, "hard": hard, "soft": soft,
         "n_tested": n_tested, "n_same": n_same, "n_reverse": n_rev,
         "n_insig": n_insig, "cols": cols}, list(ids),
        params.get("structural_kinds"))


# --------------------------------------------------------------------------- #
# 切法二：自然年
# --------------------------------------------------------------------------- #
def stability_by_year(ic: pd.DataFrame, ids: Sequence[str], years: Sequence[str],
                      params: Mapping) -> dict:
    """自然年维度的稳定性判定。

    params: `{min_rows, nw_t, reverse_ratio_max, insignificant_ratio_max,
              min_year_pos_ratio}`；`min_rows=None` 时回落旧语义
    （`max(min_n, min_seg_periods)`，见 `criteria.year_min_rows`）。
    """
    days = [str(day_text) for day_text in ic.index]
    mat, cols = _matrix(ic, ids)
    nw_t = float(params.get("nw_t", 2.0))
    rev_max = float(params.get("reverse_ratio_max", 0.0))
    insig_max = float(params.get("insignificant_ratio_max", 0.25))
    min_rows = year_min_rows(params)
    min_pos = params.get("min_year_pos_ratio")
    min_pos = None if min_pos is None else float(min_pos)

    rows, year_skips = [], []
    n_tested, n_same, n_rev, n_insig = {}, {}, {}, {}
    hard, soft = {}, {}
    if not years or not cols:
        return {"rows": rows, "year_skips": year_skips, "hard": hard, "soft": soft,
                "n_tested": n_tested, "n_same": n_same, "n_reverse": n_rev,
                "n_insig": n_insig, "cols": cols}

    # 年份边框：与旧实现 `s.index.str.startswith(y)` 等价 —— 把每年当成一个「段」，
    # 直接复用 `seg_stats` 的批量核（旧实现是 per-factor × per-year 的 pandas 切片，
    # 621 因子 × 12 年要 2.7s，占整个第 2 步的 95%）。
    ylist = [str(item_value) for item_value in years]
    bounds = [(year_text, f"{year_text}0101", f"{year_text}1231") for year_text in ylist]
    mask = k.seg_matrix(bounds, days)
    seg_idx = k.seg_of_day(bounds, days)
    stats = k.seg_stats(mat, mask, seg_idx)
    n_arr, mean_arr, t_arr = stats["n"], stats["mean"], stats["nw_t"]
    sign = _full_sign(mat)

    for j, fid in enumerate(cols):
        n_tested[fid] = 0
        n_same[fid] = 0
        n_rev[fid] = 0
        n_insig[fid] = 0
        rev_years = []
        for start_idx, year_text in enumerate(ylist):
            ni = int(n_arr[start_idx, j])
            if ni < min_rows:
                year_skips.append({"factor_id": fid, "year": year_text, "n": ni,
                                   "threshold": int(min_rows),
                                   "reason": f"有效IC {ni} < 门槛 {int(min_rows)}"})
                continue
            ic_mean_value, tt = float(mean_arr[start_idx, j]), float(t_arr[start_idx, j])
            same = (ic_mean_value * sign[j]) > 0
            sig = abs(tt) >= nw_t
            n_tested[fid] += 1
            rows.append({"factor_id": fid, "year": year_text, "n": ni,
                         "ic_mean": round(ic_mean_value, 6), "nw_t": round(tt, 3),
                         "same_sign": bool(same), "significant": bool(sig)})
            if not sig:
                # 同行情段：独立统计「所有不显著年（含方向相反的年）」，与旧实现一致
                n_insig[fid] += 1
            if same:
                n_same[fid] += 1
            else:
                n_rev[fid] += 1
                rev_years.append(year_text)
        n_yr = n_tested[fid]
        r_rev = _ratio(n_rev[fid], n_yr)
        r_ins = _ratio(n_insig[fid], n_yr)
        r_pos = _ratio(n_same[fid], n_yr)
        if n_yr and r_rev > rev_max:
            hard[fid] = [f"反号年份占比 {_pct(r_rev)}（{n_rev[fid]}/{n_yr}）"
                         f"> 上限 {_pct(rev_max)}：" + "、".join(rev_years)]
        reasons = []
        if n_yr and r_ins > insig_max:
            reasons.append(f"不显著年份占比{_pct(r_ins)}>容忍{_pct(insig_max)}"
                           f"（{n_insig[fid]}/{n_yr}）")
        if min_pos is not None and n_yr and r_pos < min_pos:
            reasons.append(f"年度同向占比{_pct(r_pos)}<要求{_pct(min_pos)}"
                           f"（{n_same[fid]}/{n_yr}）")
        if reasons:
            soft[fid] = reasons
    return _exempt_structural(
        {"rows": rows, "year_skips": year_skips, "hard": hard, "soft": soft,
         "n_tested": n_tested, "n_same": n_same, "n_reverse": n_rev,
         "n_insig": n_insig, "cols": cols}, list(ids),
        params.get("structural_kinds"))


# --------------------------------------------------------------------------- #
# 切法三：滚动窗
# --------------------------------------------------------------------------- #
def stability_by_roll(ic: pd.DataFrame, ids: Sequence[str], params: Mapping) -> dict:
    """滚动窗维度的判定：只看滚动均值的**符号**，连续 `fail_streak` 窗反号 → hard。

    params: `{roll_window, roll_min_periods, fail_streak}`
    """
    mat, cols = _matrix(ic, ids)
    win = int(params.get("roll_window", 244))
    mps = int(params.get("roll_min_periods", 150))
    streak_max = int(params.get("fail_streak", 3))
    rows, hard = [], {}
    if not cols:
        return {"rows": rows, "hard": hard, "cols": cols}
    roll = k.rolling_mean(mat, win, mps)
    worst = k.longest_opposite_streak(roll, _full_sign(mat))
    n_windows = (~np.isnan(roll)).sum(axis=0)
    for j, fid in enumerate(cols):
        w = int(worst[j])
        rows.append({"factor_id": fid, "n_windows": int(n_windows[j]),
                     "worst_opposite_streak": w})
        if w >= streak_max:
            hard[fid] = [f"滚动IC连续{w}窗翻向（阈值{streak_max}）"]
    # **结构性因子豁免（2026-11-24 补）**：三切法里只有这一道漏了豁免。
    # `small_cap_total_mv`（kind=size，池的定义性暴露）在滚动切法下会因
    # 「滚动IC连续 N 窗翻向」被 hard 淘汰，而它在行情段/年份两道里已能豁免
    # ⇒ 流水线仍选不到它。判据与 `stability_by_regime` / `stability_by_year` 同一份实现。
    verdict = {"rows": rows, "skips": [], "hard": hard, "soft": {},
               "n_tested": {}, "n_same": {}, "n_reverse": {}, "n_insig": {},
               "cols": cols}
    return _exempt_structural(verdict, list(cols), params.get("structural_kinds"))


# --------------------------------------------------------------------------- #
# 编排器
# --------------------------------------------------------------------------- #
def evaluate_stability(ic: pd.DataFrame, ids: Sequence[str], *, regimes: Any=None, years: Any=None,
                       params: Mapping) -> dict:
    """三种切法各跑一遍，按现状口径汇总 hard / soft（`pass = 两者皆空`）。

    `params` 是**该频率档已解析好的扁平视图**（键名见三个算子的 docstring）：
    `nw_t`、`min_seg_days`、`min_seg_periods`、`predict_days`、`regime_reverse_ratio_max`、
    `min_rows`、`year_reverse_ratio_max`、`insignificant_ratio_max`、
    `roll_window`、`roll_min_periods`、`fail_streak`、`min_year_pos_ratio`。

    返回 `{'out', 'regime', 'year', 'rolling', 'skipped', 'year_skipped'}`。
    """
    params_dict = dict(params or {})
    reg = stability_by_regime(ic, ids, list(regimes or []), {
        "min_seg_days": params_dict.get("min_seg_days", 60),
        "min_seg_periods": params_dict.get("min_seg_periods", 1),
        "predict_days": params_dict.get("predict_days", 1),
        "nw_t": params_dict.get("nw_t", 2.0),
        "reverse_ratio_max": params_dict.get("regime_reverse_ratio_max", 0.0),
        "insignificant_ratio_max": params_dict.get("insignificant_ratio_max", 0.25),
        # **结构性因子豁免（2026-11-24 修）**：三个子切法都要收到这份映射，
        # 否则 `_exempt_structural` 恒为空集 ⇒ 豁免形同虚设（研究 68 的修复因此从未生效）。
        "structural_kinds": params_dict.get("structural_kinds") or {},
    })
    yr = stability_by_year(ic, ids, list(years or []), {
        "min_rows": params_dict.get("min_rows"),
        "min_n": params_dict.get("min_n", 30),
        "min_seg_periods": params_dict.get("min_seg_periods", 1),
        "nw_t": params_dict.get("nw_t", 2.0),
        "reverse_ratio_max": params_dict.get("year_reverse_ratio_max", 0.0),
        "insignificant_ratio_max": params_dict.get("insignificant_ratio_max", 0.25),
        "min_year_pos_ratio": params_dict.get("min_year_pos_ratio"),
        "structural_kinds": params_dict.get("structural_kinds") or {},
    })
    rl = stability_by_roll(ic, ids, {
        "roll_window": params_dict.get("roll_window", 244),
        "roll_min_periods": params_dict.get("roll_min_periods", 150),
        "fail_streak": params_dict.get("fail_streak", 3),
        "structural_kinds": params_dict.get("structural_kinds") or {},
    })

    out_rows = []
    for fid in [str(item_value) for item_value in ids]:
        hard = list(reg["hard"].get(fid, [])) + list(yr["hard"].get(fid, [])) \
            + list(rl["hard"].get(fid, []))
        soft = list(reg["soft"].get(fid, [])) + list(yr["soft"].get(fid, []))
        n_reg = reg["n_tested"].get(fid, 0) or 0
        n_yr = yr["n_tested"].get(fid, 0) or 0
        if not hard and not soft and n_reg == 0 and n_yr == 0 and fid not in reg["cols"]:
            # 该因子根本不在 IC 面板里（或缺面板）：旧实现判「IC 序列为空」
            out_rows.append({"factor_id": fid, "pass": False, "reason": "IC 序列为空",
                             "insig_regime_ratio": 0.0, "insig_year_ratio": 0.0,
                             "year_pos_ratio": 0.0, "reverse_regime_ratio": 0.0,
                             "reverse_year_ratio": 0.0,
                             "n_regime_tested": 0, "n_year_tested": 0,
                             "n_regime_reverse": 0, "n_year_reverse": 0, "warn": ""})
            continue
        passed = (not hard) and (not soft)
        warn = "行情维度未检验（0 段达标，见 skip_rows）" if n_reg == 0 else ""
        out_rows.append({
            "factor_id": fid,
            "pass": bool(passed),
            "insig_regime_ratio": round(_ratio(reg["n_insig"].get(fid, 0), n_reg), 3),
            "insig_year_ratio": round(_ratio(yr["n_insig"].get(fid, 0), n_yr), 3),
            "year_pos_ratio": round(_ratio(yr["n_same"].get(fid, 0), n_yr), 3),
            "reverse_regime_ratio": round(_ratio(reg["n_reverse"].get(fid, 0), n_reg), 3),
            "reverse_year_ratio": round(_ratio(yr["n_reverse"].get(fid, 0), n_yr), 3),
            "n_regime_tested": int(n_reg),
            "n_year_tested": int(n_yr),
            "n_regime_reverse": int(reg["n_reverse"].get(fid, 0) or 0),
            "n_year_reverse": int(yr["n_reverse"].get(fid, 0) or 0),
            "warn": warn,
            "reason": "；".join(hard) or "；".join(soft),
        })
    # `structural_exempt` 必须透出：它是「哪些因子被结构性豁免」的唯一留痕。
    # 三个算子各自算出该字段，但汇总层若不收集，报告里就看不到豁免是否真的发生
    # ——排查时会误判「豁免没生效」（2026-11-24 两处接线错误之二，与 ``workers`` 配套）。
    exempt_seen: list[str] = []
    for part in (reg, yr, rl):
        for fid in (part.get("structural_exempt") or []):
            if fid not in exempt_seen:
                exempt_seen.append(fid)
    return {"out": out_rows, "regime": reg["rows"], "year": yr["rows"],
            "rolling": rl["rows"], "skipped": reg["skips"],
            "year_skipped": yr["year_skips"],
            "structural_exempt": exempt_seen}


# --------------------------------------------------------------------------- #
# 过渡期兼容入口（旧签名；内部走 evaluate_stability）
# --------------------------------------------------------------------------- #
def screen_stability(ic: Any, ids: Any, trade_days: Any, regimes: Any, years: Any, criteria: Any) -> Any:
    """**兼容包装**：旧签名 `(ic, ids, trade_days, regimes, years, criteria)`。

    2026-11-07 重构后唯一实现是 `evaluate_stability` + 三个切法算子；本函数只做
    「旧 criteria 键名 → 新 params」的翻译，供尚未迁移的调用方与历史测试使用。
    新代码请直接调 `evaluate_stability`。
    """
    factor_id = dict(criteria or {})
    params = {
        # 结构性因子（池定义性暴露）的类别表，由**策略层**注入（基础层不查因子库）
        "structural_kinds": factor_id.get("structural_kinds") or {},
        "nw_t": factor_id.get("stability_nw_t", 2.0),
        "min_seg_days": factor_id.get("min_seg_days", 60),
        "min_seg_periods": factor_id.get("min_seg_periods", 1),
        "predict_days": factor_id.get("predict_days", 1),
        "regime_reverse_ratio_max": factor_id.get("regime_reverse_ratio_max",
                                          factor_id.get("reverse_ratio_max", 0.0)),
        "min_rows": factor_id.get("min_rows"),
        "min_n": factor_id.get("min_n", 30),
        "year_reverse_ratio_max": factor_id.get("year_reverse_ratio_max",
                                        factor_id.get("reverse_ratio_max", 0.0)),
        "insignificant_ratio_max": factor_id.get("insignificant_ratio_max",
                                         factor_id.get("insig_tol_ratio", 0.25)),
        "min_year_pos_ratio": factor_id.get("min_year_pos_ratio"),
        "roll_window": factor_id.get("roll_window", 244),
        "roll_min_periods": factor_id.get("roll_min_periods", 150),
        "fail_streak": factor_id.get("fail_streak", 3),
    }
    stability_result = evaluate_stability(ic, ids, regimes=regimes, years=years, params=params)
    return stability_result["out"], stability_result["regime"], stability_result["year"], stability_result["rolling"], stability_result["skipped"]


# --------------------------------------------------------------------------- #
# regime 划分器（可注入；缺省用池等权净值自划分）
# --------------------------------------------------------------------------- #
class RegimeSplitter:
    """市场状态划分策略。build(periods, nav) -> list[dict(name, state, start, end)]。"""

    def build(self, periods: Any, nav: Any) -> Any:
        raise NotImplementedError


class FixedRegime(RegimeSplitter):
    """外部给定分段（原主线 18 段手写 REGIMES）。"""

    def __init__(self, segments: Any) -> Any:
        self.segments = segments

    def build(self, periods: Any, nav: Any=None) -> Any:
        return self.segments


class MarketNavRegime(RegimeSplitter):
    """按基准净值相对历史峰值/谷底的涨跌幅自动划分牛/熊/震荡（原 08_board 口径）。"""

    def __init__(self, bear_dd: Any=-0.20, bull_up: Any=0.20, min_seg_days: Any=60) -> Any:
        self.bear_dd = bear_dd
        self.bull_up = bull_up
        self.min_seg_days = min_seg_days

    def build(self, periods: Any, nav: Any) -> Any:
        nav = np.asarray(nav, dtype=np.float64)
        n = len(nav)
        state = np.full(n, "range", dtype=object)
        peak = np.maximum.accumulate(nav)
        trough = np.minimum.accumulate(nav)
        with np.errstate(invalid="ignore", divide="ignore"):
            dd = nav / peak - 1.0
            up = nav / trough - 1.0
        state = np.where(dd <= self.bear_dd, "bear", state)
        state = np.where(up >= self.bull_up, "bull", state)
        segs = []
        i = 0
        while i < n:
            j = i
            while j + 1 < n and state[j + 1] == state[i]:
                j += 1
            segs.append({"state": state[i], "start": periods[i], "end": periods[j],
                         "n": j - i + 1})
            i = j + 1
        return segs


__all__ = [
    "build_regimes_hysteresis", "RegimeSplitter", "FixedRegime", "MarketNavRegime",
    "stability_by_regime", "stability_by_year", "stability_by_roll",
    "evaluate_stability", "screen_stability",
]
