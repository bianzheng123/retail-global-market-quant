# -*- coding: utf-8 -*-
"""common.factor_operator.s4_group_filter.folds：**自然年滚动折划分 + 折外确认**——中立层。

2026-11-04 由 `equity_selection.multifactor.s4_group_filter.confirm` 上提（用户决议：
选股与择时共用同一份折几何 `year_folds` 与折外裁决）。选股侧原模块保留薄转发。

**折外确认（out-of-fold confirm）**：给「增量裁决」产出的因子集一次**不消耗测试段**的
样本外考试。

为什么需要：四步筛选 + 增量裁决全部在训练段上完成，「在训练段上好」正是因子被选中的
原因，不构成有效证据；测试段只有一次机会且已被多轮实验消费。折外确认在训练段内部
切出**未参与该折因子挑选**的年份，逐因子复核「正交后增量」是否复现。

两种模式（真身 `train.yaml::s4_group_filter.step4_confirm.mode`，装载后为
`strategy_config.CONFIRM_CRITERIA` / `confirm_criteria()`）：

  · `wfo`（缺省）：滚动 `train_years` 年训练 + 1 年折外，逐年滚动（2010–2021 训练段约 6 折），
    按「折外同向折占比」聚合；
  · `three_way`：训练段尾部 1 年作 valid，单段检验（有效折数=1，证据更弱，仅作省时备选）。

**裁决对象是「折外增量」，不是单因子 IC**：每折用内层已选集合构造等权 z-score 合成分 S，
候选对 S 做逐日截面一元回归取残差，再算残差与折外期收益的 Rank IC → ICIR。
与训练段的增量裁决同口径，避免误杀「单独弱、正交后有用」的对冲因子。

裁决规则：

  · seed（`small_cap_total_mv`）**永远保留**、不参与淘汰（收益来源，用户口径）；
  · 其余因子需同时满足：有效折数 ≥ `min_valid_folds`、折外同向折占比 ≥ `min_pos_ratio`、
    折外增量 ICIR 中位数与训练段增量符号同向、`|中位数| ≥ min_oos_icir`；
  · 剔除后只剩 seed → `verdict="fail"`，由调用方 `SystemExit`（不交付单因子组合）。

⚠️ 功效上限（如实声明）：6 折下 `min_pos_ratio=0.8`（需 5/6 同向）对应的单侧符号检验
   p≈0.109，只能挡「方向翻了」的因子，挡不住「略弱」的因子。要更强只能加折（缩短
   `train_years`）或引入折外 pooled t 检验，两者都有新代价。

用法（自检）：

    python test/equity_selection/multifactor/test_confirm.py
"""
from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from common.factor_operator.ic_engine import run_ic_vectorized, summarize_values
from common.factor_operator.s4_group_filter.fama_macbeth_filter import (
    residual_dispersion_ratio, residualize, zscore_masked,
)

#: 单折折外窗的最小交易日数（低于此值的年份不构成一折，如训练段末尾的不完整年）
MIN_TEST_DAYS = 120

#: 残差弥散度下限（与 `fama_macbeth_select.min_resid_ratio` 同口径）
MIN_RESID_RATIO = 1e-3


# --------------------------------------------------------------------------- #
# 一、折划分（自然年，纯计算）
# --------------------------------------------------------------------------- #
def year_folds(days: Sequence[str], train_years: int = 5,
               min_test_days: int = MIN_TEST_DAYS,
               test_years: int = 1) -> List[dict]:
    """按自然年滚动切折：`[y-test_years-train_years+1, y-test_years]` 训练 → 后 `test_years` 年折外。

    days     : 训练段交易日（升序，YYYYMMDD 字符串；必须已经是训练段，不含测试段）
    train_years: 折内训练窗年数
    test_years : 折外窗年数（**不是写死的 1 年**；缺省 1 = 历史口径）
    返回 [{"fold": 2015, "train_range": (lo, hi), "test_range": (lo, hi),
           "train_days": [...], "test_days": [...], "years": (train, 0, test)}, ...]

    只保留**完整度足够**的年份：`test_days` 少于 `min_test_days` 的年份直接丢弃
    （训练段末尾常是半个自然年，那里算出来的 ICIR 噪声极大）。

    **实现即真身（2026-11-13）**：折几何原本委托 `validation.wfo.windows.fold_years_in`，
    那让基础层反向依赖验证域（`scripts/smoke.py` 第 19 项判红）。现改为在这里实现，
    `validation.wfo.windows.fold_years_in` 反向薄转发——**纯计算、无状态、无 IO**，
    搬过来不改变任何数值。两份签名不同（本函数第三个位置参数是 `min_test_days`），
    转发一律用关键字，避免位置参数错位。
    """
    ds = [str(trade_date) for trade_date in days]
    if not ds:
        return []
    train_year_count = max(int(train_years), 1)
    test_year_count = max(int(test_years), 1)
    min_test_day_count = max(int(min_test_days), 30)
    years = sorted({trade_date[:4] for trade_date in ds})
    out: List[dict] = []
    for year_index, year in enumerate(years):
        if year_index < train_year_count + test_year_count - 1:
            continue                       # 前面装不下 训练 + 测试
        tr_years = set(years[year_index - train_year_count - test_year_count + 1: year_index - test_year_count + 1])
        te_years = set(years[year_index - test_year_count + 1: year_index + 1])
        test = [trade_date for trade_date in ds if trade_date[:4] in te_years]
        if len(test) < min_test_day_count:
            continue
        train = [trade_date for trade_date in ds if trade_date[:4] in tr_years]
        if not train:
            continue
        out.append({"fold": int(year),
                    "train_range": (train[0], train[-1]),
                    "test_range": (test[0], test[-1]),
                    "train_days": train, "test_days": test,
                    "years": (train_year_count, 0, test_year_count)})
    return out


def folds_to_index(folds: Sequence[dict], day_index: Dict[str, int]) -> List[dict]:
    """日期折 → 行号折（`test_idx` 左闭右开），供 ndarray 切片使用。"""
    out = []
    for fold_item in folds:
        lo = day_index.get(fold_item["test_days"][0])
        hi = day_index.get(fold_item["test_days"][-1])
        if lo is None or hi is None:
            continue
        out.append({"fold": fold_item["fold"], "test_idx": (int(lo), int(hi) + 1),
                    "test_range": fold_item["test_range"]})
    return out


# --------------------------------------------------------------------------- #
# 二、折外增量确认
# --------------------------------------------------------------------------- #
def _sum_cross(fids: Sequence[str],
               load: Callable[[str], np.ndarray],
               mask: np.ndarray, min_n: int,
               fill_zero: bool = True) -> np.ndarray:
    """已选集合的等权 z-score 合成分 S（缺失按 0 累加，与 fama_macbeth_select 同口径）。"""
    total = None
    for fid in fids:
        z = zscore_masked(load(fid), mask, min_n=min_n, fill_zero=fill_zero)
        total = z.astype(np.float64) if total is None else total + z
    if total is None:
        raise ValueError("[confirm] 已选集合为空，无法构造控制变量 S")
    return total


def confirm_factors(load: Callable[[str], np.ndarray], returns: np.ndarray,
                    mask: np.ndarray, ids: Sequence[str],
                    folds: Sequence[dict], *, seed: str = "small_cap_total_mv",
                    train_sign: Optional[Dict[str, int]] = None,
                    min_pos_ratio: float = 0.8, min_valid_folds: int = 4,
                    min_oos_icir: float = 0.10, min_n: int = 30,
                    min_lag: "int | None" = None, min_resid_ratio: float = MIN_RESID_RATIO,
                    verbose: bool = False,
                    freq_ctx: Optional[Dict[str, dict]] = None) -> dict:
    """逐因子折外增量确认（纯计算，面板由 `load` 惰性注入）。

    参数
      load    : `fid -> (T, N) ndarray`，行必须与 `ret` / `mask` 对齐
      ret     : 主周期 forward 收益面板（`s3_single_filter.fwd_panels.ic_ret_panels[h]` 的 ndarray），
                `run_ic_vectorized` 内部取 `F[t] × R[t+1]`，与第 1 步/增量裁决同口径
      mask    : (T, N) bool 池掩码
      ids     : 参与确认的因子（通常 = 增量裁决产出，含 seed）
      folds   : `folds_to_index` 的输出（含 `test_idx` 行号区间）
      seed    : 强制保留、不参与淘汰的因子
      train_sign: {fid: ±1}，训练段增量 IC 的方向基准；缺省用该折外 ICIR 中位数自身符号
                  （只做同向一致性，不与训练段比对——调用方应尽量传入）
    返回
      {"selected": [...], "rows": [...], "summary": [...], "verdict": str, "params": {...}}
      verdict ∈ {"pass", "trimmed", "fail"}；fail = 剔除后只剩 seed（调用方应 SystemExit）
    """
    ids = [str(factor_id) for factor_id in ids]
    if not ids:
        raise ValueError("[confirm] 候选为空")
    if not folds:
        raise ValueError("[confirm] 折为空（训练段装不下一折，换 three_way 或缩短 train_years）")
    train_sign = dict(train_sign or {})
    seed = str(seed) if seed else ""

    # 面板只读一次并缓存：参与确认的因子通常 5 个以内（≈80MB），无需像增量那样惰性丢弃
    cache: Dict[str, np.ndarray] = {}

    def _load(fid: str) -> Any:
        if fid not in cache:
            cache[fid] = np.asarray(load(fid), dtype=np.float32)
        return cache[fid]

    rows: List[dict] = []
    for fid in ids:
        if fid == seed:
            continue                       # seed 免疫，不检验
        others = [factor_id for factor_id in ids if factor_id != fid]
        if not others:
            rows.append({"factor_id": fid, "fold": None, "status": "no_control",
                         "ic_mean": None, "icir": None, "n": 0, "note": "无控制变量"})
            continue
        # 控制变量 S 在**整段**上按逐日截面构造（无跨期参数、无前视），再按折切片；
        # 每个候选因子只算一次，避免「折数 × 因子数」次全段 z-score。
        ctrl_full = _sum_cross(others, _load, mask, min_n)
        g = (freq_ctx or {}).get(fid)
        if g:
            # 混频因子：折内只取「落在该折区间里的观测日」，控制变量按同网格切片
            vrows = np.asarray(g["rows"], dtype=int)
            grid = {"fac": _load(fid)[vrows], "ctrl": ctrl_full[vrows],
                    "mask": g["mask"], "ret": g["ret"]}
            mn = int((g.get("criteria") or {}).get("min_n", min_n))
            lag = min_lag                     # None = 按序列期数走书式(2.65) 自动
        else:
            vrows = None
            mn, lag = int(min_n), min_lag
        for fold_item in folds:
            lo, hi = fold_item["test_idx"]
            if vrows is not None:
                keep = (vrows >= lo) & (vrows < hi)
                if int(keep.sum()) < 3:
                    rows.append({"factor_id": fid, "fold": fold_item["fold"],
                                 "test_range": list(fold_item.get("test_range") or []),
                                 "status": "insufficient", "ic_mean": None,
                                 "icir": None, "n": 0,
                                 "note": "该折内观测日不足 3 个"})
                    continue
                sub_mask = grid["mask"][keep]
                ctrl = grid["ctrl"][keep]
                fac = grid["fac"][keep]
                ret_sub = grid["ret"][keep]
            else:
                sub_mask = mask[lo:hi]
                ctrl = ctrl_full[lo:hi]
                fac = _load(fid)[lo:hi]
                ret_sub = returns[lo:hi]
            residual = residualize(fac, ctrl, sub_mask, min_n=mn)
            disp = residual_dispersion_ratio(residual, fac, sub_mask)
            if not np.isfinite(disp) or disp < min_resid_ratio:
                # 已被合成分完全解释：残差只剩浮点噪声，算出来的 ICIR 是假的
                rows.append({"factor_id": fid, "fold": fold_item["fold"],
                             "test_range": list(fold_item.get("test_range") or []),
                             "status": "fully_explained",
                             "ic_mean": 0.0, "icir": 0.0, "n": 0,
                             "resid_ratio": float(disp)})
                continue
            ic, _cnt = run_ic_vectorized(residual, ret_sub, sub_mask, min_n=mn)
            st = summarize_values(ic, fid, max_lag=lag)
            n = int(st.get("n", 0) or 0)
            icir = st.get("icir")
            rows.append({
                "factor_id": fid, "fold": fold_item["fold"],
                "test_range": list(fold_item.get("test_range") or []),
                "status": "ok" if n > 0 else "no_obs",
                "ic_mean": st.get("ic_mean"), "icir": icir,
                "ic_t_nw": st.get("ic_t_nw"), "n": n,
                "resid_ratio": float(disp),
            })
            if verbose:
                print(f"[confirm] {fid} fold={fold_item['fold']} 增量IC={st.get('ic_mean')} "
                      f"ICIR={icir} n={n}", flush=True)

    summary = _aggregate(ids, rows, seed, train_sign, min_pos_ratio,
                         min_valid_folds, min_oos_icir)
    selected = [result_row["factor_id"] for result_row in summary if result_row["verdict"] == "pass"]
    if seed and seed not in selected:
        selected.insert(0, seed)
    # 「fail」的判据是**剔除 seed 后没有任何因子存活**（2026-11-02 修）：
    #   有 seed → 只剩 seed 才算 fail（原写法 `len(selected) <= 1`）；
    #   无 seed（`seed_factor: null`，纯增量）→ 至少要有一个因子通过折外确认才不算 fail。
    # 此前写成 `if not seed or ...` 会让「无 seed」**恒定 fail**，即使全部因子都通过——
    # 无基底模式因此永远出不了交付物（本轮 weekly5 实测：4 个因子 7/7 折同向仍被判 fail）。
    kept = [factor_id for factor_id in selected if factor_id != seed] if seed else list(selected)
    if not kept:
        verdict = "fail"
    elif len(selected) < len(ids):
        verdict = "trimmed"
    else:
        verdict = "pass"
    return {"selected": selected, "rows": rows, "summary": summary, "verdict": verdict,
            "params": {"seed": seed, "min_pos_ratio": float(min_pos_ratio),
                       "min_valid_folds": int(min_valid_folds),
                       "min_oos_icir": float(min_oos_icir),
                       "min_resid_ratio": float(min_resid_ratio),
                       "n_folds": len(folds), "folds": [factor_id["fold"] for factor_id in folds]}}


def _aggregate(ids: Sequence[str], rows: Sequence[dict], seed: str,
               train_sign: Dict[str, int], min_pos_ratio: float,
               min_valid_folds: int, min_oos_icir: float) -> List[dict]:
    """按因子聚合折外增量 ICIR → 裁决。"""
    out = []
    for fid in ids:
        mine = [result_row for result_row in rows if result_row["factor_id"] == fid]
        if fid == seed:
            out.append({"factor_id": fid, "verdict": "pass", "reason": "seed 强制保留",
                        "oos_icir_median": None, "pos_folds": None, "valid_folds": None,
                        "pos_ratio": None, "train_sign": train_sign.get(fid),
                        "direction_consistent": None})
            continue
        vals = [float(result_row["icir"]) for result_row in mine
                if result_row.get("status") == "ok" and result_row.get("icir") is not None
                and np.isfinite(float(result_row["icir"]))]
        n_valid = len(vals)
        if n_valid == 0:
            out.append({"factor_id": fid, "verdict": "reject", "reason": "折外无有效观测",
                        "oos_icir_median": None, "pos_folds": 0, "valid_folds": 0,
                        "pos_ratio": 0.0, "train_sign": train_sign.get(fid),
                        "direction_consistent": False})
            continue
        med = float(np.median(vals))
        sign = int(train_sign.get(fid) or (1 if med > 0 else -1))
        pos = int(sum(1 for icir_value in vals if np.sign(icir_value) == sign))
        ratio = pos / n_valid
        consistent = bool(np.sign(med) == sign)
        reasons = []
        if n_valid < int(min_valid_folds):
            reasons.append(f"有效折 {n_valid} < {int(min_valid_folds)}")
        if ratio < float(min_pos_ratio):
            reasons.append(f"同向折占比 {ratio:.0%} < {float(min_pos_ratio):.0%}")
        if not consistent:
            reasons.append(f"折外中位数 {med:+.3f} 与训练段方向相反")
        if abs(med) < float(min_oos_icir):
            reasons.append(f"|折外中位 ICIR| {abs(med):.3f} < {float(min_oos_icir):.3f}")
        out.append({"factor_id": fid, "verdict": "reject" if reasons else "pass",
                    "reason": "；".join(reasons),
                    "oos_icir_median": round(med, 4), "pos_folds": pos,
                    "valid_folds": n_valid, "pos_ratio": round(ratio, 4),
                    "train_sign": sign, "direction_consistent": consistent})
    return out


# --------------------------------------------------------------------------- #
# 三、（2026-11-16 删除）原「单折 holdout 复核」——`confirm_holdout` / `_aggregate_holdout`
# --------------------------------------------------------------------------- #
# 下线原因：选股第 4 步整步删除（其判据与增量裁决同源，且 FMB 的 min_inc_t=3.4 已含
# 多重检验校正）。多折 `confirm_factors` 保留——择时侧仍用它做「年折同向占比」诊断。

# --------------------------------------------------------------------------- #
# 四、年折同向占比（择时口径）
# --------------------------------------------------------------------------- #
def confirm_year_ratio(series_by_label: Any, folds: Sequence[dict], *,
                       min_pass_ratio: float = 0.6,
                       min_seg_rows: int = 20) -> Dict[str, Any]:
    """**年折同向占比**（择时口径）→ `{label: {"pass": bool|None, "ratio": float|None}}`。

    与 `confirm_factors`（多折增量 ICIR）**并列，不合并**：

    | 口径 | 判什么 | 数据形态 |
    |---|---|---|
    | `confirm_factors` | 折外**增量 ICIR** 中位数 + 同向折占比 + 最小有效折数 | 选股 `(T,N)` 面板 |
    | `confirm_year_ratio` | 每折**训练窗** IC 方向是否等于**全样本**方向，占比 ≥ `min_pass_ratio` | 择时单序列 IC 面板 |

    参数
    ----
    series_by_label : `{实例 label: 日频 IC 序列}`；序列**索引是关键**（须为 YYYYMMDD 字符串，
        与 `folds[i]["train_range"]` 可直接比较）
    folds : `year_folds(...)` 的返回值（只用 `train_range`）
    min_pass_ratio : 同向折占比下限
    min_seg_rows : 单折训练窗内最少观测数，不足的折不计入分母（原择时实现同样跳过）

    说明：`ratio` 先 `round(..., 4)` 再与门槛比较——与择时原实现逐位一致（边界值不漂移）。
    """
    need = float(min_pass_ratio)
    out = {}
    for label, series in dict(series_by_label or {}).items():
        signal_series = series.dropna() if hasattr(series, "dropna") else None
        if signal_series is None or not len(signal_series) or not folds:
            out[str(label)] = {"pass": None, "ratio": None}
            continue
        sign = 1.0 if signal_series.mean() > 0 else -1.0
        hit = tot = 0
        for fold_item in folds:
            lo, hi = fold_item["train_range"]
            seg = signal_series.loc[(signal_series.index >= str(lo)) & (signal_series.index <= str(hi))]
            if len(seg) < int(min_seg_rows):
                continue
            tot += 1
            hit += int(seg.mean() * sign > 0)
        if not tot:
            out[str(label)] = {"pass": None, "ratio": None}
            continue
        ratio = round(hit / tot, 4)
        out[str(label)] = {"pass": bool(ratio >= need), "ratio": ratio}
    return out


# --------------------------------------------------------------------------- #
# 五、自检（构造已知方向的 3 折，断言剔除与保留）
# --------------------------------------------------------------------------- #

# 自检不在本模块：2026-11-02 起 `src/` 不保留自检代码，断言见 `test/equity_selection/multifactor/test_confirm.py`。
