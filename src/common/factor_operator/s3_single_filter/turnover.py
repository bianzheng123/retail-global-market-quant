# -*- coding: utf-8 -*-
"""common.factor_operator.s3_single_filter.turnover：**可交易性评估**（信号 AR1 + 组合换手）——中立层。

2026-11-04 由 `equity_selection.multifactor.s3_single_filter.turnover` 上提（用户决议：
选股与择时共用同一份换手门槛）。选股侧原模块保留薄转发，唯一实现是这里。

**可交易性（tradability）评估**：给每个候选因子算两个「按它选股会不会频繁换名单」的指标，
供第 1 步 IC 粗筛做**两个否决门槛**（`signal_ar1_min` / `turnover_pct_max`）与 s5 的
`ic_net` 定权使用。

## 为什么要有这一层

第 1 步原有的四条件（|IC| / |ICIR| / |NW-t| / 方向一致率）全是**信号有效性**，没有一项衡量
**信号持续性**与**可交易性**。结果是系统必然偏好「每周大洗牌的高频量价信号」：实测同一条策略
周换手 86%/次（年化 46x），0.2% 单边成本吃掉 20pp/年——毛收益 47.8%、净只剩 23.1%。

## 口径（唯一实现，2026-11-03 用户决议：旧「1 − ρ(rank)」口径已整体删除）

两个指标都在**池内截面**上、按**组合调仓频率**采样的观测日上逐对相邻日计算，再对全部相邻对取均值；
NaN 视为「当日该票不可用」，按对做共同掩码（不做 ffill，避免把停牌票算成「信号不动」）。

### 1) `signal_ar1` —— 因子值一阶自相关（不是秩相关）

对每对相邻观测日 `(t−1, t)`，取共同有效样本（两者皆非 NaN 且样本数 ≥ `min_n`），
直接算**原始（预处理后）因子值**的 Pearson 相关，再取均值。值域 `[−1, 1]`：
`1` = 信号完全持续、`0` = 相邻两期无关、`−1` = 完全反转。

> 为什么不用秩相关：`1 − ρ(rank)` 衡量的是「排名跳变」，与「因子值本身是否连续」不是一回事；
> 用户要的是后者，故按原始值算。两者在无极端值时常高度相关，但门槛值不可互相换算。

### 2) `turnover_pct` / `turnover_daily` —— 模拟组合的日均双边换手

按因子值排序取池内 **Top-N（固定只数）**（`top_n`，缺省 30，池内有效样本不足时自动降）
等权做一个模拟多头，逐对相邻日统计
`(进入只数 + 退出只数) / 当期持仓只数` = **单期双边换手**，再除以该频率的交易日数
（daily 1 / weekly 5 / monthly 20 / quarterly 60）= **日均双边换手**。
> 2026-11-07 由「Top 分位」改为「固定只数」：分位口径下模拟只数随池规模漂移
> （smallFreeCapLiq 池 P10/P50/P90 = 227/543/985 只 → 旧值 10% 等于中位 55 只、极端日 9~37 只），
> 同一因子跨池/跨年份不可比。

**与回测口径的关系**：真组合换手由 `validation.backtest.rebalance.RebalancePlan.turn` 给出（**单边** =
`max(卖出,买入)`，含权重漂移、涨跌停重试）。本模块是**筛选期**的便宜近似且为**双边**
（进 + 出），**不能与回测单边换手直接比数值**：约差 2 倍口径。标定见 `docs/02_开发infra/模块_执行总览与选股链路.md`
「换手与成本」章。

## 门槛

- `signal_ar1_min`：按观测频率分档（`by_freq[freq]`），**每个采样频率都要满足该档下限**，任一档不达标即淘汰；
- `turnover_pct_max`：单值上限，跨频率取**最差（最大）日均值**与它比；
- 两者都由 `apply_tradability_gate` 施加（唯一入口）：命中则 `pass=False`，`fail_on` 分别追加
  `signal_ar1` / `turnover_pct`；指标为 `None` 的行**不判**（数据不足不是淘汰理由）。

## 性能

整表 float32 + `DataFrame.rank(axis=1, method="first")`（C 实现）一次算完 Top 分位掩码，
相邻对只做布尔异或与计数；`panel_ar1` 用 float64 累加（求和/相关不用 float32，避免 ICIR 在
阈值边界翻案）。观测日约 800（周频）、池列约 2700 时，单因子两指标合计 < 20ms。
**不要**改成逐日 Python 循环 + 逐行 `.loc`（红线 9）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "panel_ar1", "signal_ar1", "position_turnover", "topq_portfolio_turnover",
    "aggregate_tradability", "apply_tradability_gate",
]

#: 各观测频率一期的交易日数（`turnover_pct` 折日均用）；与
#: `strategy_config.FREQ_CRITERIA[f].predict_days` 同源
DAYS_PER_PERIOD = {"daily": 1, "weekly": 5, "monthly": 20, "quarterly": 60}

#: `position_turnover` 的两种口径（**物理量不同，禁止互相替换**）
TURNOVER_SIDES = ("single", "double")


def signal_ar1(series: Any, *, min_obs: int = 30) -> Any:
    """**单序列**信号值一阶自相关（择时原口径；选股的面板版见 `panel_ar1`）。

    样本 < `min_obs` 或方差为 0 → `None`（不参与判定，而不是当作 0 淘汰）。
    与 `panel_ar1` 的区别：这里只吃一维序列、不涉及池掩码与列方向，择时用它；
    两者判定的门槛键是同一个 `signal_ar1_min`。
    """
    series_value = pd.Series(series, dtype="float64").dropna()
    if len(series_value) < int(min_obs):
        return None
    if float(series_value.std(ddof=1)) <= 0:
        return None
    ar1_value = float(series_value.autocorr(lag=1))
    return ar1_value if np.isfinite(ar1_value) else None


def position_turnover(pos: Any, *, side: str = "single") -> Any:
    """仓位序列的换手（`side` 显式区分两种口径，默认择时口径）。

    * `side="single"`：`mean(|Δpos|)` —— **择时**用的单边换手（首日 Δ 为 NaN，被 `mean` 跳过），
      与 `timings.s3_single_filter.turnover.signal_turnover` 改调前的数值逐位一致；
    * `side="double"`：`2 × 单边` —— **双边**口径（历史「双边换手 ≈ 单边 × 2」的换算）。

    ⚠️ **不许拿本函数的返回值与选股的 `turnover_pct_max` 直接比**：选股门槛量的是
    `topq_portfolio_turnover` 的**日均双边**（含 `/days_per_period` 折算），与本函数的口径、
    频率折算都不同。两者同名（换手）不同义，`docs/02_开发infra/模块_执行总览与选股链路.md` 的「口径对照」有登记。
    """
    if side not in TURNOVER_SIDES:
        raise ValueError(f"[position_turnover] side 只支持 {TURNOVER_SIDES}，收到 {side!r}")
    series_value = pd.Series(pos, dtype="float64")
    if series_value.empty:
        return None
    mean_value = float(series_value.diff().abs().mean())
    if not np.isfinite(mean_value):
        return None
    return mean_value if side == "single" else 2.0 * mean_value


def _empty_ar1(n_obs: Any=0) -> Any:
    return {"signal_ar1": None, "n_pairs": 0, "n_obs": int(n_obs)}


def panel_ar1(values: Any, min_n: int = 30, mask: Any=None) -> dict:
    """`(T, N)` 预处理后因子面板（观测日 × 池列）→ 因子值一阶自相关。

    返回 `{"signal_ar1", "n_pairs", "n_obs"}`：
      · `signal_ar1` = 相邻观测日原始值 Pearson 相关的均值；`n_pairs == 0` 时为 `None`；
      · `n_pairs`     参与均值的相邻对数（每对要求共同有效样本 ≥ `min_n`）；
      · `n_obs`       面板观测日数。

    `mask`（可选，(T, N) bool）= **逐日池内成员**；给定后非池成员按「不可用」处理
    （仅在当日池内算相关，与 IC 口径一致）。`None` = 只在整块列集上算。
    NaN 按对做共同掩码（不 ffill）；样本不足的相邻对直接跳过，不计入均值。
    累加用 float64（float32 求和会让长序列的相关性偏 1e-3 量级，足以在门槛边界翻案）。
    """
    value_matrix = np.asarray(values, dtype="float32")
    if value_matrix.ndim != 2 or value_matrix.shape[0] < 2:
        return _empty_ar1(value_matrix.shape[0] if value_matrix.ndim == 2 else 0)
    valid = np.isfinite(value_matrix)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    rhos = []
    for i in range(1, value_matrix.shape[0]):
        keep = valid[i] & valid[i - 1]
        if int(keep.sum()) < int(min_n):
            continue
        current_row = value_matrix[i][keep].astype("float64")
        previous_row = value_matrix[i - 1][keep].astype("float64")
        current_row = current_row - current_row.mean()
        previous_row = previous_row - previous_row.mean()
        den = float(np.sqrt((current_row * current_row).sum() * (previous_row * previous_row).sum()))
        if den <= 0:
            continue
        rhos.append(float((current_row * previous_row).sum() / den))
    if not rhos:
        return _empty_ar1(value_matrix.shape[0])
    return {
        "signal_ar1": round(float(np.mean(rhos)), 4),
        "n_pairs": len(rhos),
        "n_obs": int(value_matrix.shape[0]),
    }


def _top_mask(value_matrix: Any, top_n: int, valid: Any=None) -> Any:
    """`(T, N)` 面板 → `(mask, n_valid, k)`：当期有效样本中因子值最大的 `k` 只。

    一次 `rank(axis=1, ascending=False, method="first")`（C 实现）拿每行名次，
    `k = min(max(1, top_n), n_valid)`（**固定只数**：池内有效样本不足 `top_n` 时自动降为全部）；
    NaN 的秩为 NaN，比较结果为 False，自然落选。
    `valid` 给定（逐日池内成员）时，非池成员先置 NaN 再排名。
    """
    if value_matrix.ndim != 2 or value_matrix.shape[0] == 0:
        return np.zeros_like(value_matrix, dtype=bool), np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    ar1_value = np.isfinite(value_matrix) if valid is None else (np.isfinite(value_matrix) & valid)
    work = np.where(ar1_value, value_matrix, np.nan)
    ranks = pd.DataFrame(work).rank(axis=1, ascending=False, method="first").to_numpy(
        dtype="float32")
    n_valid = ar1_value.sum(axis=1).astype(int)
    k = np.minimum(np.maximum(1, int(top_n)), np.maximum(n_valid, 1))
    mask = ranks <= k[:, None].astype("float32")
    return mask, n_valid, k


def topq_portfolio_turnover(values: Any, top_n: int = 30, *, min_n: int = 30,
                            days_per_period: int = 1, mask: Any=None) -> dict:
    """`(T, N)` 面板 → Top-N（固定只数）等权模拟多头的换手（含日均折算）。

    返回 `{"turnover_pct", "turnover_daily", "n_hold", "n_pairs", "n_obs"}`：
      · `turnover_pct`   = 相邻观测日 `(进入数 + 退出数) / 当期持仓数` 的均值（**双边**）；
      · `turnover_daily` = `turnover_pct / max(days_per_period, 1)`；
      · `n_hold`         = 每期持仓只数的中位数；
      · 样本不足（< 2 个观测日 / 无有效相邻对）时前三个为 `None`。

    `mask`（可选，(T, N) bool）= **逐日池内成员**，选股与持仓只数都只在当日池内算
    （与 IC 口径一致）。相邻对只在「两侧有效样本都 ≥ `min_n`」时计入；进入/退出只统计
    **共同有效样本内**的变化（停牌票不算「排名不动」，与 `panel_ar1` 同一掩码口径）。
    """
    value_matrix = np.asarray(values, dtype="float32")
    n_obs = int(value_matrix.shape[0]) if value_matrix.ndim == 2 else 0
    if value_matrix.ndim != 2 or n_obs < 2:
        return {"turnover_pct": None, "turnover_daily": None, "n_hold": None,
                "n_pairs": 0, "n_obs": n_obs}
    valid = np.isfinite(value_matrix) if mask is None else (np.isfinite(value_matrix) & np.asarray(mask, dtype=bool))
    top, n_valid, _k = _top_mask(value_matrix, top_n, valid)
    pcts, holds = [], []
    for i in range(1, n_obs):
        if int(n_valid[i]) < int(min_n) or int(n_valid[i - 1]) < int(min_n):
            continue
        keep = valid[i] & valid[i - 1]
        cur, prev = top[i][keep], top[i - 1][keep]
        hold = int(cur.sum())
        if hold <= 0:
            continue
        chg = int((cur != prev).sum())          # 进入 + 退出（对称差）
        pcts.append(chg / hold)
        holds.append(hold)
    if not pcts:
        return {"turnover_pct": None, "turnover_daily": None, "n_hold": None,
                "n_pairs": 0, "n_obs": n_obs}
    pct = float(np.mean(pcts))
    days = max(int(days_per_period), 1)
    return {
        "turnover_pct": round(pct, 4),
        "turnover_daily": round(pct / days, 4),
        "n_hold": int(np.median(holds)),
        "n_pairs": len(pcts),
        "n_obs": n_obs,
    }


def aggregate_tradability(per_freq: dict, ar1_min_by_freq: dict,
                          ar1_freq_of: dict | None = None) -> dict:
    """逐频率结果 → 每因子单值汇总（供结果表与门槛用）。

    `per_freq` 形如 `{freq: {fid: metrics}}`（`factor_tradability` 的返回值按频率收集）。
    `ar1_freq_of` = `{fid: 该因子的观测频率}`：给定后 **AR1 只取该因子自己那一档**
    （`by_freq` 的语义 = 观测频率档；日频因子不该被月频稀疏采样判「信号不稳」）；
    `None` = 对所有采样频率都判（逐档 AND，用于没有因子频率信息的场景）。

    输出 `{fid: {...}}`，字段：
      · `signal_ar1`     参与判定的频率里 AR1 的**最小值**（最差档，报告展示用）；
      · `ar1_min_freq`   该最小值所属频率（各档门槛不同，展示时要能对上号）；
      · `ar1_fail_freq`  低于该频率档 `signal_ar1_min` 的频率（逗号分隔，空串 = 全部达标）；
      · `turnover_pct` / `turnover_daily`  各频率的**最大值**（最差档，门槛取它）；
      · `n_hold`         持仓只数的中位数（代表性）

    AR1 必须**逐频率**比该档门槛（各档值不同，不能拿最小值对单一阈值）；
    因此这里把判定结果直接落成 `ar1_fail_freq`，由 `apply_tradability_gate` 只读该列。
    """
    fids = sorted({fid for mean_value in per_freq.values() for fid in mean_value})
    out = {}
    for fid in fids:
        ar1_vals, pct_vals, daily_vals, holds = [], [], [], []
        fails, min_fr, min_val = [], None, None
        # 给定因子频率就只判那一档；该因子没有频率信息（None）时退回「各档都判」
        _want = (ar1_freq_of or {}).get(fid) if ar1_freq_of is not None else None
        want = (_want,) if _want else None
        for fr, metrics in per_freq.items():
            mean_value = metrics.get(fid) or {}
            ar1_value = mean_value.get("signal_ar1")
            use_ar1 = want is None or fr in want
            if use_ar1 and ar1_value is not None:
                ar1_value = float(ar1_value)
                ar1_vals.append(ar1_value)
                if min_val is None or ar1_value < min_val:
                    min_val, min_fr = ar1_value, fr
                thr = ar1_min_by_freq.get(fr)
                if thr is not None and ar1_value < float(thr):
                    fails.append(fr)
            for src, dst in (("turnover_pct", pct_vals), ("turnover_daily", daily_vals)):
                current_row = mean_value.get(src)
                if current_row is not None:
                    dst.append(float(current_row))
            if mean_value.get("n_hold") is not None:
                holds.append(int(mean_value["n_hold"]))
        out[fid] = {
            "signal_ar1": round(min(ar1_vals), 4) if ar1_vals else None,
            "ar1_min_freq": min_fr,
            "ar1_fail_freq": ",".join(sorted(fails)),
            "turnover_pct": round(max(pct_vals), 4) if pct_vals else None,
            "turnover_daily": round(max(daily_vals), 4) if daily_vals else None,
            "n_hold": int(np.median(holds)) if holds else None,
        }
    return out


def _append_fail(result_frame: pd.DataFrame, hit: Any, tag: str) -> None:
    """把 `tag` 追加到命中行的 `fail_on`（`|` 连接，幂等）。"""
    old = result_frame.loc[hit, "fail_on"].fillna("").astype(str)
    result_frame.loc[hit, "fail_on"] = [
        (f"{o}|{tag}" if o and tag not in o.split("|") else (tag if not o else o)) for o in old
    ]


def apply_tradability_gate(result_frame: pd.DataFrame, *, pct_max: Any, ar1_fail_col: str = "ar1_fail_freq",
                           pct_col: str = "turnover_daily") -> pd.DataFrame:
    """两个换手门槛的**唯一**施加入口（返回副本，不改其它列、不改行序）。

    · `ar1_fail_col` 非空（逐频率 AR1 判定已在 `aggregate_tradability` 完成）→
      `pass=False`，`fail_on` 追加 `signal_ar1`；
    · `pct_col > pct_max` → `pass=False`，`fail_on` 追加 `turnover_pct`；
    · `pct_max` 为 `None` 或 `>= 1.0` 时该门槛关闭（1.0 是上限语义上的「不可能值」）；
    · 指标为 `None` 的行**不判**（数据不足不是淘汰理由）。
    """
    out = result_frame.copy()
    if not len(out):
        return out
    if "pass" not in out.columns:
        return out
    if ar1_fail_col in out.columns:
        hit = out[ar1_fail_col].fillna("").astype(str).str.strip().ne("")
        if hit.any():
            out.loc[hit, "pass"] = False
            _append_fail(out, hit, "signal_ar1")
    try:
        thr = None if pct_max is None else float(pct_max)
    except (TypeError, ValueError):
        thr = None
    if thr is not None and thr < 1.0 and pct_col in out.columns:
        hit = out[pct_col].apply(
            lambda ar1_value: ar1_value is not None and np.isfinite(float(ar1_value)) and float(ar1_value) > thr)
        if hit.any():
            out.loc[hit, "pass"] = False
            _append_fail(out, hit, "turnover_pct")
    return out
