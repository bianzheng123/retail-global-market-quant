# -*- coding: utf-8 -*-
"""common.factor_operator.kernels.stability：稳定性判定的**批量张量核**（GPU，唯一实现）。

为什么单独一层：第 2 步原来的实现是「621 个因子 × 3 组 Python 循环 + pandas 切片」，
20s 里有 19s 花在循环与标签对齐，算力几乎没被用上。本模块把三组判定全部改成
**一次矩阵运算覆盖所有 (段 × 因子)**，输入只有约 7MB（2856 期 × 621 因子 × float32）。

## 四个核

| 函数 | 做什么 | 复杂度 |
|---|---|---|
| `seg_stats` | 每个 (段/年 × 因子) 的 `n / mean / NW-t` | `O(lag·S·T·F)` |
| `rolling_mean` | 逐列 pandas `rolling(window, min_periods).mean()` 的等价物 | `O(T·F)` 两次 cumsum |
| `longest_opposite_streak` | 逐列「最长连续与全样本反号」的窗口个数 | `O(T·F)` |
| `seg_matrix` | `[(label,start,end)]` × 日期网格 → `(S,T)` 掩码（CPU，字符串比较） | `O(S·T)` |

## 必须逐位复刻旧实现的三处细节（否则会在阈值边界翻案）

1. **`NW_LAG_STABILITY = 20`**：`stability._seg_stat` 调 `_nw_t(v)` 用的是**缺省 20**，
   **不是** IC 粗筛的门槛口径。混用会让 t 值系统性不同。
2. **方差用总体口径**（`Σd²/n`，不是 `n-1`），与 `ic_engine._nw_t` 一致。
3. **有效样本用 `np.isfinite`**（排除 NaN 与 ±inf），与旧实现的 `if np.isfinite(x)` 一致。

## 含 NaN 的段为什么走 CPU 回退

旧实现是「先 `dropna` 压缩成连续序列，再算 lag 协方差」。批量版若用 `d=0` 填充，
lag-1 的乘积会把「跨无效位置」的对算成 0，而压缩版会把它与上一个**有效**点配对——
两者不等价。所以：段内该列非有限值个数 > 0 时，该 (段, 因子) 回退到
`ic_engine._nw_t`（压缩后重算）。这类格子占比极低（多数段内 IC 连续有效），不影响提速。

## dtype

遵循 `util/gpu.py` 的铁律：**存值 float32，求和/协方差 float64**。
float32 求和会让 NW-t 漂到 1e-6 量级，足以在 `stability_nw_t=2.0` 这类边界上翻案。
"""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np

from common.factor_operator.hac import bartlett_weights
from common.util import gpu

#: 稳定性检验的 Newey-West 滞后阶——**固定 20**（实测按段自动定阶会让短段 15%~23% 的
#: 「显著/不显著」结论翻转，见 `seg_stats` 内注释）。权重公式与方差口径统一走 `hac.bartlett_weights`。
NW_LAG_STABILITY = 20


# --------------------------------------------------------------------------- #
# 一、掩码构造（CPU：日期字符串比较，数据量 O(S·T)，比上卡还快）
# --------------------------------------------------------------------------- #
def seg_matrix(bounds: Iterable[Sequence[str]], days: Sequence[str]) -> np.ndarray:
    """`[(label, start, end), ...]` × 日期网格 → `(S, T)` float32 段掩码（左闭右闭）。

    与旧实现 `s.loc[(s.index >= st) & (s.index <= ed)]` 完全一致（含端点）。
    段之间若重叠（正常不会），同一交易日会被多段同时计入——这正是旧实现的行为
    （每段独立切片），因此这里不强制互斥。
    """
    bounds = list(bounds)
    dd = np.asarray([str(day_text) for day_text in days], dtype=object)
    out = np.zeros((len(bounds), len(dd)), dtype=np.float32)
    for i, (_lab, st, ed) in enumerate(bounds):
        out[i] = ((dd >= str(st)) & (dd <= str(ed))).astype(np.float32)
    return out


def seg_of_day(bounds: Iterable[Sequence[str]], days: Sequence[str]) -> np.ndarray:
    """每个交易日属于第几段（`-1` = 不属于任何段；重叠时取**第一段**）。

    NW-t 的 `demean = x - 段内均值` 需要「按段取均值」再广播回时间轴，
    因此需要这条 `(T,)` 的归属索引。
    """
    bounds = list(bounds)
    dd = np.asarray([str(day_text) for day_text in days], dtype=object)
    out = np.full(len(dd), -1, dtype=np.int64)
    for i, (_lab, st, ed) in enumerate(bounds):
        if i == 0:
            hit = (dd >= str(st)) & (dd <= str(ed))
        else:
            hit = (dd >= str(st)) & (dd <= str(ed)) & (out < 0)
        out[hit] = i
    return out


# --------------------------------------------------------------------------- #
# 二、段/年统计：n / mean / NW-t（一次矩阵乘覆盖所有 (段 × 因子)）
# --------------------------------------------------------------------------- #
def seg_stats(ic: np.ndarray, mask: np.ndarray, seg_index: np.ndarray) -> dict:
    """按段统计每个因子的 `n / mean / nw_t`。

    ic        : `(T, F)` 数组（可含 NaN / ±inf；内部按 isfinite 判定有效）
    mask      : `(S, T)` 段掩码（`seg_matrix` 产物）
    seg_index : `(T,)` 每行所属段（`seg_of_day` 产物，`-1` 表示不属任何段）

    返回 `{"n": (S,F) int64, "mean": (S,F) float64, "nw_t": (S,F) float64}`；
    `n == 0` 的格子 `mean / nw_t` 为 NaN（与 `_seg_stat` 对空段的返回一致）。
    """
    ic = np.asarray(ic, dtype=np.float64, order="C")
    T, F = ic.shape
    mask = np.asarray(mask, dtype=np.float64, order="C")
    S = mask.shape[0]
    if S == 0 or F == 0 or T == 0:
        z = np.zeros((S, F), dtype=np.float64)
        return {"n": np.zeros((S, F), dtype=np.int64),
                "mean": z.copy(), "nw_t": z.copy()}

    finite = np.isfinite(ic)
    torch_mod = gpu.torch()
    dev = gpu.require_cuda()

    with gpu.dev_ctx():
        M = gpu.to_dev(mask)                                  # (S,T) f64
        V = gpu.to_dev(finite.astype(np.float64))             # (T,F) f64
        ICz = gpu.to_dev(np.where(finite, ic, 0.0))           # NaN/inf → 0，避免污染求和
        N = M @ V                                             # (S,F)
        Nc = N.clamp(min=1.0)
        S1 = M @ ICz
        MEAN = S1 / Nc

        # demean 按段广播回时间轴：d = x - mean(所属段)，无效位置与无段位置记 0
        si = np.clip(np.asarray(seg_index, dtype=np.int64), 0, max(S - 1, 0))
        in_seg = np.asarray(seg_index, dtype=np.int64) >= 0
        SI = gpu.to_dev(si)
        MEAN_T = MEAN[SI]                                     # (T,F)
        keep = gpu.to_dev((finite & in_seg[:, None]).astype(np.float64))
        D = (gpu.to_dev(np.where(finite, ic, 0.0)) - MEAN_T) * keep
        S2 = M @ (D * D)
        var = S2 / Nc

        # 滞后协方差：cov_lag = Σ_{t∈段} d[t]·d[t-lag] / n，权重 Bartlett。
        # ⚠️ 必须用 `W = M[:, lag:] * M[:, :-lag]` 限制「t 与 t-lag 同属本段」：
        #    `D` 是「每行减去它**自己所属段**的均值」，跨段边界时 D 不为 0，
        #    只用 `M[:, lag:]` 会把「本段首元素 × 上一段末元素」当成一对计入，
        #    实测让 NW-t 从 5.70 漂到 5.37（5.8%），足以在阈值边界翻案。
        # 滞后阶**固定 20**（与 IC 粗筛的 `nw_lag_auto` 不同口径，原因见文件头 docstring）。
        # 试过改成按段自动定阶（`nw_lag_auto(n_sf)`）：短段（n=8~20）上 |t|≥2 的结论
        # 有 15%~23% 的格子翻转、显著格占比从 0.43 掉到 0.25，远超「5% 因子翻转」的容忍线
        # （实测 `research/季频小样本检验/result/diff_autolag_summary.json`），故回退固定值。
        weights = bartlett_weights(NW_LAG_STABILITY)
        for lag in range(1, NW_LAG_STABILITY + 1):
            if lag >= T:
                break
            prod = D[lag:] * D[:-lag]                         # (T-lag, F)
            W = M[:, lag:] * M[:, :-lag]                      # (S, T-lag) 同段配对
            cov = (W @ prod) / Nc
            var = var + (2.0 * float(weights[lag - 1])) * cov

        se = torch_mod.sqrt(var / Nc)                                 # var<0 → nan（与 np.sqrt 同）
        nw = torch_mod.where(se > 0, MEAN / se, torch_mod.full_like(MEAN, float("nan")))
        n_np = gpu.to_host(N).astype(np.int64)
        mean_np = gpu.to_host(MEAN)
        nw_np = gpu.to_host(nw)
        gpu.clear()

    # 空段：与 `_seg_stat` 一致（n=0 时 mean/t 都是 nan）
    empty = n_np == 0
    mean_np[empty] = np.nan
    nw_np[empty] = np.nan

    # 段内含非有限值的格子：旧实现是 dropna 后压缩，批量路径不等价 → CPU 回退
    nonfinite = (~finite).astype(np.float64)
    bad_cnt = (mask @ nonfinite)                              # (S,F) 非有限值个数
    if bad_cnt.any():
        from common.factor_operator.hac import nw_t                    # 唯一实现，压缩语义在此
        rows, cols = np.nonzero(bad_cnt > 0)
        for s_i, f_i in zip(rows, cols):
            sel = mask[s_i] > 0
            seg_vals = ic[sel, f_i]
            segment_values = seg_vals[np.isfinite(seg_vals)]
            if segment_values.size == 0:
                continue
            mean_np[s_i, f_i] = float(segment_values.mean())
            # 缺省 = 自动定阶，与改造前的 `_nw_t(segment_values)` 逐位一致
            nw_np[s_i, f_i] = float(nw_t(segment_values))
    return {"n": n_np, "mean": mean_np, "nw_t": nw_np}


# --------------------------------------------------------------------------- #
# 三、滚动均值（pandas `rolling(window, min_periods).mean()` 的等价物）
# --------------------------------------------------------------------------- #
def rolling_mean(ic: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """逐列滚动均值，`(T, F)` float64；未达 `min_periods` 的位置为 NaN。

    等价于 `pd.Series(x).rolling(window, min_periods=min_periods).mean()`：
    窗口在前段自动收缩（`[max(0, i-window+1), i]`），只要窗口内**非 NaN** 数
    `>= min_periods` 就出值。NaN 不参与求和也不计入计数（nan-aware）。
    """
    ic = np.asarray(ic, dtype=np.float64, order="C")
    T, F = ic.shape
    w = max(int(window), 1)
    mp = max(int(min_periods), 1)
    if T == 0 or F == 0:
        return np.full((T, F), np.nan, dtype=np.float64)

    finite = np.isfinite(ic)
    torch_mod = gpu.torch()
    with gpu.dev_ctx():
        X = gpu.to_dev(np.where(finite, ic, 0.0))
        V = gpu.to_dev(finite.astype(np.float64))
        z = torch_mod.zeros((1, F), dtype=X.dtype, device=X.device)
        cs = torch_mod.cat([z, torch_mod.cumsum(X, dim=0)], dim=0)             # (T+1,F)
        cc = torch_mod.cat([z, torch_mod.cumsum(V, dim=0)], dim=0)
        arange_index = torch_mod.arange(1, T + 1, device=X.device)             # 右端 = i+1
        lo = torch_mod.clamp(arange_index - w, min=0)                          # 左端 = max(0, i-w+1)
        sum_w = cs[arange_index] - cs[lo]
        cnt_w = cc[arange_index] - cc[lo]
        ok = cnt_w >= float(mp)
        mean = sum_w / cnt_w.clamp(min=1.0)
        out = torch_mod.where(ok, mean, torch_mod.full_like(mean, float("nan")))
        host_result = gpu.to_host(out)
        gpu.clear()
    return host_result


# --------------------------------------------------------------------------- #
# 四、最长连续反号窗（旧实现：dropna 后逐点扫，NaN 既不清零也不累加）
# --------------------------------------------------------------------------- #
def longest_opposite_streak(roll: np.ndarray, full_sign: np.ndarray) -> np.ndarray:
    """`(T,F)` 滚动均值 + `(F,)` 全样本方向 → `(F,)` 最长连续反号窗口数。

    语义与旧实现完全一致：
      · `sign == 0` 记为「非反向」→ **清零**（旧代码 `v != 0 and v != full_sign` 才累加）；
      · `NaN`（未出值的窗口）在旧实现里被 `dropna()` 删掉 → **既不累加也不清零**。
        这里用「有效位置的压缩索引」实现：`pos = cumsum(valid)-1`，
        最近一次「非反向」的压缩位置记为 `last_good`，连续长度 = `pos - last_good`。
    """
    roll = np.asarray(roll, dtype=np.float64, order="C")
    T, F = roll.shape
    if T == 0 or F == 0:
        return np.zeros(F, dtype=np.int64)
    fs = np.asarray(full_sign, dtype=np.float64).reshape(1, F)

    torch_mod = gpu.torch()
    with gpu.dev_ctx():
        R = gpu.to_dev(roll)
        V = torch_mod.isfinite(R)
        sgn = torch_mod.sign(torch_mod.where(V, R, torch_mod.zeros_like(R)))
        prod = sgn * gpu.to_dev(np.broadcast_to(fs, (T, F)).copy())
        opp = V & (prod < 0)                                  # 反向（NaN 不算）
        good = V & (prod >= 0)                                # 同向或 0 → 清零
        pos = torch_mod.cumsum(V.to(torch_mod.float64), dim=0) - 1.0
        pos = torch_mod.where(V, pos, torch_mod.full_like(pos, -1.0))         # 无效位置不占位
        last_good = torch_mod.cummax(torch_mod.where(good, pos, torch_mod.full_like(pos, -1.0)), dim=0).values
        length = torch_mod.where(opp, pos - last_good, torch_mod.zeros_like(pos))
        host_result = gpu.to_host(length.max(dim=0).values).astype(np.int64)
        gpu.clear()
    return host_result


__all__ = [
    "NW_LAG_STABILITY",
    "seg_matrix",
    "seg_of_day",
    "seg_stats",
    "rolling_mean",
    "longest_opposite_streak",
]
