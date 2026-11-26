# -*- coding: utf-8 -*-
"""factor_operator：**IC 检验引擎**（截面标准化、日频 IC、Newey-West、汇总）——中立层。

**IC 的 GPU 实现唯一真身就在本文件**（张量层 `_rank_axis1_t` / `_ic_corr_t` / `_ic_t` /
`_ic_pearson_t`，对外 `_rank_axis1` / `run_ic_vectorized`）；设备层在 `src/common/util/gpu.py`。
`_rank_axis1_t` 带 `nan_only` 开关，被 `common/factor_operator/collinearity.py` 的逐对相关复用
（`nan_only=True` = pandas `.notna()` 口径），**不做第二份拷贝**。算子自检在仓库根目录
`test/equity_selection/multifactor/test_ic_rank.py`。

## 两种 IC 口径（2026-11-16 引入）

同一份「去均值相关核」`_ic_corr_t` 服务两条口径，**有效集与切片对齐完全共享**：

| 口径 | 入核矩阵 | 与谁等价 | 用途 |
|---|---|---|---|
| `method="spearman"`（缺省） | 因子 rank × 收益 rank | Spearman 秩相关（= Rank IC） | 选股 s3 粗筛主口径（`ic_mean` / `icir` / 显著性判定） |
| `method="pearson"` | **原始因子值 × 原始收益** | Pearson 线性相关 | 选股 s3 粗筛第二口径（`ic_mean_pearson`；书 p296 的 2% 就是这个口径） |

> **择时滚动的 IC 不经过本文件的 `_ic_t`**：`timings/s3_single_filter/evaluate.py::ic_series`
> 用 `rolling(w).corr()`，即 **Pearson 线性相关**（看板按此口径把择时列标为 `Pearson IC`）；
> 本文件只给它的 `summarize_values` 统计核。

两条口径只有在「有效集逐位相同」时才可比，所以 valid 只在 `_ic_t` / `_ic_pearson_t` 里算一次、
传给同一个核，**不允许各自重算掩码**。`±inf` / `NaN` 一律按 `isfinite` 判无效（与历史口径一致）。

## 为什么在这一层（2026-11-04 用户决议）

IC 统计既是**选股截面**的核心，也是**择时时序**的核心（滚动 IC 序列 → `summarize_values`）。
把它放在任一策略包里都会让另一条线横向依赖本包；上提到 `common.factor_operator` 后两边单向调用。
本包**不得 import 任何策略包**（`equity_selection.multifactor` / `equity_selection.earnings_event` / `timings` / `predict`）。

## 不在本文件的内容

`build_pool_mask` / `run_ic` / `run_composite_ic` 依赖选股因子库（`factors.runtime.mask`）与
z-score 合成口径，属选股专属，留在 `equity_selection.multifactor.s3_single_filter.ic_engine`。
"""
from typing import Any

import numpy as np
import pandas as pd

from common.util import gpu
from common.factor_operator.hac import nw_lag_auto, nw_t
from common.factor_operator.mbb import block_mean_test


# --------------------------------------------------------------------------- #
# 一、IC 的 GPU 张量层（内部用；对外接口在下一节）
# --------------------------------------------------------------------------- #
def _rank_axis1_t(values_tensor: Any, valid: Any, nan_only: bool = False) -> Any:
    """axis=1 average-rank（并列取平均），无效位 NaN。**float32 全程**。

    无效位换成哨兵值排在尾部（不参与名次），并列用「连续相等段」的起止位置取平均。

    `nan_only=False`（缺省，IC 路径）：只有**有限值**参与，`±inf` 与 `NaN` 都按无效
    —— 这是 `run_ic_vectorized` 的原口径（`np.isfinite`），哨兵用 `+inf`。
    `nan_only=True`（分层/相关路径）：**`±inf` 是有效值**，只有 `NaN` 无效 ——
    这是 pandas `.notna()` / `rank()` / `corr()` 的口径（哨兵用 NaN，torch 排序同样把 NaN 排最后）。
    两条口径必须分开：真实面板存在 `±inf`（如 alpha084 原始值带 inf、去极值也压不掉），
    用错口径会让这些票被静默剔除，分层组均值差到 1e-3 量级。

    **并列平均 + 反置换**这一段交给 Triton（`common.factor_operator.kernels.rank`，2026-11-08）：
    原来是 `cummax` + `cummin(flip)` + 两次 `where` + `scatter_`，需要 6 份与输入同尺寸的
    float32 临时量；现在压成 1 个 kernel（行内两次正向扫描）。**排序仍用 torch**——
    CUB 的 radix `argsort` 就是最快路径。两版逐位一致由
    `test/common/factor_operator/test_triton_rank.py` 守着。
    """
    torch_mod = gpu.torch()
    from common.factor_operator.kernels import rank as _rank_kernel   # 惰性：Triton 首次调用才 JIT

    values_tensor = values_tensor.to(torch_mod.float32)
    ok = valid & (~torch_mod.isnan(values_tensor) if nan_only else torch_mod.isfinite(values_tensor))
    pad = float("nan") if nan_only else float("inf")
    key = torch_mod.where(ok, values_tensor, torch_mod.tensor(pad, dtype=torch_mod.float32, device=values_tensor.device))
    order = torch_mod.argsort(key, dim=1)
    xs = torch_mod.gather(key, 1, order)
    return _rank_kernel.tie_average_rank(xs, order, nan_only=nan_only)


def _nansum0(values_tensor: Any, cn: Any) -> Any:
    """按行 nan 求和并除以有效计数（cn 已 clamp≥1；无用行随后被掩掉）。"""
    return values_tensor.nansum(dim=1) / cn


def _ic_corr_t(A: Any, B: Any, valid: Any, min_n: int) -> Any:
    """**公共去均值相关核**：已对齐的 A/B（rank 或原始值）+ valid → IC 序列。

    两条口径（Spearman / Pearson）共用本核，`valid` 由调用方算好后同一个传进来，
    因此两口径的**有效期逐位相同**（否则统计量不可比）。

    无效位先按 0 参与，再做「减均值 → 内积 → 除以两边范数」；`A`/`B` 里的 NaN 不会被
    用到（`t.where(valid, …)` 在条件为 False 时取 0 分支，不传播 NaN），所以不做额外
    `nan_to_num`。`den > 0` 保护零方差截面（全同值时出 NaN），`cnt >= min_n` 过滤薄截面。
    """
    torch_mod = gpu.torch()
    nan = torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=A.device)
    zero = torch_mod.zeros((), dtype=torch_mod.float64, device=A.device)
    valid_count = valid.sum(dim=1)
    cn = valid_count.clamp(min=1).to(torch_mod.float64)
    Ac_all = torch_mod.where(valid, A.to(torch_mod.float64), zero)
    Bc_all = torch_mod.where(valid, B.to(torch_mod.float64), zero)
    meanA = _nansum0(Ac_all, cn)
    meanB = _nansum0(Bc_all, cn)
    Ac = torch_mod.where(valid, Ac_all - meanA[:, None], zero)
    Bc = torch_mod.where(valid, Bc_all - meanB[:, None], zero)
    numerator = torch_mod.einsum("ij,ij->i", Ac, Bc)
    denA = torch_mod.sqrt(torch_mod.einsum("ij,ij->i", Ac, Ac))
    denB = torch_mod.sqrt(torch_mod.einsum("ij,ij->i", Bc, Bc))
    den = denA * denB
    ic = torch_mod.where(den > 0, numerator / den, nan)
    return torch_mod.where(valid_count >= int(min_n), ic, nan), valid_count


def _ic_t(F: Any, R: Any, M: Any, min_n: int) -> Any:
    """**Spearman（Rank IC）**：`(T,N)` 因子/收益/掩码 → IC 序列（t 期因子 × t+1 期收益）。

    先对因子与收益各取 rank，再走公共相关核 —— 等价 `scipy.stats.spearmanr`。
    """
    torch_mod = gpu.torch()
    Fp, Rn, Mp = F[:-1], R[1:], M[:-1]
    valid = Mp & torch_mod.isfinite(Fp) & torch_mod.isfinite(Rn)
    return _ic_corr_t(_rank_axis1_t(Fp, valid), _rank_axis1_t(Rn, valid), valid, min_n)


def _ic_pearson_t(F: Any, R: Any, M: Any, min_n: int) -> Any:
    """**Pearson**：`(T,N)` 因子/收益/掩码 → IC 序列（原始值，不做 rank）。

    与 `_ic_t` 的唯一差别是「不取 rank」；切片、valid、样本下限、零方差保护完全相同，
    所以两口径可以直接逐期对比。
    """
    torch_mod = gpu.torch()
    Fp, Rn, Mp = F[:-1], R[1:], M[:-1]
    valid = Mp & torch_mod.isfinite(Fp) & torch_mod.isfinite(Rn)
    return _ic_corr_t(Fp, Rn, valid, min_n)


# --------------------------------------------------------------------------- #
# 二、对外接口（numpy in / numpy out）
# --------------------------------------------------------------------------- #
def _rank_axis1(values_tensor: Any, valid: Any) -> Any:
    """axis=1 average-rank（并列取平均），valid=False 的位置不参与、rank 置 NaN。

    GPU 实现（本文件张量层 `_rank_axis1_t`）：纯比较 + 整数 rank 值，
    在 3090 上 `(2855, 4227)` 实测 0.07s（含 H2D/D2H）vs numpy 逐日循环 0.25s。
    输出 float32（rank 值 1..N 及 0.5 步长在 float32 下无损，N ≪ 2^24），
    与旧 numpy 实现**逐位一致**（并列按连续相等段取平均；`NaN` 即便 `valid=True` 也按无效）。
    """
    with gpu.dev_ctx():
        out = _rank_axis1_t(gpu.to_dev(np.asarray(values_tensor, dtype="float32")),
                            gpu.to_dev(np.asarray(valid, dtype=bool)))
        return gpu.to_host(out)


def run_ic_vectorized(factor: Any, returns_panel: Any, mask: Any, min_n: Any=30, method: Any="spearman") -> Any:
    """截面 IC：一次算出整条 IC 序列，无逐期 Python 循环（**GPU 唯一实现**）。

    参数（与选股范围/时间粒度无关，纯数组）：
      factor : (T, N) float32/float64 因子面板
      ret    : (T, N) 收益面板（ret_t 为 t 期收益）
      mask   : (T, N) bool 当期池内掩码（True=参与截面）
      min_n  : 单期共同有效样本下限，低于则 IC 记为 NaN
      method : `"spearman"`（缺省，Rank IC）或 `"pearson"`（原始值线性相关）

    返回 (ic, n_valid)：
      ic      : (T-1,) float64，IC_t = corr(factor_t, ret_{t+1})，在 t 期池内且共同有效的位置上
      n_valid : (T-1,) int，每期共同有效样本数

    **两口径的有效集与切片对齐完全相同**（`F[:-1]` 对 `R[1:]`、同一 `valid`），
    因此可以直接逐期对比；差别只在「是否先取 rank」。

    数值口径与旧 scipy.spearmanr 逐日循环一致：
      - 有效集 = 池内 ∩ 因子非NaN ∩ 收益非NaN（即原 dropna 后取交集）
      - 并列用 average 法（与 scipy rankdata 同口径）
      - rank 阶段 float32（无损），Pearson 累加 float64（避免统计量漂移）
    """
    if method not in ("spearman", "pearson"):
        raise ValueError(f"[ic_engine] method 只支持 'spearman' / 'pearson'，收到 {method!r}")
    with gpu.dev_ctx():
        F = gpu.to_dev(np.asarray(factor, dtype="float32"))
        R = gpu.to_dev(np.asarray(returns_panel, dtype="float32"))
        M = gpu.to_dev(np.asarray(mask, dtype=bool))
        kernel = _ic_t if method == "spearman" else _ic_pearson_t
        ic, valid_count = kernel(F, R, M, int(min_n))
        return gpu.to_host(ic).astype("float64"), gpu.to_host(valid_count)


def significance_test(vals: Any, rule: Any, max_lag: Any=None) -> Any:
    """**判定用统计量与临界值**（按有效期数分档）→ dict。

    `rule` = `small_sample` 块（`n_cut` / `min_n` / `n_boot` / `block_len` / `seed`）
    加本步的**二分判据**（由配置 `step1_ic.t_alpha: {large_n, small_n}` 解析而来）：

      · `crit_large`  —— `n ≥ n_cut` 时用的 **t 临界值**（配置里的 `large_n`，当前 2.0）
      · `alpha_small` —— `n < n_cut` 时用的 **名义水平**（配置里的 `small_n`，当前 0.10）

    ⚠️ 两者单位不同（一个是临界值、一个是 p 阈值），配置键名仍叫 `t_alpha`，解析时已改名。

    | 分支 | 统计量 | 临界值 | p 值 |
    |---|---|---|---|
    | `n ≥ n_cut` | Newey–West t（`hac.nw_t`，书 p64–66 §2.4.3） | `crit_large`（配置常量） | 不产出（NaN） |
    | `n < n_cut` | **AR 残差块均值**（`mbb.block_mean_test`，不做 studentization） | 自助分布的 `1−α_small` 分位 | 自助双侧 p |

    为什么小样本换掉 NW-t：n≈11 时 HAC 的长程方差估不准，`N(0,1)` 临界值实测拒绝率
    8%~35%（ρ 越大越糟）；且统计量本身带标准误就离不开「方差估得准不准」这个问题。
    换成残差块均值后统计量与 IC 同量纲，临界值由同一条序列的自助分布给出。

    `method ∈ {"nw", "mbb", "degenerate"}`；退化返回全 NaN，调用方按 NaN 语义判**失败**。
    """
    vals = np.asarray(list(vals), dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    crit_large = float(rule["crit_large"])
    alpha_small = float(rule["alpha_small"])
    n_cut = int(rule["n_cut"])
    min_n = int(rule["min_n"])
    nan = float("nan")
    if n >= n_cut:
        return {"stat": float(nw_t(vals, max_lag=max_lag)),
                "crit": crit_large,
                "p_boot": nan, "ci_lo": nan, "ci_hi": nan,
                "method": "nw", "block_len": 0, "sens": {}, "l_robust": False}
    if n < min_n:
        return {"stat": nan, "crit": nan, "p_boot": nan, "ci_lo": nan, "ci_hi": nan,
                "method": "degenerate", "block_len": 0, "sens": {}, "l_robust": False}
    return block_mean_test(vals, alpha=alpha_small, n_boot=int(rule["n_boot"]),
                           block_len=int(rule["block_len"]), seed=int(rule["seed"]),
                           min_n=min_n)


def summarize_values(vals: Any, name: Any, max_lag: Any=None,
                     small_sample: Any=None) -> Any:
    """IC 序列（可含 NaN 的一维数组/列表）→ 统计量 dict。**IC 统计的唯一实现**。

    口径：n = 有效（非 NaN）期数；ic_t = 普通 t 值；ic_t_nw = Newey-West 调整 t 值
    （`max_lag=None` = 由 `nw_lag_auto(n)` 按书中式(2.65) 现算）；
    icir = mean/std（ddof=1）；ic_pos_ratio = IC>0 的占比。

    **判定口径**（2026-11-18 换口径）：`small_sample` 给了（含 `crit_large` / `alpha_small` / `n_cut` /
    `min_n` / `n_boot` / `block_len` / `seed`）就额外产出下面这些键：

      · `ic_stat_hac` —— 判定统计量：`n ≥ n_cut` 为 NW-t（无量纲），
        `n < n_cut` 为**AR 残差块均值**（IC 单位，不做 studentization）；
      · `stat_crit`   —— 与它配套的临界值（正态分位 / 自助分位，与统计量同量纲）；
      · `p_boot`      —— 自助双侧 p（仅小样本分支；大样本分支为 NaN）；
      · `ci_lo` / `ci_hi` —— `stat ∓ stat_crit`（无 studentization 的百分位反演）；
      · `stat_method` —— `nw` / `mbb` / `degenerate`；
      · `stat_l2` / `stat_l3` / `stat_l4` —— 块长敏感性：l=2/3/4 各自的自助 p（诊断用）；
      · `l_robust`    —— 上述块长与默认块长的判定是否一致（诊断用，不进判定）。

    `ic_t_nw` **口径不变**，仍是「全样本 NW-t」，只作诊断与旧结论复核（分段稳定性、
    合成因子统计、线上 IC 监控读的都是它）。`small_sample=None` 时三键记 NaN/`none`。
    """
    vals = np.asarray(list(vals), dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    if n == 0:
        # 键必须齐全：下游（`composite.build_composite` 的 compare 表、
        # `screen_stage` 的 fail_on 汇总）会直接索引 `icir` / `ic_mean`，
        # 早期只返回 {factor_id, n} 会让「样本不足」直接炸成 KeyError。
        nan = float("nan")
        return {"factor_id": name, "n": 0, "ic_mean": nan, "ic_std": nan,
                "ic_t": nan, "ic_t_nw": nan, "icir": nan, "ic_pos_ratio": nan,
                "ic_stat_hac": nan, "stat_crit": nan, "p_boot": nan,
                "ci_lo": nan, "ci_hi": nan, "stat_method": "none",
                "stat_l2": nan, "stat_l3": nan, "stat_l4": nan,
                "l_robust": False}
    mean = vals.mean()
    std = vals.std(ddof=1)
    torch_mod = mean / (std / np.sqrt(n)) if std > 0 else float("nan")
    icir = mean / std if std > 0 else float("nan")
    nan = float("nan")
    if small_sample is None:
        sig = {"stat": nan, "crit": nan, "p_boot": nan, "ci_lo": nan, "ci_hi": nan,
               "method": "none", "sens": {}, "l_robust": False}
    else:
        sig = significance_test(vals, rule=small_sample, max_lag=max_lag)
    sens = sig.get("sens") or {}
    return {
        "factor_id": name,
        "n": int(n),
        "ic_mean": round(float(mean), 6),
        "ic_std": round(float(std), 6),
        "ic_t": round(float(torch_mod), 3),
        "ic_t_nw": round(float(nw_t(vals, max_lag=max_lag)), 3),
        # 判定用统计量与临界值：**保留 6 位**——小样本分支是 IC 单位（0.0x 量级），
        # 3 位会把临界值四舍五入到 0.02 这种粗粒度，直接改判定。
        "ic_stat_hac": round(float(sig["stat"]), 6),
        "stat_crit": round(float(sig["crit"]), 6),
        "p_boot": round(float(sig["p_boot"]), 4),
        "ci_lo": round(float(sig["ci_lo"]), 6),
        "ci_hi": round(float(sig["ci_hi"]), 6),
        "stat_method": sig["method"],
        "stat_l2": round(float(sens.get(2, nan)), 4),
        "stat_l3": round(float(sens.get(3, nan)), 4),
        "stat_l4": round(float(sens.get(4, nan)), 4),
        "l_robust": bool(sig["l_robust"]),
        "icir": round(float(icir), 3),
        "ic_pos_ratio": round(float((vals > 0).mean()), 4),
    }


def summarize(series: Any, name: Any, max_lag: Any=None) -> Any:
    """[(date, ic), ...] → 统计量 dict（委托 summarize_values，唯一实现）。"""
    return summarize_values([value for _, value in series], name, max_lag=max_lag)


def split_series(series: Any, segments: Any) -> Any:
    """按时间区间切分 IC 序列（左闭右闭 [start, end]）。

    series   : [(date, ic), ...]，date 为 YYYYMMDD 字符串（升序）
    segments : {段名: (start, end)}，start/end 为 YYYYMMDD 字符串或 None（该侧无界）
    返回     : {段名: [(date, ic), ...]}（保持原升序）
    """
    out = {}
    for name, (start_day, end_day) in segments.items():
        out[name] = [
            (dim_index, value) for dim_index, value in series
            if (start_day is None or dim_index >= start_day) and (end_day is None or dim_index <= end_day)
        ]
    return out


def summarize_segments(series: Any, segments: Any, name: Any="") -> Any:
    """分段汇总 IC 统计：返回 {段名: summarize(该段)}，空段含 n=0。"""
    return {seg: summarize(sub, name) for seg, sub in split_series(series, segments).items()}


def walk_forward(series: Any, train_days: Any=756, test_days: Any=252, step: Any=None, name: Any="") -> Any:
    """滚动样本外（walk-forward）：固定 train/test 交易日窗口逐段前移。

    train_days / test_days : 交易日数（series 元素数），默认 3 年 / 1 年
    step                   : 滚动步长（交易日数），默认 = test_days
    返回                   : list of dict，每项含 train/test 起止日期与 test 段 summarize
    """
    step = step or test_days
    n = len(series)
    results = []
    i = 0
    while i + train_days + test_days <= n:
        train_seg = series[i:i + train_days]
        test_seg = series[i + train_days:i + train_days + test_days]
        results.append({
            "train_start": train_seg[0][0],
            "train_end": train_seg[-1][0],
            "test_start": test_seg[0][0],
            "test_end": test_seg[-1][0],
            "summary": summarize(test_seg, name),
        })
        i += step
    return results
