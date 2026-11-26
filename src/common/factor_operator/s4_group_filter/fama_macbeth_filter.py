# -*- coding: utf-8 -*-
"""common.factor_operator.s4_group_filter.fama_macbeth_filter：**Fama–MacBeth 筛选**（group_filter 第 3 步 / 最后一步）——中立层。

2026-11-04 由 `equity_selection.multifactor.s4_group_filter.fama_macbeth_select` 上提（用户决议：
选股截面与择时时序共用同一份残差正交实现）。选股侧原模块保留薄转发，唯一实现是这里。
**2026-11-16 用户决议：判据由「残差增量 ICIR」整条替换为书中的 Fama–MacBeth 多元截面回归。**

为什么用 FMB：增量筛选要回答的是「控制住已选因子之后，新因子还能不能解释截面收益」。
书中 p296 §7.1.3 的做法正是把「已有变量 + 新变量」放进同一次截面回归，「如果新的预测
变量的回归系数非常显著，那么它就是一个好的预测变量」；p82 式(2.92)–(2.94) 给出数学
等价：多元回归中某变量的系数 = 它对其他变量正交化后残差对 y 的投影系数，所以「系数
显著」与「残差仍有增量解释力」是同一件事。t 值门槛取 p231（Chordia et al. 2020）
对 FMB 的建议 3.4（时序回归分支为 3.8）。

本模块的口径（**它就是 `s4_group_filter` 的第 3 步 / 最后一步**，不是独立阶段）：

**2026-11-20 用户决议：由「单起点 + 逐轮贪婪增量」改为「联合检验 + 反向淘汰」。**
原因：旧构造里起点 = 候选内层 |ICIR| 最大者，**起点自身必须过 `min_inc_t`，不过就整折返回
空集且不会换起点重试**；36 个月折窗上实测起点 |NW-t| 常落在 2.2~2.9，于是 5 折里 3 折「零通过」。
新口径（用户原话「应该是多个通过筛选的因子共同确认是否非零」）：

  · **一轮 = 一次联合回归**：把当前候选集 `S` 的**全部因子同时**放进同一组逐期截面回归
    `R_{i,t+h} = λ0 + Σ_{j∈S} λj x_{j,i,t} + ε`，得到每个 j 的 λ 序列（`period_lambda_joint`）；
  · 判据（三者同时满足才「达标」）：
      ① `|NW-t(λj)| ≥ min_inc_t`（p231，Chordia et al. 2020 对 FMB 的建议值）；
      ② 方向稳定：λ 序列分段后，显著反号段占比 ≤ `seg_reverse_ratio_max`、
         显著同向段数 ≥ `min_effective_segs`（p296 §7.1.3 的「时段一致性」）；
      ③ 残差弥散度 ≥ `min_resid_ratio`：联合模型里 = `1/sqrt(VIF_j)`，即该因子对其余因子
         正交后的残差 sd / 原 sd；接近 0 说明被组内其他因子线性解释到不可识别；
  · **反向淘汰自洽**：只要 `S` 里还有不达标者，就剔除 **|NW-t| 最小者**
    （并列按 |λ| 升序、再按 id 升序，保证确定性）后**重新联合回归**，
    直到全员达标（`stop_reason="全员达标"`）或淘汰至空（`stop_reason="淘汰至空…"`）。
    为什么要重估：剔掉一个噪声项会改变其余因子 λ 的标准误，一次联合回归的 t 不等于
    最终模型的 t；
  · `max_factors` 语义 = **达标集的上限**：`null` = 全部保留；正整数 = 按 |NW-t| 降序取前 N
    （`stop_reason="达 max_factors=N"`）。

混频（**每期可用集不同**）：季频因子（财报类）在 3 年折窗内只有 ~10 期观测，若要求「当期
任一因子缺失就剔行」，整组可用期数会被压到 ~10 < `min_n`。因此 `period_lambda_joint`
**每期只用当期可用的那部分因子**建解释集、每期用「当期解释集全列非 NaN 的股票」作样本，
未参与的格点留 NaN；每个因子只在**自己有观测的期**上算 NW-t 与分段稳定性。
代价：各期解释集不同（每期都是「当期全部可用因子」的共同控制），报告口径里必须写明。

z-score 口径与 `panel_ops.zscore_rows` 一致（skipna、ddof=1、std=0 整行置 0），
本文件是 ndarray 热路径实现，数值一致性由 `test/equity_selection/multifactor/test_fama_macbeth_select.py` 断言（避免两份口径分叉）。

用法（调试/自检，正常由 `s3_single_filter/screen_pipeline.py` 调用）：

    python test/equity_selection/multifactor/test_fama_macbeth_select.py
"""
from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from common.factor_operator.ic_engine import summarize_values
from common.util import gpu

#: FMB 批量块大小（候选数）。
#: 一批 `(T,N,C)` float64 在 T≈2800、N≈1400 时约 31MB×C；取 8 让峰值 ≈ 250MB，
#: 与「同时驻留一个因子面板」的峰值同量级。调大提速但吃内存。
#: ⚠️ 块大小**同时决定结果**（`_project_out` 的有效行 = 块内全部候选都非 NaN），
#: 所以它既是内存旋钮也是口径旋钮——改它必须重跑对照，不能当纯性能参数用。
RESID_BATCH = 8


# --------------------------------------------------------------------------- #
# 一、逐日截面算子（ndarray 热路径）
# --------------------------------------------------------------------------- #
#: 逐日回归的按天切块大小：`(chunk, N, k)` float64 峰值 ≈ 250MB @N=4227/k=28，
#: 24GB 卡上安全；`(T,N,k)` 一次算要 2.7GB，必须切。
DAY_CHUNK = 256


# --------------------------------------------------------------------------- #
# 一、张量层（GPU 实现；numpy 接口在下一节）
# --------------------------------------------------------------------------- #
def _zscore_masked_t(panel_values: Any, mask: Any, min_n: int = 1,
                     fill_zero: Optional[bool] = None) -> Any:
    """池内逐日截面 z-score（skipna、ddof=1、std=0 整行置 0）。"""
    torch_mod = gpu.torch()
    panel_values = panel_values.to(torch_mod.float64)
    value = torch_mod.where(mask & torch_mod.isfinite(panel_values), panel_values, torch_mod.tensor(float("nan"), dtype=torch_mod.float64,
                                                  device=panel_values.device))
    fin = torch_mod.isfinite(value)
    n = fin.sum(dim=1, keepdim=True)
    safe = n.clamp(min=1)
    mu = torch_mod.where(fin, value, torch_mod.zeros((), dtype=torch_mod.float64, device=panel_values.device)).sum(
        dim=1, keepdim=True) / safe
    deviation = torch_mod.where(fin, value - mu, torch_mod.zeros((), dtype=torch_mod.float64, device=panel_values.device))
    var = (deviation * deviation).sum(dim=1, keepdim=True) / torch_mod.clamp(n - 1, min=1)
    sd = torch_mod.sqrt(var)
    thr = max(int(min_n), 1)
    ok = (sd[:, 0] > 0) & (n[:, 0] >= thr)
    out = torch_mod.where(ok[:, None], deviation / sd, torch_mod.zeros((), dtype=torch_mod.float64, device=panel_values.device))
    out = torch_mod.where((n[:, 0] < thr)[:, None],
                  torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=panel_values.device), out)
    if fill_zero:
        out = torch_mod.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _residualize_t(factor_values: Any, control_values: Any, mask: Any,
                   min_n: int = 30) -> Any:
    """逐日截面一元回归取残差（float64）。"""
    torch_mod = gpu.torch()
    factor_values = factor_values.to(torch_mod.float64)
    control_values = control_values.to(torch_mod.float64)
    valid = mask & torch_mod.isfinite(factor_values) & torch_mod.isfinite(control_values)
    n = valid.sum(dim=1, keepdim=True)
    safe = n.clamp(min=1).to(torch_mod.float64)
    zero = torch_mod.zeros((), dtype=torch_mod.float64, device=factor_values.device)
    target_series = torch_mod.where(valid, factor_values, zero)
    control_series = torch_mod.where(valid, control_values, zero)
    ym = target_series.sum(dim=1, keepdim=True) / safe
    sm = control_series.sum(dim=1, keepdim=True) / safe
    dy = torch_mod.where(valid, target_series - ym, zero)
    ds = torch_mod.where(valid, control_series - sm, zero)
    cov = (dy * ds).sum(dim=1, keepdim=True)
    var = (ds * ds).sum(dim=1, keepdim=True)
    beta = torch_mod.where(var > 0, cov / var, zero)
    out = dy - beta * ds
    out = torch_mod.where(n < max(int(min_n), 1),
                  torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=factor_values.device), out)
    return out


def _project_out(Y: Any, X: Any, mask: Any, min_n_c: int) -> Any:
    """把 `Y (Tc,N,C)` 的每一列对 `X (Tc,N,k)` 的列空间投影后取残差。

    用**掩码正规方程 + pinv** 替代逐日 QR：`resid = Y − X·(XᵀX)⁺XᵀY`。
    对满秩 X，两者残差相同（都是对 col(X) 的正交投影）；秩亏时 `pinv` 给最小范数解，
    残差仍然定义良好（与原实现 `rcond` 兜底的语义一致）。
    有效行 = 掩码内且 X 与 Y **全部**列都非 NaN（与原批量版同口径）。
    """
    torch_mod = gpu.torch()
    slice_count = X.shape[2]
    ok = mask & torch_mod.isfinite(Y).all(dim=2) & torch_mod.isfinite(X).all(dim=2)
    okf = ok.to(torch_mod.float64)
    n = okf.sum(dim=1, keepdim=True)
    safe = n.clamp(min=1)
    zero = torch_mod.zeros((), dtype=torch_mod.float64, device=Y.device)
    m3 = ok[:, :, None]
    # 先掩码再**去均值后再次掩码**：无效行在去均值后会变成 `-mean`（非 0），
    # 不重新归零就会混进 `XᵀX / XᵀY`（实测会把相关阵抬高 1.2，残差全错）。
    Xc = (torch_mod.where(m3, X, zero) - torch_mod.where(m3, X, zero).sum(dim=1, keepdim=True)
          / safe[:, :, None]) * okf[:, :, None]
    Yc = (torch_mod.where(m3, Y, zero) - torch_mod.where(m3, Y, zero).sum(dim=1, keepdim=True)
          / safe[:, :, None]) * okf[:, :, None]
    XtX = torch_mod.einsum("tnk,tnl->tkl", Xc, Xc)
    XtY = torch_mod.einsum("tnk,tnc->tkc", Xc, Yc)
    beta = torch_mod.linalg.pinv(XtX) @ XtY                          # (T,k,C)
    fit = torch_mod.einsum("tnk,tkc->tnc", Xc, beta)
    out = Yc - fit
    nan = torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=Y.device)
    bad = (n[:, 0] < max(int(min_n_c), slice_count + 1))[:, None, None] | ~ok[:, :, None]
    return torch_mod.where(bad, nan, out)


def _row_sd_t(panel_values: Any, mask: Any) -> Any:
    """逐日截面标准差（只用池内有效值）；有效样本 < 2 记 NaN。"""
    torch_mod = gpu.torch()
    value = torch_mod.where(mask & torch_mod.isfinite(panel_values), panel_values, torch_mod.tensor(float("nan"), dtype=torch_mod.float64,
                                                  device=panel_values.device))
    fin = torch_mod.isfinite(value)
    n = fin.sum(dim=1)
    safe = n.clamp(min=1).to(torch_mod.float64)
    mu = torch_mod.where(fin, value, torch_mod.zeros((), dtype=torch_mod.float64, device=panel_values.device)).sum(dim=1) / safe
    deviation = torch_mod.where(fin, value - mu[:, None], torch_mod.zeros((), dtype=torch_mod.float64, device=panel_values.device))
    sd = torch_mod.sqrt((deviation * deviation).sum(dim=1) / torch_mod.clamp(n - 1, min=1).to(torch_mod.float64))
    return torch_mod.where(n >= 2, sd, torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=panel_values.device))


def _demean_masked_t(panel_values: Any, mask: Any, min_n: int = 3) -> Any:
    """池内逐期去均值（= 无控制变量时的「对截距投影」，FMB 的 λ0 已扣掉）。"""
    torch_mod = gpu.torch()
    ok = mask[:, :, None] & torch_mod.isfinite(panel_values)
    okf = ok.to(torch_mod.float64)
    n = okf.sum(dim=1, keepdim=True)
    zero = torch_mod.zeros((), dtype=torch_mod.float64, device=panel_values.device)
    filled = torch_mod.where(ok, panel_values, zero)
    out = (filled - filled.sum(dim=1, keepdim=True) / n.clamp(min=1)) * okf
    nan = torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=panel_values.device)
    bad = (n[:, :, 0] < max(int(min_n), 3))[:, :, None] | ~ok
    return torch_mod.where(bad, nan, out)


def _period_lambda_t(resid_c: Any, resid_y: Any, mask: Any, min_n: int = 30) -> Any:
    """逐期 FMB 系数 `λ_t = Σ(r_c·r_y) / Σ(r_c²)`（掩码内），返回 `(T, C)`。

    `r_c` / `r_y` 是候选与收益**对控制集投影后**的残差（`_project_out` 输出，已去均值）。
    有效行 = 池内且两侧残差都非 NaN；期数不足 `min_n` 或 `Σ(r_c²)=0`（候选被控制集完全
    解释）时该期记 NaN —— 后者同时由 `min_resid_ratio` 护栏在上层拦截。
    """
    torch_mod = gpu.torch()
    ok = (mask[:, :, None] & torch_mod.isfinite(resid_c)
          & torch_mod.isfinite(resid_y)[:, :, None])
    okf = ok.to(torch_mod.float64)
    n = okf.sum(dim=1)
    zero = torch_mod.zeros((), dtype=torch_mod.float64, device=resid_c.device)
    rc = torch_mod.where(ok, resid_c, zero)
    ry = torch_mod.where(ok, resid_y[:, :, None], zero)
    cov = (rc * ry).sum(dim=1)
    var = (rc * rc).sum(dim=1)
    lam = torch_mod.where(var > 0, cov / torch_mod.clamp(var, min=1e-300), zero)
    nan = torch_mod.tensor(float("nan"), dtype=torch_mod.float64, device=resid_c.device)
    bad = (n < max(int(min_n), 3)) | (var <= 0)
    return torch_mod.where(bad, nan, lam)


# 二、逐日截面算子（numpy in / numpy out）
# --------------------------------------------------------------------------- #
def zscore_masked(panel_values: Any, mask: Any, min_n: int = 1,
                  fill_zero: Optional[bool] = None) -> np.ndarray:
    """池内逐日截面 z-score（**GPU 实现**）。

    x     : (T, N) 面板（float32/float64）
    mask  : (T, N) bool，True=当日池内（只有池内参与均值/标准差）
    min_n : 当日有效样本下限，低于则该整行置 NaN
    fill_zero: None=保持 NaN（残差回归要用有效集）；True=NaN 填 0（合成累加要用）

    口径与 `panel_ops.zscore_rows(df, fill_zero, ddof=1)` 一致（skipna、ddof=1、std=0 整行置 0），
    数值一致性由 `test/equity_selection/multifactor/test_incremental_select.py` 断言（float64 累加顺序变 → allclose 1e-5）。
    """
    with gpu.dev_ctx():
        out = _zscore_masked_t(gpu.to_dev(np.asarray(panel_values, dtype="float64")),
                               gpu.to_dev(np.asarray(mask, dtype=bool)),
                               int(min_n), fill_zero)
        return gpu.to_host(out)


def residualize(factor: np.ndarray, control: np.ndarray, mask: np.ndarray,
                min_n: int = 30) -> np.ndarray:
    """逐日截面一元回归取残差（**GPU 实现**）：R = (F − F̄) − b·(S − S̄)。

    有效集 = 池内 ∩ F 非 NaN ∩ S 非 NaN；有效样本 < min_n 的交易日整行置 NaN。
    `S̄/F̄` 按当日有效集计算，因此残差天然去均值（与带截距的 OLS 等价）。
    """
    with gpu.dev_ctx():
        out = _residualize_t(gpu.to_dev(np.asarray(factor, dtype="float64")),
                             gpu.to_dev(np.asarray(control, dtype="float64")),
                             gpu.to_dev(np.asarray(mask, dtype=bool)), int(min_n))
        return gpu.to_host(out)


def residualize_multi(factor: np.ndarray, controls: Sequence[np.ndarray],
                      mask: np.ndarray, min_n: int = 30) -> np.ndarray:
    """逐日截面**多元**回归取残差（**GPU 实现**）：R = F − X·β，X = [z_1 … z_k]。

    与 `residualize`（对**一个**合成分做一元回归）的区别：一元只控制「合成分方向」，
    多元能控制每个老因子的**独立**贡献（用户口径「新因子对老因子回归、取残差」即此处）。

    实现：control 矩阵按天切块（`DAY_CHUNK`）后**批量**求 `XᵀX`/`XᵀY` 再 `pinv` 求解，
    替代原来的逐日 QR。满秩时两者残差相同（都是对 col(X) 的正交投影），秩亏走最小范数解
    （与原 `rcond` 兜底语义一致）；实测真实面板差 1e-15 量级。
    """
    if not controls:
        return np.asarray(factor, dtype="float64").copy()
    with gpu.dev_ctx():
        F = gpu.to_dev(np.asarray(factor, dtype="float64"))
        M = gpu.to_dev(np.asarray(mask, dtype=bool))
        cs = [gpu.to_dev(np.asarray(control_panel, dtype="float64")) for control_panel in controls]
        T, N = F.shape
        out = np.empty((T, N), dtype="float64")
        torch_mod = gpu.torch()
        for i in range(0, T, DAY_CHUNK):
            j = min(i + DAY_CHUNK, T)
            X = torch_mod.stack([control_panel[i:j] for control_panel in cs], dim=2)
            R = _project_out(F[i:j, :, None], X, M[i:j], min_n)
            out[i:j] = gpu.to_host(R[:, :, 0])
        return out


def residualize_multi_batch(Y: np.ndarray, controls: Sequence[np.ndarray],
                            mask: np.ndarray, min_n: int = 30) -> np.ndarray:
    """`residualize_multi` 的批量版（**GPU 实现**）：`Y` → `(T, N, C)`，一次投影覆盖 C 个候选。

    有效行要求「全部候选列都非 NaN」（与原实现同口径，块划分仍是口径的一部分）。
    调用方按 `RESID_BATCH` 切块；整块在卡上算完，只把统计量搬回 CPU。
    """
    if not controls:
        return np.array(Y, dtype="float64", copy=True)
    with gpu.dev_ctx():
        Yd = gpu.to_dev(np.asarray(Y, dtype="float64"))
        Md = gpu.to_dev(np.asarray(mask, dtype=bool))
        cs = [gpu.to_dev(np.asarray(control_panel, dtype="float64")) for control_panel in controls]
        T = Yd.shape[0]
        out = np.empty(Yd.shape, dtype="float64")
        torch_mod = gpu.torch()
        for i in range(0, T, DAY_CHUNK):
            j = min(i + DAY_CHUNK, T)
            X = torch_mod.stack([control_panel[i:j] for control_panel in cs], dim=2)
            R = _project_out(Yd[i:j], X, Md[i:j], min_n)
            out[i:j] = gpu.to_host(R)
        return out


def _row_sd(panel_values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """逐日截面标准差（**GPU 实现**，只用池内有效值）；当日有效样本 < 2 记为 NaN。"""
    with gpu.dev_ctx():
        return gpu.to_host(_row_sd_t(gpu.to_dev(np.asarray(panel_values, dtype="float64")),
                                     gpu.to_dev(np.asarray(mask, dtype=bool))))


def residual_dispersion_ratio(residual: np.ndarray, factor: np.ndarray,
                              mask: np.ndarray) -> float:
    """残差弥散度（**GPU 实现**）：残差截面 sd / 原因子截面 sd 的**中位数**。

    用途：拦截「与已选合成分几乎完全共线」的候选。这类因子正交后残差只剩 float 舍入
    噪声，rank IC 会变成纯随机数（可能弹出假的 |ICIR|），必须在算 IC 之前识别出来。
    """
    with gpu.dev_ctx():
        R = gpu.to_dev(np.asarray(residual, dtype="float64"))
        F = gpu.to_dev(np.asarray(factor, dtype="float64"))
        M = gpu.to_dev(np.asarray(mask, dtype=bool))
        sd_r = _row_sd_t(R, M)
        sd_f = _row_sd_t(F, M)
        torch_mod = gpu.torch()
        ok = torch_mod.isfinite(sd_r) & torch_mod.isfinite(sd_f) & (sd_f > 0)
        if not bool(ok.any()):
            return 0.0
        return float(gpu.to_host(torch_mod.median(sd_r[ok] / sd_f[ok])))


def period_lambda_batch(candidates: np.ndarray, returns: np.ndarray,
                        controls: Sequence[np.ndarray], mask: np.ndarray,
                        min_n: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """批量 FWL：候选 `(T,N,C)` + 收益 `(T,N)` 一起对控制集投影，逐期求 λ。

    返回 `(lam (T,C), ratios (C,))`：
      · `lam`    = 逐期 FMB 系数 λ_t；
      · `ratios` = 候选对控制集正交后的残差弥散度（残差截面 sd / 原始 sd 的期中位数），
                   由同一次投影顺带算出，供 `min_resid_ratio` 护栏使用（不额外读盘/投影）。

    这是 FMB 的**唯一数值入口**：一次性把候选与收益投影到「已选因子张成的空间」之外，
    再逐期做一维斜率，等价于每期解一次含 K+1 个解释变量的多元回归（书 p82 式 2.93），
    但不需要为每个候选单独构造设计矩阵与 pinv。

    **有效行口径**：`_project_out` 要求「掩码内且 X 与 Y 的全部列都非 NaN」——块内任一
    候选缺失会剔除该行（与旧残差批量版同口径，块划分因此是口径的一部分，`RESID_BATCH`
    不能当纯性能旋钮）。无控制变量（首轮）时退化为逐期去均值（只扣截距）。
    """
    C = int(np.asarray(candidates).shape[2])
    Y = np.concatenate([np.asarray(candidates, dtype="float64"),
                        np.asarray(returns, dtype="float64")[:, :, None]], axis=2)
    T = Y.shape[0]
    lam_out = np.empty((T, C), dtype="float64")
    ratios = np.zeros(C, dtype="float64")
    with gpu.dev_ctx():
        Yd = gpu.to_dev(Y)
        Md = gpu.to_dev(np.asarray(mask, dtype=bool))
        cs = [gpu.to_dev(np.asarray(control_panel, dtype="float64")) for control_panel in controls]
        torch_mod = gpu.torch()
        # 原始候选的截面 sd（分母）一次算完；分子随块内的残差算
        sd_f = _row_sd_t(Yd[:, :, :-1], Md[:, :, None])          # (T,C)
        sd_r = torch_mod.full((T, C), float("nan"), dtype=torch_mod.float64,
                              device=Yd.device)
        for i in range(0, T, DAY_CHUNK):
            j = min(i + DAY_CHUNK, T)
            if cs:
                X = torch_mod.stack([control_panel[i:j] for control_panel in cs], dim=2)
                R = _project_out(Yd[i:j], X, Md[i:j], min_n)
            else:
                R = _demean_masked_t(Yd[i:j], Md[i:j], min_n)
            rc = R[:, :, :-1]
            lam_out[i:j] = gpu.to_host(_period_lambda_t(rc, R[:, :, -1], Md[i:j], min_n))
            sd_r[i:j] = _row_sd_t(rc, Md[i:j][:, :, None])
        ok = torch_mod.isfinite(sd_r) & torch_mod.isfinite(sd_f) & (sd_f > 0)
        for combo_index in range(C):
            picked = sd_r[:, combo_index][ok[:, combo_index]] / sd_f[:, combo_index][ok[:, combo_index]]
            ratios[combo_index] = (float(gpu.to_host(torch_mod.median(picked)))
                         if int(picked.numel()) else 0.0)
    return lam_out, ratios


def lambda_stats(vals: Any, name: Any = "lambda", max_lag: Any = None) -> dict[str, Any]:
    """λ 时序 → 统计量（均值 / t / NW-t / IR / 正比例）。复用 `summarize_values` 的唯一实现。

    键名按 λ 语义重命名（`ic_*` → `lambda_*`），数值口径（NW 自动定阶、ddof=1）与第 1 步
    IC 统计完全同源，避免两条序列各算一套标准误。
    """
    base = summarize_values(vals, name, max_lag=max_lag)
    return {
        "factor_id": name,
        "n": base["n"],
        "lambda_mean": base["ic_mean"],
        "lambda_std": base["ic_std"],
        "lambda_t": base["ic_t"],
        "lambda_t_nw": base["ic_t_nw"],
        "lambda_ir": base["icir"],
        "lambda_pos_ratio": base["ic_pos_ratio"],
    }


def _segment_stability(ic: np.ndarray, seg_rows: Sequence[Any],
                       min_seg_rows: int, nw_t: float,
                       max_lag: Any = None) -> dict[str, Any]:
    """**增量残差 IC 的分段方向稳定性**（2026-11-11 用户决议）。

    把 IC 序列按**固定长度、不重叠**切成段（不依赖日历年，训练段短也能用），逐段算
    IC 均值与 Newey-West t，产出四个读数：

      · `n_tested`  被检验的段数（段内有效 IC 期数 ≥ `min_seg_rows` 的段才算数）；
      · `n_rev`     **显著反号**段数（段内均值与全段方向相反 **且** |NW-t| ≥ `nw_t`）；
      · `n_sig`     显著同向段数（|NW-t| ≥ `nw_t` **且**与全段同向）；
      · `rev_ratio` 反号占比 = n_rev / n_tested（无段被检验时为 None）。

    语义边界（就是用户原话的落地）：
      · **允许一段时间弱** —— 不显著段只记「不显著」，**既不淘汰、也不计入反号**
        （弱段的符号本身就是噪声，把它算成「反向」会把「允许弱」这一半直接废掉）；
      · **必须一段时间有效** —— 由调用方要求 `n_sig >= min_effective_segs`；
      · **不许正反翻转** —— 由调用方要求 `rev_ratio <= seg_reverse_ratio_max`。

    为什么不在这里直接判「通过/不通过」：阈值属于配置（按频率档给），本函数只负责
    「如实数清楚」，判定留在 `incremental_select` 的聚合层，便于把读数原样落盘。
    全段均值不可定（全 NaN / 恰好为 0）时返回全 0 读数 → 调用方视为「判据不生效」。
    """
    vals = np.asarray(ic, dtype="float64").reshape(-1)
    seg = max(int(seg_rows or 0), 1)
    out = {"seg_rows": int(seg), "n_seg": 0, "n_tested": 0, "n_rev": 0, "n_sig": 0,
           "rev_ratio": None}
    fin = vals[np.isfinite(vals)]
    if fin.size == 0:
        return out
    full_mean = float(fin.mean())
    if not np.isfinite(full_mean) or full_mean == 0.0:
        # 全段方向定不下来（IC 恰好抵消成 0）→ 没有「反号」这个概念，判据不生效
        return out
    sgn = 1.0 if full_mean > 0 else -1.0
    n_seg = int(np.ceil(len(vals) / seg))
    out["n_seg"] = n_seg
    need = max(int(min_seg_rows or 0), 2)
    n_tested = n_rev = n_sig = 0
    for i in range(n_seg):
        part = vals[i * seg:(i + 1) * seg]
        if int(np.isfinite(part).sum()) < need:
            # 段内样本不足 → 跳过：既不当作反号证据，也不算有效段
            continue
        n_tested += 1
        st = summarize_values(part, "seg", max_lag=None if max_lag is None else int(max_lag))
        ic_mean_value = float(st["ic_mean"])
        if not np.isfinite(ic_mean_value) or ic_mean_value == 0.0:
            continue
        nw_t_value = st["ic_t_nw"]
        sig = bool(np.isfinite(nw_t_value) and abs(float(nw_t_value)) >= float(nw_t))
        if (1.0 if ic_mean_value > 0 else -1.0) != sgn:
            # 只有**显著反向**才算「一段正向一段反向」；微弱反号 = 弱段（噪声），
            # 不计入反号（否则「允许一段时间弱」与「反号占比 0」在数学上互相矛盾）。
            if sig:
                n_rev += 1
            continue
        if sig:
            n_sig += 1
    out.update({"n_tested": int(n_tested), "n_rev": int(n_rev), "n_sig": int(n_sig),
                "rev_ratio": (float(n_rev) / n_tested) if n_tested else None})
    return out


def _panel_of(panels: Mapping[str, np.ndarray], fid: str) -> np.ndarray:
    """取因子面板：`panels` 可以是 dict（自检/小样本）或 callable（编排层惰性读盘）。

    惰性读盘的意义：50 个候选 × (2856 天 × 池并集 1400 列) × float32 ≈ 800MB，
    全部驻留会顶爆内存；每轮只取当前候选、用完即弃，内存峰值 = 一个因子。
    """
    return panels[fid] if isinstance(panels, dict) else panels(fid)

# --------------------------------------------------------------------------- #
# 三、联合截面回归（`period_lambda_joint`）
# --------------------------------------------------------------------------- #
def period_lambda_joint(panels_stack: np.ndarray, returns: np.ndarray,
                        mask: np.ndarray, min_n: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """**联合截面回归**：每期把「当期可用的全部因子」同时放进一组含截距的 OLS。

    这是 2026-11-20「多个因子共同确认是否非零」的数值核心（替代 FWL 逐个投影）：
    一次解出 `λj_t`（j = 当期解释集），因此每个 λ 都是「控制住当期其余全部因子后」的
    偏回归系数——这正是 Fama–MacBeth 多元回归的含义（书 p296 §7.1.3、p82 式 2.92–2.94）。

    参数
    ----
    panels_stack
        `(T, N, K)` 因子面板（已预处理、与 `returns`/`mask` 同轴）。
    returns
        `(T, N)` **主档 forward 收益**（调用方已上移一行对齐 `F[t] → R[t+1]`）。
    mask
        `(T, N)` 池掩码。
    min_n
        单期最少有效股票数；不足则该期整行 NaN（不参与任何因子的 NW 统计）。

    口径（**每期解释集可以不同**，混频因子的关键）
    ----------------------------------------------
    * 当期解释集 `A_t` = 掩码内有效样本 ≥ `min_n` 的因子列；
    * 当期样本 = 掩码内 ∧ `A_t` 全列非 NaN ∧ 收益非 NaN 的股票，样本数 < `min_n` 则跳过；
    * 未参与的 `(t, j)` 在 λ 矩阵里留 NaN，调用方按列各自统计（季频因子只在自己
      有观测的期上被评估，日频因子不会被它的缺失期拖死）。

    返回
    ----
    `(lam (T, K), ratios (K,))`
      · `lam`   逐期 λ；
      · `ratios` 每因子对其余因子的**正交残差弥散度** = `1/sqrt(VIF_j)`，
        跨期取中位数（无有效期的因子为 0 → 由 `min_resid_ratio` 护栏判死）。
    """
    F = np.asarray(panels_stack, dtype="float64")
    Y = np.asarray(returns, dtype="float64")
    M = np.asarray(mask, dtype=bool)
    if F.ndim != 3:
        raise SystemExit(f"[fama-macbeth] period_lambda_joint 需要 (T,N,K) 面板，得到 {F.shape}")
    T, N, K = F.shape
    need = max(int(min_n), 2)
    lam = np.full((T, K), np.nan, dtype="float64")
    ratio_rows = np.full((T, K), np.nan, dtype="float64")
    for t in range(T):
        m = M[t]
        if not bool(m.any()):
            continue
        # 当期解释集：池内有效样本足够的因子（季频因子只在财报更新期满足）
        avail = [j for j in range(K)
                 if int(np.isfinite(F[t, :, j][m]).sum()) >= need]
        if not avail:
            continue
        cols = np.asarray(avail, dtype=int)
        sub = F[t][:, cols]                                    # (N, k)
        ok = m & np.isfinite(Y[t]) & np.isfinite(sub).all(axis=1)
        n = int(ok.sum())
        if n < need:
            continue
        Xf = sub[ok]
        y = Y[t][ok]
        k = Xf.shape[1]
        X = np.empty((n, k + 1), dtype="float64")
        X[:, 0] = 1.0
        X[:, 1:] = Xf
        XtX = X.T @ X
        Xty = X.T @ y
        # 相对抖动：防完全共线时 solve 抛错（反向淘汰会把它剔掉，而不是在这里崩）
        jitter = 1e-10 * max(float(np.trace(XtX)) / (k + 1), 1e-12)
        XtX[np.diag_indices_from(XtX)] += jitter
        try:
            beta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
        lam[t, cols] = beta[1:]
        if k == 1:
            ratio_rows[t, cols[0]] = 1.0                       # 无组内同伴 → 弥散度 1
            continue
        Xc = Xf - Xf.mean(axis=0)
        S = Xc.T @ Xc
        S[np.diag_indices(k)] += 1e-12 * np.maximum(np.diag(S), 1e-12)
        try:
            vif = np.diag(np.linalg.inv(S)) * np.diag(S)
        except np.linalg.LinAlgError:
            continue
        ratio_rows[t, cols] = 1.0 / np.sqrt(np.clip(vif, 1.0, None))
    ratios = np.zeros(K, dtype="float64")
    for j in range(K):
        col = ratio_rows[:, j]
        col = col[np.isfinite(col)]
        ratios[j] = float(np.median(col)) if col.size else 0.0
    return lam, ratios

# --------------------------------------------------------------------------- #
# 四、单因子裁决（`_judge_lambda`）+ 联合裁决主函数
# --------------------------------------------------------------------------- #
def _judge_lambda(fid: str, lam: np.ndarray, ratio: float, cr: Mapping[str, Any],
                  min_resid_ratio: float) -> tuple[dict[str, Any] | None, str]:
    """λ 时序 → 统计量（含方向稳定性读数）。返回 `(stat | None, reason)`。

    `ratio` 是候选对控制集正交后的残差弥散度，由调用方（批量投影处）一并算出：
    「正交化到底消掉多少」是审计唯一口径，落盘到 `screen_incremental_steps.csv` 的
    `rejected` 里；失败时 reason 说明卡在哪一层。

    成功时 `stat` 里额外带 `seg`（`_segment_stability` 的分段读数，判定对象已改为 λ 序列）；
    criteria 无 `seg_rows` 时不带该键 → 方向稳定性判据不启用。
    """
    # 护栏：正交后只剩浮点噪声 → 候选已被控制集完全解释，λ 不可识别
    if ratio < min_resid_ratio:
        return None, "below_resid_guard"
    stat = lambda_stats(lam, fid)         # NW 滞后阶按书式(2.65) 由序列期数自动
    if int(stat.get("n") or 0) == 0:
        return None, "no_lambda"
    seg_rows = int(cr.get("seg_rows", 0) or 0)
    if seg_rows > 0:
        # **段「显著」门槛按段长期数缩放**（2026-11-24）：
        # 全段门槛 `min_inc_t` 判的是整段 λ 序列（T 期），而分段门槛判的是 **T/段数** 期的子序列。
        # 若因子效应在各段均匀，两者换算关系是 段内 t = 全段 t × sqrt(seg_rows/T)。
        # 沿用同一个数字会让「方向稳定」等效要求 全段 t ≥ min_inc_t × sqrt(T/seg_rows)，
        # 在 3 段（T=727、seg_rows=244）时是 **3.45**，比 min_inc_t=2.0 严 1.7 倍 ⇒ 边缘带的强因子被误杀
        # （实测 `[2.0,2.5)` 区间 n_sig>0 仅 1/3，而 `≥3.0` 是 10/10）。
        # 缩放后语义与全段门槛一致：段内 t 只需达到「该段样本量对应的等效显著」。
        _lam_arr = np.asarray(lam, dtype="float64").reshape(-1)
        T_total = int(np.isfinite(_lam_arr).sum())
        seg_nw_t = float(cr.get("seg_nw_t", 2.0))
        if T_total > 0 and seg_rows < T_total:
            seg_nw_t = seg_nw_t * float(np.sqrt(seg_rows / T_total))
        stat["seg"] = _segment_stability(
            lam, seg_rows, cr.get("seg_min_rows", 30), seg_nw_t, None)
        stat["seg"]["seg_nw_t_used"] = round(seg_nw_t, 4)
    return stat, ""


def fama_macbeth_select(panels: Mapping[str, Any], returns: np.ndarray,
                        mask: np.ndarray, ids: Sequence[str],
                        criteria: dict,
                        max_factors: Optional[int] = None,
                        min_resid_ratio: float = 1e-3,
                        verbose: bool = False) -> dict[str, Any]:
    """**联合截面 Fama–MacBeth + 反向淘汰**：全体候选同进一个模型，共同确认各自 λ 是否非零。

    口径（2026-11-20 用户决议，整条替代原「单起点贪婪增量」）
    ------------------------------------------------------
    每轮把**当前候选集 S 的全部因子同时**放进同一组逐期截面回归
    `R_{i,t+h} = λ0 + Σ_{j∈S} λj x_{j,i,t} + ε`（`period_lambda_joint`），然后：

      · 达标 = `|NW-t(λj)| ≥ min_inc_t` ∧ 方向稳定（显著反号段占比 ≤ 上限、
        显著同向段 ≥ `min_effective_segs`）∧ 残差弥散度 ≥ `min_resid_ratio`；
      · 若 S 里有不达标者 → 剔除 **|NW-t| 最小者**（并列按 |λ| 升序、再按 id 升序）后
        **重新联合回归**，直到全员达标（`全员达标`）或淘汰至空（`淘汰至空…`）；
      · `max_factors` = **达标集上限**：`None` = 全部保留；正整数 = 按 |NW-t| 降序取前 N
        （`达 max_factors=N`）。

    为什么必须重估：剔掉一个噪声项会改变其余因子 λ 的标准误；「含噪声项的模型里算出的 t」
    不等于「最终模型的 t」。留下的每个因子都是在**最终模型**里依然显著非零的。

    **为什么删掉起点**：旧构造里起点 = 候选内层 |ICIR| 最大者，且起点必须自己先过门槛，
    不过就整折返回空集、不换起点重试。36 个月折窗实测起点 |NW-t| 常落 2.2~2.9，
    于是「一个因子不合格」被放大成「整折零通过」；联合裁决下任何单个因子都无法拖空整组。

    参数
    ----
    panels    : {factor_id: (T,N)} 或 `callable(fid) -> (T,N)`（列顺序须与 ret/mask 一致）
    returns   : (T,N) **主档 forward 收益**（`ic_ret_panels[h]`）；内部自动上移一行
                （`F[t]` 对 `R[t+1]`），调用方不要自己 shift
    mask      : (T,N) bool 池掩码
    ids       : 候选因子 id（s3 前三步 + s4 前三步通过集）
    criteria  : `strategy_config.fama_macbeth_criteria(freq)` 的视图
                （`min_inc_t` / `min_n` / 方向稳定五项）
    max_factors    : 达标集上限；`None` = 不限
    min_resid_ratio: 残差弥散度下限（联合模型 = `1/sqrt(VIF)`，低于此 = 不可识别）

    返回
    ----
    `{"selected", "steps", "per_factor", "stop_reason", "params", "n_candidates", "n_dropped"}`
      · `steps`：**每轮 × 每因子一行**（列见 `_STEP_COLUMNS`）；
      · `per_factor`：每个候选的最终读数（λ 均值 / NW-t / resid_ratio / 分段 / kept / 原因）。
    """
    min_n = int(criteria.get("min_n", 30))
    min_inc_t = float(criteria.get("min_inc_t", 2.0))
    seg_rev_max = float(criteria.get("seg_reverse_ratio_max", 1.0))
    min_eff_segs = int(criteria.get("min_effective_segs", 0) or 0)
    cap = None if max_factors is None else max(int(max_factors), 1)
    ids = [str(factor_id) for factor_id in ids]
    if not ids:
        raise SystemExit("[fama-macbeth] 候选为空：Fama–MacBeth 筛选至少需要一个候选")
    if len(set(ids)) != len(ids):
        raise SystemExit(f"[fama-macbeth] 候选有重复 id：{ids}")
    # ---- 目标对齐（2026-11-16 修，勿动）----
    # 入参 `returns` 的契约是 `R[t+1] = fwd_h[t]`；截面回归必须是「t 期因子 → t+1…t+h 收益」，
    # 所以在这里把 R 上移一行；末行置 NaN，由 `min_n` 自然剔除。
    _ret_raw = np.asarray(returns, dtype="float64")
    returns = np.vstack([_ret_raw[1:],
                         np.full((1, _ret_raw.shape[1]), np.nan, dtype="float64")])

    # 面板只读一次（反向淘汰会反复重估同一批因子）
    _cache: Dict[str, np.ndarray] = {}

    def _panel(fid: str) -> np.ndarray:
        arr = _cache.get(fid)
        if arr is None:
            arr = np.asarray(_panel_of(panels, fid), dtype="float64")
            _cache[fid] = arr
        return arr

    active: List[str] = list(ids)
    steps: List[dict] = []
    per_factor: Dict[str, dict] = {}
    stop_reason = ""
    round_no = 0
    if verbose:
        print(f"  [fama-macbeth] 联合裁决：候选 {len(active)} 个，"
              f"min_inc_t={min_inc_t}，方向稳定（段长 {criteria.get('seg_rows')} 期、"
              f"反号占比<={seg_rev_max}、显著同向段>={min_eff_segs}）", flush=True)
    while True:
        round_no += 1
        panels_now = [_panel(fid) for fid in active]
        stack = (np.stack(panels_now, axis=2) if len(panels_now) > 1
                 else panels_now[0][:, :, None])
        lam, ratios = period_lambda_joint(stack, returns, mask, min_n)
        verdicts: List[tuple[str, Optional[dict], float, bool, str]] = []
        for j, fid in enumerate(active):
            ratio = float(ratios[j])
            stat, reason = _judge_lambda(fid, lam[:, j], ratio, criteria, min_resid_ratio)
            why: List[str] = []
            if stat is None:
                why.append(reason or "no_lambda")
            else:
                t_abs = abs(float(stat["lambda_t_nw"]))
                if not np.isfinite(t_abs) or t_abs < min_inc_t:
                    why.append(f"t_below({t_abs:.2f})")
                seg = stat.get("seg") or {}
                if int(seg.get("n_tested") or 0) > 0:
                    rev = seg.get("rev_ratio")
                    if rev is not None and float(rev) > seg_rev_max:
                        why.append("reverse_unstable")
                    if min_eff_segs > 0 and int(seg.get("n_sig") or 0) < min_eff_segs:
                        why.append("no_effective_seg")
            ok = not why
            verdicts.append((fid, stat, ratio, ok, "+".join(why)))
            seg = (stat or {}).get("seg") or {}
            steps.append({
                "round": round_no,
                "factor_id": fid,
                "lambda_mean": (round(float(stat["lambda_mean"]), 6) if stat else None),
                "lambda_std": (round(float(stat["lambda_std"]), 6) if stat else None),
                "lambda_t": (round(float(stat["lambda_t"]), 3) if stat else None),
                "lambda_nw_t": (round(float(stat["lambda_t_nw"]), 3) if stat else None),
                "lambda_ir": (round(float(stat["lambda_ir"]), 4)
                              if stat and np.isfinite(float(stat["lambda_ir"])) else None),
                "resid_ratio": round(ratio, 6),
                "seg_n_tested": seg.get("n_tested"),
                "seg_n_rev": seg.get("n_rev"),
                "seg_n_sig": seg.get("n_sig"),
                "seg_rev_ratio": (round(float(seg["rev_ratio"]), 4)
                                  if seg.get("rev_ratio") is not None else None),
                "kept": bool(ok),
                "drop_reason": "" if ok else "+".join(why),
                "n_remaining": len(active),
            })
        if verbose:
            _txt = "; ".join(f"{fid}:{'保持' if ok else why}"
                             for fid, _s, _r, ok, why in verdicts)
            print(f"  [fama-macbeth] 第 {round_no} 轮（{len(active)} 个）：{_txt}", flush=True)
        bad = [row for row in verdicts if not row[3]]
        if not bad:
            stop_reason = f"全员达标（{len(active)} 个）"
            break

        # 剔除 |NW-t| 最小者（并列按 |λ| 升序、再按 id 升序 → 确定性）
        def _worst_key(row: tuple) -> tuple:
            stat = row[1]
            t_abs = (abs(float(stat["lambda_t_nw"]))
                     if stat is not None and np.isfinite(float(stat["lambda_t_nw"])) else -1.0)
            lam_abs = (abs(float(stat["lambda_mean"])) if stat is not None else 0.0)
            return (t_abs, lam_abs, row[0])

        worst = min(bad, key=_worst_key)
        active.remove(worst[0])
        if verbose:
            print(f"  [fama-macbeth] 剔除 {worst[0]}（{worst[4]}）", flush=True)
        if not active:
            stop_reason = ("淘汰至空（联合模型里无因子同时满足 "
                           f"|NW-t|>={min_inc_t} + 方向稳定 + 弥散度>={min_resid_ratio}）")
            break

    # 最终读数：最后一轮在场的因子用最后一轮读数；更早被淘汰的用其被淘汰那一轮
    last_round = [row for row in steps if row["round"] == round_no]
    keys = ("lambda_mean", "lambda_nw_t", "lambda_t", "lambda_ir", "resid_ratio",
            "seg_n_tested", "seg_n_rev", "seg_n_sig", "seg_rev_ratio")
    for row in last_round:
        per_factor[row["factor_id"]] = {k: row[k] for k in keys}
        per_factor[row["factor_id"]].update(
            {"kept": bool(row["kept"]), "drop_reason": row["drop_reason"]})
    for fid in ids:
        if fid in per_factor:
            continue
        marks = [row for row in steps if row["factor_id"] == fid]
        if not marks:
            continue
        _m = marks[-1]
        per_factor[fid] = {k: _m[k] for k in keys}
        per_factor[fid].update({"kept": False, "drop_reason": _m["drop_reason"]})

    # `max_factors` = 达标集上限：按 |NW-t| 降序截断（并列按 |λ|、再 id）
    selected = list(active)
    if cap is not None and len(selected) > cap:
        def _rank_key(fid: str) -> tuple:
            stat_t = abs(float(per_factor[fid]["lambda_nw_t"] or 0.0))
            lam_abs = abs(float(per_factor[fid]["lambda_mean"] or 0.0))
            return (-stat_t, -lam_abs, fid)

        ordered = sorted(selected, key=_rank_key)
        selected = ordered[:cap]
        for fid in ordered[cap:]:
            per_factor[fid]["kept"] = False
            per_factor[fid]["drop_reason"] = "capped"
        stop_reason = f"达 max_factors={cap}"
    if verbose:
        print(f"  [fama-macbeth] 联合裁决结果 {len(selected)} 个（{stop_reason}）："
              f"{', '.join(selected)}", flush=True)

    return {
        "selected": selected,
        "steps": steps,
        "per_factor": per_factor,
        "stop_reason": stop_reason,
        "rule": "joint_backward",
        "n_candidates": len(ids),
        "n_dropped": int(len(ids) - len(selected)),
        "params": {"max_factors": cap, "min_inc_t": min_inc_t,
                   "min_resid_ratio": min_resid_ratio, "min_n": min_n,
                   "seg_rows": (int(criteria["seg_rows"])
                                if criteria.get("seg_rows") else None),
                   "seg_min_rows": criteria.get("seg_min_rows"),
                   "seg_nw_t": criteria.get("seg_nw_t"),
                   "seg_reverse_ratio_max": seg_rev_max,
                   "min_effective_segs": min_eff_segs},
    }

# --------------------------------------------------------------------------- #
# 五、自检（口径守卫）
# --------------------------------------------------------------------------- #

# 自检不在本模块：2026-11-02 起 `src/` 不保留自检代码，断言见
# `test/equity_selection/multifactor/test_fama_macbeth_filter.py`（2026-11-20 起覆盖联合裁决四组用例）。
