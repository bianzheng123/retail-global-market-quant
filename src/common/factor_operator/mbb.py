# -*- coding: utf-8 -*-
"""common.factor_operator.mbb：**小样本（有效期数 n < 100）的块状自助检验**（唯一实现）。

大样本（n ≥ n_cut）仍走 Newey–West t + 正态分位（`hac.py`）；本模块只服务 n 小到
渐近分布不可用的一侧（季频实测中位 n=11、月频 n≈36）。

## 七步算法（用户 2026-11-18 给定，逐条落地）

1. **AR 取残差**：无截距 AR(1) `φ̂ = Σ x_t x_{t−1} / Σ x_{t−1}²`，`ε_t = x_t − φ̂ x_{t−1}`。
2. **中心化**：`ε̃ = ε − mean(ε)`（自助分布必须以 0 为中心）。
3. **块长**：`ℓ = max(2, ⌊m^(1/3)⌋)`，`m = n−1` 为残差长度；配置给非 0 值则用配置。
4. **MBB 重抽样**：`k = ⌈m/ℓ⌉`，从 `[0, m−ℓ]` 有放回抽 `k` 个起点（**块可重叠**），
   拼接后截断到 `m`，重复 `B` 次。
5. **统计量**：`stat = mean(ε)`（IC 单位，**不做 studentization** —— 不出现任何标准误）。
6. **临界值 / p / 接受域**：`crit = 分位_{1−α}(|mean(ε̃*)|)`；
   `p = (1 + #{|mean(ε̃*)| ≥ |stat|}) / (B+1)`；`ci = stat ∓ crit`。
7. **块长敏感性**：`ℓ ∈ {2,3,4}`（且 `≤ m//2`）各算一次 p，三者判定是否与默认一致 → `l_robust`。

## 两条硬约束（写错就白做）

**① AR 不能带截距。** `x_t = c + φx_{t−1} + ε_t` 的 OLS 残差均值恒为 0（代数恒等式），
块均值也恒为 0 → p 恒约 0.5、功效为 0。无截距时 `E[ε] = μ(1−φ)`，`1−φ > 0` 保证
`sign(E[ε]) = sign(μ)`，故 `μ = 0 ⟺ E[ε] = 0`。

**② 必须做双侧取绝对值。** 本项目支持 `direction = −1` 的反向因子（IC 均值为负），
用 `|stat| > crit` 而不是单侧 `stat > crit`，否则反向因子被一票否决；
`p` 也用 `|·|` 版本，与判定严格同源。

## 与旧实现的关系（2026-11-18 换口径，非重构）

旧实现是「去均值 + MBB + **每次算 NW-t** + 取 `|t*|` 分位」（studentized 版）。
本模块把它换成分位更稳的「AR 残差 + 块均值」，代价是：
- 不再对异方差稳健；
- `crit` 变成**IC 单位的临界块均值**，与旧的 1.65/1.46 不可比、跨因子也不可直接比大小
  （每条序列有自己的自助分布）。
因此 `t_alpha.small_n` 必须重新定标，不能沿用旧值。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

#: 算法常量（**不是决策阈值**；决策阈值在 `config/<包名>/*.yaml`）：重复次数取奇数避开分位插值；
#: seed 固定 → 同一序列每次逐位相同（种子由 `(seed, m, ℓ)` 组成，不含因子 id、不含调用顺序）。
BOOT_N_BOOT = 399
BOOT_SEED = 20261118

#: AR 阶数（方法常量）。n<100 的样本量撑不起二阶，固定 1 阶。
AR_ORDER = 1

#: `|φ̂|` 超过它视为非平稳 → 退化（残差符号会被翻转，检验失去意义）
PHI_MAX = 0.99


def ar_residual(vals: Any, order: int = AR_ORDER) -> tuple[np.ndarray, float]:
    """无截距 AR(1) 残差 → `(resid, phi)`；病态返回 `(空数组, nan)`。

    `resid` 长度 `m = n−1`。**不加截距**（原因见模块 docstring 第 ① 条）。
    `|phi| ≥ PHI_MAX` 或 `1 − phi ≤ 0` 时判退化：此时 `E[ε] = μ(1−φ)` 的符号会与 `μ` 相反，
    残差检验的方向失去意义。`order` 目前只支持 1。
    """
    if int(order) != 1:
        raise ValueError(f"[mbb] 只支持 AR(1)，收到 order={order}")
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.empty(0, dtype=np.float64), float("nan")
    z, y = x[:-1], x[1:]
    sxx = float(z @ z)
    if not np.isfinite(sxx) or sxx <= 0:
        return np.empty(0, dtype=np.float64), float("nan")
    phi = float(z @ y) / sxx
    if not np.isfinite(phi) or abs(phi) >= PHI_MAX or (1.0 - phi) <= 0:
        return np.empty(0, dtype=np.float64), float("nan")
    return y - phi * z, phi


def block_len_auto(m: int) -> int:
    """块长缺省规则 `max(2, ⌊m^(1/3)⌋)`（分块重抽样的 MSE 最优阶 `ℓ ∝ m^(1/3)`）。

    `m=10/18 → 2`、`m=35 → 3`、`m=98 → 4`。
    下界 2：`ℓ=1` 退化成 iid 重抽样，捕获不到自相关；
    上界由调用方约束 `ℓ ≤ m//2`：`ℓ` 接近 `m/3` 时块数太少，自助分布会严重低估离散度。
    **不采用** `⌊4(m/100)^(2/9)⌋`（与 NW 滞后阶同式）：n≈11~20 时它给 0~1，
    取 1 就退化成 iid 重抽样，完全失去处理自相关的能力。
    """
    m = int(m)
    if m < 8:
        return 2
    return max(2, int(math.floor(m ** (1.0 / 3.0))))


def mbb_indices(m: int, ell: int, n_boot: int, rng: np.random.Generator) -> Any:
    """一次生成 `(n_boot, m)` 的移动块索引矩阵（int64）。

    起点 `~ U{0, …, m−ℓ}`（**可重叠**）、块内连续、拼到 `m` 期即截断。
    """
    m, ell, n_boot = int(m), int(ell), int(n_boot)
    if ell < 1 or ell > m:
        raise ValueError(f"[mbb] 块长越界：ell={ell}, m={m}")
    k = int(math.ceil(m / ell))
    starts = rng.integers(0, m - ell + 1, size=(n_boot, k))
    idx = starts[:, :, None] + np.arange(ell, dtype=np.int64)[None, None, :]
    return idx.reshape(n_boot, k * ell)[:, :m]


def block_mean_dist(resid: Any, ell: int, n_boot: int,
                    rng: np.random.Generator) -> Any:
    """残差块均值的自助分布 `(n_boot,)`（内部先中心化，使分布在 0 附近）。"""
    r = np.asarray(resid, dtype=np.float64)
    centred = r - r.mean()
    idx = mbb_indices(len(centred), ell, n_boot, rng)
    return centred[idx].mean(axis=1)


def block_mean_test(vals: Any, alpha: float, n_boot: int = BOOT_N_BOOT,
                    block_len: Any = None, seed: int = BOOT_SEED,
                    min_n: int = 6, sens_lens: tuple = (2, 3, 4)) -> dict:
    """AR 残差块均值的自助检验（**不做 studentization**）。

    返回
    ----
    `{stat, crit, p_boot, ci_lo, ci_hi, method, block_len, phi, m,
       sens: {ℓ: p}, l_robust}`

    `method ∈ {"mbb", "degenerate"}`；退化时 `stat/crit/p_boot/ci_*` 全为 NaN，
    调用方按 NaN 语义判**失败**（不静默放行）。

    退化条件：`n < min_n`、`m = n−1 < 4`、AR 拟合退化（见 `ar_residual`）、
    `ℓ > m//2`、自助分布为空。
    """
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    alpha = float(alpha)
    out = {"stat": float("nan"), "crit": float("nan"), "p_boot": float("nan"),
           "ci_lo": float("nan"), "ci_hi": float("nan"), "method": "degenerate",
           "block_len": 0, "phi": float("nan"), "m": 0, "sens": {}, "l_robust": False}
    if n < int(min_n):
        return out

    resid, phi = ar_residual(x)
    m = len(resid)
    out["phi"], out["m"] = phi, m
    if m < 4 or not np.isfinite(phi):
        return out

    ell = block_len_auto(m) if block_len in (None, 0) else int(block_len)
    if ell < 2 or ell > m // 2:
        return out
    out["block_len"] = int(ell)

    rng = np.random.default_rng([int(seed), m, ell])
    dist = np.abs(block_mean_dist(resid, ell, n_boot, rng))
    dist = dist[np.isfinite(dist)]
    if dist.size == 0:
        return out

    stat = float(resid.mean())
    crit = float(np.quantile(dist, 1.0 - alpha))
    p_boot = float((1.0 + float(np.sum(dist >= abs(stat)))) / (dist.size + 1.0))
    out.update({"stat": stat, "crit": crit, "p_boot": p_boot,
                "ci_lo": stat - crit, "ci_hi": stat + crit, "method": "mbb"})

    # 块长敏感性：只作诊断，不进判定
    reject = bool(p_boot < alpha)
    sens, agree = {int(ell): p_boot}, True   # 默认块长的 p 也进 sens，便于三档并排看
    for ell_alt in sens_lens:
        ell_alt = int(ell_alt)
        if ell_alt < 2 or ell_alt > m // 2 or ell_alt == ell:
            continue
        rng_alt = np.random.default_rng([int(seed), m, ell_alt])
        d_alt = np.abs(block_mean_dist(resid, ell_alt, n_boot, rng_alt))
        d_alt = d_alt[np.isfinite(d_alt)]
        if d_alt.size == 0:
            continue
        p_alt = float((1.0 + float(np.sum(d_alt >= abs(stat)))) / (d_alt.size + 1.0))
        sens[ell_alt] = p_alt
        agree = agree and (bool(p_alt < alpha) == reject)
    out["sens"] = sens
    out["l_robust"] = bool(agree)
    return out


__all__ = [
    "AR_ORDER", "BOOT_N_BOOT", "BOOT_SEED", "PHI_MAX",
    "ar_residual", "block_len_auto", "mbb_indices", "block_mean_dist", "block_mean_test",
]
