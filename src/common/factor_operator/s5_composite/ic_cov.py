# -*- coding: utf-8 -*-
"""common.factor_operator.s5_composite.ic_cov：**收缩协方差 + 最大化组合 ICIR 定权**（中立层）。

两域共用的两个入口：

* `shrink_cov(R_window, method, ewma_halflife, target)`：收缩协方差 Σ（N×N，正定）。
  原实现在 `equity_selection.multifactor.s5_composite.risk_parity`，2026-11-19 上提到本层，
  因为择时侧（`timings`）也要用它求 `max_icir` 权重，而 `equity_selection` 与 `timings`
  互不 import（红线 3/8）。`risk_parity.shrink_cov` 保留为薄转发，调用点零改动。
* `max_icir_weights(keys, ic_panel, min_obs, shrinkage, missing)`：**最大化组合 ICIR** 的解析解。
* `em_fill(X)`：含缺失（不同因子观测频率不同）时的 **EM / FIML 补全**，供 `missing="em"` 使用。

## max_icir 的口径

给定 K 个因子在训练段的逐期 IC 序列 `IC_t = (IC_{1,t}, …, IC_{K,t})'`（选股 = 每期截面
Rank IC；择时 = 滚动窗口时序 IC），权重 w 下合成因子的 IC 序列为 `w'IC_t`，于是

    ICIR(w) = E[w'IC_t] / sqrt(Var(w'IC_t)) = w'μ / sqrt(w'Σw)

`max_w w'μ / sqrt(w'Σw)` 的一阶条件给出 `w* ∝ Σ⁻¹μ`（比值与尺度无关，故只需定方向）。

外部依据（书 → 页码，非本项目事实源）：
  · 石川等（2020）《因子投资：方法与实践》**p319 §7.3.2**「目标函数」：均值—方差/最大化
    夏普的目标函数与最优权重；
  · 同书 **p321 §7.3.3**「不同目标函数的比较」：不同目标函数在特定条件下的等价性
    （本项目固定用 `Σ|w|=1` 归一，属项目约定，不是书里的结论）；
  · 同书 **p315 §7.2.4**「协方差矩阵」：Ledoit & Wolf（2003）把贝叶斯收缩用于协方差矩阵估计。

## 为什么必须收缩

K 个因子的 IC 样本协方差在小样本（如季频 ~20 期、K=8）下近奇异，裸 `Σ⁻¹` 会把估计噪声
放大成几十倍的权重（符号也可能翻）。所以默认 `ledoit_wolf`：向「常数相关目标」收缩，
强度 δ∈[0,1] 由数据估（见 `shrink_cov`）。`none` 只用于调试，不用于生产配置。

## 归一化与方向

收尾统一走 `normalize_weights`：`Σ|w| = 1`、**允许负权重**。方向（符号）由 `Σ⁻¹μ` 自带，
**不再额外挂一次训练段 IC 符号**——这与 `max_ir`（`w = Σ⁻¹μ`，Σ 为纯因子收益协方差）同一约定；
`equal` / `ic_net` / `erc` 那套「按 IC 符号定向」在这里是多余的，重复取反会把方向弄错。

**防前视**：本模块只消费调用方传入的面板；调用方必须只传训练窗（选股 `ic.loc[train_days]`、
择时训练窗 `ic_panel`）。本层不做任何日期裁剪，也不读盘。

自检：`test/equity_selection/multifactor/test_max_icir.py`
（Σ|w|=1 / K=1 退化 / 解析解对拍 / 病态 Σ 经 LW 可逆 / min_obs 报错 / 只用训练段）。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from common.factor_operator.s5_composite.compose import normalize_weights

#: 协方差收缩目标（`composite.optimizer.shrinkage` / `composite.risk_parity.shrinkage` 的合法取值）
SHRINKAGE_METHODS = ("ledoit_wolf", "diagonal", "none")

#: 缺失值口径（`max_icir_weights(missing=...)`）：
#:   `drop` = 只保留「全部因子都有值」的行（2026-11-20 之前的口径，逐位可复现）；
#:   `em`   = 按行的缺失模式做 EM/FIML 补全（见 `em_fill`），不丢长历史因子的观测。
MISSING_MODES = ("drop", "em")


def _weights_ewma(n: int, halflife: Any) -> np.ndarray:
    """EWMA 权重（越新越大；和为 n，便于与等权样本量对齐）。"""
    if halflife is None or float(halflife) <= 0:
        return np.ones(n, dtype=float)
    age = np.arange(n - 1, -1, -1, dtype=float)          # 最后一期 age=0
    w = 0.5 ** (age / float(halflife))
    return w * (n / w.sum())


def shrink_cov(R_window: Any, method: str = "ledoit_wolf", ewma_halflife: Any = None,
               target: str = "constant_corr", *, cov_override: Any = None) -> np.ndarray:
    """收缩协方差 Σ（N×N，正定）。

    method:
      `ledoit_wolf` 样本协方差向「常数相关目标」收缩（Ledoit-Wolf κ 估计），
                    强度 δ∈[0,1] 由数据定；`target="diagonal"` 时改为向对角阵收缩。
      `diagonal`    直接用同样的 δ 公式、但目标恒为对角阵。
      `none`        样本协方差（仅调试用；小样本可能病态）。

    `ewma_halflife`：给了就按半衰期加权（越近的观测权重越高），有效样本量
    `T_eff = (Σw)²/Σw²` 参与 δ 的估计，避免 EWMA 把有效样本「算多」。

    参数
    ----
    R_window
        `(T, N)` 的收益/IC 观测矩阵（**必须已对齐到同一个有效集**，行内含 NaN 会让 Σ 失真）。
    method
        `SHRINKAGE_METHODS` 之一。
    ewma_halflife
        EWMA 半衰期（期数）；`None`/`<=0` = 等权。
    target
        `constant_corr`（缺省）/ `diagonal`。
    cov_override
        外部给定的**样本协方差**（`(N, N)`）。给了就用它替代从 `R_window` 估的 `S`，
        `R_window` 只用来估收缩强度 δ（标量，对补全造成的偏差不敏感）。
        用途：`missing="em"` 时传入 EM 的 ML 协方差——**补全后的样本协方差会低估方差**
        （缺失块被条件期望值替代，二阶矩只剩条件协方差那部分），必须用 ML 矩才能对齐口径。

    返回
    ----
    对称正定的 `(N, N)` 数组（对角加 `1e-12` 抖动，保证可解）。
    """
    X = np.asarray(R_window, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"[ic-cov] shrink_cov 需要至少 2 期、二维输入，得到 {X.shape}")
    method = str(method or "ledoit_wolf").strip().lower()
    if method not in SHRINKAGE_METHODS:
        raise SystemExit(f"[ic-cov] 未知 shrinkage={method!r}，可选 {list(SHRINKAGE_METHODS)}")
    n_obs, n_asset = X.shape

    w = _weights_ewma(n_obs, ewma_halflife)
    w = w / w.sum()
    t_eff = float(1.0 / np.sum(w ** 2))                  # (Σw)²/Σw²，w 已归一

    mu = w @ X
    Xc = X - mu
    S = (Xc * w[:, None]).T @ Xc                          # 加权样本协方差（Σw=1 时即无偏近似）
    S = 0.5 * (S + S.T)
    if cov_override is not None:                          # 用外部矩替换样本矩（EM 的 ML Σ）
        S_hat = np.asarray(cov_override, dtype=float)
        if S_hat.shape != S.shape:
            raise SystemExit(f"[ic-cov] cov_override 形状 {S_hat.shape} != {S.shape}")
        S = 0.5 * (S_hat + S_hat.T)
    diag_s = np.clip(np.diag(S), 1e-16, None)
    sd = np.sqrt(diag_s)

    if method == "none":
        return S

    if target == "diagonal" or method == "diagonal":
        F = np.diag(diag_s)
    else:
        corr = S / np.outer(sd, sd)
        off = ~np.eye(n_asset, dtype=bool)
        rbar = float(corr[off].mean()) if n_asset > 1 else 0.0
        rbar = max(-0.999, min(0.999, rbar))
        F = rbar * np.outer(sd, sd)
        np.fill_diagonal(F, diag_s)

    # Ledoit-Wolf 收缩强度：δ = (π − ρ)/γ / T_eff
    prod = Xc[:, :, None] * Xc[:, None, :]                # (T, N, N)
    pi_hat = float(np.sum(((prod - S) ** 2) * w[:, None, None]))
    A = Xc ** 2 - diag_s                                  # (T, N)
    cross = np.einsum("t,tij->ij", w, A[:, :, None] * (prod - S))
    rho_hat = float(np.trace(cross))                      # Σ_i E[(x_i²−s_ii)²]
    if method != "diagonal" and target != "diagonal" and n_asset > 1:
        for i in range(n_asset):
            for j in range(n_asset):
                if i == j:
                    continue
                rho_hat += 0.5 * (np.sqrt(diag_s[j] / diag_s[i]) * cross[i, j]
                                  + np.sqrt(diag_s[i] / diag_s[j]) * cross[j, i])
    gamma_hat = float(np.sum((F - S) ** 2))
    delta = 0.0 if gamma_hat <= 1e-18 else float(np.clip((pi_hat - rho_hat) / gamma_hat / t_eff,
                                                         0.0, 1.0))
    sigma = delta * F + (1.0 - delta) * S
    return 0.5 * (sigma + sigma.T) + 1e-12 * np.eye(n_asset)


def _em_fit(X: Any, *, max_iter: int = 200, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """含缺失的 `(T, N)` 观测矩阵 → **EM（FIML）补全**后的无缺失矩阵。

    为什么需要它
    ------------
    `max_icir` 要把多个因子的 IC 序列估成联合 μ/Σ，但因子**观测频率可能不同**
    （日频 IC 约 1500 期、季频（财报类）在 2017–2023 训练段只有 25~28 期）。
    只保留「全部因子都有值」的行（listwise 截断）会把公共网格压到最短那一档，
    日频信息整段丢掉，且季频因子期数往往低于 `min_obs` 直接判死。

    外部依据（非本项目事实源）
    -------------------------
    * Stambaugh (1997), *Journal of Financial Economics* 45(3): 285–331,
      「Analyzing Investments Whose Histories Differ in Length」：历史长度不一致时，
      长历史也为短历史资产的矩提供信息；截断（truncation）会丢信息。
    * Dempster, Laird & Rubin (1977) 的 EM：缺失数据下多元正态的极大似然。
      E 步按缺模式做条件期望补缺失块，M 步用补全值重估 μ/Σ。
    * Schneider (2001), *Journal of Climate*：正则化 EM（收缩嵌进 M 步）同时处理缺失与病态；
      本项目把「收缩」留给调用方的 `shrink_cov`，本函数只补全。

    **不做**：不填充常数、不做前向填充（那样会重复观测 → 低估 Σ → 系统性放大低频因子权重）。

    参数
    ----
    X
        `(T, N)` 观测矩阵，允许 NaN；**整列全缺失**的因子由调用方先剔除（本函数会报错）。
    max_iter
        迭代上限（K ≤ 50、T ≤ 5000 时 200 次绰绰有余）。
    tol
        μ 的相对收敛阈。

    返回
    ----
    `(filled, mu, sigma)`：`filled` 为与 `X` 同形的 `(T, N)` 无缺失矩阵；
    `mu` / `sigma` 为 EM 的 **ML 均值与协方差**（分母 T，非 T−1——补全矩阵的样本协方差
    会低估方差，下游必须用这对矩）。入参无缺失时 `filled` 为原矩阵副本、矩即普通样本矩。
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"[ic-cov] em_fill 需要至少 2 期、二维输入，得到 {X.shape}")
    miss = np.isnan(X)
    if not miss.any():
        mu0 = X.mean(axis=0)
        Xc = X - mu0
        return X.copy(), mu0, (Xc.T @ Xc) / X.shape[0]
    T, N = X.shape
    if miss.all(axis=0).any():
        bad = np.where(miss.all(axis=0))[0].tolist()
        raise SystemExit(f"[ic-cov] em_fill 收到整列全缺失的列（索引 {bad}）：请先剔除该因子")
    # 同一缺失模式的行共享一次 solve（典型只有 2~3 种模式）
    patterns: dict[tuple, list[int]] = {}
    for i, mask_key in enumerate(map(tuple, miss)):
        patterns.setdefault(mask_key, []).append(i)
    filled = X.copy()
    mu = np.nanmean(X, axis=0)
    var = np.nanvar(X, axis=0, ddof=0)
    sigma = np.diag(np.where(np.isfinite(var) & (var > 0), var, 1.0))
    eye_n = np.eye(N)
    prev_mu, prev_sigma = mu.copy(), sigma.copy()
    for _it in range(max(int(max_iter), 3)):
        cond_cov = np.zeros((N, N))                       # Σ_rows C_i（M 步用）
        for mask_key, rows in patterns.items():
            m = np.asarray(mask_key, dtype=bool)
            if not m.any():                               # 该模式无缺失
                continue
            o = ~m
            idx_o, idx_m = np.where(o)[0], np.where(m)[0]
            s_oo = sigma[np.ix_(idx_o, idx_o)]
            s_mo = sigma[np.ix_(idx_m, idx_o)]
            s_mm = sigma[np.ix_(idx_m, idx_m)]
            try:
                beta = np.linalg.solve(s_oo, s_mo.T).T     # Σ_mo Σ_oo⁻¹
            except np.linalg.LinAlgError:                  # 初值/退化：兜底伪逆
                beta = np.linalg.pinv(s_oo) @ s_mo.T
                beta = beta.T
            resid = X[np.ix_(rows, idx_o)] - mu[idx_o]     # (n_rows, n_o)
            filled[np.ix_(rows, idx_m)] = mu[idx_m] + resid @ beta.T
            cond_cov[np.ix_(idx_m, idx_m)] += (s_mm - beta @ s_mo.T) * len(rows)
        mu = filled.mean(axis=0)
        centered = filled - mu
        sigma = (centered.T @ centered) / T + cond_cov / T
        sigma = 0.5 * (sigma + sigma.T) + 1e-12 * eye_n
        # 收敛判据要看 **Σ**：初值 Σ 为对角阵时，缺失块的补全值 = μ（β=0），μ 的首轮就不动，
        # 只盯 μ 会立刻「假收敛」并停在一个被衰减的 Σ 上（实测 ρ 从 0.62 掉到 0.21）。
        d_mu = np.max(np.abs(mu - prev_mu)) / (1.0 + np.max(np.abs(prev_mu)))
        d_sigma = np.max(np.abs(sigma - prev_sigma)) / (1.0 + np.max(np.abs(prev_sigma)))
        prev_mu, prev_sigma = mu.copy(), sigma.copy()
        if _it >= 2 and d_mu <= tol and d_sigma <= tol:
            break
    return filled, mu, sigma


def em_fill(X: Any, *, max_iter: int = 200, tol: float = 1e-10) -> np.ndarray:
    """`_em_fit` 的「只要补全矩阵」入口（口径与依据见 `_em_fit` 的 docstring）。"""
    return _em_fit(X, max_iter=max_iter, tol=tol)[0]


def em_moments(X: Any, *, max_iter: int = 200, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """缺失观测下多元正态的 **ML 均值与协方差**（分母 T），`_em_fit` 的矩入口。"""
    _, mu, sigma = _em_fit(X, max_iter=max_iter, tol=tol)
    return mu, sigma


def max_icir_weights(keys: Sequence[str], ic_panel: Any, *, min_obs: int,
                     shrinkage: str = "ledoit_wolf",
                     missing: str = "drop",
                     min_obs_by: Mapping[str, int] | None = None) -> dict[str, float]:
    """**最大化组合 ICIR** 的解析解：`w* ∝ Σ̂⁻¹μ`，收尾 `Σ|w| = 1`（允许负权重）。

    参数
    ----
    keys
        参与定权的因子 id 列表（顺序即输出 dict 顺序）。
    ic_panel
        **训练段**的逐期 IC 序列面板（`DataFrame`，index=期、columns=因子 id）。
        选股传 `ic.loc[train_days]`、择时传训练窗 `ic_panel`；本层不裁剪日期。
    min_obs
        有效 IC 期数下限，低于该值直接 `SystemExit`（不静默降权、不退等权）。
        **口径随 `missing` 而变**：
          · `missing="drop"`：全因子**共同**有效行数（历史口径）；
          · `missing="em"`：**每个因子各自**的非 NaN 期数（+ 至少一期有观测的行数）。
    shrinkage
        `SHRINKAGE_METHODS` 之一，缺省 `ledoit_wolf`。
    missing
        `MISSING_MODES` 之一，缺省 `drop`（历史口径，逐位可复现）。
        `em` = 先 `em_fill` 补全再走同一条 `shrink_cov` —— 用于**混频**因子面板
        （日频 + 季频），避免 listwise 截断把季频因子判死、同时不浪费日频观测。

    返回
    ----
    `{因子 id: 权重}`，`Σ|w| = 1`，符号由 `Σ̂⁻¹μ` 自带。

    异常
    ----
    SystemExit
        面板缺列 / 有效期数不足 `min_obs` / 两因子无共同观测期（协方差不可识别）/
        μ 全为 0 / 归一化分母近 0。
    """
    ids = [str(key_name) for key_name in keys]
    if not ids:
        raise SystemExit("[ic-cov] max_icir 需要至少一个因子")
    mode = str(missing or "drop").strip().lower()
    if mode not in MISSING_MODES:
        raise SystemExit(f"[ic-cov] max_icir 的 missing 非法 {missing!r}，可选 {list(MISSING_MODES)}")
    panel = pd.DataFrame(ic_panel)
    absent = [factor_id for factor_id in ids if factor_id not in panel.columns]
    if absent:
        raise SystemExit(
            f"[ic-cov] max_icir 的 IC 面板缺因子 {absent[:5]}"
            f"（面板列数 {len(panel.columns)}）\n"
            "  修复：确认 s3 第 1 步产出的 ic_series.csv 覆盖入选因子，"
            "或改用 weight_schema=equal")

    values = panel.loc[:, ids].apply(pd.to_numeric, errors="coerce")
    need = max(int(min_obs), 2)
    per_factor = {factor_id: int(values[factor_id].notna().sum()) for factor_id in ids}

    if mode == "em":
        # 每个因子按**自己的**观测网格计期数（季频天然只有 25~28 期，不能用日频尺度卡）。
        # `min_obs_by`（2026-11-20）：按因子频率折算出的**每因子**下限（「至少 N 年观测」），
        # 优先于全局 `min_obs`；未列出的因子退回 `min_obs`。
        floors = {fid: max(int(min_obs_by[fid]), 2)
                  for fid in ids if min_obs_by and fid in min_obs_by}
        short = {factor_id: n for factor_id, n in per_factor.items()
                 if n < floors.get(factor_id, need)}
        if short:
            raise SystemExit(
                f"[ic-cov] max_icir（missing=em）有 {len(short)} 个因子的有效期数不足："
                f"{ {fid: (n, floors.get(fid, need)) for fid, n in short.items()} }"
                "（每因子下限：按因子自身频率折算的「至少 N 年观测」）\n"
                "  修复：① 拉长训练段；② 剔除该因子；③ 或改用 weight_schema=equal")
        n_rows = int(values.notna().any(axis=1).sum())
        if n_rows < need:
            raise SystemExit(
                f"[ic-cov] max_icir（missing=em）有观测的行数 {n_rows} < min_obs={need}"
                f"（各因子有效期数：{per_factor}）")
        # 两两共同观测期 = 协方差的可识别样本量；为 0/1 时 EM 也估不出该对
        for i, first in enumerate(ids):
            for second in ids[i + 1:]:
                overlap = int((values[first].notna() & values[second].notna()).sum())
                if overlap < 2:
                    raise SystemExit(
                        f"[ic-cov] max_icir（missing=em）{first} 与 {second} 的共同观测期仅 {overlap} 期，"
                        "协方差不可识别（EM 无法估这一对）\n"
                        f"  各因子有效期数：{per_factor}\n"
                        "  修复：剔除其中观测期过短的因子，或改用 weight_schema=equal")
        matrix, mu, sigma = _em_fit(values.to_numpy(dtype="float64"))
        # 用 ML Σ 做收缩（补全矩阵只用来估收缩强度 δ，避免「补全 → 低估方差」）
        sigma = shrink_cov(matrix, method=shrinkage, cov_override=sigma)
    else:
        used = values.dropna(how="any")
        n_obs = int(len(used))
        if n_obs < need:
            raise SystemExit(
                f"[ic-cov] max_icir 有效 IC 期数 {n_obs} < min_obs={need}"
                f"（共同有效行口径：全部因子都非 NaN 的期数；missing=drop）\n"
                f"  各因子单独有效期数：{per_factor}\n"
                "  修复：① 拉长训练段；② 减少因子数；③ 改用 missing=em（混频因子面板）；"
                "④ 或把 weight_schema 改成 equal（不依赖 IC 协方差）")
        matrix = used.to_numpy(dtype="float64")
        mu = matrix.mean(axis=0)
        sigma = shrink_cov(matrix, method=shrinkage)
    if not np.all(np.isfinite(mu)):
        raise SystemExit(f"[ic-cov] max_icir 的 IC 均值出现非有限值：{mu}")
    if float(np.abs(mu).max()) <= 1e-15:
        raise SystemExit(
            "[ic-cov] max_icir 的训练段 IC 均值全为 0（或因子的 IC 序列全常数），"
            "方向不可识别；请检查 ic_series.csv 是否为空，或改用 weight_schema=equal")

    try:
        raw = np.linalg.solve(sigma, mu)
    except np.linalg.LinAlgError:                    # LW 已保正定，此分支仅兜底
        print("[ic-cov] ⚠️ max_icir：Σ 求解失败，退 pinv（结果仅作兜底，请检查 IC 序列）", flush=True)
        raw = np.linalg.pinv(sigma) @ mu
    if not np.all(np.isfinite(raw)):
        raise SystemExit(f"[ic-cov] max_icir 求解出非有限权重：{raw}")

    weights = normalize_weights({factor_id: float(value)
                                 for factor_id, value in zip(ids, raw)})
    if sum(abs(value) for value in weights.values()) <= 1e-12:
        raise SystemExit(
            "[ic-cov] max_icir 归一化分母近 0（Σ⁻¹μ 全为 0）\n"
            "  修复：① 确认训练段 IC 非常数；② 或把 weight_schema 改成 equal")
    return weights


__all__ = ["MISSING_MODES", "SHRINKAGE_METHODS", "em_fill", "em_moments",
           "shrink_cov", "max_icir_weights"]
