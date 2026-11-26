# -*- coding: utf-8 -*-
"""`max_icir` 定权自检（`common.factor_operator.s5_composite.ic_cov.max_icir_weights`，纯 CPU）。

跑法：`python test/equity_selection/multifactor/test_max_icir.py`

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md` 的 `s5_composite/weights.py` 小节）：
  1. **Σ|w| = 1** 恒成立（与其它静态方案同一归一化）；
  2. **方向由 Σ⁻¹μ 自带**：μ 为负的因子拿负权重，不做二次符号翻转；
  3. **K = 1 退化**：单因子权重 = ±1（符号跟 IC 均值）；
  4. **解析解对拍**：两个独立、同方差因子的权重比 ≈ μ 比（`w ∝ Σ⁻¹μ`）；
  5. **病态 Σ 经 LW 收缩仍可解**：3 因子高度共线、期数仅略多于 K 时权重有限；
  6. **min_obs 护栏**：共同有效行数不足 → SystemExit（不静默退等权）；
  7. **只用训练段**：面板里追加训练段之外的行，权重逐位不变（前视边界由调用方裁剪）。
"""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.factor_operator.s5_composite.ic_cov import (  # noqa: E402
    em_fill, em_moments, max_icir_weights,)


def _days(n: int, start_month: int = 1) -> list:
    """生成 n 个唯一日期标签（YYYYMMDD 形式，仅作 index）。"""
    out = []
    year, month, day = 2018, start_month, 1
    while len(out) < n:
        out.append(f"{year}{month:02d}{day:02d}")
        day += 1
        if day > 28:
            day = 1
            month += 1
        if month > 12:
            month = 1
            year += 1
    return out


def _panel(mu, sigma, n, seed=0):
    """按给定均值向量与协方差生成 IC 面板（columns = a,b,c…）。"""
    rng = np.random.default_rng(seed)
    mu = np.asarray(mu, dtype=float)
    k = len(mu)
    cov = np.asarray(sigma, dtype=float)
    x = rng.multivariate_normal(mu, cov, size=n)
    return pd.DataFrame(x, index=_days(n), columns=[f"f{i}" for i in range(k)])


def check_sum_abs_is_one():
    """Σ|w| = 1，且负 μ 的因子拿负权重。"""
    ic = _panel([0.05, 0.03, -0.02], np.diag([0.01, 0.01, 0.01]), 80)
    w = max_icir_weights(["f0", "f1", "f2"], ic, min_obs=30)
    assert abs(sum(abs(v) for v in w.values()) - 1.0) < 1e-12, w
    assert w["f0"] > 0 and w["f1"] > 0, w
    assert w["f2"] < 0, w


def check_single_factor_degenerates_to_pm_one():
    """K=1：权重 = ±1（符号跟 IC 均值）。"""
    pos = _panel([0.04], np.diag([0.0004]), 60)
    neg = _panel([-0.04], np.diag([0.0004]), 60)
    w_pos = max_icir_weights(["f0"], pos, min_obs=30)
    w_neg = max_icir_weights(["f0"], neg, min_obs=30)
    assert abs(w_pos["f0"] - 1.0) < 1e-12, w_pos
    assert abs(w_neg["f0"] + 1.0) < 1e-12, w_neg


def check_analytic_ratio_matches_mu():
    """正交同方差因子：样本 Σ 恰为 cI，故 w 之比 **精确** = μ 之比（`w ∝ Σ⁻¹μ`）。"""
    n, k = 200, 2
    rng = np.random.default_rng(3)
    z = rng.normal(size=(n, k))
    z = z - z.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(z)                      # 列正交且已中心化 → 样本协方差 = (c/(n-1))·I
    mu = np.array([0.04, 0.01])
    ic = pd.DataFrame(q * np.sqrt(0.0025 * (n - 1)) + mu, index=_days(n),
                      columns=["f0", "f1"])
    w = max_icir_weights(["f0", "f1"], ic, min_obs=30)
    ratio = w["f0"] / w["f1"]
    assert abs(ratio - 4.0) < 1e-6, (ratio, w)


def check_ill_conditioned_sigma_still_solvable():
    """3 因子高度共线、期数仅略多于 K：LW 收缩后权重有限且归一。"""
    n = 12
    base = np.random.default_rng(5).normal(size=(n, 1))
    x = np.hstack([base + 1e-6 * np.random.default_rng(i).normal(size=(n, 1)) for i in range(3)])
    ic = pd.DataFrame(x * 0.01 + np.array([0.03, 0.02, 0.01]), index=_days(n),
                      columns=["f0", "f1", "f2"])
    w = max_icir_weights(["f0", "f1", "f2"], ic, min_obs=4)
    assert all(np.isfinite(v) for v in w.values()), w
    assert abs(sum(abs(v) for v in w.values()) - 1.0) < 1e-12, w


def check_min_obs_guard():
    """共同有效行数 < min_obs → SystemExit（不静默退等权）。"""
    ic = _panel([0.05, 0.03], np.diag([0.01, 0.01]), 20)
    try:
        max_icir_weights(["f0", "f1"], ic, min_obs=30)
    except SystemExit as exc:
        assert "min_obs" in str(exc), exc
        return
    raise AssertionError("min_obs 不足未报错")


def check_missing_column_guard():
    """面板缺因子列 → SystemExit。"""
    ic = _panel([0.05], np.diag([0.01]), 60)
    try:
        max_icir_weights(["f0", "absent"], ic, min_obs=30)
    except SystemExit as exc:
        assert "缺因子" in str(exc), exc
        return
    raise AssertionError("缺列未报错")


def check_all_zero_mu_guard():
    """IC 均值全 0（常数 0 序列）→ SystemExit。"""
    ic = pd.DataFrame(0.0, index=_days(60), columns=["f0", "f1"])
    try:
        max_icir_weights(["f0", "f1"], ic, min_obs=30)
    except SystemExit as exc:
        assert "IC 均值全为 0" in str(exc), exc
        return
    raise AssertionError("全 0 μ 未报错")


def check_only_train_rows_matter():
    """`compute_weights(max_icir)` 只读 train_days 行：面板混入未来行，权重逐位不变。"""
    from equity_selection.multifactor.s5_composite.weights import compute_weights

    # `compute_weights` 会按「每因子至少 2 年观测」（≈500 期）算 min_obs_by，面板必须够长
    ic = _panel([0.05, 0.02, -0.01], np.diag([0.01, 0.008, 0.006]), 600, seed=11)
    train = list(ic.index[:520])
    rng = np.random.default_rng(99)
    extra = pd.DataFrame(rng.normal(size=(40, 3)) * 0.2 + np.array([9.0, -9.0, 9.0]),
                         index=[f"2099{m:02d}01" for m in range(1, 41)],
                         columns=ic.columns)
    cols = list(ic.columns)
    w_ref = max_icir_weights(cols, ic.loc[train], min_obs=30,
                             min_obs_by={c: 10 for c in cols})
    w_mixed = compute_weights(cols, pd.concat([ic.loc[train], extra]), train, "max_icir")
    for fid in cols:
        assert abs(w_ref[fid] - w_mixed[fid]) < 1e-12, (fid, w_ref, w_mixed)


def check_em_fill_complete_is_identity():
    """无缺失 → `em_fill` 原样返回（改造前后逐位相同）。"""
    ic = _panel([0.05, 0.03], np.diag([0.01, 0.01]), 40)
    out = em_fill(ic.to_numpy(dtype="float64"))
    assert np.array_equal(out, ic.to_numpy(dtype="float64")), "无缺失时被改动"


def check_em_fill_recovers_moments():
    """MCAR 挖掉 40% 观测 → EM 的 ML 均值/相关接近未缺失样本的矩。

    ⚠️ 只检查 `em_moments`（ML 矩）：补全矩阵本身的样本相关**必然被衰减**
    （缺失块被条件期望替代，二阶矩少了条件协方差那部分），所以下游必须用 ML Σ。
    """
    truth_mu = np.array([0.06, -0.04, 0.02])
    corr = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, -0.2], [-0.3, -0.2, 1.0]])
    std = np.array([0.05, 0.04, 0.03])
    cov = corr * np.outer(std, std)
    ic = _panel(truth_mu, cov, 400, seed=7)
    x = ic.to_numpy(dtype="float64")
    rng = np.random.default_rng(20261120)
    x_missing = x.copy()
    x_missing[rng.random(x.shape) < 0.4] = np.nan
    filled = em_fill(x_missing)
    assert not np.isnan(filled).any(), "补全后仍有 NaN"
    mu_ml, sigma_ml = em_moments(x_missing)
    assert np.max(np.abs(mu_ml - truth_mu)) < 0.02, mu_ml
    sd = np.sqrt(np.diag(sigma_ml))
    rho_ml = sigma_ml / np.outer(sd, sd)
    rho_true = np.corrcoef(x, rowvar=False)
    assert np.max(np.abs(rho_ml - rho_true)) < 0.12, (rho_ml - rho_true)
    # 方差不能被补全拉低（ML Σ 的对角应接近未缺失样本方差）
    assert np.max(np.abs(np.diag(sigma_ml) / np.diag(np.cov(x, rowvar=False, ddof=0)) - 1)) < 0.15


def check_em_mode_handles_ragged_panel():
    """混频面板（1 个日频 + 2 个「季度」但网格错开）：
    `drop` 口径下**共同**有效行只有 ~8 期 → 报错；`em` 口径下（每因子各自 ≥15 期）正常出权重。"""
    ic = _panel([0.05, 0.03, -0.02], np.diag([0.01, 0.008, 0.006]), 200, seed=5)
    keep1 = np.zeros(len(ic), dtype=bool)
    keep1[::8] = True                  # 25 期
    keep2 = np.zeros(len(ic), dtype=bool)
    keep2[4::12] = True                # 17 期，与 keep1 的网格错开
    ic.loc[ic.index[~keep1], "f1"] = np.nan
    ic.loc[ic.index[~keep2], "f2"] = np.nan
    common = int(ic.notna().all(axis=1).sum())
    assert common < 15, common
    try:
        max_icir_weights(["f0", "f1", "f2"], ic, min_obs=15, missing="drop")
    except SystemExit as exc:
        assert "min_obs" in str(exc), exc
    else:
        raise AssertionError("drop 口径下混频面板未报错")
    w = max_icir_weights(["f0", "f1", "f2"], ic, min_obs=15, missing="em")
    assert set(w) == {"f0", "f1", "f2"} and np.isfinite(list(w.values())).all(), w
    assert abs(sum(abs(v) for v in w.values()) - 1.0) < 1e-12, w


def check_em_overlap_guard():
    """两因子观测行完全不重叠 → 协方差不可识别 → SystemExit。"""
    ic = _panel([0.05, 0.03], np.diag([0.01, 0.008]), 80, seed=3)
    ic.iloc[40:, 0] = np.nan
    ic.iloc[:40, 1] = np.nan
    try:
        max_icir_weights(["f0", "f1"], ic, min_obs=20, missing="em")
    except SystemExit as exc:
        assert "不可识别" in str(exc), exc
        return
    raise AssertionError("零重叠未报错")


def main():
    checks = [
        ("Σ|w|=1 且方向自带", check_sum_abs_is_one),
        ("K=1 退化为 ±1", check_single_factor_degenerates_to_pm_one),
        ("解析解权重比 ≈ μ 比", check_analytic_ratio_matches_mu),
        ("病态 Σ 经 LW 可解", check_ill_conditioned_sigma_still_solvable),
        ("min_obs 护栏", check_min_obs_guard),
        ("缺列护栏", check_missing_column_guard),
        ("μ 全 0 护栏", check_all_zero_mu_guard),
        ("只用传入的面板", check_only_train_rows_matter),
        ("EM：无缺失逐位不变", check_em_fill_complete_is_identity),
        ("EM：补全恢复矩", check_em_fill_recovers_moments),
        ("EM：混频面板可解", check_em_mode_handles_ragged_panel),
        ("EM：零重叠护栏", check_em_overlap_guard),
    ]
    for name, fn in checks:
        fn()
        print(f"  ✓ {name}")
    print(f"\n[max-icir] ✓ {len(checks)} 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
