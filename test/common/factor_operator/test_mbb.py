# -*- coding: utf-8 -*-
"""`common.factor_operator.mbb` 自检：AR 残差口径、块构造、p 与判定等价、退化语义。

跑法：`python test/common/factor_operator/test_mbb.py`

守七件事（2026-11-18 换口径时的验收点）：

1. **AR 不能带截距**：带截距的 OLS 残差均值恒为 0（代数恒等式）→ 块均值恒 0、p≈0.5、功效 0。
   这里用反例护栏把这条路钉死：若有人改回带截距，`test_no_intercept_required` 会红。
2. **无截距残差均值 ∝ 长期均值**：长 AR(1) 上 `mean(ε) ≈ μ(1−φ)`，符号与 `μ` 同。
3. **块构造**：长度恰为 m、块内连续、起点覆盖 `[0, m−ℓ]`、块可重叠。
4. **块长规则**：`max(2, ⌊m^(1/3)⌋)`，且**不采用** `⌊4(m/100)^(2/9)⌋`（那会给 0~1）。
5. **p 与判定同源**：`p < α` ⟺ `|stat| > crit`（同一份自助分布导出，不能各算一套）。
6. **确定性**：同 seed 两次逐位相同；不同 m/ℓ 结果不同。
7. **退化**：`n < min_n`、`m < 4`、`|φ̂| ≥ 0.99` → `method="degenerate"` + 全 NaN。

不依赖真实行情：全部在内存里构造 AR(1)。
"""
import math
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402

from common.factor_operator.mbb import (  # noqa: E402
    BOOT_N_BOOT, PHI_MAX, ar_residual, block_len_auto, block_mean_dist,
    block_mean_test, mbb_indices)


def _ar1(n: int, rho: float, mu: float = 0.0, sigma: float = 0.1,
         seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.empty(n)
    u[0] = rng.normal(0.0, sigma / math.sqrt(1.0 - rho ** 2))
    shock = rng.normal(0.0, sigma, n)
    for t in range(1, n):
        u[t] = rho * u[t - 1] + shock[t]
    return mu + u


def test_no_intercept_required():
    """反例护栏：带截距的 OLS 残差均值恒为 0 → 这条路必然功效为 0。"""
    x = _ar1(11, 0.4, 0.05, seed=3)
    A = np.column_stack([np.ones(len(x) - 1), x[:-1]])
    beta, *_ = np.linalg.lstsq(A, x[1:], rcond=None)
    resid_with_intercept = x[1:] - A @ beta
    assert abs(float(resid_with_intercept.mean())) < 1e-12, \
        "带截距残差均值应为 0（这正是不能用它的原因）"

    resid, phi = ar_residual(x)
    assert abs(float(resid.mean())) > 1e-6, "无截距残差均值必须保留信号，不能是 0"
    print(f"  ✓ 带截距残差均值 = {float(resid_with_intercept.mean()):.2e}（恒 0）；"
          f"无截距残差均值 = {float(resid.mean()):.6f}")


def test_residual_mean_sign():
    """无截距残差均值 ≈ μ(1−φ)，符号与 μ 同（长序列上成立）。"""
    for mu in (0.05, -0.05):
        x = _ar1(400, 0.5, mu, sigma=0.1, seed=11)
        resid, phi = ar_residual(x)
        expect = mu * (1.0 - phi)
        assert abs(float(resid.mean()) - expect) < 0.01, (mu, resid.mean(), expect)
        assert np.sign(resid.mean()) == np.sign(mu)
    print("  ✓ 长 AR(1) 上 mean(ε) ≈ μ(1−φ)，符号跟随 μ")


def test_block_len_rule():
    got = {m: block_len_auto(m) for m in (5, 7, 10, 18, 35, 98)}
    want = {5: 2, 7: 2, 10: 2, 18: 2, 35: 3, 98: 4}
    assert got == want, f"块长规则不对：{got} ≠ {want}"
    # 必须至少 2：ℓ=1 退化成 iid 重抽样，捕获不到自相关
    assert min(got.values()) >= 2
    print(f"  ✓ 块长 max(2, ⌊m^(1/3)⌋)：{got}")


def test_indices_shape_and_blocks():
    m, ell, B = 10, 2, 300
    rng = np.random.default_rng(0)
    idx = mbb_indices(m, ell, B, rng)
    assert idx.shape == (B, m), idx.shape
    assert idx.min() >= 0 and idx.max() <= m - 1
    # 块内连续：把 (B,m) 看成 ⌈m/ℓ⌉ 个长度 ℓ 的块，块内相邻索引差恒为 1
    k = int(math.ceil(m / ell))
    blocks = idx[:, : k * ell].reshape(B, k, ell)
    assert np.all(np.diff(blocks, axis=2) == 1), "块内索引必须连续"
    # 起点可重叠：大量抽样后 0..m-ℓ 每个起点都出现过
    starts = blocks[:, :, 0]
    assert set(np.unique(starts)) == set(range(m - ell + 1)), np.unique(starts)
    print(f"  ✓ (B,m)=({B},{m}) 索引矩阵：块内连续、起点覆盖 0..{m - ell}、可重叠")


def test_p_and_crit_equivalent():
    """p < α ⟺ |stat| > crit（同一份自助分布导出，不允许各算一套）。"""
    rng = np.random.default_rng(4)
    bad = 0
    for s in range(300):
        x = rng.normal(0.02, 0.12, 11)
        out = block_mean_test(x, alpha=0.10, n_boot=399)
        if out["method"] != "mbb":
            continue
        if (out["p_boot"] < 0.10) != (abs(out["stat"]) > out["crit"]):
            bad += 1
    assert bad == 0, f"p 与 |stat|>crit 有 {bad} 组不一致"
    print("  ✓ p < α 与 |stat| > crit 严格同结论（300 条序列）")


def test_deterministic():
    x = _ar1(11, -0.3, 0.04, seed=99)
    a = block_mean_test(x, alpha=0.25)
    _ = block_mean_test(_ar1(19, 0.4, seed=5), alpha=0.05)      # 中间插一次别的调用
    b = block_mean_test(x, alpha=0.25)
    for key in ("stat", "crit", "p_boot", "ci_lo", "ci_hi", "block_len"):
        assert a[key] == b[key], f"{key} 不可复现：{a[key]} ≠ {b[key]}"
    assert a["sens"] == b["sens"]
    # 不同块长必须给出不同的自助分布（否则说明 ell 没进随机流）
    other = block_mean_test(x, alpha=0.25, block_len=3)
    assert other["crit"] != a["crit"] or other["block_len"] == 2
    print(f"  ✓ 可复现：stat={a['stat']:.6f} crit={a['crit']:.6f} "
          f"p={a['p_boot']:.4f} ℓ={a['block_len']}")


def test_sensitivity_columns():
    x = _ar1(11, 0.2, 0.05, seed=21)
    out = block_mean_test(x, alpha=0.25)
    assert set(out["sens"]) == {2, 3, 4}, out["sens"]      # 默认 ℓ=2 也在里面
    assert isinstance(out["l_robust"], bool)
    print(f"  ✓ 块长敏感性 {dict((k, round(v, 4)) for k, v in out['sens'].items())} "
          f"l_robust={out['l_robust']}")


def test_degenerate():
    # n < min_n
    assert block_mean_test(_ar1(5, 0.0), alpha=0.25, min_n=6)["method"] == "degenerate"
    # m < 4（n=4 → m=3）
    out = block_mean_test(_ar1(4, 0.0), alpha=0.25, min_n=4)
    assert out["method"] == "degenerate", out
    # |phi| >= 0.99：×0.995 的近单位根序列
    n = 40
    x = np.empty(n)
    x[0] = 0.1
    for t in range(1, n):
        x[t] = 0.995 * x[t - 1] + 1e-6
    out = block_mean_test(x, alpha=0.25, min_n=6)
    assert out["method"] == "degenerate", out
    _, phi = ar_residual(x)
    assert not np.isfinite(phi) or abs(phi) < PHI_MAX
    print("  ✓ 退化：n<min_n / m<4 / |φ|≥0.99 → degenerate + NaN")


def main() -> int:
    print("[mbb] 分块自助检验自检：")
    test_no_intercept_required()
    test_residual_mean_sign()
    test_block_len_rule()
    test_indices_shape_and_blocks()
    test_p_and_crit_equivalent()
    test_deterministic()
    test_sensitivity_columns()
    test_degenerate()
    print(f"[mbb] ✓ self-test 通过（B={BOOT_N_BOOT}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
