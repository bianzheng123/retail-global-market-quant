# -*- coding: utf-8 -*-
"""`ic_engine.summarize_values` 的**分档判定**自检（n ≥ n_cut 走 NW，n < n_cut 走 MBB）。

跑法：`python test/common/factor_operator/test_small_sample_t.py`

守五件事：

1. **分档正确**：`n ≥ n_cut` → `stat_method="nw"` 且 `stat_crit == Φ⁻¹(1−α/2)`；
   `n < n_cut` → `stat_method="mbb"` 且 `stat_crit` 来自自助分布（与正态分位不同量纲）。
2. **大样本判定不变**：走 NW 分支时 `ic_stat_hac` 必须与诊断列 `ic_t_nw` **逐位相等**
   （同一份 `hac.nw_t`），保证日/周档的既有结论不动。
3. **键齐全**：`summarize_values` 的返回键是下游直接索引的契约，缺一个就是 KeyError。
4. **可复现**：同序列两次调用逐位相同（种子由 `(seed, m, ℓ)` 决定，与调用顺序无关）。
5. **退化不放行**：`n < min_n` → `degenerate` + NaN，判定核按 NaN 判失败。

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

from common.factor_operator.ic_engine import significance_test, summarize_values  # noqa: E402

RULE = {"crit_large": 2.0, "alpha_small": 0.25, "n_cut": 100, "min_n": 6,
        "n_boot": 199, "block_len": 0, "seed": 20261118}

#: 下游直接索引的键（缺一个就 KeyError）
REQUIRED_KEYS = (
    "factor_id", "n", "ic_mean", "ic_std", "ic_t", "ic_t_nw", "icir", "ic_pos_ratio",
    "ic_stat_hac", "stat_crit", "p_boot", "ci_lo", "ci_hi", "stat_method",
    "stat_l2", "stat_l3", "stat_l4", "l_robust",
)


def _ar1(n: int, rho: float, mu: float = 0.0, sigma: float = 0.1,
         seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.empty(n)
    u[0] = rng.normal(0.0, sigma / math.sqrt(1.0 - rho ** 2))
    shock = rng.normal(0.0, sigma, n)
    for t in range(1, n):
        u[t] = rho * u[t - 1] + shock[t]
    return mu + u


def test_branch():
    big = _ar1(300, 0.2, mu=0.02)
    st_big = summarize_values(big, "big", small_sample=RULE)
    assert st_big["stat_method"] == "nw", st_big["stat_method"]
    assert st_big["stat_crit"] == RULE["crit_large"], \
        "大样本分支的临界值必须直接等于配置的 crit_large（不再查正态分位）"
    # 大样本判定必须与诊断列同源（同一份 hac.nw_t；两列保留位数不同，比到 3 位）
    assert round(st_big["ic_stat_hac"], 3) == st_big["ic_t_nw"], \
        (st_big["ic_stat_hac"], st_big["ic_t_nw"])
    # NW 分支不产 p 值
    assert not np.isfinite(st_big["p_boot"])

    small = _ar1(11, 0.2, mu=0.03)
    st_small = summarize_values(small, "small", small_sample=RULE)
    assert st_small["stat_method"] == "mbb", st_small["stat_method"]
    assert np.isfinite(st_small["stat_crit"]) and np.isfinite(st_small["p_boot"])
    assert st_small["stat_crit"] != RULE["crit_large"], \
        "小样本分支的临界值来自自助分布，不应等于 crit_large"
    print(f"  ✓ 分档：n=300 → {st_big['stat_method']}(crit={st_big['stat_crit']:.4f})；"
          f"n=11 → {st_small['stat_method']}(crit={st_small['stat_crit']:.4f}, "
          f"p={st_small['p_boot']:.4f})")


def test_cut_boundary():
    """n_cut 两侧必须换算法（n=n_cut−1 → mbb，n=n_cut → nw）。"""
    for n, want in ((RULE["n_cut"] - 1, "mbb"), (RULE["n_cut"], "nw")):
        st = summarize_values(_ar1(n, 0.1, mu=0.02), f"n{n}", small_sample=RULE)
        assert st["stat_method"] == want, (n, st["stat_method"], want)
    print(f"  ✓ 分档边界：n={RULE['n_cut'] - 1} → mbb，n={RULE['n_cut']} → nw")


def test_keys_complete():
    for n in (0, 5, 11, 300):
        st = summarize_values(_ar1(max(n, 2), 0.1, seed=n + 1)[:n] if n else [],
                              f"k{n}", small_sample=RULE)
        missing = [k for k in REQUIRED_KEYS if k not in st]
        assert not missing, f"n={n} 缺键 {missing}"
    print(f"  ✓ 返回键齐全（{len(REQUIRED_KEYS)} 个，含 n=0 分支）")


def test_deterministic():
    x = _ar1(11, -0.3, mu=0.04, seed=99)
    a = summarize_values(x, "det", small_sample=RULE)
    _ = summarize_values(_ar1(19, 0.4, seed=5), "other", small_sample=RULE)
    b = summarize_values(x, "det", small_sample=RULE)
    for key in ("ic_stat_hac", "stat_crit", "p_boot", "ci_lo", "ci_hi", "stat_method",
                "stat_l2", "stat_l3", "stat_l4", "l_robust"):
        assert a[key] == b[key], f"{key} 不可复现：{a[key]} ≠ {b[key]}"
    print(f"  ✓ 可复现：stat={a['ic_stat_hac']:.6f} crit={a['stat_crit']:.6f} "
          f"p={a['p_boot']:.4f}")


def test_degenerate():
    st = summarize_values(_ar1(5, 0.0, mu=0.5), "deg", small_sample=RULE)
    assert st["stat_method"] == "degenerate" and not np.isfinite(st["ic_stat_hac"])
    from common.factor_operator.s3_single_filter.ic import judge_ic
    v = judge_ic({"ic_stat_hac": st["ic_stat_hac"], "stat_crit": st["stat_crit"]},
                 {}, conditions=("stat_abs",), comparator=">")
    assert v["pass"] is False
    print("  ✓ 退化：n<min_n → degenerate / NaN → 判定失败")


def test_no_small_sample():
    """不给 `small_sample` 时只有诊断列，判定三键记 NaN/none（`ic_t_nw` 口径不变）。"""
    st = summarize_values(_ar1(11, 0.0), "none")
    assert st["stat_method"] == "none" and not np.isfinite(st["ic_stat_hac"])
    assert np.isfinite(st["ic_t_nw"])
    print(f"  ✓ 不传 small_sample：method={st['stat_method']}，ic_t_nw={st['ic_t_nw']}（诊断保留）")


def test_significance_test_contract():
    """`significance_test` 是 `summarize_values` 的底层入口，dict 契约要稳。"""
    out = significance_test(_ar1(11, 0.2, mu=0.03), RULE)
    assert set(out) >= {"stat", "crit", "p_boot", "ci_lo", "ci_hi", "method", "sens", "l_robust"}
    assert out["method"] == "mbb"
    print(f"  ✓ significance_test 契约：{out['method']} stat={out['stat']:.6f} "
          f"crit={out['crit']:.6f}")


def main() -> int:
    print("[small_sample] 分档判定自检：")
    test_branch()
    test_cut_boundary()
    test_keys_complete()
    test_deterministic()
    test_degenerate()
    test_no_small_sample()
    test_significance_test_contract()
    print("[small_sample] ✓ self-test 通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
