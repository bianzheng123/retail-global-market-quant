# -*- coding: utf-8 -*-
"""风险平价权重自检（`src/equity_selection/multifactor/s5_composite/risk_parity.py`）。

跑法：`python test/equity_selection/multifactor/test_risk_parity.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `src/equity_selection/multifactor/s5_composite/risk_parity.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
> 断言函数是原样搬过来的（口径不变）；本文件用 `globals().update(vars(_M))` 把被检模块的
> 全部模块级名字（含 `np` / `pd` 与私有辅助函数）注入命名空间，故函数体可以逐字复用。
"""
import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("equity_selection.multifactor.s5_composite.risk_parity")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test() -> int:
    """口径守卫（不依赖真实数据）。返回 0=全绿，1=有断言失败。"""
    fails = []

    def chk(name, cond, detail=""):
        if not cond:
            fails.append(f"{name} {detail}")
        print(f"  {'✓' if cond else '✗'} {name}{(' ' + detail) if detail else ''}")

    print("[risk-parity] self-test")

    # ① 对角协方差 → 1/σ 解析解；RC 各 1/N
    sig = np.array([0.01, 0.02, 0.04])
    cov_d = np.diag(sig ** 2)
    w, info = solve_erc(cov_d)
    want = erc_closed_form_diag(sig ** 2)
    chk("对角阵 ERC = 1/σ", w is not None and np.allclose(w, want, atol=1e-4),
        f"{None if w is None else np.round(w, 4)} vs {np.round(want, 4)}")
    rc, mrc, sp = risk_contributions(w, cov_d)
    chk("RC 各 1/N", np.allclose(rc, 1.0 / len(sig), atol=1e-4), str(np.round(rc, 4)))
    chk("Σw = 1", abs(float(np.sum(w)) - 1.0) < 1e-8)
    chk("w ≥ 0", bool(np.all(w >= -1e-12)))
    chk("σ_p = sqrt(wᵀΣw)", abs(sp - float(np.sqrt(w @ cov_d @ w))) < 1e-12)

    # ② 等波动 + 等相关 → ERC 就是等权
    n = 4
    corr = np.full((n, n), 0.3)
    np.fill_diagonal(corr, 1.0)
    cov_eq = corr * 0.02 ** 2
    w2, _ = solve_erc(cov_eq)
    chk("等波动等相关 → 等权", np.allclose(w2, 1.0 / n, atol=1e-5), str(np.round(w2, 4)))

    # ③ 高相关时 ERC 与等权不同（说明风险预算真的在起作用）
    corr2 = np.array([[1.0, 0.95, 0.0], [0.95, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cov2 = corr2 * 0.02 ** 2
    w3, _ = solve_erc(cov2)
    chk("高相关对权重被压低（≠ 等权）", abs(w3[0] - 1.0 / 3) > 0.02,
        f"w={np.round(w3, 4)}")

    # ④ 收缩后正定：T < N 的病态样本
    rng = np.random.default_rng(7)
    X = rng.standard_normal((6, 8)) * 0.01
    X[:, 1] = X[:, 0]                       # 完全共线
    S = shrink_cov(X, method="ledoit_wolf")
    eig = np.linalg.eigvalsh(S)
    chk("收缩后正定（T<N 且含完全共线列）", bool(eig.min() > 0), f"λmin={eig.min():.2e}")
    S_raw = shrink_cov(X, method="none")
    chk("未收缩样本协方差秩亏", bool(np.linalg.eigvalsh(S_raw).min() < 1e-12))

    # ⑤ 单因子 → w = 1
    w1, _ = solve_erc(np.array([[0.0004]]))
    chk("单因子 w=1", w1 is not None and abs(float(w1[0]) - 1.0) < 1e-12)

    # ⑥ 无前视：未来观测改动不影响当期权重
    days = [f"2020{m:02d}{d:02d}" for m in range(1, 13) for d in (3, 10, 17, 24)]
    idx = pd.to_datetime(days).strftime("%Y%m%d")
    base = np.cumsum(rng.standard_normal((len(idx), 2)) * 0.001, axis=0)
    R1 = pd.DataFrame(base, index=idx, columns=["f1", "f2"])
    R2 = R1.copy()
    cut = 30
    R2.iloc[cut:] = R2.iloc[cut:] * 50.0 + 0.5     # 未来被彻底改写
    W1 = rolling_weights(R1, list(idx), cov_window=20, cov_freq="daily", min_obs=10)
    W2 = rolling_weights(R2, list(idx), cov_window=20, cov_freq="daily", min_obs=10)
    same = np.allclose(W1.iloc[:cut].to_numpy(dtype=float),
                       W2.iloc[:cut].to_numpy(dtype=float), equal_nan=True)
    chk("无前视（改写未来不影响当期权重）", same)

    # ⑦ 月频：月内权重沿用（重算次数 ≈ 月份数）
    Wm, dm = rolling_weights(R1, list(idx), cov_window=20, cov_freq="monthly",
                             min_obs=10, return_diag=True)
    chk("月频重算次数 ≤ 月份数", 0 < dm["n_recompute"] <= 12, f"n_recompute={dm['n_recompute']}")
    m6 = [d for d in Wm.index if d.startswith("202006")]
    same_month = (len(m6) >= 2
                  and np.allclose(Wm.loc[m6].to_numpy(dtype=float),
                                  Wm.loc[m6[0]].to_numpy(dtype=float)[None, :],
                                  equal_nan=True))
    chk("月频月内沿用（同月各行权重相同）", same_month)
    chk("月频行非全空", int(Wm.notna().any(axis=1).sum()) > 0)

    # ⑧ 做空边界可行性
    try:
        solve_erc(cov_eq, allow_short=True, max_short=0.5)
        bad = True
    except SystemExit:
        bad = False
    chk("做空额度不可行时报错", not bad)
    ws_, _ = solve_erc(cov_eq, allow_short=True, max_short=0.05)
    chk("做空额度可行时正常返回", ws_ is not None and abs(float(ws_.sum()) - 1.0) < 1e-8)

    # ⑨ 符号：apply_signs 只翻方向、不改风险预算
    W = pd.DataFrame({"f1": [0.7], "f2": [0.3]})
    Ws = apply_signs(W, {"f1": -1, "f2": 1})
    chk("apply_signs 只翻符号", abs(Ws["f1"].iloc[0] + 0.7) < 1e-12
        and abs(Ws["f2"].iloc[0] - 0.3) < 1e-12)

    # ⑩ 分位多空：构造「因子值越大收益越差」的合成面板，多空收益应为负
    days10 = [f"2021{m:02d}{d:02d}" for m in range(1, 7) for d in range(1, 25)]
    codes = [f"s{i:02d}" for i in range(60)]
    rets = pd.DataFrame(rng.standard_normal((len(days10), len(codes))) * 0.01,
                        index=days10, columns=codes)
    fval = pd.DataFrame(rng.standard_normal((len(days10), len(codes))),
                        index=days10, columns=codes)
    # 让 t+1 收益与 t 日因子值负相关：模拟「因子值越大、下期越差」
    for k in range(len(days10) - 1):
        rets.iloc[k + 1] = -0.05 * fval.iloc[k].to_numpy() + \
            rng.standard_normal(len(codes)) * 0.002
    pools10 = {d: codes for d in days10}
    R = factor_longshort_returns(["f_neg"], lambda f: fval, rets, days10, pools10,
                                 n_groups=5, freq="monthly", min_names=20)
    # 因子值↑→下期收益↓ ⇒ 低分位组赚钱、多空（组1 − 组5）为**正**；方向翻转交给 factor_signs
    chk("分位多空方向正确（因子值↑→收益↓ 时 R>0）",
        len(R) > 0 and float(np.nanmean(R["f_neg"].to_numpy())) > 0,
        f"mean={np.nanmean(R['f_neg'].to_numpy()):.5f}" if len(R) else "empty")

    print(f"[risk-parity] self-test {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return 0 if not fails else 1


def main() -> int:
    return int(_self_test())


if __name__ == "__main__":
    raise SystemExit(main())
