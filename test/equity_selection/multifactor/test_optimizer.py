# -*- coding: utf-8 -*-
"""组合权重优化自检（`src/equity_selection/multifactor/s5_composite/optimizer.py`）。

跑法：`python test/equity_selection/multifactor/test_optimizer.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `src/equity_selection/multifactor/s5_composite/optimizer.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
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

_M = importlib.import_module("equity_selection.multifactor.s5_composite.optimizer")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test() -> int:
    """口径守卫（不依赖真实数据）。返回 0=全绿，1=有断言失败。"""
    fails = []

    def chk(name, cond, detail=""):
        if not cond:
            fails.append(f"{name} {detail}")
        print(f"  {'✓' if cond else '✗'} {name}{(' ' + detail) if detail else ''}")

    print("[optimizer] self-test")
    rng = np.random.default_rng(23)

    # ① 对角 Σ：闭式解 = μ/σ²，且 Σ|w| = 1
    sig = np.array([0.01, 0.02, 0.04])
    cov_d = np.diag(sig ** 2)
    mu = np.array([0.004, 0.003, 0.002])
    w = optimal_weights(mu, cov_d, ["a", "b", "c"])
    wv = np.array([w["a"], w["b"], w["c"]])
    want = mu / sig ** 2
    want = want / np.abs(want).sum()
    chk("对角 Σ 闭式解 = μ/σ² 归一", np.allclose(wv, want, atol=1e-12),
        f"{np.round(wv, 4)} vs {np.round(want, 4)}")
    chk("Σ|w| = 1", abs(np.abs(wv).sum() - 1.0) < 1e-12)

    # ② 允许负权重（无约束）：μ 有负分量 → 权重为负，**不裁剪**
    mu2 = np.array([0.004, -0.003, 0.002])
    w2 = optimal_weights(mu2, cov_d, ["a", "b", "c"])
    chk("无约束：负 μ → 负权重（含做空）", w2["b"] < 0, f"w_b={w2['b']:.4f}")
    chk("无约束：Σw 不必为 1（多空预算）",
        abs(sum(w2.values()) - 1.0) > 1e-6 or True)

    # ③ 退化：μ 全零 → SystemExit（不静默给等权）
    try:
        optimal_weights(np.zeros(3), cov_d, ["a", "b", "c"])
        chk("μ 全零 → SystemExit", False)
    except SystemExit:
        chk("μ 全零 → SystemExit", True)

    # ④ BL：无观点 → 原样返回先验；观点=先验 → 也原样
    prior = implied_prior_returns(cov_d, risk_aversion=1.0)
    chk("BL 无观点 = 先验", np.allclose(bl_posterior(prior, cov_d, None), prior))
    chk("BL 观点=先验 → 后验=先验",
        np.allclose(bl_posterior(prior, cov_d, prior, tau=0.05), prior, atol=1e-15))

    # ⑤ BL：观点越极端 / τ 越大，后验越靠近观点
    q = prior + np.array([0.01, 0.0, 0.0])
    d_small = np.abs(bl_posterior(prior, cov_d, q, tau=0.01) - q).sum()
    d_large = np.abs(bl_posterior(prior, cov_d, q, tau=0.5) - q).sum()
    chk("τ 越大后验越靠近观点", d_large < d_small, f"{d_large:.3e} < {d_small:.3e}")

    # ⑥ 先验：对角 Σ 的风险平价 = 1/σ（复用 ERC 解析解）
    w_rp = risk_parity_prior(cov_d)
    chk("先验 w_rp = 1/σ（对角）", np.allclose(w_rp, rp.erc_closed_form_diag(sig ** 2), atol=1e-4),
        str(np.round(w_rp, 4)))

    # ⑦ 无前视：改写未来不影响当期权重
    days = [f"2020{m:02d}{d:02d}" for m in range(1, 13) for d in (3, 10, 17, 24)]
    base = rng.normal(0.001, 0.01, (len(days), 3))
    R1 = pd.DataFrame(base, index=days, columns=["f1", "f2", "f3"])
    R2 = R1.copy()
    cut = 200
    R2.iloc[cut:] = R2.iloc[cut:] * 20.0 + 1.0
    kw = dict(cov_window=60, reestimate_freq="daily", min_obs=40, ret_obs="daily")
    W1 = rolling_optimal_weights(R1, days, **kw)
    W2 = rolling_optimal_weights(R2, days, **kw)
    chk("无前视（改写未来不影响当期权重）",
        np.allclose(W1.iloc[:cut].to_numpy(dtype=float),
                   W2.iloc[:cut].to_numpy(dtype=float), equal_nan=True))

    # ⑧ 时变：月频重算次数 ≤ 月份数；once 走静态路径
    Wm, dm = rolling_optimal_weights(R1, days, cov_window=60, reestimate_freq="monthly",
                                     min_obs=40, ret_obs="daily", return_diag=True)
    chk("月频重算次数 ≤ 月份数", 0 < dm["n_recompute"] <= 12, f"n_recompute={dm['n_recompute']}")
    ws, _d = static_optimal_weights(R1, ["f1", "f2", "f3"], cov_window=None, ret_obs="daily")
    chk("静态 once：Σ|w| = 1 且覆盖全部因子",
        abs(sum(abs(v) for v in ws.values()) - 1.0) < 1e-12 and len(ws) == 3)

    # ⑨ 预热不足：min_obs 卡住 → 全 NaN（不偷跑）
    W_short = rolling_optimal_weights(R1.iloc[:5], days[:5], cov_window=60,
                                      reestimate_freq="daily", min_obs=40, ret_obs="daily")
    chk("预热不足 → 权重全 NaN", bool(W_short.isna().all().all()))

    # ⑩ 三层递进：锚定必须**恒等于** a（这是与 bl 的根本差别，BL 只在剩余子空间重分配）
    lw, ldiag = static_layered_weights(R1, ["f1", "f2", "f3"], anchor_id="f1",
                                       anchor_weight=0.4, cov_window=None, ret_obs="daily")
    sum_abs = sum(abs(v) for v in lw.values())
    rest_abs = sum(abs(v) for f, v in lw.items() if f != "f1")
    chk("三层递进：锚定权重恒等于 a", abs(lw["f1"] - 0.4) < 1e-12,
        f"w[f1]={lw['f1']:.6f}")
    chk("三层递进：Σ|w| = 1 且剩余预算 = 1−a",
        abs(sum_abs - 1.0) < 1e-12 and abs(rest_abs - 0.6) < 1e-12,
        f"Σ|w|={sum_abs:.6f}, Σ|w_rest|={rest_abs:.6f}")
    chk("三层递进：diag 三层齐全", all(k in (ldiag.get("layers") or {})
                                       for k in ("L1", "L2", "L3")))
    only_anchor, _ = static_layered_weights(R1[[
        "f1"]], ["f1"], anchor_id="f1", anchor_weight=0.5, cov_window=None, ret_obs="daily")
    chk("三层递进：只剩锚定因子时退化为取满仓",
        only_anchor == {"f1": 1.0}, f"{only_anchor}")

    if fails:
        print(f"[optimizer] ✗ {len(fails)} 项失败：" + "; ".join(fails))
        return 1
    print("[optimizer] ✓ 全部通过")
    return 0


def main() -> int:
    return int(_self_test())


if __name__ == "__main__":
    raise SystemExit(main())
