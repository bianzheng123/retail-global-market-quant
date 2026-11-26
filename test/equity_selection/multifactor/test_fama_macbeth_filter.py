# -*- coding: utf-8 -*-
"""Fama–MacBeth **联合裁决 + 反向淘汰**自检（2026-11-20 重写）。

跑法：`python test/equity_selection/multifactor/test_fama_macbeth_filter.py`
（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-20 用户决议：判据由「单起点 + 逐轮贪婪增量」改为「全体候选同进一组截面回归、
> 共同确认各自 λ 是否非零，不达标者反向淘汰后**重估**」。守七件事：
> ① `period_lambda_joint` 的 λ 与「显式逐期多元 OLS 的对应系数」逐位一致（数值契约）；
> ② K=1 时与 FWL 版 `period_lambda_batch(controls=[])` 一致（退化契约）；
> ③ 端到端：两个真信号全保留、纯噪声被剔除；
> ④ **关键**：噪声即使排在第一位（旧算法里它会当起点并拖空整组）也不影响其余因子入选；
> ⑤ 完全共线的冗余因子被弥散度护栏挡下（below_resid_guard）；
> ⑥ 反向淘汰的**重估生效**：剔除一个因子后，其余因子的 |NW-t| 与上一轮不同；
> ⑦ 全噪声 → 淘汰至空（stop_reason 明示），且 `max_factors` 三态正确。
"""
import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("common.factor_operator.s4_group_filter.fama_macbeth_filter")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})

import numpy as np  # noqa: E402


def _as_forward(target: np.ndarray) -> np.ndarray:
    """把「与 F 同期」的目标改成 `R[t+1] = target[t]` 的 forward 面板。

    `fama_macbeth_select` 的入参契约是 `ic_ret_panels[h]`（`R[t+1] = fwd_h[t]`），
    内部会把 R 上移一行再回归；测试数据也必须按同一约定构造。
    """
    shifted = np.full_like(target, np.nan)
    shifted[1:] = target[:-1]
    return shifted


def _cols(*panels) -> np.ndarray:
    """若干 `(T,N)` → `(T,N,K)`。"""
    return np.stack([np.asarray(p, dtype="float64") for p in panels], axis=2)


def check_lambda_equals_explicit_ols() -> bool:
    """① 联合回归的 λ ≡ 显式逐期多元 OLS 的系数（同参数化）。"""
    rng = np.random.default_rng(11)
    T, N, K = 120, 200, 3
    F = [rng.standard_normal((T, N)) for _ in range(K)]
    ret = 0.06 * F[0] - 0.04 * F[1] + 0.03 * F[2] + 0.05 * rng.standard_normal((T, N))
    mask = np.ones((T, N), dtype=bool)
    lam, _ratios = period_lambda_joint(_cols(*F), ret, mask, 30)
    t_check = 7
    X = np.column_stack([np.ones(N), F[0][t_check], F[1][t_check], F[2][t_check]])
    beta, *_ = np.linalg.lstsq(X, ret[t_check], rcond=None)
    if not np.allclose(lam[t_check], beta[1:], atol=1e-9):
        print(f"[self-test] ✗ 联合 λ 与显式 OLS 不一致：{lam[t_check]} vs {beta[1:]}")
        return False
    return True


def check_single_factor_matches_fwl() -> bool:
    """② K=1 退化：与 `period_lambda_batch(controls=[])` 逐位一致。"""
    rng = np.random.default_rng(12)
    T, N = 150, 200
    f = rng.standard_normal((T, N))
    ret = 0.05 * f + 0.04 * rng.standard_normal((T, N))
    mask = np.ones((T, N), dtype=bool)
    lam_j, _ = period_lambda_joint(f[:, :, None], ret, mask, 30)
    lam_b, _ = period_lambda_batch(f[:, :, None], ret, [], mask, 30)
    if not np.allclose(lam_j, lam_b, atol=1e-10, equal_nan=True):
        bad = np.nanmax(np.abs(lam_j - lam_b))
        print(f"[self-test] ✗ K=1 与 FWL 版不一致（最大差 {bad:.3e}）")
        return False
    return True


def check_signals_kept_noise_dropped() -> bool:
    """③ 两个真信号全保留、纯噪声被剔除；规则/字段齐全。"""
    rng = np.random.default_rng(7)
    T, N = 400, 300
    f0 = rng.standard_normal((T, N))
    f1 = rng.standard_normal((T, N))
    noise = rng.standard_normal((T, N))
    ret = 0.006 * f0 - 0.005 * f1 + 0.02 * rng.standard_normal((T, N))
    mask = np.ones((T, N), dtype=bool)
    crit = {"min_inc_t": 2.0, "min_n": 30, "min_resid_ratio": 1e-3,
            "seg_rows": 100, "seg_min_rows": 10, "seg_nw_t": 2.0,
            "seg_reverse_ratio_max": 1.0, "min_effective_segs": 1}
    res = fama_macbeth_select({"f0": f0, "f1": f1, "noise": noise}, _as_forward(ret),
                              mask, ["f0", "f1", "noise"], crit, max_factors=None)
    if sorted(res["selected"]) != ["f0", "f1"]:
        print(f"[self-test] ✗ 期望 ['f0','f1']，实际 {res['selected']}（{res['stop_reason']}）")
        return False
    if res.get("rule") != "joint_backward" or int(res.get("n_candidates") or 0) != 3:
        print(f"[self-test] ✗ 结果字段不全：rule={res.get('rule')} n_candidates={res.get('n_candidates')}")
        return False
    if res["per_factor"]["noise"]["kept"]:
        print("[self-test] ✗ 噪声因子被标成保留")
        return False
    if not str(res["per_factor"]["noise"]["drop_reason"]).startswith("t_below"):
        print(f"[self-test] ✗ 噪声应因 t_below 被剔，实际 {res['per_factor']['noise']['drop_reason']}")
        return False
    return True


def check_noise_first_does_not_kill_group() -> bool:
    """④ 噪声排在第一位（旧算法会拿它当起点并整折归零）也必须不影响其余因子入选。"""
    rng = np.random.default_rng(21)
    T, N = 400, 300
    noise = rng.standard_normal((T, N))
    f0 = rng.standard_normal((T, N))
    f1 = rng.standard_normal((T, N))
    ret = 0.006 * f0 + 0.005 * f1 + 0.02 * rng.standard_normal((T, N))
    mask = np.ones((T, N), dtype=bool)
    crit = {"min_inc_t": 2.0, "min_n": 30, "min_resid_ratio": 1e-3}
    res = fama_macbeth_select({"noise": noise, "f0": f0, "f1": f1}, _as_forward(ret),
                              mask, ["noise", "f0", "f1"], crit, max_factors=None)
    if sorted(res["selected"]) != ["f0", "f1"]:
        print(f"[self-test] ✗ 首位置噪声不应拖空整组，实际 {res['selected']}（{res['stop_reason']}）")
        return False
    return True


def check_duplicate_blocked_by_resid_guard() -> bool:
    """⑤ 与组内其他因子完全共线的冗余项 → below_resid_guard。"""
    rng = np.random.default_rng(31)
    T, N = 300, 200
    size = rng.standard_normal((T, N))
    dup = size * 2.0 + 1.0
    good = rng.standard_normal((T, N))
    ret = -0.08 * size + 0.06 * good + 0.03 * rng.standard_normal((T, N))
    mask = np.ones((T, N), dtype=bool)
    crit = {"min_inc_t": 2.0, "min_n": 30, "min_resid_ratio": 1e-3}
    res = fama_macbeth_select({"size": size, "dup": dup, "good": good}, _as_forward(ret),
                              mask, ["size", "dup", "good"], crit, max_factors=None)
    if res["per_factor"]["dup"]["drop_reason"] != "below_resid_guard":
        print(f"[self-test] ✗ dup 应为 below_resid_guard，实际 "
              f"{res['per_factor']['dup']['drop_reason']}")
        return False
    if "dup" in res["selected"]:
        print(f"[self-test] ✗ dup 不应入选，实际 {res['selected']}")
        return False
    return True


def check_backward_reestimate_changes_t() -> bool:
    """⑥ 反向淘汰后重估生效：同一因子在两轮的 |NW-t| 必须不同（不是沿用一次联合的读数）。"""
    rng = np.random.default_rng(41)
    T, N = 350, 250
    f0 = rng.standard_normal((T, N))
    f1 = rng.standard_normal((T, N))
    f2 = f0 + 0.3 * rng.standard_normal((T, N))        # 与 f0 高度相关（抬高第一轮标准误）
    ret = 0.006 * f0 + 0.004 * f1 + 0.02 * rng.standard_normal((T, N))
    mask = np.ones((T, N), dtype=bool)
    crit = {"min_inc_t": 2.0, "min_n": 30, "min_resid_ratio": 1e-3}
    res = fama_macbeth_select({"f0": f0, "f1": f1, "f2": f2}, _as_forward(ret),
                              mask, ["f0", "f1", "f2"], crit, max_factors=None)
    rows_f0 = [row for row in res["steps"] if row["factor_id"] == "f0"]
    if len(rows_f0) < 2:
        print(f"[self-test] ✗ f0 应至少出现两轮，实际 {len(rows_f0)} 轮"
              f"（{res['stop_reason']}）")
        return False
    t_rounds = {row["lambda_nw_t"] for row in rows_f0}
    if len(t_rounds) < 2:
        print(f"[self-test] ✗ 重估未生效：f0 各轮 |NW-t| 相同 {t_rounds}")
        return False
    return True


def check_alignment_negative_control() -> bool:
    """⑦ 对齐负对照：拿「已实现收益」当因子必须一文不值（守住内部上移一行）。"""
    rng = np.random.default_rng(51)
    T, N = 300, 200
    size = rng.standard_normal((T, N))
    ret = -0.08 * size + 0.03 * rng.standard_normal((T, N))
    mask = np.ones((T, N), dtype=bool)
    crit = {"min_inc_t": 2.0, "min_n": 30, "min_resid_ratio": 1e-3}
    fwd = _as_forward(ret)
    res = fama_macbeth_select({"size": size, "past": fwd}, fwd, mask,
                              ["size", "past"], crit, max_factors=None)
    if "past" in res["selected"]:
        print(f"[self-test] ✗ 已实现收益当因子不应入选，实际 {res['selected']}")
        return False
    return True


def check_segment_stability_on_joint_lambda() -> bool:
    """⑧ 方向稳定性判在联合 λ 序列上：先正后反的被拒，前强后弱的保留。"""
    rng = np.random.default_rng(61)
    T2, N2 = 480, 120
    mask2 = np.ones((T2, N2), dtype=bool)
    size2 = rng.standard_normal((T2, N2))
    flip = rng.standard_normal((T2, N2))
    weak = rng.standard_normal((T2, N2))
    pos = np.arange(T2)
    prof_flip = np.where(pos < 360, 0.35, -0.55)      # 前 6 段同向、后 2 段强反号
    prof_weak = np.where(pos < 120, 0.35, 0.0)        # 前 2 段强、后 6 段无信号
    ret2 = (-0.10 * size2
            + prof_flip[:, None] * flip
            + prof_weak[:, None] * weak
            + 0.05 * rng.standard_normal((T2, N2)))
    seg_crit = {"min_inc_t": 2.0, "min_n": 30, "min_resid_ratio": 1e-3,
                "seg_rows": 60, "seg_min_rows": 10, "seg_nw_t": 2.0,
                "seg_reverse_ratio_max": 0.0, "min_effective_segs": 1}
    res = fama_macbeth_select({"size": size2, "flip": flip, "weak": weak}, _as_forward(ret2),
                              mask2, ["size", "flip", "weak"], seg_crit, max_factors=None)
    if "weak" not in res["selected"]:
        print(f"[self-test] ✗ 弱段同向的因子应入选，实际 {res['selected']}（{res['stop_reason']}）")
        return False
    if "flip" in res["selected"]:
        print(f"[self-test] ✗ 先正后反的因子应被拒，实际 {res['selected']}")
        return False
    reason = str(res["per_factor"]["flip"]["drop_reason"])
    if "reverse_unstable" not in reason:
        print(f"[self-test] ✗ flip 应记 reverse_unstable，实际 {reason!r}")
        return False
    return True


def check_all_noise_empties_and_cap() -> bool:
    """⑨ 全噪声 → 淘汰至空；`max_factors` 三态（None / 正整数截断）。"""
    rng = np.random.default_rng(71)
    T, N = 300, 200
    mask = np.ones((T, N), dtype=bool)
    gs = [rng.standard_normal((T, N)) for _ in range(3)]
    ret = sum(0.06 * g for g in gs) + 0.03 * rng.standard_normal((T, N))
    crit = {"min_inc_t": 2.0, "min_n": 30, "min_resid_ratio": 1e-3}
    panels = {f"g{i + 1}": g for i, g in enumerate(gs)}
    r_all = fama_macbeth_select(panels, _as_forward(ret), mask, list(panels), crit,
                                max_factors=None)
    if sorted(r_all["selected"]) != sorted(panels):
        print(f"[self-test] ✗ 三个真信号应全留，实际 {r_all['selected']}（{r_all['stop_reason']}）")
        return False
    r_cap = fama_macbeth_select(panels, _as_forward(ret), mask, list(panels), crit,
                                max_factors=2)
    if len(r_cap["selected"]) != 2 or "max_factors=2" not in r_cap["stop_reason"]:
        print(f"[self-test] ✗ max_factors=2 应截断，实际 {r_cap['selected']}"
              f"（{r_cap['stop_reason']}）")
        return False
    # 全噪声：门槛不可达 → 淘汰至空
    r_bad = fama_macbeth_select(panels, _as_forward(rng.standard_normal((T, N))), mask,
                                list(panels), {"min_inc_t": 99.0, "min_n": 30})
    if r_bad["selected"] or "淘汰至空" not in r_bad["stop_reason"]:
        print(f"[self-test] ✗ 门槛不可达应淘汰至空，实际 {r_bad['selected']}"
              f"（{r_bad['stop_reason']}）")
        return False
    return True


def _self_test() -> int:
    checks = [
        ("联合 λ ≡ 显式 OLS", check_lambda_equals_explicit_ols),
        ("K=1 与 FWL 一致", check_single_factor_matches_fwl),
        ("真信号全留 / 噪声剔除", check_signals_kept_noise_dropped),
        ("首位置噪声不拖空整组", check_noise_first_does_not_kill_group),
        ("完全共线 → 弥散度护栏", check_duplicate_blocked_by_resid_guard),
        ("反向淘汰重估生效", check_backward_reestimate_changes_t),
        ("对齐负对照（已实现收益）", check_alignment_negative_control),
        ("方向稳定性（联合 λ）", check_segment_stability_on_joint_lambda),
        ("全噪声淘汰至空 + max_factors", check_all_noise_empties_and_cap),
    ]
    ok = True
    for name, fn in checks:
        try:
            passed = bool(fn())
        except Exception as exc:                              # noqa: BLE001
            print(f"[self-test] ✗ {name} 抛异常：{type(exc).__name__}: {exc}")
            passed = False
        if passed:
            print(f"  ✓ {name}")
        else:
            print(f"  ✗ {name}")
            ok = False
    print(f"[self-test] {'✓ FMB 联合裁决自检通过' if ok else '失败'}"
          f"（{len(checks)} 组）")
    return 0 if ok else 1


def main() -> int:
    return int(_self_test())


if __name__ == "__main__":
    raise SystemExit(main())
