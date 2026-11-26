# -*- coding: utf-8 -*-
"""`judge_ic` 与两域**判定语义**的逐位对拍自检。

跑法：`python test/common/factor_operator/test_judge_ic.py`

为什么存在（2026-11-13）：`judge_ic` 是把选股 `freq_stats`（严格 `>`）与择时
`ic_gate`（含 `min_n`、`>=`）两份判定合并后的唯一核。合并的**唯一允许结果**是
:「同输入同输出」，所以这里把判定逻辑原样内联当 golden，逐组对拍：

* 选股口径：`abs(x) > thr`（严格大于）+ 外层 `n > 1` 前置，**不判 min_n**；
* 择时口径：`abs(x) >= thr` + `n >= min_n`；
* 边界值（恰好等于阈值）、NaN / None / 缺键、负值（反向因子）、零方差统计量。

2026-11-16 起条件名 `ic_abs` 改名 `ic_spearman_abs`（两域同步），选股侧另加
`ic_pearson_abs`（`SCREEN_IC_CONDITIONS` 五条件）。

2026-11-18 起 `nw_t_abs` 改名 `t_abs`，且**门槛不再从 rule 读**：它比的是
`metrics["ic_stat_hac"]` 与 `metrics["stat_crit"]`（后者由有效期数现算——n≥n_cut 用正态分位、
n<n_cut 用分块 bootstrap 的自主分位）。所以 golden 里的阈值也取自 metrics。

不依赖真实行情：全部在内存里构造。
"""
import itertools
import math
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402

from common.factor_operator.s3_single_filter.ic import (  # noqa: E402
    IC_CONDITIONS, SCREEN_IC_CONDITIONS, judge_ic)


def _abs_gt(value, threshold) -> bool:
    """`|实测| > 门槛`；任一非有限 → False（与 `judge_ic` 的 NaN 语义一致）。"""
    try:
        v, t = float(value), float(threshold)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(v) and np.isfinite(t) and abs(v) > t)


# --------------------------------------------------------------------------- #
# golden：选股 `freq_stats` 的四条件判定（阈值口径与 `judge_ic` 完全一致）
# --------------------------------------------------------------------------- #
def _ref_stock(metrics, crit):
    n_eff = int(metrics.get("n", 0) or 0)
    win = metrics.get("win_ratio")
    win = float(win) if win is not None and math.isfinite(float(win)) else 0.0
    failed = [
        name for name, ok in (
            ("ic_spearman_abs", _abs_gt(metrics.get("ic_mean"), crit["ic_spearman_abs"])),
            ("icir_abs", _abs_gt(metrics.get("icir"), crit["icir_abs"])),
            ("stat_abs", _abs_gt(metrics.get("ic_stat_hac"), metrics.get("stat_crit"))),
            ("pos_min", win > crit["pos_min"]),
        ) if not ok
    ]
    return bool(n_eff > 1 and not failed), "|".join(failed)


# --------------------------------------------------------------------------- #
# golden：择时 `ic_gate` 的五条件判定（`>=` + 独立观测数下限）
# --------------------------------------------------------------------------- #
def _ref_timing(metrics, crit):
    n = int(metrics.get("n") or 0)
    ic_mean, icir, t = metrics.get("ic_mean"), metrics.get("icir"), metrics.get("ic_stat_hac")
    win_ratio = metrics.get("win_ratio")
    fails = []
    if n < int(crit["min_n"]):
        fails.append("min_n")
    if ic_mean is None or not np.isfinite(ic_mean) or abs(ic_mean) < float(crit["ic_spearman_abs"]):
        fails.append("ic_spearman_abs")
    if icir is None or not np.isfinite(icir) or abs(icir) < float(crit["icir_abs"]):
        fails.append("icir_abs")
    if t is None or not np.isfinite(t) or abs(t) < float(metrics.get("stat_crit", 0.0)):
        fails.append("stat_abs")
    if win_ratio is None or win_ratio < float(crit["pos_min"]):
        fails.append("pos_min")
    return not fails, "|".join(fails)


def test_stock_equivalence():
    """选股口径：4 条件 + 严格 `>`，`n > 1` 前置在外层（不含 Pearson，见下一个用例）。"""
    crit = {"ic_spearman_abs": 0.02, "icir_abs": 0.2, "t_alpha": 0.05, "pos_min": 0.6,
            "min_periods": 16}
    values = [-0.5, -0.02, -0.019999, 0.0, 0.019999, 0.02, 0.020001, 0.5,
              float("nan"), None]
    bad = 0
    for ic_mean, icir, t, crit_t, win, n in itertools.product(
            values, [-0.3, -0.2, 0.19999, 0.2, 0.21, float("nan"), None],
            [-3.0, -2.0, 1.999, 2.0, 2.1, None], [2.0, 2.5, float("nan")],
            [0.0, 0.5999, 0.6, 0.61, None], [0, 1, 2, 30]):
        metrics = {"ic_mean": ic_mean, "icir": icir, "ic_stat_hac": t, "stat_crit": crit_t,
                   "win_ratio": win, "n": n}
        exp_pass, exp_fail = _ref_stock(metrics, crit)
        v = judge_ic(metrics, crit,
                     conditions=("ic_spearman_abs", "icir_abs", "stat_abs", "pos_min"),
                     comparator=">")
        got_pass = bool(n > 1 and v["pass"])
        if got_pass != exp_pass or v["fail_on"] != exp_fail:
            bad += 1
            if bad <= 5:
                print(f"  ✗ 选股不一致 {metrics} → 期望 {exp_pass}/{exp_fail!r}，"
                      f"实得 {got_pass}/{v['fail_on']!r}")
    assert bad == 0, f"选股口径有 {bad} 组不一致"
    print("  ✓ 选股口径 4 条件（严格 >）与 golden 逐位一致")


def test_stock_dual_condition():
    """选股五条件（含 Pearson）：任一不过即淘汰，`fail_on` 顺序 = `SCREEN_IC_CONDITIONS`。"""
    assert SCREEN_IC_CONDITIONS == (
        "ic_spearman_abs", "ic_pearson_abs", "icir_abs", "stat_abs", "pos_min"), \
        "选股条件集顺序变了：`fail_on` 拼接顺序会随之改变"
    crit = {"ic_spearman_abs": 0.02, "ic_pearson_abs": 0.02,
            "icir_abs": 0.2, "t_alpha": 0.05, "pos_min": 0.6}
    base = {"n": 30, "ic_mean": 0.03, "ic_mean_pearson": 0.03,
            "icir": 0.3, "ic_stat_hac": 2.5, "stat_crit": 2.0, "win_ratio": 0.7}
    assert judge_ic(base, crit, conditions=SCREEN_IC_CONDITIONS, comparator=">")["pass"] is True

    # 双 IC 是「或」组（2026-11-20 用户决议）：Pearson 单独不过、Rank IC 过 → 该组通过，
    # 但 Pearson 单项仍在 detail 里记为未通过（供审计看两条各差多少）
    weak_p = dict(base, ic_mean_pearson=0.019)
    v = judge_ic(weak_p, crit, conditions=SCREEN_IC_CONDITIONS, comparator=">")
    assert v["pass"] is True and v["fail_on"] == "", v
    assert v["detail"]["ic_pearson_abs"][2] is False, "Pearson 单项应记为未通过"

    # 两项都不够 → 按条件集顺序拼接
    weak_both = dict(base, ic_mean=0.019, ic_mean_pearson=0.019)
    v = judge_ic(weak_both, crit, conditions=SCREEN_IC_CONDITIONS, comparator=">")
    assert v["fail_on"] == "ic_spearman_abs|ic_pearson_abs", v

    # 两口径方向相反、但绝对值都过门槛 → 仍通过（方向由调用方另行记 sign_agree）
    opposite = dict(base, ic_mean=0.03, ic_mean_pearson=-0.03)
    assert judge_ic(opposite, crit, conditions=SCREEN_IC_CONDITIONS, comparator=">")["pass"] is True

    # Pearson 缺失 → 该单项判失败（不当通过）；「或」组里 Rank IC 仍过 → 整条仍通过
    missing = {k: v for k, v in base.items() if k != "ic_mean_pearson"}
    v = judge_ic(missing, crit, conditions=SCREEN_IC_CONDITIONS, comparator=">")
    assert v["pass"] is True and v["fail_on"] == "", v
    assert v["detail"]["ic_pearson_abs"][2] is False, "缺失的 Pearson 必须记未通过"

    # 显著性：`stat_crit` 缺失/NaN → 该条件判失败（**不看 rule 里的 t_alpha**）
    no_crit = {k: v for k, v in base.items() if k != "stat_crit"}
    v = judge_ic(no_crit, crit, conditions=SCREEN_IC_CONDITIONS, comparator=">")
    assert v["pass"] is False and v["fail_on"] == "stat_abs", v
    print("  ✓ 选股口径 5 条件（含 Pearson，严格 >）语义符合预期")


def test_timing_equivalence():
    """择时口径：5 条件（含 min_n）+ `>=`，**不含 Pearson**。"""
    crit = {"min_n": 48, "ic_spearman_abs": 0.02, "icir_abs": 0.2, "t_alpha": 0.05,
            "pos_min": 0.6, "predict_days": 20}
    assert "ic_pearson_abs" not in IC_CONDITIONS, \
        "择时共用条件集不得含 Pearson（择时阈值字典没有该键，会 KeyError）"
    values = [-0.5, -0.02, -0.019999, 0.0, 0.019999, 0.02, 0.020001, 0.5,
              float("nan"), None]
    bad = 0
    for ic_mean, icir, t, crit_t, win, n in itertools.product(
            values, [-0.3, -0.2, 0.19999, 0.2, 0.21, float("nan"), None],
            [-3.0, -2.0, 1.999, 2.0, 2.1, None], [2.0, 2.5],
            [0.0, 0.5999, 0.6, 0.61, None], [0, 47, 48, 49, 1000]):
        metrics = {"ic_mean": ic_mean, "icir": icir, "ic_stat_hac": t, "stat_crit": crit_t,
                   "win_ratio": win, "n": n}
        exp_pass, exp_fail = _ref_timing(metrics, crit)
        v = judge_ic(metrics, crit, conditions=IC_CONDITIONS, comparator=">=")
        if v["pass"] != exp_pass or v["fail_on"] != exp_fail:
            bad += 1
            if bad <= 5:
                print(f"  ✗ 择时不一致 {metrics} → 期望 {exp_pass}/{exp_fail!r}，"
                      f"实得 {v['pass']}/{v['fail_on']!r}")
    assert bad == 0, f"择时口径有 {bad} 组不一致"
    print("  ✓ 择时口径 5 条件（>=，含 min_n）与 golden 逐位一致")


def test_boundary_and_contract():
    """边界语义：恰好等于阈值 / NaN / 缺键 / 非法参数。"""
    crit = {"ic_spearman_abs": 0.02, "icir_abs": 0.2, "t_alpha": 0.05, "pos_min": 0.6}
    eq = {"n": 30, "ic_mean": 0.02, "icir": 0.2, "ic_stat_hac": 2.0, "stat_crit": 2.0,
          "win_ratio": 0.6}
    assert judge_ic(eq, crit, conditions=("ic_spearman_abs",), comparator=">")["pass"] is False, \
        "严格 > 时等于阈值应失败"
    assert judge_ic(eq, crit, conditions=("ic_spearman_abs",), comparator=">=")["pass"] is True, \
        ">= 时等于阈值应通过"
    assert judge_ic(eq, crit, conditions=("stat_abs",), comparator=">")["pass"] is False, \
        "t 条件严格 > 时等于临界值应失败"
    assert judge_ic(eq, crit, conditions=("stat_abs",), comparator=">=")["pass"] is True, \
        "t 条件 >= 时等于临界值应通过"

    # 缺键 → 按 NaN 判失败（不是 KeyError）
    v = judge_ic({}, crit, conditions=("ic_spearman_abs", "pos_min"), comparator=">=")
    assert v["pass"] is False and v["fail_on"] == "ic_spearman_abs|pos_min"

    # NaN / None / 不可解析字符串 → 失败
    for bad in (float("nan"), None, "abc"):
        v = judge_ic({"ic_mean": bad}, crit, conditions=("ic_spearman_abs",), comparator=">=")
        assert v["pass"] is False, f"{bad!r} 应判失败"

    # 反向因子：取绝对值后通过
    v = judge_ic({"ic_mean": -0.05}, crit, conditions=("ic_spearman_abs",), comparator=">=")
    assert v["pass"] is True, "反向因子应取绝对值后通过"

    # 非法 comparator / 未知条件名 → 立即可见
    for kwargs in ({"comparator": "!="}, {"conditions": ("ic_abs_typo",)}):
        try:
            judge_ic(eq, crit, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kwargs} 应抛 ValueError")

    # detail 三元组结构
    v = judge_ic(eq, crit, conditions=("ic_spearman_abs",), comparator=">=")
    assert v["detail"]["ic_spearman_abs"] == (0.02, 0.02, True)
    print("  ✓ 边界语义（等于阈值 / NaN / 缺键 / 反向 / 非法参数）符合预期")


def main():
    print("[judge_ic] 与判定 golden 逐位对拍：")
    test_stock_equivalence()
    test_stock_dual_condition()
    test_timing_equivalence()
    test_boundary_and_contract()
    print("[judge_ic] ✓ self-test 通过")


if __name__ == "__main__":
    main()
