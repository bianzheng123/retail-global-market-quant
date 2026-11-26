# -*- coding: utf-8 -*-
"""第 3 阶段第 2 步「稳定性」重构的**逐值等价验收**（A 段）。

背景：2026-11-07 把 `stability.screen_stability`（一个函数里循环三遍）拆成
`stability_by_regime` / `stability_by_year` / `stability_by_roll` + `evaluate_stability`，
判定数学下沉到 `stability_kernels`（GPU 批量矩阵核）。

验收分两段：
* **A 段（本文件）**：旧口径参数下，新实现必须与冻结的黄金基准
  `test/fixtures/stability_golden.json` 一致——证明重构本身没有改口径；
* **B 段（不在单测里）**：新档位（按频率档的 min_seg_periods / min_rows /
  reverse_ratio_max / insignificant_ratio_max）的影响，需在 dev 档跑筛选对照。

## 为什么 `nw_t` 不做逐值断言

旧实现 `_nw_t` 直接吃 **float32** 序列（`ic_series` 是 float32），累加也在 float32；
新核遵循 `util/gpu.py` 的 dtype 铁律用 **float64**。在 n<=7 的小段上两者会差到 8 个单位
（黄金基准里 `shock` 段 / `flip_tail` / n=7：旧 -13.17 vs 新 -4.91），
但 `|t| >= 2` 的**显著性类别完全一致**。因此断言：
  · `n` / `ic_mean` / 滚动均值 / 最长反号串：逐值一致；
  · `nw_t`：显著性类别（`|t| >= 2`）一致 + 相对差在 1e-6 之外仅允许出现在 n<=10 的格子。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(FIXTURES))

from _gen_stability_golden import CRITERIA, REGIMES, _build_ic  # noqa: E402
from common.factor_operator.s3_single_filter.stability import (  # noqa: E402
    evaluate_stability, screen_stability, stability_by_regime,
)

GOLDEN = json.loads((FIXTURES / "stability_golden.json").read_text(encoding="utf-8"))
NW_T = 2.0


@pytest.fixture(scope="module")
def ic():
    return _build_ic()


def _by(df_rows, key):
    return {str(r[key]): r for r in df_rows}


# --------------------------------------------------------------------------- #
# A 段：与黄金基准等价
# --------------------------------------------------------------------------- #
def test_golden_out_pass_and_ratios(ic):
    out, _reg, _yr, _rl, _sk = screen_stability(
        ic, list(ic.columns), list(ic.index), REGIMES,
        sorted({d[:4] for d in ic.index}), CRITERIA)
    got = _by(out, "factor_id")
    exp = _by(GOLDEN["out"], "factor_id")
    assert set(got) == set(exp)
    for fid, e in exp.items():
        g = got[fid]
        assert bool(g["pass"]) == bool(e["pass"]), f"{fid} pass 不一致"
        # reason 文案在重构后改成「占比 + 命中时段」的汇总式，这里只比数值类字段
        for key in ("insig_regime_ratio", "insig_year_ratio", "year_pos_ratio",
                    "n_regime_tested", "n_year_tested"):
            assert abs(float(g[key]) - float(e[key])) < 1e-9, f"{fid}.{key}"


def test_golden_regime_rows(ic):
    _o, reg, _yr, _rl, _sk = screen_stability(
        ic, list(ic.columns), list(ic.index), REGIMES,
        sorted({d[:4] for d in ic.index}), CRITERIA)
    key = lambda r: (str(r["factor_id"]), str(r["regime"]), str(r["start"]), str(r["end"]))
    got = {key(r): r for r in reg}
    exp = {key(r): r for r in GOLDEN["regime"]}
    assert set(got) == set(exp)
    for kk, e in exp.items():
        g = got[kk]
        assert int(g["n"]) == int(e["n"])
        assert abs(float(g["ic_mean"]) - float(e["ic_mean"])) < 1e-9, kk
        assert bool(g["same_sign"]) == bool(e["same_sign"]), kk
        assert bool(g["significant"]) == bool(e["significant"]), kk
        assert abs(float(g["nw_t"]) - float(e["nw_t"])) < 1e-6 or int(g["n"]) <= 10, kk


def test_golden_year_rows(ic):
    _o, _r, yr, _rl, _sk = screen_stability(
        ic, list(ic.columns), list(ic.index), REGIMES,
        sorted({d[:4] for d in ic.index}), CRITERIA)
    key = lambda r: (str(r["factor_id"]), str(r["year"]))
    got = {key(r): r for r in yr}
    exp = {key(r): r for r in GOLDEN["year"]}
    assert set(got) == set(exp)
    for kk, e in exp.items():
        g = got[kk]
        assert int(g["n"]) == int(e["n"])
        assert abs(float(g["ic_mean"]) - float(e["ic_mean"])) < 1e-9, kk
        assert bool(g["same_sign"]) == bool(e["same_sign"]), kk
        assert bool(g["significant"]) == bool(e["significant"]), kk


def test_golden_rolling_rows(ic):
    _o, _r, _y, rl, _sk = screen_stability(
        ic, list(ic.columns), list(ic.index), REGIMES,
        sorted({d[:4] for d in ic.index}), CRITERIA)
    got = _by(rl, "factor_id")
    exp = _by(GOLDEN["rolling"], "factor_id")
    assert set(got) == set(exp)
    for fid, e in exp.items():
        assert int(got[fid]["n_windows"]) == int(e["n_windows"]), fid
        assert int(got[fid]["worst_opposite_streak"]) == int(e["worst_opposite_streak"]), fid


def test_golden_skipped_rows(ic):
    _o, _r, _y, _rl, sk = screen_stability(
        ic, list(ic.columns), list(ic.index), REGIMES,
        sorted({d[:4] for d in ic.index}), CRITERIA)
    key = lambda r: (str(r["factor_id"]), str(r["regime"]), str(r["start"]), str(r["end"]))
    got = {key(r): int(r["n"]) for r in sk}
    exp = {key(r): int(r["n"]) for r in GOLDEN["skipped"]}
    assert got == exp


def test_golden_case_coverage():
    """黄金基准必须覆盖四类结论，否则等价性验收是空的。"""
    out = _by(GOLDEN["out"], "factor_id")
    assert out["steady_ok"]["pass"] is True
    assert out["rev_year_2012"]["pass"] is False
    assert out["weak_soft_short"]["pass"] is False
    assert "滚动IC连续" in out["weak_all_soft"]["reason"]
    assert any(int(r["n_windows"]) == 0 for r in GOLDEN["rolling"])


# --------------------------------------------------------------------------- #
# 语义单测：新口径的边界行为
# --------------------------------------------------------------------------- #
def test_year_skipped_audit_is_emitted(ic):
    """年份期数不足时必须落 year_skipped（旧实现是静默 continue）。"""
    r = evaluate_stability(
        ic, list(ic.columns), regimes=REGIMES,
        years=sorted({d[:4] for d in ic.index}),
        params={**{k: v for k, v in CRITERIA.items()}, "min_rows": 30})
    assert r["year_skipped"], "应当有年份因期数不足被跳过"
    assert set(r["year_skipped"][0]) >= {"factor_id", "year", "n", "threshold", "reason"}


def test_reverse_ratio_zero_equals_veto(ic):
    """`reverse_ratio_max = 0` 必须与旧「任一段反号即淘汰」等价。"""
    base = {"min_seg_days": 60, "min_seg_periods": 1, "predict_days": 1,
            "nw_t": 2.0, "insignificant_ratio_max": 0.25}
    r0 = stability_by_regime(ic, list(ic.columns), REGIMES, {**base, "reverse_ratio_max": 0.0})
    for fid, row in _by(r0["rows"], "factor_id").items():
        pass  # 只用来确保返回值结构可用
    # 与 golden 的逐段 same_sign 对照：任一段反向 → 该因子必须进 hard
    per = {}
    for row in GOLDEN["regime"]:
        per.setdefault(row["factor_id"], []).append(bool(row["same_sign"]))
    for fid, flags in per.items():
        if any(not x for x in flags):
            assert fid in r0["hard"], f"{fid} 有反号段却未被 hard 淘汰"


def test_all_segments_skipped_only_warns(ic):
    """全部段都被跳过 → 只 warn，不判失败（这是旧实现的明确行为）。"""
    tiny = ic.iloc[:40].copy()
    r = stability_by_regime(tiny, list(tiny.columns),
                            [("bull", str(tiny.index[0]), str(tiny.index[-1]))],
                            {"min_seg_days": 60, "min_seg_periods": 1, "predict_days": 1,
                             "nw_t": 2.0, "reverse_ratio_max": 0.0,
                             "insignificant_ratio_max": 0.25})
    assert r["hard"] == {} and r["soft"] == {}
    assert all(v == 0 for v in r["n_tested"].values())


def test_quarterly_min_seg_periods_excludes_short_segments(ic):
    """季频 `min_seg_periods=4` 时，期数 < 4 的段必须被跳过（不再按 1 期硬判）。"""
    r = stability_by_regime(ic, list(ic.columns), REGIMES,
                            {"min_seg_days": 60, "min_seg_periods": 4,
                             "predict_days": 60, "nw_t": 2.0,
                             "reverse_ratio_max": 0.5,
                             "insignificant_ratio_max": 0.45})
    # 日频网格上 60 个交易日折算 ceil(60/60)=1 期，但按档下限 4 期 → 门槛 4
    assert all(int(x["threshold"]) == 4 for x in r["skips"])


def test_nw_t_degenerate_cases():
    """n=1 → NaN；n=2 同号 → 负自相关把方差压小、|t| 极大（病态区间的数学事实）。"""
    from common.factor_operator.ic_engine import _nw_t
    assert np.isnan(_nw_t(np.array([0.05])))
    t2 = _nw_t(np.array([0.10, 0.02]))
    assert np.isfinite(t2) and abs(t2) > 5.0
