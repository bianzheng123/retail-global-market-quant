# -*- coding: utf-8 -*-
"""双形态因子的**数值一致性**与**能力判定**自检（直跑脚本）。

跑法：`python test/factor_library/test_dual_form.py`

两条硬断言：
  1. 「面板取单列」≡「单列单独算」（同一中立层公式，`atol=1e-6`）；
  2. 命中跨列算子的公式一律判「不可时序」（fail-closed），已登记的双形态因子全部通过扫描。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.factor_operator import factors as dual  # noqa: E402
from common.factor_operator.dual_form import capability  # noqa: E402

_N_DAYS, _N_CODES, _TOL = 60, 4, 1e-6

#: id → (输入列, 参数)；窗口取整窗口，两侧用同一个 `min_periods`
CASES = {
    "dmi": (("high", "low", "close"), {"window": 14}),
    "channel_breakout": (("close",), {"window": 20}),
    "ma_abs": (("close",), {"window": 20, "band": 0.0}),
    "kdj": (("high", "low", "close"), {"n": 9, "k_smooth": 3, "d_smooth": 3}),
    "williams_r": (("high", "low", "close"), {"window": 14}),
    "boll_width": (("close",), {"window": 20, "k": 2.0}),
    "vol_abs": (("close",), {"window": 20, "cap": 0.40}),
    "range_pos": (("high", "low", "close"), {"window": 20}),
    "drawdown": (("close",), {"window": 20}),
    "nav_dd": (("nav",), {"window": 20}),
    "obv": (("close", "volume"), {"window": 20}),
    "mfi": (("high", "low", "close", "volume"), {"window": 14}),
    "pv_corr": (("close", "volume"), {"window": 20}),
}


def _panels(seed: int = 11) -> dict:
    rng = np.random.RandomState(seed)
    days = [f"2026{i:04d}" for i in range(1, _N_DAYS + 1)]
    cols = [f"s{i}" for i in range(_N_CODES)]
    steps = rng.normal(0, 0.012, size=(_N_DAYS, _N_CODES)).cumsum(axis=0)
    close = pd.DataFrame(100.0 * np.exp(steps), index=days, columns=cols)
    high = close * (1.0 + rng.uniform(0, 0.01, size=close.shape))
    low = close * (1.0 - rng.uniform(0, 0.01, size=close.shape))
    volume = pd.DataFrame(rng.uniform(1e5, 5e5, size=close.shape), index=days, columns=cols)
    return {"high": high, "low": low, "close": close, "volume": volume, "nav": close}


def _numeric_consistency() -> None:
    panels = _panels()
    checked = 0
    for fid, (inputs, params) in sorted(CASES.items()):
        windows = [int(value) for value in params.values() if isinstance(value, int)]
        min_periods = max(2, min(windows) if windows else 20)
        kwargs = {**params, "min_periods": min_periods}
        func = dual.get(fid)
        panel = func(**{name: panels[name] for name in inputs}, **kwargs)
        col = panels["close"].columns[0]
        single = func(**{name: panels[name][col] for name in inputs}, **kwargs)
        left = np.asarray(panel[col] if isinstance(panel, pd.DataFrame) else panel, dtype="float64")
        right = np.asarray(single, dtype="float64")
        assert left.shape == right.shape, f"{fid}: 形状不同 {left.shape} vs {right.shape}"
        mask = np.isfinite(left) & np.isfinite(right)
        assert mask.sum() > 0, f"{fid}: 合成样本没有有效值"
        gap = float(np.max(np.abs(left[mask] - right[mask])))
        assert gap <= _TOL, f"{fid}: 面板取单列与单列单独算不一致（max|Δ|={gap:.3e}）"
        checked += 1
    print(f"[dual_form] 面板取单列 ≡ 单列单独算：{checked} 个因子通过（atol={_TOL:g}）")


def _registered_are_columnwise() -> None:
    for fid in dual.ids():
        result = capability.scan_callable(dual.get(fid))
        assert result["capable"], f"{fid} 命中跨列算子 {result['hits']}，不能做时序"
    print(f"[dual_form] 已登记 {len(dual.ids())} 个双形态公式全部通过跨列算子扫描")


def _cross_sectional_rejected() -> None:
    result = capability.scan_source("def f(ctx):\n    return rank(ctx['close'])\n")
    assert not result["capable"] and "rank" in result["hits"]
    axis_result = capability.scan_source("def f(ctx):\n    return ctx['close'].mean(axis=1)\n")
    assert not axis_result["capable"], "axis=1 的行内聚合应判不可时序"
    for name in ("rank_roe_minus_size", "combo_w80", "half_quant_core", "expo_neg_abs_mdd"):
        assert not capability.scan_source(f"def f(ctx):\n    return {name}(ctx)\n")["capable"], name
    print("[dual_form] 跨列算子 / axis=1 / rank_* / combo_* / half_* / expo_* 全部判不可时序")


def main() -> int:
    _numeric_consistency()
    _registered_are_columnwise()
    _cross_sectional_rejected()
    print("[dual_form] 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
