# -*- coding: utf-8 -*-
"""`signal_ar1` / `position_turnover` 与择时改前实现的逐位等价自检。

跑法：`python test/common/factor_operator/test_turnover_side.py`

为什么存在（2026-11-13）：择时 `_ar1` / `signal_turnover` 原在域内自写，现改调中立层。
两域换手**口径不同**（择时单边 `mean|Δpos|`、选股双边日均 `topq_portfolio_turnover`），
所以这里只对拍「单边」这条路，并额外断言 `side="double"` 恰为 2 倍（换算关系不漂移）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.factor_operator.s3_single_filter.turnover import (  # noqa: E402
    position_turnover, signal_ar1,
)


def _old_ar1(series):
    """改前 `timings.s3_single_filter.turnover._ar1` 逐字抄录。"""
    s = pd.Series(series, dtype="float64").dropna()
    if len(s) < 30 or float(s.std(ddof=1)) <= 0:
        return None
    return float(s.autocorr(lag=1))


def _old_signal_turnover(pos):
    """改前 `signal_turnover` 末尾那一步：`float(pos.diff().abs().mean())`。"""
    return float(pd.Series(pos, dtype="float64").diff().abs().mean())


def test_signal_ar1():
    rng = np.random.default_rng(20261113)
    cases = []
    s = pd.Series(rng.normal(size=400)).cumsum()
    cases.append(s)
    cases.append(pd.Series(rng.normal(size=200), index=[f"2024{i:04d}" for i in range(200)]))
    cases.append(pd.Series([0.5] * 60))                       # 零方差
    cases.append(pd.Series(rng.normal(size=29)))               # 样本不足
    cases.append(pd.Series([np.nan] * 40))                     # 全 NaN
    s2 = pd.Series(rng.normal(size=120))
    s2.iloc[::7] = np.nan
    cases.append(s2)                                           # 含缺失
    bad = 0
    for s in cases:
        exp, got = _old_ar1(s), signal_ar1(s)
        if (exp is None) != (got is None) or (exp is not None and exp != got):
            bad += 1
            print(f"  ✗ AR1 不一致：期望 {exp!r}，实得 {got!r}")
    assert bad == 0
    print(f"  ✓ signal_ar1 与改前一致（{len(cases)} 组，含零方差/样本不足/全 NaN）")


def test_position_turnover():
    rng = np.random.default_rng(7)
    pos = (rng.random(500) > 0.5).astype("float64")
    pos[::13] = np.nan
    single = position_turnover(pos, side="single")
    assert single == _old_signal_turnover(pos), (single, _old_signal_turnover(pos))
    dbl = position_turnover(pos, side="double")
    assert abs(dbl - 2.0 * single) < 1e-15, "双边必须恰为单边的 2 倍"
    assert position_turnover(pd.Series([], dtype="float64")) is None, "空序列应返回 None"
    try:
        position_turnover(pos, side="both")
    except ValueError:
        pass
    else:
        raise AssertionError("非法 side 应抛 ValueError")
    print("  ✓ position_turnover 单边与改前逐位一致；double = 2 × single；空序列/非法 side 符合预期")


def main():
    print("[turnover] 择时换手两入口对拍：")
    test_signal_ar1()
    test_position_turnover()
    print("[turnover] ✓ self-test 通过")


if __name__ == "__main__":
    main()
