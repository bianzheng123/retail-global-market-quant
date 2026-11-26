# -*- coding: utf-8 -*-
"""择时因子评价自检（`src/timings/evaluate.py`）。

跑法：`python test/timings/test_evaluate.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

用合成数据断言「评价工具自己是对的」：
  ① `forward_return` 位移方向（未来，不是过去）
  ② `ic_stats` 对构造好的相关关系给正 IC，且 `t_overlap = t_naive / √forward_days`
  ③ `quantile_stats` 在单调关系下分组均值递增
  ④ `timing_returns` 的仓位缩放与换手成本口径
  ⑤ `nav_stats` 在常数正收益下给出「回撤 0 / 夏普极大」的边界
"""
import math
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.s3_single_filter import evaluate as E  # noqa: E402


def _self_test() -> None:
    idx = pd.Index([f"2023{i:04d}" for i in range(1, 601)]).astype(str)
    rng = np.random.default_rng(7)

    # ① forward_return：t 用 t+h（未来），尾部 h 个为 NaN
    price = pd.Series(np.arange(1.0, 11.0), index=[f"d{i}" for i in range(10)])
    fwd = E.forward_return(price, 2)
    assert abs(float(fwd.iloc[0]) - (3.0 / 1.0 - 1.0)) < 1e-12, "forward_return 位移方向错"
    assert fwd.iloc[-2:].isna().all(), "尾部 forward_days 个样本应为 NaN"

    # ② ic_stats：y = x + 噪声 → 正 IC；t_overlap = t_naive / √h
    x = pd.Series(rng.standard_normal(len(idx)), index=idx)
    y1 = x + rng.standard_normal(len(idx)) * 0.3
    s1 = E.ic_stats(x, y1, forward_days=1)
    assert s1["n"] == len(idx) and s1["ic"] > 0.8 and s1["rank_ic"] > 0.7, f"IC 偏低: {s1}"
    assert abs(s1["t_overlap"] - s1["t_naive"]) < 1e-12, "forward_days=1 时 t_overlap 应等于 t_naive"
    s5 = E.ic_stats(x, y1, forward_days=5)
    assert abs(s5["t_overlap"] - s5["t_naive"] / math.sqrt(5)) < 1e-9, "重叠样本校正不对"
    assert 0.0 <= (s1["pos_ratio"] or 0.0) <= 1.0

    # ② 反向关系 → 负 IC
    s_neg = E.ic_stats(x, -y1, forward_days=1)
    assert s_neg["ic"] < -0.8, f"反向关系应给负 IC: {s_neg['ic']}"
    # 样本不足 → 全 None（不抛异常）
    s_small = E.ic_stats(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]))
    assert s_small["n"] == 2 and s_small["ic"] is None

    # ② ic_series：滚动窗口不足时返回空表
    assert len(E.ic_series(x, y1, window=len(idx) + 10)) == 0

    # ③ quantile_stats：y 随 x 单调递增 → 各组均值递增
    y_mono = pd.Series(np.arange(len(idx), dtype="float64"), index=idx)
    q = E.quantile_stats(y_mono, y_mono, n_groups=5)
    means = [row for row in q["mean_fwd"]]
    assert len(means) == 5 and all(means[i] < means[i + 1] for i in range(4)), \
        f"分组均值应单调递增: {means}"
    assert int(q["n"].sum()) == len(idx), "分组样本数之和应等于有效样本数"

    # ④ timing_returns：满仓无成本 = 市场收益；半仓 = 一半；换手计成本
    ret = pd.Series([0.01, -0.02, 0.03, 0.0], index=idx[:4])
    pos_full = pd.Series(1.0, index=idx[:4])
    assert np.allclose(E.timing_returns(pos_full, ret, 0.0).to_numpy(), ret.to_numpy())
    assert np.allclose(E.timing_returns(pos_full * 0.5, ret, 0.0).to_numpy(),
                       (ret * 0.5).to_numpy())
    pos_switch = pd.Series([1.0, 0.0, 0.0, 0.0], index=idx[:4])
    got = E.timing_returns(pos_switch, ret, cost_rate=0.001)
    assert abs(float(got.iloc[0]) - 0.01) < 1e-12, "首日无前值，不应计换手成本"
    assert abs(float(got.iloc[1]) - (-0.001)) < 1e-12, "清仓日应扣 1.0 仓位 × 成本"

    # ⑤ nav_stats：常数正收益 → 回撤 0；样本不足 → 全 None
    flat = E.nav_stats(pd.Series([0.001] * 252, index=idx[:252]))
    assert flat["n"] == 252 and flat["max_drawdown"] == 0.0 and flat["annual_return"] > 0
    assert E.nav_stats(pd.Series([0.001] * 10))["annual_return"] is None

    print("[timings.evaluate] ✓ self-test 通过（forward_return / ic / 分位 / 择时净值 / 绩效）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
