# -*- coding: utf-8 -*-
"""择时增量正交（`timings.s4_group_filter.fama_macbeth_filter.fama_macbeth_gate`）自检。

跑法：`python test/timings/test_fama_macbeth.py`

覆盖（改 `timings/s4_group_filter/fama_macbeth_filter.py` 前必跑）：

1. **系数显著性**：与 y 有线性关系的因子通过；`min_inc_t` 拉到不可达时全拒；
2. **控制后无增量**：与已入选因子完全共线的候选，控制后系数 0 → 拒（`incr_pass=False`）；
3. **顺序稳定**：|ICIR| 打平时按**入参顺序**处理，结果可复现；
4. **缺 fwd 不崩**：`fwd_of` 里没有该实例时记 `incr_pass=False`，不抛异常。

口径（2026-11-16）：单资产走书 p231 的**时序回归**分支（t ≥ `min_inc_t`，缺省 3.8）。

不依赖真实行情：因子序列在内存里构造。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from timings.s4_group_filter.fama_macbeth_filter import fama_macbeth_gate  # noqa: E402


def _frame(seed: int = 20261116, n: int = 600):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n)
    return pd.DataFrame({
        "a": base,                                            # 主信号
        "dup": base * 2.0 + 0.001 * rng.normal(size=n),       # 与 a 几乎完全共线
        "c": rng.normal(size=n),                              # 独立
    })


def _run(matrix, criteria, icir=None, fwd_of=None):
    labels = [str(x) for x in matrix.columns]
    icir = icir if icir is not None else {name: 0.3 for name in labels}
    if fwd_of is None:
        # y = 0.5·x + 噪声（**不能等于 x 本身**：完美拟合会让 t 变成 1e16 量级，
        # 那样任何门槛都形同虚设，测不出判据）
        rng = np.random.default_rng(99)
        fwd_of = {name: 0.5 * matrix[name].to_numpy()
                  + rng.normal(scale=0.5, size=len(matrix)) for name in labels}
    return fama_macbeth_gate(matrix, labels, icir, fwd_of, criteria=criteria).set_index("实例")


def _test_pass_and_reject():
    matrix = _frame()
    # y = a（同一条序列）→ a 的系数显著；dup 在控制 a 后系数 ≈ 0（完全共线）
    out = _run(matrix, {"min_inc_t": 3.0, "min_resid_ratio": 0.3, "min_n": 30})
    assert bool(out.loc["a", "incr_pass"]), out.to_dict("index")
    assert not bool(out.loc["dup", "incr_pass"]), out.to_dict("index")
    assert out.loc["a", "incr_t_nw"] is not None
    print("[timing-fama-macbeth] ✓ 显著者通过、完全共线者被拒")


def _test_unreachable_threshold():
    matrix = _frame()
    out = _run(matrix, {"min_inc_t": 1e6, "min_n": 30})
    assert not bool(out["incr_pass"].any()), out.to_dict("index")
    print("[timing-fama-macbeth] ✓ 门槛不可达时全拒")


def _test_order_stable():
    matrix = _frame()
    icir = {"a": 0.3, "dup": 0.3, "c": 0.3}          # 三者打平 → 按入参顺序
    first = _run(matrix, {"min_inc_t": 3.0, "min_n": 30}, icir=icir)
    second = _run(matrix, {"min_inc_t": 3.0, "min_n": 30}, icir=icir)
    assert bool(first["incr_pass"].equals(second["incr_pass"])), "打平时结果必须可复现"
    print("[timing-fama-macbeth] ✓ 打平顺序稳定")


def _test_missing_fwd():
    matrix = _frame()
    out = _run(matrix, {"min_inc_t": 3.0, "min_n": 30},
               fwd_of={"a": matrix["a"].to_numpy()})     # 缺 dup / c
    assert not bool(out.loc["dup", "incr_pass"])
    assert not bool(out.loc["c", "incr_pass"])
    print("[timing-fama-macbeth] ✓ 缺 fwd 记 False 而不崩")


def main() -> int:
    _test_pass_and_reject()
    _test_unreachable_threshold()
    _test_order_stable()
    _test_missing_fwd()
    print("[timing-fama-macbeth] ✓ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
