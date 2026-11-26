# -*- coding: utf-8 -*-
"""布尔信号表达式自检（`src/timings/s5_composite/expr.py` + `levels.py`）。

跑法：`python test/timings/test_expr.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖：
① Kleene 三值真值表（and / or / not × True / False / NaN）——缺数据不判「不成立」；
② `cmp` 边界（等于阈值）与 NaN 透传；
③ 构造期快速失败（未知算子 / 键缺多 / 连续值直接进 and / `basis: value` 未接入 /
   `and` 只给一个子节点 / 项内字面量超 `max_leaves`）；
④ DNF 规范化：De Morgan 等价、吸收律 `A OR (A AND B) = A`、`implies` 项集包含；
⑤ 摘要稳定性（同输入同摘要；只改阈值必换摘要）；
⑥ 多档位：pos 严格递增 / 末档必须兜底 / 首档命中优先 / 前面档缺数据 → 当日 NaN；
⑦ 收尾：`positions_from_series` 的 shift 与兜底，`positions_from_value` 逐位等价老语义。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.s5_composite import expr as E  # noqa: E402
from timings.s5_composite import levels as LV  # noqa: E402
from timings.s5_composite import rules as R  # noqa: E402
from timings.s5_composite.signals import positions_from_series, positions_from_value  # noqa: E402

IDX = [f"d{i}" for i in range(7)]


def _lit(label: str, cmp: str, value: float, neg: bool = False) -> E.Literal:
    return E.Literal(label=label, cmp=cmp, value=float(value), neg=neg)


def _col(values) -> pd.Series:
    return pd.Series([float("nan") if v is None else float(v) for v in values],
                     index=IDX, dtype="float64")


def _expect_fail(fn, what: str):
    try:
        fn()
    except SystemExit:
        return
    raise AssertionError(f"应当 SystemExit：{what}")


def _cfg(cmp: str = "lt", value: float = 0.1, factor: str = "vol_ts",
         params: dict = None) -> dict:
    return {"op": "cmp", "cmp": cmp, "cut": value,
            "of": {"op": "factor", "factor": factor,
                   "factor_params": {"window": 20} if params is None else params}}


def _f(values) -> list:
    """1.0 / 0.0 / None(nan) → 便于断言的列表。"""
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
            for v in values]


def _self_test() -> None:
    # ① Kleene 真值表：and 有 False→False，否则有 NaN→NaN，否则 True；or 对偶；not(NaN)=NaN
    #   对 a / b 各取 `< 0.5` 得到布尔变量 A / B（NaN 表示当天缺数据）
    a = _col([1, 1, 1, 0, 0, None, None])
    b = _col([1, 0, None, 0, None, 1, None])
    cols = {"a": a, "b": b}
    A = (frozenset([_lit("a", "lt", 0.5)]),)
    B = (frozenset([_lit("b", "lt", 0.5)]),)
    got_A = _f(E.eval_dnf(A, cols, IDX))
    got_B = _f(E.eval_dnf(B, cols, IDX))
    assert got_A == [0.0, 0.0, 0.0, 1.0, 1.0, None, None], got_A
    assert got_B == [0.0, 1.0, None, 1.0, None, 0.0, None], got_B
    AND, OR = (A[0] | B[0],), (A[0], B[0])
    got_and = _f(E.eval_dnf(AND, cols, IDX))
    got_or = _f(E.eval_dnf(OR, cols, IDX))
    # 有 False → False（哪怕另一侧 NaN）；否则有 NaN → NaN；全 True → True
    assert got_and == [0.0, 0.0, 0.0, 1.0, None, 0.0, None], got_and
    # 有 True → True（哪怕另一侧 NaN）；否则有 NaN → NaN；全 False → False
    assert got_or == [0.0, 1.0, None, 1.0, 1.0, None, None], got_or
    # De Morgan：¬(A∧B) == ¬A ∨ ¬B；¬(A∨B) == ¬A ∧ ¬B
    lim = E._limits()
    nA = (frozenset([_lit("a", "lt", 0.5, neg=True)]),)
    nB = (frozenset([_lit("b", "lt", 0.5, neg=True)]),)
    assert _f(E.eval_dnf(E.not_dnf(AND, where="t", lim=lim), cols, IDX)) == \
        _f(E.eval_dnf((nA[0], nB[0]), cols, IDX)), "De Morgan① 不等价"
    assert _f(E.eval_dnf(E.not_dnf(OR, where="t", lim=lim), cols, IDX)) == \
        _f(E.eval_dnf((nA[0] | nB[0],), cols, IDX)), "De Morgan② 不等价"
    # not(NaN) 仍为 NaN
    assert _f(E.eval_dnf(nA, cols, IDX)) == [1.0, 1.0, 1.0, 0.0, 0.0, None, None]

    # ② cmp 边界：`lt 0.5` 对 0.5 判 False；`le` 判 True；NaN 透传
    edge = {"x": _col([0.49, 0.5, 0.51, None, 0.0, 1.0, 0.5])}
    assert _f(E.eval_dnf((frozenset([_lit("x", "lt", 0.5)]),), edge, IDX)) == \
        [1.0, 0.0, 0.0, None, 1.0, 0.0, 0.0]
    assert _f(E.eval_dnf((frozenset([_lit("x", "le", 0.5)]),), edge, IDX)) == \
        [1.0, 1.0, 0.0, None, 1.0, 0.0, 1.0]

    # ③ 构造期快速失败
    _expect_fail(lambda: E.parse({"op": "xor", "of": []}, where="t", norm_window=252),
                 "未知算子")
    _expect_fail(lambda: E.parse(_cfg() | {"extra": 1}, where="t", norm_window=252),
                 "cmp 多键")
    _expect_fail(lambda: E.parse({"op": "and", "of": [_cfg()]}, where="t", norm_window=252),
                 "and 只给一个子节点")
    _expect_fail(lambda: E.parse({"op": "or", "of": [
        {"op": "factor", "factor": "vol_ts", "factor_params": {"window": 20}}]},
        where="t", norm_window=252), "连续值不能直接进 or")
    _expect_fail(lambda: E.parse(
        {"op": "cmp", "cmp": "lt", "cut": 0.1,
         "of": {"op": "factor", "factor": "vol_ts", "factor_params": {"window": 20},
                "basis": "value"}}, where="t", norm_window=252), "basis: value 未接入")
    _expect_fail(lambda: E.parse(
        {"op": "and", "of": [_cfg(), _cfg(factor="momentum_ts"), _cfg(factor="nav_dd",
                                                                  params={"window": 120})]},
        where="t", norm_window=252), "项内字面量超 max_leaves")

    # ④ 规范化：A OR (A AND B) = A；implies 判定
    A, B = (frozenset([_lit("x", "lt", 0.5)]),), (frozenset([_lit("y", "lt", 0.5)]),)
    absorbed = E.simplify(list(A) + [A[0] | B[0]])
    assert absorbed == A, f"吸收律没生效：{absorbed}"
    assert E.implies(A, A + B) is True, "A ⇒ A OR B"
    assert E.implies(A + B, A) is False, "A AND B 不蕴含 A 的反向"
    assert E.implies(A, A) is True
    assert E.implies((), A) is True, "恒假蕴含一切"

    # ⑤ 摘要稳定 + 阈值敏感
    d1 = E.parse({"op": "and", "of": [_cfg(value=0.1), _cfg(cmp="gt", value=0.9,
                                                           factor="momentum_ts")]},
                 where="t", norm_window=252)
    d2 = E.parse({"op": "and", "of": [_cfg(value=0.1), _cfg(cmp="gt", value=0.9,
                                                           factor="momentum_ts")]},
                 where="t", norm_window=252)
    d3 = E.parse({"op": "and", "of": [_cfg(value=0.15), _cfg(cmp="gt", value=0.9,
                                                            factor="momentum_ts")]},
                 where="t", norm_window=252)
    assert E.dnf_summary(d1) == E.dnf_summary(d2), "同输入摘要必须一致"
    assert E.dnf_summary(d1) != E.dnf_summary(d3), "只改阈值摘要必须变"

    # ⑥ 多档位：首档命中优先 / 缺数据走在前面 → 当日 NaN / 末档兜底
    lv = LV.parse_levels([
        {"pos": 0.0, "of": _cfg(value=0.2)},
        {"pos": 0.5, "of": _cfg(cmp="gt", value=0.8, factor="momentum_ts")},
        {"pos": 1.0},
    ], where="t", norm_window=252)
    lv_cols = {"vol_ts(window=20)@252": _col([0.1, 0.5, None, 0.9, 0.9, 0.1, 0.5]),
               "momentum_ts(window=20)@252": _col([0.0, 0.9, 0.9, 0.0, 0.5, 0.0, 0.9])}
    assert _f(LV.eval_levels(lv, lv_cols, IDX)) == \
        [0.0, 0.5, None, 1.0, 1.0, 0.0, 0.5], _f(LV.eval_levels(lv, lv_cols, IDX))
    _expect_fail(lambda: LV.parse_levels([{"pos": 0.5, "of": _cfg()}, {"pos": 0.0}],
                                         where="t", norm_window=252), "pos 必须递增")
    _expect_fail(lambda: LV.parse_levels([{"pos": 0.0, "of": _cfg()}, {"pos": 1.0, "of": _cfg()}],
                                         where="t", norm_window=252), "末档必须兜底")
    # 单档：**只有无条件兜底**才合法（= 固定仓位，学习器「没学到条件」时的产物，2026-11-07）；
    # 单个条件档（无兜底）仍必须报错——那等于「多数日子没有仓位定义」。
    only_fallback = LV.parse_levels([{"pos": 1.0}], where="t", norm_window=252)
    assert len(only_fallback) == 1 and only_fallback[0].dnf is None
    _expect_fail(lambda: LV.parse_levels([{"pos": 0.0, "of": _cfg()}],
                                         where="t", norm_window=252), "单档必须是无条件兜底")

    # ⑦ 收尾：shift(1) + 兜底；老路径逐位等价
    tds = ["d0", "d1", "d2", "d3"]
    val = pd.Series([0.0, 0.5, np.nan, 1.0], index=tds)
    got = positions_from_series(val, 0.8, tds)
    assert got == {"d0": 0.8, "d1": 0.0, "d2": 0.5, "d3": 0.8}, got
    buckets = R.parse_buckets([{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}])
    a1 = positions_from_value(val, buckets, 0.8, tds)
    a2 = positions_from_series(R.apply_buckets(val, buckets, 0.8), 0.8, tds)
    assert a1 == a2, "positions_from_value 必须等价于 apply_buckets + positions_from_series"

    print("[timings.expr] ✓ self-test 通过（Kleene 三值 + cmp 边界 + 6 类非法配置 + "
          "吸收律/De Morgan/implies + 摘要稳定 + 多档首匹配 + 唯一 shift）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
