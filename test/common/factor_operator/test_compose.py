# -*- coding: utf-8 -*-
"""`s5_composite/compose.py` 的三入口与两域改前实现的逐位等价自检。

跑法：`python test/common/factor_operator/test_compose.py`

为什么存在（2026-11-13）：加权合成与 IC 族定权原本两域各写一份。合并的**唯一允许结果**
是同输入同输出，所以这里把改前实现内联成 golden 逐位对拍，并额外锁死三条**不可合并**的口径：

1. **选股 `stream` vs 择时 `axis` 结果不同**：负权重前者「乘负数」（合成值可 <0），
   后者「翻分位 1−x」（恒在 [0,1]）；求和路径也不同（流式 `add` vs 行 `sum`）。
   断言两者的输出**确实不等**，防止后来人「顺手统一」；
2. **IC 恰为 0 的符号**：选股 → -1，择时 → +1；**IC 缺失**：择时权重清零、选股仍按 |ICIR| 配权；
3. **全 0 是否退等权**：择时退、选股不退。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.factor_operator.s5_composite.compose import (  # noqa: E402
    ic_style_weights, normalize_weights, weighted_composite,
)


# --------------------------------------------------------------------------- #
# golden：改前选股 `scoring.composite_score`（逐字抄录）
# --------------------------------------------------------------------------- #
def _old_composite_score(pairs, missing="renormalize"):
    if missing not in ("renormalize", "zero"):
        raise ValueError("bad missing")
    num = None
    den = None
    for z, w in pairs:
        w = float(w)
        if w == 0.0 or z is None:
            continue
        contrib = z.astype("float64") * w
        if missing == "zero":
            contrib = contrib.fillna(0.0)
        if num is None:
            num = contrib
            den = (z.notna().astype("float64") * abs(w)) if missing != "zero" else None
        else:
            num = num.add(contrib, fill_value=0.0)
            if missing != "zero":
                den = den.add(z.notna().astype("float64") * abs(w), fill_value=0.0)
    if num is None:
        raise ValueError("all zero")
    if missing == "zero":
        return num
    return num.div(den.replace(0.0, np.nan))


# --------------------------------------------------------------------------- #
# golden：改前择时 `signals.combine_scores`（逐字抄录）
# --------------------------------------------------------------------------- #
def _old_combine_scores(matrix, weights):
    if matrix is None or matrix.empty or not len(weights):
        return pd.Series(np.nan, index=pd.Index([] if matrix is None else matrix.index),
                         dtype="float64")
    cols = [c for c in matrix.columns if c in weights]
    if not cols:
        return pd.Series(np.nan, index=matrix.index, dtype="float64")
    mat = matrix[cols].astype("float64")
    w = {c: float(weights[c]) for c in cols}
    flipped = mat.copy()
    neg = [c for c in cols if w[c] < 0]
    if neg:
        flipped[neg] = 1.0 - flipped[neg]
    mag = pd.Series({c: abs(w[c]) for c in cols}, dtype="float64")
    valid = flipped.notna()
    num = flipped.fillna(0.0).mul(mag, axis=1).sum(axis=1)
    den = valid.astype("float64").mul(mag, axis=1).sum(axis=1)
    return (num / den.where(den.abs() > 1e-12)).astype("float64")


def _panel(seed=20261113, t=120, n=40):
    rng = np.random.default_rng(seed)
    idx = [f"2025{i // 28 + 1:02d}{i % 28 + 1:02d}" for i in range(t)]
    cols = [f"f{i}" for i in range(n)]
    df = pd.DataFrame(rng.normal(size=(t, n)), index=idx, columns=cols)
    df.iloc[::11, ::5] = np.nan                    # 稀疏缺失
    return df


def test_stream_equivalence():
    panel = _panel()
    panels = {c: panel[[c]] for c in panel.columns}   # 选股实际形态：单因子也是 (T, N) 面板
    for weights, missing in (
            ({c: 1.0 for c in panel.columns}, "renormalize"),
            ({c: (1.0 if i % 2 else -1.0) for i, c in enumerate(panel.columns)}, "renormalize"),
            ({c: 1.0 for c in panel.columns}, "zero"),
            ({c: 0.0 for c in panel.columns}, None)):
        pairs = [(panels[c], weights[c]) for c in panel.columns]
        if missing is None:                        # 全 0 权重：两边都应抛
            for fn in (lambda: _old_composite_score(pairs, "renormalize"),
                       lambda: weighted_composite(pairs, mode="stream")):
                try:
                    fn()
                except ValueError:
                    pass
                else:
                    raise AssertionError("全 0 权重应抛 ValueError")
            continue
        exp = _old_composite_score([(panels[c], weights[c]) for c in panel.columns], missing)
        got = weighted_composite([(panels[c], weights[c]) for c in panel.columns],
                                 mode="stream", missing=missing)
        pd.testing.assert_frame_equal(got, exp, check_exact=True)
    print("  ✓ mode=stream 与改前 composite_score 逐位一致（含负权重 / missing=zero / 全 0 抛错）")


def test_axis_equivalence():
    matrix = _panel(t=120, n=6)
    for weights in ({c: 1.0 for c in matrix.columns},
                    {c: (1.0 if i % 2 else -1.0) for i, c in enumerate(matrix.columns)},
                    {matrix.columns[0]: -0.5, matrix.columns[1]: 0.5}):
        exp = _old_combine_scores(matrix, weights)
        got = weighted_composite(matrix, weights, mode="axis")
        pd.testing.assert_series_equal(got, exp, check_exact=True)
    # 空输入
    empty = pd.DataFrame()
    pd.testing.assert_series_equal(weighted_composite(empty, {"a": 1.0}, mode="axis"),
                                   _old_combine_scores(empty, {"a": 1.0}))
    print("  ✓ mode=axis 与改前 combine_scores 逐位一致（含负权重翻分位 / 空输入）")


def test_two_modes_must_differ():
    """两种形态在负权重下**必须不等**——这是不许合并的证据，也是回归护栏。"""
    rng = np.random.default_rng(20261113)
    # 择时输入是 0~1 的滚动分位；这里不要缺失，专测「负权重语义」这一条
    matrix = pd.DataFrame(rng.random((60, 2)), columns=["a", "b"])
    weights = {matrix.columns[0]: 1.0, matrix.columns[1]: -1.0}
    axis = weighted_composite(matrix, weights, mode="axis")
    stream = weighted_composite([(matrix[c], weights[c]) for c in matrix.columns],
                                mode="stream", missing="renormalize")
    # stream 的分母是 Σ|w|=2、分子含负项 → 可跌破 0；axis 恒在 [0,1]
    assert float(axis.min()) >= -1e-12, "axis 口径必须 ≥ 0（仓位值）"
    assert float(stream.to_numpy().min()) < 0, "stream 口径应能跌破 0（负权重乘负数）"
    for bad in ({"mode": "axis", "neg_weight": "signed"},
                {"mode": "stream", "neg_weight": "flip"},
                {"mode": "nope"}, {"neg_weight": "flip"}):
        try:
            weighted_composite(matrix, weights, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} 应抛 ValueError（口径不可混用）")
    print("  ✓ 两种形态负权重语义不同（axis ≥0 / stream 可 <0），非法组合当场报错")


def test_ic_style_weights():
    # 基础公式与归一
    out = ic_style_weights(["a", "b", "c"], {"a": 0.5, "b": -1.0, "c": None},
                           lambda f: 1.0 if f != "b" else -1.0)
    assert abs(sum(abs(v) for v in out.values()) - 1.0) < 1e-12
    assert abs(out["a"] - 0.5 / 1.5) < 1e-12 and abs(out["b"] + 1.0 / 1.5) < 1e-12
    assert out["c"] == 0.0, "ICIR 缺失 → 权重 0"

    # 换手惩罚 λ
    pen = ic_style_weights(["a"], {"a": 1.0}, lambda f: 1.0, turnover={"a": 2.0}, lam=0.5)
    assert abs(pen["a"] - 1.0) < 1e-12, "单因子归一后恒为 1"
    pen2 = ic_style_weights(["a", "b"], {"a": 1.0, "b": 1.0}, lambda f: 1.0,
                            turnover={"a": 1.0, "b": 0.0}, lam=1.0)
    # a = 1/(1+1×1) = 0.5、b = 1/(1+1×0) = 1.0，再按 Σ|w|=1.5 归一
    assert abs(pen2["a"] - 0.5 / 1.5) < 1e-12 and abs(pen2["b"] - 1.0 / 1.5) < 1e-12, \
        f"λ>0 应压低高换手因子，实得 {pen2}"

    # 边界：IC 恰为 0 / IC 缺失 —— 两域符号策略不同，必须由 sign_of 决定
    assert ic_style_weights(["a"], {"a": 1.0}, lambda f: -1.0)["a"] == -1.0
    assert ic_style_weights(["a"], {"a": 1.0}, lambda f: 0.0)["a"] == 0.0
    # 全 0 是否退等权
    z = ic_style_weights(["a", "b"], {"a": 0.0, "b": 0.0}, lambda f: 1.0)
    assert z == {"a": 0.0, "b": 0.0}, "不传 fallback_equal 时保持 0（选股口径）"
    e = ic_style_weights(["a", "b"], {"a": 0.0, "b": 0.0}, lambda f: 1.0, fallback_equal=True)
    assert e == {"a": 0.5, "b": 0.5}, "fallback_equal 时退等权（择时口径）"
    print("  ✓ ic_style_weights：公式/归一/换手惩罚/符号注入/退等权开关全部符合预期")


def test_normalize_weights():
    assert normalize_weights({"a": 2.0, "b": -2.0}) == {"a": 0.5, "b": -0.5}
    assert normalize_weights({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}
    assert normalize_weights({}) == {}
    print("  ✓ normalize_weights 按 Σ|w| 归一、全 0 保持 0")


def main():
    print("[compose] 加权合成与 IC 族定权对拍：")
    test_stream_equivalence()
    test_axis_equivalence()
    test_two_modes_must_differ()
    test_ic_style_weights()
    test_normalize_weights()
    print("[compose] ✓ self-test 通过")


if __name__ == "__main__":
    main()
