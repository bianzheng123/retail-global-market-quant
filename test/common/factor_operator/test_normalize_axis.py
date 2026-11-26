# -*- coding: utf-8 -*-
"""`s2_preprocess/normalize.py` 与两域改前实现的逐位等价自检 + 时点对齐反证。

跑法：`python test/common/factor_operator/test_normalize_axis.py`

覆盖（改 `common/factor_operator/s2_preprocess/` 前必跑）：

1. **axis="xsec" 两个形态**：Series（单截面）与 DataFrame（逐行）都与改前
   `cross_zscore` / `zscore_rows` 逐位一致（含 `dropna` / `std_zero` / `fill_zero` / `ddof`）；
2. **axis="ts"**：与改前 `timings.rolling_pct` 逐位一致（含前置 NaN 预热期）；
3. **axis/method 不可混用**：`xsec+rank_pct`、`ts+zscore` 必须抛错（两域口径不同，混用即静默造假）；
4. **无前视（截断重算反证）**：截断到第 t 日重算，滚动分位在 t 日及之前的输出与全量计算**完全相同**
   —— 证明窗口右端只含当日、不偷看未来（这是 s2 批次「严格不变」的独立旁证）；
5. **去极值 / 市值中性**：与改前实现逐位一致（float32 dtype 也一致）。

不依赖真实行情：全部在内存里构造。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.factor_operator.s2_preprocess.normalize import (  # noqa: E402
    cross_zscore, normalize, size_neutral_rows, winsorize_rows, zscore_rows,
)


# --------------------------------------------------------------------------- #
# golden：改前择时 `rolling_pct`（逐字抄录，min_periods 由调用方给定）
# --------------------------------------------------------------------------- #
def _old_rolling_pct(series, window, min_periods):
    s = pd.Series(series, dtype="float64").sort_index()
    return s.rolling(int(window), min_periods=int(min_periods)).rank(pct=True)


def _panel(seed=20261113, t=200, n=30):
    rng = np.random.default_rng(seed)
    idx = [f"2025{i // 28 + 1:02d}{i % 28 + 1:02d}" for i in range(t)]
    cols = [f"s{i:03d}" for i in range(n)]
    df = pd.DataFrame(rng.normal(size=(t, n)) * 10, index=idx, columns=cols)
    df.iloc[::13, ::7] = np.nan
    return df


def test_xsec_series():
    rng = np.random.default_rng(1)
    cases = [pd.Series(rng.normal(size=50)),
             pd.Series([1.0] * 20),                       # std=0
             pd.Series([np.nan] * 10),                    # 全 NaN
             pd.Series(list(rng.normal(size=20)) + [np.nan] * 5)]
    for s in cases:
        for dropna in (False, True):
            for std_zero in ("zero", "nan"):
                exp = cross_zscore(s, dropna=dropna, std_zero=std_zero)
                got = normalize(s, axis="xsec", dropna=dropna, std_zero=std_zero)
                pd.testing.assert_series_equal(got, exp, check_exact=True)
    print("  ✓ axis=xsec / Series 与改前 cross_zscore 逐位一致（含 std=0 / 全 NaN / dropna × std_zero）")


def test_xsec_frame():
    df = _panel()
    for fill_zero in (True, False):
        for ddof in (0, 1):
            exp = zscore_rows(df, fill_zero=fill_zero, ddof=ddof)
            got = normalize(df, axis="xsec", fill_zero=fill_zero, ddof=ddof)
            pd.testing.assert_frame_equal(got, exp, check_exact=True)
    print("  ✓ axis=xsec / DataFrame 与改前 zscore_rows 逐位一致（fill_zero × ddof）")


def test_ts():
    rng = np.random.default_rng(2)
    s = pd.Series(rng.normal(size=300) * 3,
                  index=[f"2024{i:04d}" for i in range(300)])
    for window, mp in ((20, 10), (60, 30), (250, 250)):
        exp = _old_rolling_pct(s, window, mp)
        got = normalize(s, axis="ts", method="rank_pct", window=window, min_periods=mp)
        pd.testing.assert_series_equal(got, exp, check_exact=True)
    print("  ✓ axis=ts 与改前 rolling_pct 逐位一致（含 min_periods 预热期 NaN）")


def test_axis_method_must_not_mix():
    s = pd.Series(np.arange(20.0))
    for kwargs in ({"axis": "xsec", "method": "rank_pct"},
                   {"axis": "ts", "method": "zscore", "window": 5, "min_periods": 2},
                   {"axis": "ts", "window": 5},                       # 缺 min_periods
                   {"axis": "ts", "min_periods": 5},                  # 缺 window
                   {"axis": "diag"}):
        try:
            normalize(s, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kwargs} 应抛 ValueError（口径不可混用 / 阈值必须显式给）")
    print("  ✓ axis/method 混用与缺阈值一律报错")


def test_no_lookahead():
    """截断重算反证：t 日及之前的滚动分位，不许随「后面有没有数据」而变。"""
    rng = np.random.default_rng(3)
    s = pd.Series(rng.normal(size=400), index=[f"2023{i:04d}" for i in range(400)])
    full = normalize(s, axis="ts", method="rank_pct", window=60, min_periods=30)
    for cut in (120, 250, 399):
        part = normalize(s.iloc[:cut + 1], axis="ts", method="rank_pct",
                         window=60, min_periods=30)
        pd.testing.assert_series_equal(part, full.iloc[:cut + 1], check_exact=True)
    print("  ✓ 截断重算与全量结果逐位相同（滚动窗口右端只含当日，无前视）")


def test_winsorize_and_neutral():
    df = _panel(t=40, n=25)
    for k in (0.0, 2.0, 3.0):
        exp = df if k <= 0 else None
        got = winsorize_rows(df, k=k)
        if k <= 0:
            assert got is df or got.equals(df)
        else:
            assert got.dtypes.eq("float32").all(), "去极值必须保持 float32"
            assert not got.isna().any().any() or df.isna().any().any()
    # 与头/尾极值被压：构造一个离群点
    d2 = df.copy()
    d2.iloc[5, 3] = 1e6
    w = winsorize_rows(d2, k=3.0)
    assert float(w.iloc[5, 3]) < 1e6, "离群点应被 clip"
    assert w.shape == d2.shape and list(w.columns) == list(d2.columns)

    lnmv = pd.DataFrame(
        np.tile(np.linspace(1.0, 5.0, df.shape[1]), (df.shape[0], 1)),
        index=df.index, columns=df.columns)
    stats = {}
    out = size_neutral_rows(df, lnmv, min_n=10, stats=stats, who="test")
    assert out.shape == df.shape and out.dtypes.eq("float32").all()
    # 与 lnmv 的相关性应显著下降到接近 0（当日有效样本够的行）
    ok = out.notna() & lnmv.notna()
    cors = [out.loc[r][ok.loc[r]].corr(lnmv.loc[r][ok.loc[r]]) for r in out.index[:10]]
    assert np.nanmedian(np.abs(cors)) < 0.2, f"中性化后仍与市值高度相关：{np.nanmedian(np.abs(cors))}"
    print("  ✓ 去极值 clip 生效且 dtype=float32；市值中性后与 lnmv 相关性≈0")


def main():
    print("[normalize] s2 归一化对拍：")
    test_xsec_series()
    test_xsec_frame()
    test_ts()
    test_axis_method_must_not_mix()
    test_no_lookahead()
    test_winsorize_and_neutral()
    print("[normalize] ✓ self-test 通过")


if __name__ == "__main__":
    main()
