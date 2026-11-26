# -*- coding: utf-8 -*-
"""IC 张量层自检（`common/factor_operator/ic_engine.py`）：average-rank 与日频 IC 序列。

守三条口径：
  · 并列取**平均**名次（不是 first/last）；
  · `NaN` 与 `±inf` 在 IC 路径里都算无效（`isfinite` 口径，`nan_only=False`）；
  · 单日有效样本 < `min_n` 的期记 NaN。

跑法：`python test/equity_selection/multifactor/test_ic_rank.py`
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # test/<包>/file.py → 工作区根（三层 dirname）
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np

from common.factor_operator import ic_engine as ie


def ref_rank_axis1(x, valid):
    """参考实现：逐日 numpy 排序（旧版口径，含并列取平均与 inf/NaN 无效）。"""
    x = np.asarray(x, dtype=np.float32)
    out = np.full(x.shape, np.nan, dtype=np.float32)
    for t in range(x.shape[0]):
        ok = np.asarray(valid[t], dtype=bool) & np.isfinite(x[t])
        n = int(ok.sum())
        if n == 0:
            continue
        v = np.ascontiguousarray(x[t][ok])
        order = np.argsort(v, kind="quicksort")
        sv = v[order]
        pos = np.arange(1, n + 1, dtype=np.float32)
        eq = np.zeros(n, dtype=bool)
        eq[1:] = sv[1:] == sv[:-1]
        start = np.maximum.accumulate(np.where(~eq, pos, np.float32(0)))
        end = np.minimum.accumulate(
            np.where(~np.pad(eq[1:], (0, 1)), pos, np.float32(np.inf))[::-1])[::-1]
        rk = np.empty(n, dtype=np.float32)
        rk[order] = (start + end) / np.float32(2.0)
        out[t][ok] = rk
    return out


def ref_ic(factor, ret, mask, min_n):
    """参考实现：逐期 scipy.spearmanr（旧版口径）。"""
    from scipy.stats import spearmanr

    factor = np.asarray(factor, dtype=np.float64)
    ret = np.asarray(ret, dtype=np.float64)
    out = []
    for t in range(factor.shape[0] - 1):
        ok = (np.asarray(mask[t], dtype=bool) & np.isfinite(factor[t])
              & np.isfinite(ret[t + 1]))
        if int(ok.sum()) < max(int(min_n), 2):
            out.append(np.nan)
            continue
        out.append(float(spearmanr(factor[t][ok], ret[t + 1][ok])[0]))
    return np.asarray(out, dtype=np.float64)


def ref_pearson(factor, ret, mask, min_n):
    """参考实现：逐期 `scipy.stats.pearsonr`（原始值，不取 rank）。"""
    from scipy.stats import pearsonr

    factor = np.asarray(factor, dtype=np.float64)
    ret = np.asarray(ret, dtype=np.float64)
    out = []
    for t in range(factor.shape[0] - 1):
        ok = (np.asarray(mask[t], dtype=bool) & np.isfinite(factor[t])
              & np.isfinite(ret[t + 1]))
        if int(ok.sum()) < max(int(min_n), 2):
            out.append(np.nan)
            continue
        out.append(float(pearsonr(factor[t][ok], ret[t + 1][ok])[0]))
    return np.asarray(out, dtype=np.float64)


def main() -> int:
    ok = True
    rng = np.random.default_rng(11)

    # 1) rank：30 组随机构造（并列 / NaN / ±inf / 稀疏 / 单元素行）
    bad = 0
    for _ in range(30):
        T, N = int(rng.integers(3, 40)), int(rng.integers(2, 30))
        x = rng.integers(0, 4, (T, N)).astype(np.float32)      # 大量并列
        x[rng.random((T, N)) < 0.15] = np.nan
        x[rng.random((T, N)) < 0.03] = np.inf                  # ±inf 必须按无效处理
        valid = rng.random((T, N)) < rng.uniform(0.05, 1.0)
        got, want = ie._rank_axis1(x, valid), ref_rank_axis1(x, valid)
        if not np.array_equal(np.nan_to_num(got, nan=-1), np.nan_to_num(want, nan=-1)):
            bad += 1
    if bad:
        print(f"[ic] ✗ rank 有 {bad}/30 组与参考实现不一致")
        ok = False

    # 2) rank 的边界：全无效行 → 全 NaN；单元素行 → 1.0
    x = np.array([[np.nan, np.nan], [5.0, np.nan]], dtype=np.float32)
    r = ie._rank_axis1(x, np.array([[True, True], [True, True]]))
    if not (np.isnan(r[0]).all() and r[1, 0] == 1.0):
        print(f"[ic] ✗ 空行/单元素行名次异常：{r}")
        ok = False

    # 3) IC 序列：与逐期 spearmanr 对齐（并列、缺失、min_n 截断都要覆盖）
    T, N = 60, 120
    f = rng.integers(0, 5, (T, N)).astype(np.float32) / 4.0
    f[rng.random((T, N)) < 0.2] = np.nan
    r_ = (rng.standard_normal((T, N)) * 0.02).astype(np.float32)
    m = rng.random((T, N)) < 0.55
    got, cnt = ie.run_ic_vectorized(f, r_, m, 30)
    want = ref_ic(f, r_, m, 30)
    if not (np.isfinite(got) == np.isfinite(want)).all():
        print("[ic] ✗ IC 的 NaN 位置与参考实现不一致")
        ok = False
    sel = np.isfinite(got) & np.isfinite(want)
    if sel.any() and np.max(np.abs(got[sel] - want[sel])) > 1e-12:
        print(f"[ic] ✗ IC 数值偏差 {np.max(np.abs(got[sel] - want[sel])):.2e}")
        ok = False
    if int(np.isfinite(got).sum()) == 0 or cnt.shape != got.shape:
        print(f"[ic] ✗ IC 形状/有效期异常：{got.shape} / {cnt.shape}")
        ok = False

    # 4) Pearson 分支：与逐期 pearsonr 对齐（同一批 NaN/inf/min_n 覆盖）
    got_p, cnt_p = ie.run_ic_vectorized(f, r_, m, 30, method="pearson")
    want_p = ref_pearson(f, r_, m, 30)
    if not (np.isfinite(got_p) == np.isfinite(want_p)).all():
        print("[ic] ✗ Pearson IC 的 NaN 位置与 pearsonr 不一致")
        ok = False
    sel_p = np.isfinite(got_p) & np.isfinite(want_p)
    if sel_p.any() and np.max(np.abs(got_p[sel_p] - want_p[sel_p])) > 1e-12:
        print(f"[ic] ✗ Pearson IC 数值偏差 {np.max(np.abs(got_p[sel_p] - want_p[sel_p])):.2e}")
        ok = False

    # 5) 两口径必须共用同一有效集：同一 mask 下 NaN 位置逐位相同、cnt 相同
    if not (np.isfinite(got) == np.isfinite(got_p)).all():
        print("[ic] ✗ Rank 与 Pearson 的有效期位置不同（共用 valid 被破坏）")
        ok = False
    if not np.array_equal(cnt, cnt_p):
        print("[ic] ✗ Rank 与 Pearson 的每期有效样本数不同")
        ok = False

    # 6) 非法 method 必须报错（不静默退回 spearman）
    try:
        ie.run_ic_vectorized(f, r_, m, 30, method="kendall")
        print("[ic] ✗ 非法 method 没有报错")
        ok = False
    except ValueError:
        pass

    # 7) NW 自动滞后阶：与书 p65 式(2.65) 手算逐档一致，且受 n//4 截断
    import math
    for n in (0, 3, 12, 31, 46, 136, 571, 2855):
        want_lag = 0 if n <= 0 else max(0, min(int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))), n // 4))
        if int(ie.nw_lag_auto(n)) != want_lag:
            print(f"[ic] ✗ nw_lag_auto({n}) = {ie.nw_lag_auto(n)}，手算 {want_lag}")
            ok = False

    # 8) _nw_t 的 max_lag=None 必须等于显式传 nw_lag_auto(n)
    v = rng.standard_normal(200)
    if not (np.isclose(ie.nw_t(v), ie.nw_t(v, max_lag=ie.nw_lag_auto(len(v))), equal_nan=True)):
        print("[ic] ✗ _nw_t 的自动滞后阶与显式传值不一致")
        ok = False

    print("[ic] ✓ 自检通过" if ok else "[ic] 失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
