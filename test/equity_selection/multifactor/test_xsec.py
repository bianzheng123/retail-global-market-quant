# -*- coding: utf-8 -*-
"""横截面张量层自检（`s3_single_filter/stratify.py` + `s4_group_filter/collinearity.py`）：分层分组 / 逐对 Spearman / VIF / 堆叠相关。

守三套 `±inf` 口径（用错会让票被静默剔除）：
  · 分层跟 pandas `.notna()`：**`±inf` 是有效值**；
  · 截面相关跟 pandas `DataFrame.corr`：**`±inf` 当缺失丢掉**；
  · VIF 走 `dropna(how="any")`：`inf` 有效，但整行必须全非空。

跑法：`python test/equity_selection/multifactor/test_xsec.py`
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # test/<包>/file.py → 工作区根（三层 dirname）
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd

from equity_selection.multifactor.s3_single_filter.stratify import (  # noqa: F401

    stratify_groups,

)

from common.factor_operator.s4_group_filter.collinearity import (  # noqa: F401
    xsec_corr_mean_rows, xsec_vif_rows,
)

VIF_PERFECT = 1e6


def ref_stratify(F, R, mask, G, min_per_group):
    """参考实现：逐日 `rank(method="first")` → 组号 → 组均值累加。"""
    sums = np.zeros(G)
    cnts = np.zeros(G, dtype=int)
    for t in range(F.shape[0]):
        ok = mask[t] & ~np.isnan(F[t]) & ~np.isnan(R[t])       # pandas notna：inf 有效
        if int(ok.sum()) < G * min_per_group:
            continue
        v = pd.Series(F[t][ok])
        rv = np.asarray(R[t][ok], dtype="float64")   # 与 GPU 一致：float64 累加
        ranks = v.rank(method="first").to_numpy()
        grp = np.ceil(ranks / len(rv) * G).astype(int).clip(1, G)
        for g in range(1, G + 1):
            sel = rv[grp == g]
            if len(sel):
                sums[g - 1] += float(sel.mean())
                cnts[g - 1] += 1
    return sums, cnts


def ref_corr(long_, min_overlap_stocks):
    """参考实现：逐日 pandas `corr(method="spearman")` 取期均值。"""
    cols = list(long_.columns)
    k = len(cols)
    total = np.zeros((k, k))
    cnt = np.zeros((k, k))
    nd = 0
    for _, grp in long_.groupby(level=0, sort=False):
        if len(grp) < 2:
            continue
        c = grp.corr(method="spearman", min_periods=min_overlap_stocks).to_numpy(dtype="float64")
        okm = np.isfinite(c)
        if not okm.any():
            continue
        total[okm] += c[okm]
        cnt[okm] += 1.0
        nd += 1
    mean = np.where(cnt > 0, total / np.maximum(cnt, 1.0), np.nan)
    np.fill_diagonal(mean, 1.0)
    return mean, nd


def ref_vif(long_, min_overlap_stocks, min_n):
    """参考实现：逐日 dropna(any) → 列 rank → 相关阵 → pinv 对角 → 跨日中位数。"""
    cols = list(long_.columns)
    live = [c for c in cols if long_[c].notna().any()]
    k = len(live)
    need = max(min_n, min_overlap_stocks)
    vals = {c: [] for c in cols}
    nd = npf = 0
    for _, grp in long_.groupby(level=0, sort=False):
        g = grp[live].dropna(how="any")
        if len(g) < need:
            continue
        rk = g.rank(method="average", axis=0).to_numpy(dtype="float64")
        sd = rk.std(axis=0, ddof=1)
        if not np.all(np.isfinite(sd)) or np.any(sd <= 0):
            continue
        r = np.corrcoef(rk, rowvar=False)
        if r.shape != (k, k) or not np.all(np.isfinite(r)):
            continue
        perfect = bool(np.linalg.eigvalsh(r)[0] <= 1e-10)
        vif = np.diag(np.linalg.pinv(r, hermitian=True))
        vif = np.where(np.isfinite(vif) & (vif > 0), vif, VIF_PERFECT)
        if perfect:
            npf += 1
            vif = np.maximum(vif, VIF_PERFECT)
        for j, c in enumerate(live):
            vals[c].append(float(min(vif[j], VIF_PERFECT)))
        nd += 1
    out = {c: (float(np.median(v)) if v else float("nan")) for c, v in vals.items()}
    return out, nd, npf


def build_long(rng, days, names, n_per_day, inf_col=None):
    """拼一张 (日期, 代码) 长表；`inf_col` 指定的列掺 ±inf（检验三套口径）。"""
    frames = {}
    for name in names:
        parts = []
        for d in days:
            s = pd.Series(rng.standard_normal(n_per_day), index=[f"{d}_{i}" for i in range(n_per_day)])
            s.index = pd.MultiIndex.from_product([[str(d)], s.index])
            parts.append(s)
        col = pd.concat(parts)
        col[rng.random(len(col)) < 0.12] = np.nan
        if inf_col and name == inf_col:
            idx = rng.choice(len(col), size=max(len(col) // 200, 2), replace=False)
            col.iloc[idx] = np.inf
        frames[name] = col
    return pd.DataFrame(frames)


def main() -> int:
    ok = True
    rng = np.random.default_rng(5)

    # ---- 1) 分层分组：含并列与 ±inf（inf 必须是有效值）----
    B, N = 12, 400
    F = rng.integers(0, 4, (B, N)).astype("float32") / 3.0     # 大量并列
    F[rng.random((B, N)) < 0.1] = np.nan
    F[0, :3] = np.inf
    R = (rng.standard_normal((B, N)) * 0.02).astype("float32")
    M = rng.random((B, N)) < 0.8
    got = stratify_groups(F, {5: R}, M, 5, 10)[5]
    want_s, want_c = ref_stratify(F, R, M, 5, 10)
    if not np.allclose(got["sums"], want_s, rtol=0, atol=1e-12) \
            or not np.array_equal(got["cnts"], want_c):
        print(f"[xsec] ✗ 分层矩阵不一致：{got['sums']} vs {want_s}")
        ok = False

    # ---- 2) 逐日截面 Spearman：含 ±inf（inf 当缺失）----
    days = [f"2024010{i}" for i in range(1, 7)]
    names = [f"f{i}" for i in range(6)]
    long_ = build_long(rng, days, names, 200, inf_col="f1")
    groups = [np.asarray(pos) for pos in long_.groupby(level=0, sort=False).indices.values()]
    mean, nd = xsec_corr_mean_rows(long_.to_numpy(dtype="float32"), groups, 30)
    want, want_nd = ref_corr(long_, 30)
    if nd != want_nd:
        print(f"[xsec] ✗ 相关有效日数 {nd} vs {want_nd}")
        ok = False
    if not (np.isfinite(mean) == np.isfinite(want)).all():
        print("[xsec] ✗ 相关矩阵 NaN 位置不一致")
        ok = False
    sel = np.isfinite(mean) & np.isfinite(want)
    if sel.any() and np.max(np.abs(mean[sel] - want[sel])) > 1e-12:
        print(f"[xsec] ✗ 相关矩阵偏差 {np.max(np.abs(mean[sel] - want[sel])):.2e}")
        ok = False

    # ---- 3) VIF（含全 NaN 列：不能毁掉其余因子的体检）----
    long_v = long_.copy()
    long_v["dead"] = np.nan
    groups_v = [np.asarray(pos) for pos in long_v.groupby(level=0, sort=False).indices.values()]
    vif, nd_v, npf = xsec_vif_rows(long_v.to_numpy(dtype="float32"), groups_v, 30, 30)
    ref, want_nd_v, want_npf = ref_vif(long_v, 30, 30)
    got_map = dict(zip(list(long_v.columns), [float(v) for v in vif]))
    if nd_v != want_nd_v or npf != want_npf:
        print(f"[xsec] ✗ VIF 日数/奇异日 {nd_v}/{npf} vs {want_nd_v}/{want_npf}")
        ok = False
    for c, w in ref.items():
        g = got_map[c]
        if np.isnan(g) and np.isnan(w):
            continue
        if not np.isfinite(g) or not np.isfinite(w) or abs(g - w) > 1e-9 * max(1.0, abs(w)):
            print(f"[xsec] ✗ VIF[{c}] = {g} vs 参考 {w}")
            ok = False
            break

    # 注：「整表堆叠 Spearman」用例已于 2026-11-08 随功能一起删除
    # （`collinearity.stacked_corr_rows`，只备查、不参与判定、约 95s）。

    print("[xsec] ✓ 自检通过" if ok else "[xsec] 失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
