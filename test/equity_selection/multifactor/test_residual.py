# -*- coding: utf-8 -*-
"""残差张量层自检（`s4_group_filter/converge.py`）：z-score / 一元与多元回归残差 / 弥散度。

守四条口径：
  · z-score 与 `panel_ops.zscore_rows` 同口径（skipna、ddof=1、std=0 整行置 0）；
  · 残差天然去均值（等价于带截距 OLS），有效样本 < `min_n` 整行 NaN；
  · **秩亏**（重复控制列）走 pinv 最小范数解，残差不发散、与单列回归一致；
  · 批量版与逐列版在同一块上结果一致（块划分就是口径，见 `_RESID_BATCH` 注释）。

跑法：`python test/equity_selection/multifactor/test_residual.py`
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # test/<包>/file.py → 工作区根（三层 dirname）
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd

from common.factor_operator.s4_group_filter import fama_macbeth_filter as inc
from equity_selection.multifactor.s2_preprocess.zscore import zscore_rows


def ref_residual(F, X, mask, min_n, fill=0.0):
    """参考实现：逐日带截距 OLS 取残差（lstsq，最小二乘）。"""
    F = np.asarray(F, dtype="float64")
    mask = np.asarray(mask, dtype=bool)
    # 非有效格写 0.0（旧实现 `dy`/`out` 初值就是 0，下游靠 mask 区分而不是靠 NaN）；
    # 当日有效数不足 min_n 才整行 NaN。
    out = np.full(F.shape, fill, dtype="float64")
    for t in range(F.shape[0]):
        ok = mask[t].copy()
        for c in [F[t]] + [np.asarray(c, dtype="float64")[t] for c in X]:
            ok &= np.isfinite(c)
        if int(ok.sum()) < max(int(min_n), len(X) + 1):
            out[t] = np.nan
            continue
        y = F[t][ok]
        A = np.column_stack([np.ones(int(ok.sum()))] + [c[t][ok] for c in X])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        out[t][ok] = y - A @ beta
    return out


def cmp(got, want, tol, label, valid=None):
    """逐格比对：非有效格必须是 0.0（与旧实现一致），有效格数值偏差在容差内。

    为什么非有效格是 0 而不是 NaN：`_residualize_t` / `_zscore_masked_t` 先把无效行归零
    再整行掩码，所以「池外但当日有效数够」的格子是 0.0 —— 这是旧 numpy 实现的原口径
    （`dy/out` 初值 0），下游靠 mask 区分，不靠 NaN。
    """
    if valid is not None:
        nv = ~valid
        if np.any(got[nv] != 0.0):
            print(f"[resid] ✗ {label}：非有效格应为 0.0，实际 {got[nv][0]}")
            return False
        got = np.where(valid, got, np.nan)
    if not (np.isfinite(got) == np.isfinite(want)).all():
        print(f"[resid] ✗ {label}：NaN 掩码与参考实现不一致")
        return False
    sel = np.isfinite(got) & np.isfinite(want)
    if sel.any() and np.max(np.abs(got[sel] - want[sel])) > tol:
        print(f"[resid] ✗ {label}：偏差 {np.max(np.abs(got[sel] - want[sel])):.2e}")
        return False
    return True


def main() -> int:
    ok = True
    rng = np.random.default_rng(7)
    T, N = 24, 60

    x = rng.standard_normal((T, N))
    x[rng.random((T, N)) < 0.15] = np.nan
    mask = rng.random((T, N)) < 0.7

    # 1) z-score 对齐 `panel_ops.zscore_rows`（掩码外的格子视作缺失）
    got = inc.zscore_masked(x, mask, min_n=1)
    want = zscore_rows(pd.DataFrame(np.where(mask, x, np.nan)), fill_zero=False).to_numpy()
    ok &= cmp(got, want, 1e-10, "z-score", valid=mask & np.isfinite(x))

    # 2) 一元残差 vs 带截距 OLS
    f = rng.standard_normal((T, N))
    c = rng.standard_normal((T, N))
    ok &= cmp(inc.residualize(f, c, mask, min_n=20),
              ref_residual(f, [c], mask, 20), 1e-10, "一元残差")

    # 3) 多元残差 vs OLS；k=1 时与一元残差一致
    c2 = rng.standard_normal((T, N))
    ok &= cmp(inc.residualize_multi(f, [c, c2], mask, min_n=20),
              ref_residual(f, [c, c2], mask, 20, fill=np.nan), 1e-10, "多元残差")
    # k=1 时多元走 `_project_out`（非有效格 NaN），一元走 `_residualize_t`（非有效格 0）：
    # 有效格必须相同，非有效格按各自口径
    _one = inc.residualize_multi(f, [c], mask, min_n=20)
    _uni = inc.residualize(f, c, mask, min_n=20)
    _v = np.isfinite(_one) & np.isfinite(_uni)
    if _v.any() and np.max(np.abs(_one[_v] - _uni[_v])) > 1e-10:
        print("[resid] ✗ k=1 多元残差与一元残差的有效格不一致")
        ok = False

    # 4) 秩亏：重复控制列 → 与单列回归一致（pinv 最小范数解）
    rd = inc.residualize_multi_batch(f[:, :, None], [c, c], mask, min_n=20)[:, :, 0]
    _v = np.isfinite(rd) & np.isfinite(_uni)
    if not _v.any() or np.max(np.abs(rd[_v] - _uni[_v])) > 1e-8:
        print("[resid] ✗ 秩亏时残差与单列回归不一致")
        ok = False

    # 5) 批量版 == 逐列版（同一块、同一控制变量）
    Y = np.stack([f, c2 * 2 + f], axis=2)
    batch = inc.residualize_multi_batch(Y, [c], mask, min_n=20)
    for j in range(Y.shape[2]):
        _b = batch[:, :, j]
        _s = inc.residualize_multi(Y[:, :, j], [c], mask, min_n=20)
        if not (np.isfinite(_b) == np.isfinite(_s)).all():
            print(f"[resid] ✗ 批量残差第 {j} 列的掩码与逐列版不一致")
            ok = False
        elif np.isfinite(_b).any() and np.max(np.abs(_b[np.isfinite(_b)] - _s[np.isfinite(_s)])) > 1e-10:
            print(f"[resid] ✗ 批量残差第 {j} 列与逐列版不一致")
            ok = False

    # 6) 弥散度：残差 == 原因子 → 1；残差≈0 → ≈0
    if abs(inc.residual_dispersion_ratio(f, f, mask) - 1.0) > 1e-9:
        print("[resid] ✗ 残差==因子 时弥散比应为 1")
        ok = False
    if inc.residual_dispersion_ratio(f * 1e-12, f, mask) > 1e-6:
        print("[resid] ✗ 残差≈0 时弥散比应≈0")
        ok = False

    # 7) 无控制变量：原样返回（不能悄悄改口径）
    same = inc.residualize_multi(f, [], mask, min_n=20)
    if not np.array_equal(np.nan_to_num(same), np.nan_to_num(f)):
        print("[resid] ✗ 空控制变量时应原样返回")
        ok = False

    print("[resid] ✓ 自检通过" if ok else "[resid] 失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
