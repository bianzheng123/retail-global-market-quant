# -*- coding: utf-8 -*-
"""折外复核自检（`src/common/factor_operator/folds.py`）：只测多折 `confirm_factors`（择时侧）。

跑法：`python test/equity_selection/multifactor/test_confirm.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `src/equity_selection/multifactor/s4_group_filter/confirm.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
> 2026-11-07 曾新增单折 holdout 用例。
> **2026-11-16：选股侧单折 `confirm_holdout` 已随 s4 第 4 步整步删除，该用例一并下线。**
"""
import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("common.factor_operator.s4_group_filter.folds")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test(seed: int = 20261031) -> int:
    """三折已知方向：`good` 全程同向 → 保留；`flip` 只在第一折同向 → 剔除；seed 免疫。"""
    rng = np.random.default_rng(seed)
    T, N = 900, 400
    mask = np.ones((T, N), dtype=bool)

    good = rng.normal(size=(T, N)).astype(np.float32)
    flip = rng.normal(size=(T, N)).astype(np.float32)
    base = rng.normal(size=(T, N)).astype(np.float32)
    noise = 0.01 * rng.normal(size=(T, N))

    # IC 引擎配对是 F[t] × R[t+1]：信号必须写进 ret[t+1]（即用因子 t 行的信号推到下一行）
    ret = 0.002 * base + 0.01 * noise
    ret[1:] += 0.008 * good[:-1]
    coef = np.ones(T)
    coef[300:] = -1.0                      # fold2/3 让 flip 翻向
    ret[1:] += 0.006 * coef[:-1, None] * flip[:-1]
    ret = ret.astype(np.float32)

    panels = {"small_cap_total_mv": base, "good": good, "flip": flip}
    folds = [{"fold": 1, "test_idx": (0, 300), "test_range": ["2010", "2010"]},
             {"fold": 2, "test_idx": (300, 600), "test_range": ["2011", "2011"]},
             {"fold": 3, "test_idx": (600, 900), "test_range": ["2012", "2012"]}]
    res = confirm_factors(lambda f: panels[f], ret, mask, list(panels), folds,
                          seed="small_cap_total_mv", train_sign={"good": 1, "flip": 1},
                          min_pos_ratio=0.6, min_valid_folds=2, min_oos_icir=0.0,
                          min_lag=5)
    sel = res["selected"]
    ok = ("small_cap_total_mv" in sel) and ("good" in sel) and ("flip" not in sel)
    for r in res["summary"]:
        print(f"[self-test] {r['factor_id']:<10} {r['verdict']:<6} "
              f"median={r['oos_icir_median']} pos={r['pos_folds']}/{r['valid_folds']} "
              f"{r['reason']}")
    print(f"[self-test] {'PASS' if ok else 'FAIL'}：selected={sel} verdict={res['verdict']}")
    return 0 if ok else 1


def main() -> int:
    """只跑多折 `confirm_factors`（择时侧）。

    2026-11-16：选股侧的单折 `confirm_holdout` 已随 s4 第 4 步整步删除，对应用例一并下线。
    """
    return int(_self_test())


if __name__ == "__main__":
    raise SystemExit(main())
