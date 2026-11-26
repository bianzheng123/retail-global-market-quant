# -*- coding: utf-8 -*-
"""波动率模型自检（`config/factor_library/timing/volatility.py` 的数学部分）。

跑法：`python test/timings/test_vol.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `src/timings/vol.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
> 断言函数是原样搬过来的（口径不变）；本文件用 `globals().update(vars(_M))` 把被检模块的
> 全部模块级名字（含 `np` / `pd` 与私有辅助函数）注入命名空间，故函数体可以逐字复用。
"""
import importlib.util
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_VOL_PY = os.path.join(_WS, "config", "factor_library", "timing", "volatility.py")
_spec = importlib.util.spec_from_file_location("factor_lib_timing_volatility", _VOL_PY)
assert _spec is not None and _spec.loader is not None, f"读不到 {_VOL_PY}"
_M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_M)
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test() -> None:
    """合成数据自检：拟合还原、无前视、退化等价、参数校验。"""
    rng = np.random.default_rng(20261101)

    # 1) 合成 GARCH(1,1) 序列，MLE 应能还原 α/β 量级
    omega, alpha0, beta0 = 1e-6, 0.08, 0.90
    n = 4000
    var = np.empty(n)
    eps = rng.standard_normal(n)
    v = omega / (1 - alpha0 - beta0)
    r = np.zeros(n)
    for i in range(n):
        var[i] = v
        r[i] = np.sqrt(v) * eps[i]
        v = omega + alpha0 * r[i] ** 2 + beta0 * v
    fit = fit_garch11(r)
    assert fit is not None, "GARCH 拟合失败（合成序列应可拟合）"
    assert abs(fit["alpha"] - alpha0) < 0.06, f"α 还原偏差过大: {fit['alpha']:.3f} vs {alpha0}"
    assert abs(fit["beta"] - beta0) < 0.10, f"β 还原偏差过大: {fit['beta']:.3f} vs {beta0}"
    assert fit["persistence"] < 1.0

    # 2) 无前视：篡改 t 之后的收益，σ_{≤t} 逐位不变
    cut = 1500
    sig_a = garch11_cond_vol(r, fit["omega"], fit["alpha"], fit["beta"], fit["sigma2_init"])
    r2 = r.copy()
    r2[cut + 1:] = r2[cut + 1:] * -3.0 + 0.01
    sig_b = garch11_cond_vol(r2, fit["omega"], fit["alpha"], fit["beta"], fit["sigma2_init"])
    assert np.array_equal(sig_a[: cut + 1], sig_b[: cut + 1]), "条件波动出现前视（改未来影响了历史）"

    # 3) α=β=0 退化为常数 √ω
    flat = garch11_cond_vol(r[:100], 4e-4, 0.0, 0.0, 4e-4)
    assert np.allclose(flat, 0.02), "α=β=0 应退化为常数条件波动"

    # 4) 已实现波动：常数列为 0，缩放正确
    const = pd.Series([0.01] * 100)
    assert float(realized_vol(const, 20).dropna().iloc[-1]) == 0.0
    rv = realized_vol(pd.Series(rng.standard_normal(500) * 0.01), 20)
    assert abs(float(rv.dropna().iloc[-1]) - 0.01 * 252 ** 0.5) < 0.006, "已实现波动量纲不对"

    # 5) forecast_vol：realized 分支与 realized_vol 逐位一致（同一实现，不各算一套）
    # 索引必须是「按字符串排序即按时间排序」的形态（YYYYMMDD；这里用零填充模拟）
    ret_s = pd.Series(r, index=[f"2024{i:04d}" for i in range(n)])
    rv = realized_vol(ret_s, 20)
    assert np.allclose(forecast_vol(ret_s, model="realized", rv_window=20, fit_window=200,
                                    refit_days=20, min_obs=100).to_numpy(),
                       rv.to_numpy(), equal_nan=True), "realized 分支应与 realized_vol 一致"

    # 6) forecast_vol(garch)：预热期（样本 < min_obs）回退已实现波动；之后出预测值且有限
    fv = forecast_vol(ret_s, model="garch", rv_window=20, fit_window=200,
                      refit_days=20, min_obs=100)
    assert np.allclose(fv.iloc[:100].to_numpy(), rv.iloc[:100].to_numpy(), equal_nan=True), \
        "预热期应回退已实现波动"
    tail = fv.iloc[200:].to_numpy()
    assert np.isfinite(tail).all() and (tail > 0).all(), "GARCH 预测应为正有限值"

    # 6b) forecast_vol 无前视：篡改 t 之后的收益，σ_{≤t} 逐位不变
    r_mod = r.copy()
    r_mod[cut + 1:] = r_mod[cut + 1:] * -3.0 + 0.01
    fv2 = forecast_vol(pd.Series(r_mod, index=ret_s.index), model="garch", rv_window=20,
                       fit_window=200, refit_days=20, min_obs=100)
    assert np.allclose(fv.iloc[:cut + 1].to_numpy(), fv2.iloc[:cut + 1].to_numpy(),
                       equal_nan=True), "forecast_vol 出现前视"

    # 7) 参数校验
    for bad in (lambda: realized_vol(pd.Series([0.01]), 1),
                lambda: forecast_vol(ret_s, model="nope", rv_window=20, fit_window=200,
                                     refit_days=20, min_obs=100),
                lambda: forecast_vol(ret_s, model="garch", rv_window=20, fit_window=20,
                                     refit_days=20, min_obs=10),
                lambda: forecast_vol(ret_s, model="garch", rv_window=20, fit_window=200,
                                     refit_days=0, min_obs=100),
                lambda: forecast_vol(ret_s, model="garch", rv_window=20, fit_window=200,
                                     refit_days=20, min_obs=500)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("非法参数应抛 ValueError")

    print("[timings.factors.volatility] ✓ self-test 通过"
          f"（GARCH α={fit['alpha']:.3f}/β={fit['beta']:.3f}，persistence={fit['persistence']:.3f}）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
