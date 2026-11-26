# -*- coding: utf-8 -*-
"""因子库 · 择时类别 `volatility`（4 条，`equity=None` = 只用于择时）。

一个因子的全部信息都在这里：中文名、预热天数、依赖列（`timing.needs`）、计算函数体、
实例参数（`timing.params`，键集必须与 `fn` 的关键字参数名一致）、方向、归一窗口。

改完必跑：`python scripts/check_factor_library.py`
"""
from __future__ import annotations

import warnings

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common.factor_operator import factors as _dual
from common.factor_operator.dual_form.decl import FactorDecl, TimingSpec
from timings.config.params import min_periods_of


# ---- 常量（先于函数定义）----
ANNUALIZE = 252.0
_GARCH_SCALE = 100.0

# ---- 计算体与共享 helper ----
def atr_wilder(ctx: Any, window: int) -> pd.Series:
    """`ATR / close`：真实波幅的 Wilder 平滑（`α = 1/window`），除以价格消除量纲。

    2026-11-19 由 `atr` 改名：选股侧 `atr` 是 `MA(true_range,14)/close`（简单平均），
    口径不同不能共用一个 id（用户决议 B：撞名不同义就改名，两侧读数都不变）。
    """
    window = int(window)
    if window < 2:
        raise ValueError(f"atr_wilder: window({window}) 必须 ≥ 2")
    high, low, close = ctx.col("high"), ctx.col("low"), ctx.col("close")
    mp = min_periods_of(window)
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()],
                   axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / window, adjust=False, min_periods=mp).mean() / close


def downside_vol_rms(ctx: Any, window: int) -> pd.Series:
    """下行（半）波动：`√(mean(min(r,0)²) × annualize)`，与 Sortino 分母同口径。

    2026-11-19 由 `downside_vol` 改名：选股侧同名因子用 `std(负收益)`，是另一个口径。
    """
    window = int(window)
    if window < 2:
        raise ValueError(f"downside_vol_rms: window({window}) 必须 ≥ 2")
    close = ctx.col("close")
    mp = min_periods_of(window)
    returns_series = close.pct_change(fill_method=None)
    neg = returns_series.clip(upper=0.0)
    return np.sqrt((neg ** 2).rolling(window, min_periods=mp).mean() * float(ANNUALIZE))


def vol_forecast(ctx: Any, model: str, rv_window: int, fit_window: int,
                 refit_days: int, min_obs: int) -> pd.Series:
    """GARCH(1,1) 条件波动预测（`forecast_vol`）；方向 −1。"""
    close = ctx.col("close")
    return forecast_vol(close.pct_change(fill_method=None), model=str(model),
                        rv_window=int(rv_window), fit_window=int(fit_window),
                        refit_days=int(refit_days), min_obs=int(min_obs))


def forecast_vol(returns_series: pd.Series, *, model: str, rv_window: int, fit_window: int,
                 refit_days: int, min_obs: int) -> pd.Series:
    """滚动预测年化条件波动 `σ_t`（择时因子 `vol_forecast` 的唯一实现）。

    `ret` 是**未位移**的日收益序列（`ret[t]` = t 日已实现收益），返回的 `σ_t` = 「t 日的条件
    波动」，按 GARCH 定义只吃 `r_{t-1}` 及更早；仓位链路上统一再 `shift(1)` 一次，
    因此最坏也不会偷看未来。

    `model`：
      · `garch`    —— 按 `refit_days` 分块、用「t−1 及之前 `fit_window` 个样本」重估参数；
                      块内以拟合末条件方差为初值，用 numpy 递推。
      · `realized` —— 已实现波动（`rv_window` 滚动标准差），不需要 arch，作对照臂。

    预热期（样本 < `min_obs`）回退已实现波动；两者都不可用时返回 NaN（由规则层落到
    `default_pos`）。单次拟合失败 **沿用上一组参数**并只告警一次，不中断回测。
    """
    model_name = str(model).strip().lower()
    if model_name not in ("garch", "realized"):
        raise ValueError(f"forecast_vol: model({model!r}) 非法，应为 'garch' / 'realized'")
    th = pd.Series(returns_series, dtype="float64").sort_index()
    realized = realized_vol(th, rv_window)
    if model_name == "realized":
        return realized

    if int(fit_window) < 30:
        raise ValueError(f"forecast_vol: fit_window({fit_window}) 必须 ≥ 30")
    if int(refit_days) < 1:
        raise ValueError(f"forecast_vol: refit_days({refit_days}) 必须 ≥ 1")
    if not (30 <= int(min_obs) <= int(fit_window)):
        raise ValueError(
            f"forecast_vol: min_obs({min_obs}) 必须在 [30, fit_window({fit_window})] 内"
            "（少于 30 个样本估不出 GARCH；大于 fit_window 则永远等不到首次拟合）")
    require_arch()

    vals = th.to_numpy(dtype="float64")
    n = vals.size
    sig2 = np.full(n, np.nan, dtype="float64")
    params = None
    next_fit = int(min_obs)
    sigma_value = np.nan
    n_fail = 0
    for i in range(n):
        # 重估节奏严格按 refit_days：失败也等下一档再试（否则「基准数据尚未开始」的长窗口
        # 会退化成每天一次无效拟合）
        if i >= next_fit:
            window = vals[max(0, i - int(fit_window)):i]     # 只用 i 之前（不含 i）
            fitted = fit_garch11(window)
            next_fit = i + int(refit_days)
            if fitted is None:
                n_fail += 1                                   # 沿用上一组参数
            else:
                params = fitted
                sigma_value = fitted["sigma2_init"]                    # = σ²_{i-1}
        if params is None:
            continue
        prev = vals[i - 1] if i > 0 else np.nan
        prev_r2 = float(prev) ** 2 if np.isfinite(prev) else 0.0
        if np.isfinite(sigma_value):
            sigma_value = params["omega"] + params["alpha"] * prev_r2 + params["beta"] * sigma_value
        else:
            sigma_value = params["sigma2_inf"]
        sig2[i] = max(sigma_value, 1e-12)
    if n_fail:
        print(f"[timings] ⚠️ vol_forecast GARCH 有 {n_fail} 次重估不可用（样本不足 / 零方差 / "
              f"不收敛），已沿用上一组参数或回退已实现波动", flush=True)
    # 条件方差（日）→ 年化波动；预热点保持 NaN（由下面回退已实现波动）
    fitted_series = pd.Series(np.sqrt(sig2 * ANNUALIZE), index=th.index)
    return fitted_series.where(fitted_series.notna(), realized)


def fit_garch11(ret_window: Any) -> dict | None:
    """用 arch 对一段收益序列估 GARCH(1,1)：`σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}`。

    参数：
      `ret_window` 小数日收益（一维，按时间升序；**只允许传入 t−1 及之前**的样本）

    返回 `{"omega", "alpha", "beta", "sigma2_init", "persistence", "sigma2_inf"}`（小数收益
    量纲；`sigma2_init` = 窗口末的条件方差，用于递推初值），或 `None`。

    返回 None 的三种情况（调用方沿用上一组参数并只告警一次，不中断回测）：
      ① 有效样本 < 30 或方差为 0；② MLE 不收敛 / 抛异常；③ 参数越界（α+β ≥ 1 非平稳）。
    """
    require_arch()
    from arch import arch_model

    return_array = np.asarray(pd.Series(ret_window, dtype="float64").dropna().to_numpy(), dtype="float64")
    if return_array.size < 30 or not np.all(np.isfinite(return_array)):
        return None
    if float(np.var(return_array)) <= 0:
        return None

    try:
        with warnings.catch_warnings():                     # arch 的 DataScaleWarning 在零波动段刷屏
            warnings.simplefilter("ignore")
            am = arch_model(return_array * _GARCH_SCALE, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
            fit_result = am.fit(disp="off", show_warning=False, options={"maxiter": 200})
    except Exception:                                       # noqa: BLE001 - 不收敛/数值异常一律回退
        return None

    try:
        params_dict = fit_result.params
        omega = float(params_dict["omega"]) / _GARCH_SCALE ** 2       # %² → 小数方差
        alpha = float(params_dict["alpha[1]"])
        beta = float(params_dict["beta[1]"])
        sigma2_init = float(fit_result.conditional_volatility[-1]) ** 2 / _GARCH_SCALE ** 2
    except Exception:                                       # noqa: BLE001 - 参数名/形状变化
        return None

    persist = alpha + beta
    if not np.isfinite([omega, alpha, beta]).all():
        return None
    if omega <= 0 or alpha < 0 or beta < 0 or persist >= 1.0:
        return None
    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "sigma2_init": max(sigma2_init, 1e-12),
        "persistence": persist,
        "sigma2_inf": omega / (1.0 - persist),              # 无条件长期方差
    }


def garch11_cond_vol(ret_window: Any, omega: float, alpha: float, beta: float,
                    sigma2_init: float) -> np.ndarray:
    """GARCH(1,1) 条件波动率递推（返回标准差序列，**未年化**）。

    `var[i] = omega + alpha·r[i]² + beta·var[i-1]`，初值 `var[-1] = sigma2_init`。
    递推本质串行，用 `scipy.signal.lfilter` 一次解完（C 实现，不逐日 Python 循环）。
    """
    from scipy.signal import lfilter

    r = np.asarray(ret_window, dtype="float64")
    if r.size == 0:
        return r
    drive = float(omega) + float(alpha) * r * r
    prev = max(float(sigma2_init), 1e-12)
    var, _ = lfilter([1.0], [1.0, -float(beta)], drive, zi=[float(beta) * prev])
    return np.sqrt(np.maximum(var, 0.0))


def require_arch() -> None:
    """确保 arch 可 import；缺失时快速失败并给安装命令（不静默降级成已实现波动）。"""
    try:
        import arch  # noqa: F401
    except ImportError:                                     # pragma: no cover - 环境问题
        raise SystemExit(
            "[timings] 波动率目标择时 vol_model=garch 需要 arch 包（GARCH(1,1) 极大似然估计）。\n"
            "  修复：uv add arch       # 会同时更新 pyproject.toml 与 uv.lock\n"
            "  或把该档位的 params.vol_model 改成 realized（已实现波动，不需要 arch）")


def realized_vol(returns_series: pd.Series, window: int, annualize: float = ANNUALIZE,
                 min_periods: Any=None) -> pd.Series:
    """滚动已实现年化波动：`std(ddof=1) × √annualize`（缺省 252）。

    `ret` 必须是**已经 shift(1) 过**的收益序列（或由调用方保证只用历史），本函数不再做
    时间位移——防前视的位置在调用方，只在此注明。

    `min_periods` 缺省 = `max(2, window//2)`（短样本也能出值）。
    """
    if int(window) < 2:
        raise ValueError(f"realized_vol: window({window}) 必须 ≥ 2")
    mp = max(2, int(window) // 2) if min_periods is None else int(min_periods)
    return returns_series.rolling(int(window), min_periods=mp).std(ddof=1) * float(annualize) ** 0.5


def vol_ts(ctx: Any, window: int) -> pd.Series:
    """已实现年化波动（`realized_vol`）；方向 −1。"""
    window = int(window)
    if window < 2:
        raise ValueError(f"vol_ts: window({window}) 必须 ≥ 2")
    return realized_vol(ctx.col("close").pct_change(fill_method=None), window)

FACTS = {
    'atr_wilder': FactorDecl(
        id='atr_wilder', category='volatility', name='ATR 波幅（Wilder）',
        lookback_days=14, inputs=(),
        fn=atr_wilder,
        notes='Wilder ATR / close：越高越看空；与选股侧 atr（MA 平滑）不是同一因子',
        equity=None,
        timing=TimingSpec(category='volatility', params={'window': 14},
                          direction=-1, label='ATR 波幅（Wilder）',
                          needs=('high', 'low', 'close',), markets=('us',),
                          predict_days=5)),

    'downside_vol_rms': FactorDecl(
        id='downside_vol_rms', category='volatility', name='下行波动（RMS）',
        lookback_days=60, inputs=(),
        fn=downside_vol_rms,
        notes='负收益均方根（年化）：跌得越猛越看空；与选股侧 downside_vol（std 口径）不同',
        equity=None,
        timing=TimingSpec(category='volatility', params={'window': 60},
                          direction=-1, label='下行波动（RMS）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),

    'vol_forecast': FactorDecl(
        id='vol_forecast', category='volatility', name='波动预测',
        lookback_days=252, inputs=(),
        fn=vol_forecast,
        notes='GARCH(1,1) 条件波动预测（model=realized 为已实现波动对照臂）',
        equity=None,
        timing=TimingSpec(category='volatility', params={'model': 'realized', 'rv_window': 20, 'fit_window': 252, 'refit_days': 20, 'min_obs': 120},
                          direction=-1, label='波动预测',
                          needs=('close',), markets=('us',),
                          predict_days=5)),

    'vol_ts': FactorDecl(
        id='vol_ts', category='volatility', name='已实现波动（时序口径）',
        lookback_days=20, inputs=(),
        fn=vol_ts,
        notes='已实现年化波动（原 vol；窗口可配，与选股 vol_20 不是同一口径）',
        equity=None,
        timing=TimingSpec(category='volatility', params={'window': 20},
                          direction=-1, label='已实现波动（时序口径）',
                          needs=('close',), markets=('us',),
                          predict_days=5)),
}
