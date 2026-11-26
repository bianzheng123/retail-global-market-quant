# -*- coding: utf-8 -*-
"""择时因子库自检（`src/timings/factors/` + `src/timings/min_periods.py`）。

跑法：`python test/timings/test_factors.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖六类断言：
  ① 注册表完整性 —— 名称唯一、参数非空且无重复、`needs` 合法、`direction=±1`、`markets` 非空、
     九个类别齐全、**每个因子都有测试参数**（新增因子不补参数 = 这里直接红）
  ② 公式 —— 与手算逐位一致（`ma_dev = (ma_short − ma_long) / ma_long` 是用户指定口径）
  ③ 取值范围 —— RSI/MFI 0~100、区间位置 0~1、净流入 −1~1、ADX 0~1 等
  ④ 方向 —— 负向因子（`vol` / `williams_r` / `index_pe_ttm`）内部取负，全因子统一「越大越看多」
  ⑤ 参数 —— 缺键 / 多键 / 非法值快速失败（`SystemExit` / `ValueError`）
  ⑥ 防前视 —— 篡改 t 之后的数据，`factor[≤t]` 逐位不变；`live_bar` 只能覆盖最后一个交易日
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings import TimingContext  # noqa: E402
from timings import factors as F  # noqa: E402
from timings import min_periods_of, rolling_pct  # noqa: E402
from timings.factors import CATEGORIES, FACTOR_PREDICT_DAYS, MARKETS, NEEDS, PRICE_NEEDS, by_category  # noqa: E402

#: 每个因子的测试参数（**必须覆盖全部注册因子**，缺一个就断言失败）
_PARAMS = {
    # trend
    "ma_dev_ts": {"fast": 5, "slow": 20},
    "ma_slope_ts": {"window": 20, "lag": 5},
    "macd_ts": {"fast": 12, "slow": 26, "signal": 9},
    "dmi": {"window": 14},
    "adx_wilder": {"window": 14},
    "boll_pos_ts": {"window": 20, "k": 2},
    "ma_abs": {"window": 60, "band": 0.0},      # 绝对阈值规则（0/1，配 composite 的 norm=raw）
    # momentum
    "momentum_ts": {"window": 20},
    "rsi_ts": {"window": 14},
    "kdj": {"n": 9, "k_smooth": 3, "d_smooth": 3},
    "williams_r": {"window": 14},
    "cci": {"window": 20},
    # volatility
    "vol_ts": {"window": 20},
    "vol_forecast": {"model": "realized", "rv_window": 60, "fit_window": 500,
                     "refit_days": 20, "min_obs": 120},
    "atr_wilder": {"window": 14},
    "boll_width": {"window": 20, "k": 2},
    "downside_vol_rms": {"window": 20},
    "vol_abs": {"window": 20, "cap": 0.40},     # 绝对阈值规则（0/1，配 composite 的 norm=raw）
    # position
    "range_pos": {"window": 60},
    "drawdown": {"window": 60},
    "nav_dd": {"window": 60},
    # volume
    "obv": {"window": 20},
    "mfi": {"window": 14},
    "vol_ratio_ma5_20": {"short": 5, "long": 20},
    "pv_corr": {"window": 20},
    # breadth
    "adv_dec_ratio": {"window": 5},
    "above_ma_ratio": {"ma_window": 20, "window": 5},
    "new_high_low": {"window": 5},
    "breadth_health": {"ma_window": 20, "window": 5},
    "breadth_delta": {"ma_window": 20, "lag": 20},
    # crowding（2026-11-05）
    "amount_concentration": {"window": 20},
    "smallcap_amount_share": {"window": 20},
    "amount_hhi": {"window": 20},
    # futures（2026-11-05）
    "basis_pct": {"symbol": "IC", "window": 20},
    "basis_mom": {"symbol": "IC", "lookback": 20},
    # credit（2026-11-05）
    "credit_spread_mom": {"lookback": 20},
    "credit_spread_level": {"window": 20},
    # valuation
    "index_pe_ttm": {},
    "index_pb": {},
    "index_turnover": {"window": 5},
    # macro
    "macro_score": {"lookback": 20},
    "macro_m1_mom": {"lookback": 20},
    "macro_m2_mom": {"lookback": 20},
    "macro_m1_m2_gap": {"lookback": 20},
    "macro_cpi_mom": {"lookback": 20},
    "macro_ppi_mom": {"lookback": 20},
    "macro_scissors": {"lookback": 20},
    "macro_shibor_mom": {"lookback": 20},
    "macro_margin_mom": {"lookback": 20},
    "macro_sf_yoy": {"lookback": 20},
    "macro_sf_impulse": {"lookback": 20},
    # seasonality
    "days_to_month_end": {},
    "pre_holiday": {"gap_days": 4, "norm_days": 10},
    # ---- 2026-11-07 新增（择时因子补全：trend / momentum / structure / rates / credit / futures）----
    "channel_breakout": {"window": 20},
    "long_momentum_ts": {"window": 120, "skip": 5},
    "limit_up_ratio": {"window": 20},
    "limit_down_ratio": {"window": 20},
    "turnover_heat": {"window": 20},
    "term_spread": {},
    "gov_10y_mom": {"lookback": 20},
    "cn_us_spread_mom": {"lookback": 20},
    "erp_equity_bond": {},
    "fut_net_pos": {"symbol": "IC", "window": 20},
    "adv_dec_amount_diff": {"window": 20},
    "macro_margin_buy_mom": {"lookback": 20},
    "margin_intensity": {"lookback": 20},
    # ---- 2026-11-25 补全（注册表新增的绝对规则因子 / 宏观缺口因子）----
    "down_streak": {"days": 3},
    "macro_m1_ppi_gap": {"lookback": 20},
}


def _days(n: int = 400):
    """交易日序列（`YYYYMMDD` 格式，跨 13 个月以覆盖季节因子的月末判定）。"""
    return pd.Index([str(d) for d in pd.bdate_range("2024-01-02", periods=n)]).str.replace("-", "")


def _frame(close, *, n=None):
    """量价宽表（high/low ±1%、vol 随机正数、amount 同量级）。"""
    idx = close.index
    n = len(idx) if n is None else n
    rng = np.random.default_rng(20261104)
    px = np.asarray(close, dtype="float64")
    vol = 1e6 * (1.0 + rng.random(n))
    return pd.DataFrame({
        "close": px,
        "high": px * 1.01,
        "low": px * 0.99,
        "vol": vol,
        "amount": vol * px / 100.0,
    }, index=idx)


def _ctx(close, *, nav=None, days=None, valuation=None, macro=None, breadth=None,
         crowding=None, futures=None, credit=None, holding=None):
    """构造测试 context（缺省补齐 OHLCV；各类外部数据直接注入预对齐 dict）。"""
    idx = days if days is not None else close.index
    px = pd.Series(close, dtype="float64").reindex(idx)
    ctx = TimingContext(list(idx), bench_frames=_frame(px), nav=nav or {}, valuation=valuation,
                        crowding=crowding, futures=futures, credit=credit, holding=holding)
    if macro is not None:
        ctx._macro = macro
    if breadth is not None:
        ctx._breadth = breadth
    return ctx


def _fake_breadth(idx):
    """假宽度数据（0~1 占比 + 新高新低差值 + 涨跌停/换手中位数）。

    后三列给 `structure` 类（2026-11-07）：`limit_up_ratio` / `limit_down_ratio` /
    `turnover_median`——它们与宽度因子共用 `breadth` context。
    """
    n = len(idx)
    t = np.linspace(0.0, 1.0, n)
    days = [str(d) for d in idx]
    return {
        "adv_dec_ratio": {d: 0.3 + 0.4 * v for d, v in zip(days, t)},
        "above_ma20": {d: 0.2 + 0.6 * v for d, v in zip(days, t)},
        "above_ma60": {d: 0.1 + 0.5 * v for d, v in zip(days, t)},
        "new_high_low": {d: -0.2 + 0.4 * v for d, v in zip(days, t)},
        # 2026-11-07 structure（涨跌停/换手热度）
        "limit_up_ratio": {d: 0.010 + 0.005 * v for d, v in zip(days, t)},
        "limit_down_ratio": {d: 0.008 - 0.004 * v for d, v in zip(days, t)},
        "turnover_median": {d: 1.2 + 0.5 * v for d, v in zip(days, t)},
    }


def _fake_macro(idx):
    """假宏观（覆盖 `TimingContext._load_macro` 会产出的全部指标名）。"""
    n = len(idx)
    days = [str(d) for d in idx]
    t = np.arange(n, dtype=float)
    return {
        "m1_yoy": {d: 5.0 + 0.010 * v for d, v in zip(days, t)},
        "m2_yoy": {d: 8.0 + 0.005 * v for d, v in zip(days, t)},
        "cpi_yoy": {d: 2.0 + 0.002 * v for d, v in zip(days, t)},
        "ppi_yoy": {d: 1.0 + 0.003 * v for d, v in zip(days, t)},
        "scissors": {d: -1.0 + 0.001 * v for d, v in zip(days, t)},
        "shibor_3m": {d: 2.5 - 0.001 * v for d, v in zip(days, t)},
        "margin_rzye": {d: 1.5e12 + 1e8 * v for d, v in zip(days, t)},
        # 2026-11-05 新增（社融，信用维度）
        "sf_yoy": {d: 0.10 + 0.00001 * v for d, v in zip(days, t)},
        "sf_impulse": {d: 0.05 + 0.00002 * v for d, v in zip(days, t)},
        # 2026-11-07 新增（融资买入额占成交额比 → macro_margin_buy_mom）
        "margin_buy_ratio": {d: 0.020 + 0.00001 * v for d, v in zip(days, t)},
        # M1−PPI 剩余流动性水位（`macro_m1_ppi_gap`，M1/PPI 同比按 MACRO_LAGS 平移后相减）
        "m1_ppi_gap": {d: 4.0 + 0.004 * v for d, v in zip(days, t)},
        # 两融存量强度（融资余额 ÷ 全市场流通市值，% → margin_intensity）
        "margin_intensity": {d: 2.4 + 0.001 * v for d, v in zip(days, t)},
    }


def _fake_crowding(idx):
    """假拥挤度（集中度递减、小盘占比递增、HHI 递减、涨跌成交额占比差递增）。"""
    n = len(idx)
    days = [str(d) for d in idx]
    t = np.linspace(0.0, 1.0, n)
    return {
        "amount_top5pct_share": {d: 0.45 - 0.10 * v for d, v in zip(days, t)},
        "smallcap_amount_share": {d: 0.08 + 0.04 * v for d, v in zip(days, t)},
        "amount_hhi": {d: 0.004 - 0.001 * v for d, v in zip(days, t)},
        # 2026-11-07 新增（涨跌成交额占比差）
        "adv_dec_amount_diff": {d: -0.10 + 0.20 * v for d, v in zip(days, t)},
    }


def _fake_futures(idx):
    """假基差（四个品种年化贴水缓慢收窄：从 -0.20 到 -0.05）。"""
    n = len(idx)
    days = [str(d) for d in idx]
    t = np.linspace(0.0, 1.0, n)
    out = {}
    for sym in ("IF", "IC", "IH", "IM"):
        out[f"{sym}_ann"] = {d: -0.20 + 0.15 * v for d, v in zip(days, t)}
        out[sym] = {d: -0.010 + 0.008 * v for d, v in zip(days, t)}
    return out


def _fake_holding(idx):
    """假期货会员净持仓占比（四个品种净空缓慢收窄：−0.15 → −0.05）。

    ⚠️ 走 `holding` 通道而不是 `futures`：`futures_value` 按列名分派
    （`FUT_HOLDING_COLUMNS` = `{IF,IC,IH,IM}_net` → `data/futures/holding_daily.parquet`）。
    """
    n = len(idx)
    days = [str(d) for d in idx]
    t = np.linspace(0.0, 1.0, n)
    return {f"{sym}_net": {d: -0.15 + 0.10 * v for d, v in zip(days, t)}
            for sym in ("IF", "IC", "IH", "IM")}


def _fake_credit(idx):
    """假信用利差（水平递减 = 利差收窄，从 1.2 到 0.2 个百分点）+ 利率曲线三列。"""
    n = len(idx)
    days = [str(d) for d in idx]
    t = np.linspace(0.0, 1.0, n)
    return {
        "aaa_5y": {d: 3.5 - 1.0 * v for d, v in zip(days, t)},
        "gov_5y": {d: 2.3 - 0.0 * v for d, v in zip(days, t)},
        "credit_spread": {d: 1.2 - 1.0 * v for d, v in zip(days, t)},
        # 2026-11-07 新增（rates：期限利差 / 10Y 动量 / 中美利差动量；erp 也读 gov_10y）
        "gov_10y": {d: 2.80 + 0.002 * v for d, v in zip(days, t)},
        "term_spread": {d: 0.50 + 0.001 * v for d, v in zip(days, t)},
        "cn_us_spread": {d: -1.00 + 0.003 * v for d, v in zip(days, t)},
    }


def _fake_valuation(idx):
    """假指数估值（PE 递减 = 越来越便宜、PB 递减、换手递增）。"""
    n = len(idx)
    days = [str(d) for d in idx]
    t = np.linspace(0.0, 1.0, n)
    return {
        "pe_ttm": {d: 20.0 - 5.0 * v for d, v in zip(days, t)},
        "pb": {d: 2.0 - 0.5 * v for d, v in zip(days, t)},
        "turnover_rate": {d: 0.5 + 0.5 * v for d, v in zip(days, t)},
    }


def _expect_fail(fn, exc, what: str):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"应当抛 {exc.__name__}：{what}")


# --------------------------------------------------------------------------- #
# ① 注册表完整性
# --------------------------------------------------------------------------- #
def _check_registry() -> None:
    names = list(F.FACTOR_NAMES)
    assert len(names) == len(set(names)), "因子名重复"
    assert set(names) == set(_PARAMS), (
        f"测试参数与注册表不一致：缺 {sorted(set(names) - set(_PARAMS))}，"
        f"多 {sorted(set(_PARAMS) - set(names))}（新增因子必须补 _PARAMS）")
    for name, spec in F.FACTOR_REGISTRY.items():
        assert spec.name == name, f"{name} 的 spec.name 与注册键不一致"
        assert spec.label and spec.note, f"{name} 缺 label / note"
        assert len(set(spec.params)) == len(spec.params), f"{name} 的 params 有重复"
        assert spec.needs, f"{name} 未声明 needs"
        assert all(n in NEEDS for n in spec.needs), f"{name} 的 needs 含未登记词"
        assert spec.direction in (1, -1), f"{name} 的 direction 非法"
        assert spec.markets and all(m in MARKETS for m in spec.markets), f"{name} 的 markets 非法"
        assert spec.category in CATEGORIES, f"{name} 的 category 非法"
        # 预测期必须显式声明且落在允许域（1/5/20/60）——它决定筛选用哪一条未来收益
        assert spec.predict_days in FACTOR_PREDICT_DAYS, \
            f"{name} 的 predict_days={spec.predict_days} 非法"
        # 低频宏观/估值/季节必须 > 5（沿用 5 日尺子会把它们判死，2026-11-05 口径修复）
        if spec.category in ("valuation", "seasonality"):
            assert spec.predict_days == 20, \
                f"{name}（{spec.category}）的 predict_days 应为 20"
        # 声明的参数必须与测试参数**恰好**一致（保证测试真的覆盖到实现的全部入参）
        assert set(spec.params) == set(_PARAMS[name]), f"{name} 的测试参数与声明不一致"
        # live_compatible 与 needs 的定义同构
        assert F.live_compatible(spec) == all(n in PRICE_NEEDS for n in spec.needs)
    groups = by_category()
    assert set(groups) == set(CATEGORIES), f"类别未全部注册：{sorted(set(CATEGORIES) - set(groups))}"
    for cat, rows in groups.items():
        assert rows, f"类别 {cat} 没有任何因子"


# --------------------------------------------------------------------------- #
# ②③④ 公式 / 取值范围 / 方向
# --------------------------------------------------------------------------- #
def _check_values(ctx, close, idx) -> None:
    # ② 公式：ma_dev 与手算逐位一致（用户口径）
    got = F.compute("ma_dev_ts", ctx, {"fast": 5, "slow": 20}).reindex(idx)
    ma_f = close.rolling(5, min_periods=min_periods_of(5)).mean()
    ma_s = close.rolling(20, min_periods=min_periods_of(20)).mean()
    want = ((ma_f - ma_s) / ma_s).reindex(idx)
    assert np.allclose(got.dropna().to_numpy(), want.dropna().to_numpy(), equal_nan=True), \
        "ma_dev 与 (ma_short − ma_long)/ma_long 不一致"

    # ③ 取值范围
    rsi_v = F.compute("rsi_ts", ctx, {"window": 14}).dropna()
    assert rsi_v.between(0.0, 100.0).all(), "rsi 应落在 0~100"
    mfi_v = F.compute("mfi", ctx, {"window": 14}).dropna()
    assert mfi_v.between(0.0, 100.0).all(), "mfi 应落在 0~100"
    dd = F.compute("drawdown", ctx, {"window": 60}).dropna()
    assert dd.max() <= 1e-12, f"drawdown 应 ≤ 0，实际最大 {dd.max()}"
    rp = F.compute("range_pos", ctx, {"window": 60}).dropna()
    assert rp.between(-0.05, 1.05).all(), "range_pos 应落在 0~1（容差 5%）"
    # 布林带位置：0=下轨、1=上轨；突破带外时为负 / 大于 1（正常，位置是连续量）
    bp = F.compute("boll_pos_ts", ctx, {"window": 20, "k": 2}).dropna()
    assert bp.between(-1.0, 2.0).all(), f"boll_pos 越界：{bp.min()}~{bp.max()}"
    obv_v = F.compute("obv", ctx, {"window": 20}).dropna()
    assert obv_v.between(-1.05, 1.05).all(), "obv（净流入占比）应落在 −1~1"
    adx_v = F.compute("adx_wilder", ctx, {"window": 14}).dropna()
    assert adx_v.between(0.0, 1.05).all(), "adx 应落在 0~1"
    # 波动率类 direction=-1：原始值 > 0，compute 输出取负后 < 0
    atr_v = F.compute("atr_wilder", ctx, {"window": 14}).dropna()
    assert (atr_v < 0).all(), "atr 取负后应 < 0（波动高 = 看空）"
    bw = F.compute("boll_width", ctx, {"window": 20, "k": 2}).dropna()
    assert (bw < 0).all(), "boll_width 取负后应 < 0"
    dv = F.compute("downside_vol_rms", ctx, {"window": 20}).dropna()
    assert (dv <= 0).all(), "downside_vol 取负后应 ≤ 0"
    pvc = F.compute("pv_corr", ctx, {"window": 20}).dropna()
    assert pvc.between(-1.05, 1.05).all(), "pv_corr 应落在 −1~1"

    # ③ 季节类：月末位置落在 [0,1]，长假临近度落在 [0,1]
    dme = F.compute("days_to_month_end", ctx, {}).dropna()
    assert dme.between(0.0, 1.0).all(), "days_to_month_end 应落在 0~1"
    ph = F.compute("pre_holiday", ctx, {"gap_days": 4, "norm_days": 10}).dropna()
    assert ph.between(0.0, 1.0).all(), "pre_holiday 应落在 0~1"

    # ④ 方向：vol 内部取负 → 与已实现波动负相关
    vol_f = F.compute("vol_ts", ctx, {"window": 20})
    rv = close.pct_change(fill_method=None).rolling(20, min_periods=10).std()
    pair = pd.concat([vol_f.rename("f"), rv.rename("v")], axis=1).dropna()
    assert float(pair["f"].corr(pair["v"])) < -0.999, "vol 因子未按方向取负"
    assert F.FACTOR_REGISTRY["vol_ts"].direction == -1

    # ④ williams_r（标准 %R 为负）+ direction=-1 → 输出为正、越大越强
    wr = F.compute("williams_r", ctx, {"window": 14}).dropna()
    assert wr.max() <= 100.0 + 1e-9 and wr.min() >= -1e-9, "williams_r 取负后应落在 0~100"

    # ④ nav_dd：需要净值；无净值时全 NaN（由规则层落 default_pos）
    assert F.compute("nav_dd", ctx, {"window": 60}).isna().all(), "无净值时 nav_dd 应为全 NaN"
    nav = (close / close.iloc[0]).to_dict()
    nctx = _ctx(close, nav=nav)
    ndd = F.compute("nav_dd", nctx, {"window": 60}).dropna()
    assert ndd.max() <= 1e-12 and len(ndd) > 0, "nav_dd 应 ≤ 0"

    # ④ macro_score：三票投票（+1 / −1），全缺数据 → NaN
    mctx = _ctx(close, macro={
        "m2_yoy": {d: float(i) for i, d in enumerate(idx)},                 # 单调上行 → +1
        "shibor_3m": {d: float(len(idx) - i) for i, d in enumerate(idx)},   # 单调下行 → +1
        "margin_rzye": {d: float(i % 7) for i, d in enumerate(idx)},        # 噪声
    })
    ms = F.compute("macro_score", mctx, {"lookback": 20}).dropna()
    assert len(ms) > 0 and ms.max() <= 3.0 and ms.min() >= -3.0, "macro_score 应在 [−3, 3]"
    assert float(ms.iloc[-1]) >= 1.0, "M2 上行 + Shibor 下行时至少应得 2 分"
    empty = _ctx(close, macro={"m2_yoy": {}, "shibor_3m": {}, "margin_rzye": {}})
    assert F.compute("macro_score", empty, {"lookback": 20}).isna().all(), "全缺宏观应为 NaN"

    # ④ 宽度 / 估值：注入假数据后应有值；未注入时全 NaN（不是 0）
    bctx = _ctx(close, breadth=_fake_breadth(idx))
    for name in ("adv_dec_ratio", "above_ma_ratio", "new_high_low"):
        s = F.compute(name, bctx, _PARAMS[name]).dropna()
        assert len(s) > 0, f"宽度因子 {name} 注入数据后仍无值"
    assert F.compute("adv_dec_ratio", ctx, {"window": 5}).isna().all(), "无宽度数据应为全 NaN"

    vctx = _ctx(close, valuation=_fake_valuation(idx))
    for name in ("index_pe_ttm", "index_pb", "index_turnover"):
        s = F.compute(name, vctx, _PARAMS[name]).dropna()
        assert len(s) > 0, f"估值因子 {name} 注入数据后仍无值"
    # PE 递减 + direction=-1 → 因子值递增（越便宜越看多）
    pe = F.compute("index_pe_ttm", vctx, {}).dropna()
    assert float(pe.iloc[-1]) > float(pe.iloc[0]), "index_pe_ttm 未按 direction 取负"
    assert F.compute("index_pb", ctx, {}).isna().all(), "无估值数据应为全 NaN"

    # 全部因子在「齐全 context」上都能算出有限值（除需要专门数据的之外）
    # 拥挤度 / 基差 / 信用利差（2026-11-05）
    cctx = _ctx(close, crowding=_fake_crowding(idx), futures=_fake_futures(idx),
                credit=_fake_credit(idx), holding=_fake_holding(idx))
    for name in ("amount_concentration", "smallcap_amount_share", "amount_hhi",
                 "basis_pct", "basis_mom", "credit_spread_mom", "credit_spread_level"):
        s = F.compute(name, cctx, _PARAMS[name]).dropna()
        assert len(s) > 0, f"因子 {name} 注入数据后仍无值"
    assert F.compute("credit_spread_mom", ctx, {"lookback": 20}).isna().all(), \
        "无信用利差数据应为全 NaN"

    full = _ctx(close, nav=(close / close.iloc[0]).to_dict(),
                macro=_fake_macro(idx), breadth=_fake_breadth(idx),
                valuation=_fake_valuation(idx), crowding=_fake_crowding(idx),
                futures=_fake_futures(idx), credit=_fake_credit(idx),
                holding=_fake_holding(idx))
    for name in F.FACTOR_NAMES:
        s = F.compute(name, full, _PARAMS[name]).dropna()
        assert len(s) > 0, f"因子 {name} 在齐全 context 上没有任何有效值"
        assert np.isfinite(s.to_numpy()).all(), f"因子 {name} 出现非有限值"


# --------------------------------------------------------------------------- #
# ⑤ 参数快速失败
# --------------------------------------------------------------------------- #
def _check_params(ctx, idx) -> None:
    _expect_fail(lambda: F.compute("ma_dev_ts", ctx, {"fast": 5}), SystemExit, "ma_dev 缺 slow")
    _expect_fail(lambda: F.compute("ma_dev_ts", ctx, {"fast": 5, "slow": 20, "x": 1}),
                 SystemExit, "ma_dev 多写参数")
    _expect_fail(lambda: F.get_factor("nope"), SystemExit, "未知因子")
    _expect_fail(lambda: F.compute("ma_dev_ts", ctx, {"fast": 20, "slow": 20}),
                 ValueError, "slow 必须大于 fast")
    _expect_fail(lambda: F.compute("range_pos", TimingContext(list(idx)), {"window": 20}),
                 SystemExit, "缺 high/low 列应报错（线上只装配 close 的场景）")
    _expect_fail(lambda: F.compute("index_pe_ttm", ctx, {"x": 1}), SystemExit,
                 "无参因子多写参数")
    _expect_fail(lambda: rolling_pct(pd.Series(np.arange(50.0)), 1), ValueError,
                 "分位窗口必须 ≥ 2")
    _expect_fail(lambda: F.compute("rsi_ts", ctx, {"window": 1}), ValueError, "rsi 窗口 ≥ 2")
    _expect_fail(lambda: F.compute("pre_holiday", ctx, {"gap_days": 4, "norm_days": 0}),
                 ValueError, "norm_days 必须 ≥ 1")
    # 宽度列名拼错 → 报错（否则静默全 NaN）
    bctx = _ctx(pd.Series(np.arange(len(idx), dtype=float), index=idx),
                breadth=_fake_breadth(idx))
    _expect_fail(lambda: bctx.breadth_value("ad_dec_ratio", str(idx[-1])), SystemExit,
                 "未知宽度列应报错")


# --------------------------------------------------------------------------- #
# ⑥ 防前视
# --------------------------------------------------------------------------- #
def _check_lookahead(ctx, close, idx) -> None:
    cut = 260
    close2 = close.copy()
    close2.iloc[cut + 1:] = close2.iloc[cut + 1:] * 1.8
    ctx2 = _ctx(close2, breadth=_fake_breadth(idx),
                valuation=_fake_valuation(idx),
                macro={"m2_yoy": {d: float(i) for i, d in enumerate(idx)},
                       "shibor_3m": {d: float(len(idx) - i) for i, d in enumerate(idx)},
                       "margin_rzye": {d: float(i % 7) for i, d in enumerate(idx)}})
    ctx1 = _ctx(close, breadth=_fake_breadth(idx), valuation=_fake_valuation(idx),
                macro=ctx2._macro)
    # 全部「只依赖量价」的因子逐一验证：篡改 t 之后的数据，t 及之前逐位不变
    price_only = [n for n, s in F.FACTOR_REGISTRY.items()
                  if all(x in PRICE_NEEDS for x in s.needs)]
    assert len(price_only) >= 20, f"量价因子过少（{len(price_only)}），检查注册表"
    for name in price_only:
        a = F.compute(name, ctx1, _PARAMS[name])
        b = F.compute(name, ctx2, _PARAMS[name])
        assert np.allclose(a.iloc[:cut + 1].to_numpy(), b.iloc[:cut + 1].to_numpy(),
                           equal_nan=True), f"因子 {name} 出现前视"

    # 滚分位：窗口右端含当日，且只由历史决定
    pct = rolling_pct(close, 60)
    assert pct.dropna().between(0.0, 1.0).all(), "分位应落在 0~1"
    pct2 = rolling_pct(close2, 60)
    assert np.allclose(pct.iloc[:cut + 1].to_numpy(), pct2.iloc[:cut + 1].to_numpy(),
                       equal_nan=True), "滚动分位出现前视"
    assert pct.iloc[:min_periods_of(60) - 1].isna().all(), "预热期分位应为 NaN"


def _check_live_bar(close, idx) -> None:
    """实时 bar：只允许覆盖最后一个交易日，且必须带 close。"""
    frame = _frame(close)
    last = str(idx[-1])
    live = {"date": last, "open": 1.0, "high": 2.0, "low": 0.5, "close": 123.0,
            "vol": 1e6, "amount": 1e9}
    ctx = TimingContext(list(idx), bench_frames=frame, live_bar=live)
    assert float(ctx.col("close").iloc[-1]) == 123.0, "live_bar 未覆盖当日收盘价"
    assert float(ctx.col("high").iloc[-1]) == 2.0, "live_bar 未覆盖当日最高价"
    assert len(ctx.col("close")) == len(idx), "live_bar 不应改变交易日长度"
    # 只给 close 也能覆盖（其余列缺失 → NaN，不报错）
    ctx2 = TimingContext(list(idx), bench_frames=frame, live_bar={"date": last, "close": 99.0})
    assert float(ctx2.col("close").iloc[-1]) == 99.0
    _expect_fail(lambda: TimingContext(list(idx), bench_frames=frame,
                                       live_bar={"date": "19990101", "close": 1.0}),
                 SystemExit, "live_bar 日期不是最后一个交易日")
    _expect_fail(lambda: TimingContext(list(idx), bench_frames=frame,
                                       live_bar={"date": last, "open": 1.0}),
                 SystemExit, "live_bar 缺 close")


def _self_test() -> None:
    idx = _days()
    rng = np.random.default_rng(20261103)
    close = pd.Series(100.0 * np.exp(np.cumsum(rng.standard_normal(len(idx)) * 0.012)), index=idx)
    ctx = _ctx(close)

    _check_registry()
    _check_values(ctx, close, idx)
    _check_params(ctx, idx)
    _check_lookahead(ctx, close, idx)
    _check_live_bar(close, idx)

    groups = by_category()
    detail = "；".join(f"{c}={len(r)}" for c, r in groups.items())
    print(f"[timings.factors] ✓ self-test 通过（{len(F.FACTOR_NAMES)} 个因子，"
          f"{len(CATEGORIES)} 类：{detail}）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
