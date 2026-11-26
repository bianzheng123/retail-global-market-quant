# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.trend：趋势确认层（ADX 强度 + MA 斜率方向）——事件驱动策略专属。

设计原则（2026-11-02 修订）：**本策略独立实现价格确认指标**，不 import 多因子选股包的
因子库（`factors`）——事件驱动与多因子选股是两条方法论完全不同的策略线，用户裁决
两者不得互相调用。指标算法落在包内 `indicators.py`，与因子库的 `f_adx` 口径等价、
**有意并存、各自演进**——不是漏改，也不要把它们「统一」回因子库。

本模块只做三件事：
  1. 把 `data.load_panels` 的宽表（index=YYYYMMDD, columns=ts_code）装配成指标输入；
  2. 只算一次、被 5 组阈值复用（ADX/斜率的 rolling 是 508×4230 量级，别重复算）；
  3. 给出**布尔宽表**形式的入场/离场判定，且全部 NaN 安全。

⚠️ ADX 只衡量趋势**强度**、不含方向（持续下跌的票 ADX 同样很高）——
所以 `trend_above` 强制要求方向项 `slope > 0`，不能只给 `adx >= x` 就买。

用法（`run.py` 里 signal_mode=trend 时）::

    ctx = trend_panels(close_df, high_df, low_df)      # 只算一次
    above = trend_above(ctx["adx"], ctx["slope"], adx_min=25)
    weak = trend_weak(ctx["adx"], ctx["slope"], adx_min=25)
"""
from typing import Any
import numpy as np
import pandas as pd

from equity_selection.earnings_event import indicators as _ind

# 注意：早期版本这里借因子库的 `adx` 因子公式，并把 `SLOPE_ID="ma20_slope"` 当参照。
# 2026-11-02 起两条策略线解耦：ADX 由包内 `indicators.adx` 实现，斜率在本模块现算
# （`_slope_of` 可按 `slope_ma`/`slope_lookback` 配置，因子库那份把 20/10 写死了）。


def trend_panels(close_df: Any, high_df: Any, low_df: Any, slope_ma: Any=20, slope_lookback: Any=10,
                 momentum_days: Any=0, near_high_days: Any=0, slope_mas: Any=None) -> Any:
    """算趋势指标宽表 → `{"adx": DataFrame, "slope": DataFrame}`。

    · `adx`   ：包内 `indicators.adx` 的 ADX(14)（强度，无方向）
    · `slope` ：`MA(slope_ma) / MA(slope_ma).shift(slope_lookback) − 1`（方向，窗口可配置）

    参数均为 `data.load_panels` 返回的宽表（index=YYYYMMDD 字符串, columns=ts_code）。
    """
    if close_df is None or high_df is None or low_df is None:
        raise ValueError("[et-trend] trend_panels 需要 close/high/low 三张宽表")
    adx = _ind.adx(high_df, low_df, close_df)
    adx = adx.reindex(index=close_df.index, columns=close_df.columns)
    def _slope_of(_n: Any) -> Any:
        _k = int(_n)
        _ma = close_df.rolling(_k, min_periods=max(2, int(_k * 0.8))).mean()
        return _ma / _ma.shift(int(slope_lookback)) - 1.0

    if slope_mas:
        # 多尺度：每个尺度各算一条斜率，投票作为方向强度（Invesco 的 1~12 月窗口平均思路）
        slopes = {int(_x): _slope_of(_x) for _x in slope_mas}
        out = {"adx": adx, "slopes": slopes, "slope": slopes.get(int(slope_ma))}
    else:
        out = {"adx": adx, "slope": _slope_of(slope_ma)}
    # 可选趋势维度：动量（N 日涨跌幅）与「距 N 日高点百分比」
    if int(momentum_days or 0) > 0:
        window_days = int(momentum_days)
        out["mom"] = close_df / close_df.shift(window_days) - 1.0
    if int(near_high_days or 0) > 0:
        window_days = int(near_high_days)
        hi = close_df.rolling(window_days, min_periods=max(2, int(window_days * 0.8))).max()
        out["near_high"] = close_df / hi - 1.0     # 0 = 正好创新高，负值 = 距高点回撤
    return out


def slope_votes(slopes: Any) -> Any:
    """多尺度投票：返回「斜率为正的尺度个数」宽表（0..n）。"""
    count_value = None
    for _df in slopes.values():
        _v = (_df > 0).astype("float64")
        count_value = _v if count_value is None else count_value + _v
    return count_value


def trend_above(adx: Any, slope: Any, adx_min: Any, close_df: Any=None, ma_df: Any=None, require_ma: Any=False,
                mom: Any=None, mom_min: Any=0.0, near_high: Any=None, near_high_max: Any=None,
                long_ma_df: Any=None, votes: Any=None, votes_min: Any=None,
                touch_ma: Any=False, high_df: Any=None) -> Any:
    """**入场**判定布尔宽表：`adx ≥ adx_min` 且 `slope > 0`（可选再叠加 `close > MA`）。

    · `adx` 给强度、`slope` 给方向 —— 缺任一为 NaN 时该格为 False（不触发，避免缺数据误买）；
    · `require_ma=True` 时再要求收盘站上均线（用于「趋势 + 保留原均线条件」的 A/B 组）。
    """
    if adx is None or slope is None:
        raise ValueError("[et-trend] trend_above 需要 adx / ma20_slope 宽表")
    if votes is not None and votes_min is not None:
        # 多尺度投票：>= votes_min 个尺度同时为正（不看单条斜率）
        ok = (adx >= float(adx_min)) & (votes >= float(votes_min))
    else:
        ok = (adx >= float(adx_min)) & (slope > 0.0)
    if mom is not None:                       # 动量 > 阈值（默认 >0）
        ok = ok & (mom > float(mom_min))
    if near_high is not None and near_high_max is not None:
        # 距 N 日高点不超过 near_high_max（near_high 是负值，越接近 0 越靠近新高）
        ok = ok & (near_high >= -abs(float(near_high_max)))
    if long_ma_df is not None:                # 长期趋势过滤（如收盘 > MA200）
        lm = long_ma_df.reindex(index=close_df.index, columns=close_df.columns)
        ok = ok & (close_df > lm)
    if require_ma:
        if close_df is None or ma_df is None:
            raise ValueError("[et-trend] require_close_above_ma=True 需要 close_df 与 ma_df")
        ma = ma_df.reindex(index=close_df.index, columns=close_df.columns)
        if touch_ma and high_df is not None:
            # 盘中触及口径：当日最高价曾达到均线上方就算（不要求尾盘守住）
            # 对应「盘中触及买点、但尾盘不在买点」的那批票
            hi = high_df.reindex(index=close_df.index, columns=close_df.columns)
            ok = ok & (hi >= ma)
        else:
            ok = ok & (close_df > ma)
    return ok.fillna(False).astype(bool)


def trend_weak(adx: Any, slope: Any, adx_min: Any, votes: Any=None, out_votes: Any=None, days: Any=1) -> Any:
    """**离场**判定布尔宽表：`adx < adx_min` 或 `slope ≤ 0`（趋势转弱）。

    NaN 格返回 False —— 缺数据日不强制卖（与现有 `np.isfinite` 保护一致）。
    """
    if adx is None or slope is None:
        raise ValueError("[et-trend] trend_weak 需要 adx / ma20_slope 宽表")
    if votes is not None and out_votes is not None:
        # 多尺度离场：跌破 out_votes 票视为转弱（比入场宽松时不会被单次回踩洗出）
        weak = votes < float(out_votes)
        if float(adx_min or 0) > 0:
            weak = weak | (adx < float(adx_min))
        return weak.fillna(True).astype(bool)
    if int(days or 1) > 1:
        # 连续 N 日斜率都为负才认输：单日回踩不卖，避免在震荡里被洗出
        _neg = (slope <= 0.0).astype("float64")
        _cnt = _neg.rolling(int(days), min_periods=int(days)).sum()
        _w = _cnt >= int(days)
        if float(adx_min or 0) > 0:
            _w = _w | (adx < float(adx_min))
        return _w.fillna(False).astype(bool)
    return ((adx < float(adx_min)) | (slope <= 0.0)).fillna(False).astype(bool)


def describe(adx_min: Any, slope_ma: Any=20, slope_lookback: Any=10, require_ma: Any=False) -> Any:
    """一句口径说明（日志/报告用，保证文字与参数不各说一套）。"""
    txt = (f"ADX(14) ≥ {float(adx_min):.0f} 且 MA{int(slope_ma)} 斜率({int(slope_lookback)} 日) > 0")
    if require_ma:
        txt += " 且 收盘站上均线"
    return txt


def distribution(adx: Any, slope: Any, rows: Any, cols: Any=None) -> Any:
    """给定 (行下标, 列下标) 抽样，返回 ADX 分位与「斜率>0」占比 —— 用于阈值前置检查。

    返回 `{"n": 样本数, "adx_p10": …, "adx_p50": …, "adx_p90": …, "slope_pos_ratio": …}`。
    """
    a = np.asarray(adx.to_numpy(dtype="float64"))[rows, cols] if cols is not None else None
    if a is None:
        raise ValueError("[et-trend] distribution 需要 cols（列下标数组）")
    series_value = np.asarray(slope.to_numpy(dtype="float64"))[rows, cols]
    ok = np.isfinite(a)
    av = a[ok]
    out = {"n": int(ok.sum())}
    if av.size:
        out.update({"adx_p10": float(np.percentile(av, 10)),
                    "adx_p50": float(np.percentile(av, 50)),
                    "adx_p90": float(np.percentile(av, 90))})
    sv = series_value[np.isfinite(series_value)]
    out["slope_pos_ratio"] = float((sv > 0).mean()) if sv.size else float("nan")
    return out
