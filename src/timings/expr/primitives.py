# -*- coding: utf-8 -*-
"""timings/expr/primitives：`signal: expr` 的**五个原语**（口径逐字对齐 research 侧）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/expr/primitives.py

| 原语 | 参数 | 语义 |
|---|---|---|
| `pe_pct` | `window_obs` / `min_obs` / `column` | 对**原始观测序列（不 ffill）**算 `mean(hist <= x)`，再 as-of 前向填到交易日 |
| `realized_vol` | `n` / `annualize` | `close.pct_change().rolling(n).std() * sqrt(annualize)` |
| `ma` | `n` | 简单均线（含 t 日收盘，与因子层 `ma_dev` 同源） |
| `new_week` | — | 该交易日所在 ISO 周 ≠ 上一交易日所在周（定投节拍） |
| `breadth_pct` | `column` / `window` / `min_obs` / `smooth` | 市场级指标（宽度 / 拥挤度 / 信用）的 **观测数滚动分位**，与 `pe_pct` 同一算法 |
| `lag` | `of` / `fill` | 上一期值（**只允许 1 期**；由 `evaluate` 负责，不在本模块求值） |

为什么 `pe_pct` 必须按**观测数**算：港股 PE-TTM 是**周频**（每周一）。先 ffill 到交易日再按
交易日窗算，会让同一观测被重复计权 5 次、窗口右端滑出真实观测 → 与研究侧差远超 1e-4。
A 股日频 PE 也走同一实现（`window_obs` = 1250 / 750），语义统一。
"""

from __future__ import annotations

import bisect
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["PRIMITIVES", "breadth_pct", "breadth_delta", "holiday_pct", "ma",
           "new_week", "pe_pct", "realized_vol"]


def _as_array(series: Any, trade_days: Sequence[str]) -> np.ndarray:
    """任意序列 → 与 `trade_days` 对齐的 `float64` 数组（缺失保 NaN）。"""
    idx = pd.Index([str(day) for day in trade_days])
    if isinstance(series, pd.Series):
        aligned = series.astype("float64").reindex(idx)
        return aligned.to_numpy(dtype="float64")
    return pd.Series(series, index=idx, dtype="float64").to_numpy(dtype="float64")


def ma(close: Any, *, n: int, min_periods: Optional[int] = None,
       trade_days: Sequence[str]) -> np.ndarray:
    """简单均线（含 t 日收盘）。

    `min_periods` 缺省 = `n`；只有显式传入更小值才「预热更短」（不使用因子层 gates 的缺省，
    因为表达式档的参数必须自解释、不能靠别处的隐含常量）。
    """
    window = int(n)
    if window < 1:
        raise SystemExit(f"[timings.expr] ma: n={n} 必须 ≥ 1")
    values = _as_array(close, trade_days)
    series = pd.Series(values, index=pd.RangeIndex(len(values)), dtype="float64")
    out = series.rolling(window, min_periods=int(min_periods or window)).mean()
    return out.to_numpy(dtype="float64")


def realized_vol(close: Any, *, n: int, annualize: int = 252,
                 trade_days: Sequence[str]) -> np.ndarray:
    """过去 `n` 日已实现波动（年化）：`pct_change().rolling(n).std() * sqrt(annualize)`。"""
    window = int(n)
    if window < 2:
        raise SystemExit(f"[timings.expr] realized_vol: n={n} 必须 ≥ 2")
    values = _as_array(close, trade_days)
    series = pd.Series(values, index=pd.RangeIndex(len(values)), dtype="float64")
    ret = series.pct_change()
    out = ret.rolling(window, min_periods=window).std(ddof=1) * float(np.sqrt(float(annualize)))
    return out.to_numpy(dtype="float64")


def new_week(trade_days: Sequence[str]) -> np.ndarray:
    """新的一周（ISO 周切换）→ 1.0，否则 0.0（第一天也是 1.0，视作「可以投第一笔」）。"""
    days = [str(day) for day in trade_days]
    if not days:
        return np.zeros(0, dtype="float64")
    weeks = pd.to_datetime(pd.Series(days), format="%Y%m%d", errors="coerce").dt.isocalendar()
    keys = list(zip(weeks["year"].fillna(0).astype(int), weeks["week"].fillna(0).astype(int)))
    out = np.zeros(len(days), dtype="float64")
    out[0] = 1.0
    for i in range(1, len(days)):
        out[i] = 1.0 if keys[i] != keys[i - 1] else 0.0
    return out


#: `breadth_pct` 允许的市场级通道（context 上的取值方法名，与 `timing_context` 一致）
MARKET_CHANNELS = {"breadth": "breadth_value", "crowding": "crowding_value",
                   "credit": "credit_value", "macro": "macro_value",
                   "futures": "futures_value"}


def market_series(ctx: Any, channel: str, column: str,
                  trade_days: Sequence[str]) -> pd.Series:
    """按 `channel` 从 context 取市场级日频序列（缺失 → NaN，**不填 0**）。

    `channel` 只允许 `breadth` / `crowding` / `credit`（与 `timing_context.*_value` 一一对应）；
    取值口径与 `config/factor_library/timing/{breadth,crowding,credit}.py` 的 `_breadth_series`
    完全一致（逐交易日 `ctx.<channel>_value(column, day)`），保证表达式档与因子档看到同一个数。
    """
    getter = getattr(ctx, MARKET_CHANNELS.get(str(channel), ""), None)
    if not callable(getter):
        raise SystemExit(
            f"[timings.expr] breadth_pct: 通道 {channel!r} 不可用（可选 {sorted(MARKET_CHANNELS)}）；"
            f"该 context 没有对应取值方法")
    days = [str(day) for day in trade_days]
    values = []
    for day in days:
        got = getter(str(column), day)
        values.append(np.nan if got is None else float(got))
    return pd.Series(values, index=pd.Index(days), dtype="float64")


def breadth_pct(ctx: Any, *, channel: str = "breadth", column: str, window: int,
                min_obs: Optional[int] = None, smooth: int = 1,
                trade_days: Sequence[str]) -> np.ndarray:
    """市场级指标（宽度 / 拥挤度 / 信用）的**观测数滚动分位**（0~1）。

    为什么用分位而不是绝对值：这三类量（涨停家数占比、成交集中度、信用利差）的**绝对水平
    随年代漂移**（注册制、涨跌停规则、信用环境都变过），只有滚动分位在跨年代可比；
    这与本库择时因子一律走分位口径一致（`config/timings/gates.yaml` 的 norm 口径）。

    分位定义与 `pe_pct` 逐字一致：窗内观测里 `value <= 当前值` 的占比（含当日收盘可得）。
    窗内观测数 < `min_obs`（缺省 `window`）时该点 NaN（**不降级成 0.5**）。
    """
    series = market_series(ctx, channel, column, trade_days).dropna()
    if series.empty:
        return np.full(len(trade_days), np.nan, dtype="float64")
    win = int(window)
    if win < 2:
        raise SystemExit(f"[timings.expr] breadth_pct: window={window} 必须 ≥ 2")
    need = int(min_obs if min_obs is not None else win)
    if need < 1:
        raise SystemExit(f"[timings.expr] breadth_pct: min_obs={min_obs} 必须 ≥ 1")
    if int(smooth) > 1:
        series = series.rolling(int(smooth), min_periods=max(2, int(smooth)) // 2
                                if int(smooth) > 2 else int(smooth)).mean().dropna()

    values = series.to_numpy(dtype="float64")
    dates = [str(index_value) for index_value in series.index]
    pct = np.full(len(values), np.nan, dtype="float64")
    for i in range(len(values)):
        lo = max(0, i + 1 - win)
        hist = values[lo:i + 1]
        if len(hist) < need:
            continue
        pct[i] = float(np.count_nonzero(hist <= values[i])) / float(len(hist))
    aligned = (pd.Series(pct, index=pd.Index(dates))
               .reindex(pd.Index([str(day) for day in trade_days]), method="ffill"))
    return aligned.to_numpy(dtype="float64")


def holiday_pct(trade_days: Sequence[str], *, gap_days: int = 3,
                norm_days: int = 5) -> np.ndarray:
    """长假临近度（0~1）：越靠近长假前最后一个交易日越高，平时 0。

    口径与 `config/factor_library/timing/seasonality.py::pre_holiday` **逐字一致**
    （同一套「相邻交易日间隔 > gap_days 自然日 ⇒ 长假」判定与同一归一化），
    这样表达式档与因子档对「长假前 N 日」看到同一个数。

    为什么需要它：本库唯一被多段独立验证过的择时先验是「春节后效应」
    （`research/keep/其他/小市值风格择时验证`：节后 20 日超额 +5.22%、15/17 胜、NW-t 5.07），
    但它此前只能在因子档表达，表达式档拿不到日历量 ⇒ 无法在任意载体上直接检验。
    """
    gap, norm = int(gap_days), int(norm_days)
    if gap < 1 or norm < 1:
        raise SystemExit(f"[timings.expr] holiday_pct: gap_days/norm_days 必须 ≥ 1"
                         f"（收到 {gap_days}/{norm_days}）")
    days = [str(day) for day in trade_days]
    n = len(days)
    if n == 0:
        return np.zeros(0, dtype="float64")
    dts = pd.to_datetime(pd.Series(days), format="%Y%m%d", errors="coerce")
    gaps = dts.diff().dt.days.to_numpy()
    ends = np.where(gaps > gap)[0]
    pre_idx = np.unique(ends - 1)
    pre_idx = pre_idx[pre_idx >= 0]
    if not pre_idx.size:
        return np.zeros(n, dtype="float64")
    pos = np.searchsorted(pre_idx, np.arange(n), side="left")
    dist = np.full(n, np.inf, dtype="float64")
    has = pos < pre_idx.size
    dist[has] = pre_idx[pos[has]] - np.arange(n)[has]
    return np.clip((norm - dist) / norm, 0.0, 1.0)


def breadth_delta(ctx: Any, *, channel: str = "crowding", column: str,
                  window: int, change: int = 20, smooth: int = 1,
                  min_obs: Optional[int] = None,
                  trade_days: Sequence[str]) -> np.ndarray:
    """市场级指标的**变化率分位**（0~1）：先取 `change` 日差分，再算滚动分位。

    与 `breadth_pct` 的区别是**水平 vs 变化**：`breadth_pct` 问「现在有多高」，
    本原语问「最近涨得多快」。两者在高位钝化时的信息不同——
    水平分位在极端区会饱和（一直贴近 1），而变化分位仍能分辨「还在加速」与「已见顶回落」。

    `smooth` 先对**原始序列**做等权平滑（降噪），`change` 用平滑后再差分（避免单日跳变）。
    """
    raw = market_series(ctx, channel, column, trade_days)
    win = int(window)
    chg = int(change)
    if win < 2:
        raise SystemExit(f"[timings.expr] breadth_delta: window={window} 必须 ≥ 2")
    if chg < 1:
        raise SystemExit(f"[timings.expr] breadth_delta: change={change} 必须 ≥ 1")
    need = int(min_obs if min_obs is not None else max(2, win // 2))
    if int(smooth) > 1:
        raw = raw.rolling(int(smooth), min_periods=int(smooth)).mean()
    diff = raw.diff(chg).dropna()
    if diff.empty:
        return np.full(len(trade_days), np.nan, dtype="float64")
    values = diff.to_numpy(dtype="float64")
    dates = [str(index_value) for index_value in diff.index]
    pct = np.full(len(values), np.nan, dtype="float64")
    for i in range(len(values)):
        lo = max(0, i + 1 - win)
        hist = values[lo:i + 1]
        if len(hist) < need:
            continue
        pct[i] = float(np.count_nonzero(hist <= values[i])) / float(len(hist))
    aligned = (pd.Series(pct, index=pd.Index(dates))
               .reindex(pd.Index([str(day) for day in trade_days]), method="ffill"))
    return aligned.to_numpy(dtype="float64")


def pe_pct(pe: Any, *, window_obs: Optional[int] = None, window_years: Optional[int] = None,
           min_obs: int, trade_days: Sequence[str]) -> np.ndarray:
    """PE（或任意估值列）的**观测数滚动经验分位** → as-of 前向填到交易日。

    分位定义 = 窗内观测里 `value <= 当前值` 的占比（`[0, 1]`，与研究侧
    `mean(hist <= x)` 逐位一致）。窗内观测数 < `min_obs` 时该点 NaN（**不降级成 0.5**）。

    **两种窗口语义，必须与载体的 PE 频率配对**（选错会静默改口径）：

    | 参数 | 语义 | 谁用 | 复现依据 |
    |---|---|---|---|
    | `window_years` | **自然年**窗（`idx − DateOffset(years=N)`，`searchsorted(..., "left")`） | 港股周频 / 月度 PE | research `signals.py::rolling_percentile_time` 逐字 |
    | `window_obs` | **观测数**窗（周频 PE 250/150/52/58 点；A 股日频 1250/750 天） | A 股日频 PE（≈5 年交易日） | research `run_backtest.py` 的 `window=1250` |
    """
    if (window_obs is None) == (window_years is None):
        raise SystemExit(
            "[timings.expr] pe_pct: `window_obs` 与 `window_years` 必须**恰好给一个**"
            "（自然年窗给 window_years；观测数窗给 window_obs）")
    need = int(min_obs)
    if need < 1:
        raise SystemExit(f"[timings.expr] pe_pct: min_obs={min_obs} 必须 ≥ 1")

    obs = pd.Series(pe, dtype="float64").dropna()
    if obs.empty:
        return np.full(len(trade_days), np.nan, dtype="float64")
    obs = obs[~obs.index.duplicated(keep="last")].sort_index()

    values = obs.to_numpy(dtype="float64")
    dates = [str(index_value) for index_value in obs.index]
    pct = np.full(len(values), np.nan, dtype="float64")

    if window_years is not None:
        # 自然年窗：与 research `rolling_percentile_time` 同一算法（DateOffset + side="left"）
        idx = pd.DatetimeIndex(pd.to_datetime(pd.Index(dates), format="%Y%m%d"))
        left = idx - pd.DateOffset(years=int(window_years))
        starts = np.searchsorted(idx.values, left.values, side="left")
        for i in range(len(values)):
            hist = values[int(starts[i]):i + 1]
            if len(hist) >= need:
                pct[i] = float(np.mean(hist <= values[i]))
    else:
        window = int(window_obs)
        if need > window:
            raise SystemExit(
                f"[timings.expr] pe_pct: min_obs={need} 不得大于 window_obs={window}"
                "（样本不足时以 min_obs 判 NaN，不可能比窗口更多）")
        window_sorted: list = []
        for i, current in enumerate(values):
            bisect.insort(window_sorted, current)
            if len(window_sorted) > window:
                drop = values[i - window]
                pos = bisect.bisect_left(window_sorted, drop)
                if pos < len(window_sorted) and window_sorted[pos] == drop:
                    window_sorted.pop(pos)
                else:                                    # 浮点漂移兜底：按值删一个最近的
                    nearest = min(range(len(window_sorted)),
                                  key=lambda j: abs(window_sorted[j] - drop))
                    window_sorted.pop(nearest)
            if len(window_sorted) >= need:
                count = bisect.bisect_right(window_sorted, current)
                pct[i] = count / float(len(window_sorted))

    aligned = (pd.Series(pct, index=pd.Index(dates))
               .reindex(pd.Index([str(day) for day in trade_days]), method="ffill"))
    return aligned.to_numpy(dtype="float64")


#: 原语名 → 求值函数（`evaluate` 只查这张表；`lag` 不在此处，它由求值器按状态处理）
PRIMITIVES = {
    "ma": ma,
    "realized_vol": realized_vol,
    "new_week": new_week,
    "pe_pct": pe_pct,
    "breadth_pct": breadth_pct,
    "breadth_delta": breadth_delta,
    "holiday_pct": holiday_pct,
}
