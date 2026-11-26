# -*- coding: utf-8 -*-
"""timings.s3_single_filter.evaluate：**择时因子评价**（研究用统计量；只读，不出任何实盘仓位）。

**库模块**（无可执行入口）：被单因子筛查（`ic/stats/stratify`）、权重学习、分段绩效与
`research/大盘择时/` 的研究脚本 import。2026-11-04 从包顶 `timings/evaluate.py` 移入本阶段
（顶层只留门面 `asset.py` / 管理器 `timings.py` + `__init__.py`）。

## 为什么单独一个文件

评价必须**看未来**（未来 N 日大盘收益），而仓位链路必须**严禁看未来**。把两者物理分开是
最便宜的护栏：本文件里的 `forward_return` 是全项目唯一允许「用 t 之后的数据算 t 的指标」
的地方，而它产出的东西只进报表、绝不回流到 `signals.FactorTiming`。

## 三层评价（从「因子有没有预测力」到「真按它择时能挣多少」）

| 层 | 函数 | 回答 |
|---|---|---|
| ① 预测力 | `ic_stats` / `ic_series` | 因子值与未来 N 日大盘收益是否相关、是否稳定（不只看全程平均） |
| ② 单调性 | `quantile_stats` | 分位越高、未来收益是否越高（阈值择时的前提） |
| ③ 可交易性 | `timing_returns` / `nav_stats` | 按真实分档规则出仓位后，扣换手成本的净值 vs 买入持有 |

## 口径约定（读结论前必须知道）

* `values` 是**已归一化的分位（0~1）或原始因子值**，与未来收益做**时间序列**相关
  （不是截面 IC）——这是大盘择时，样本是「日期」而不是「股票」。
* 未来收益默认用**收盘价**（`close.shift(-h)/close − 1`），即「t 日收盘决定、t+1 起持有」；
  与 `FactorTiming` 的 `shift(1)` 口径一致，但**评价本身不做位移**（用 t 的因子对 t+1 起的收益）。
* 重叠样本（`forward_days > 1`）会让 t 值虚高：`ic_stats` 同时给 `t_naive` 与按
  `√forward_days` 粗校正的 `t_overlap`，**结论一律以 `t_overlap` 为准**
  （粗校正，不替代 Newey-West）。
* 净值为「仓位 × 指数日收益 − 换手成本」的简化模型（单账户、无杠杆、不加选股超额），
  与 `validation.metrics` 的组合指标不是同一口径，**不要跨口径对比数值**。
"""
from __future__ import annotations

from typing import Any
import math

import numpy as np
import pandas as pd

#: 年化交易日数（真身 `config/timings/gates.yaml::annualize`，经 `timings.config.params` 装载）
from timings.config.params import ANNUALIZE


def _clean(raw_input: Any) -> pd.Series:
    series_value = pd.Series(raw_input, dtype="float64")
    series_value.index = series_value.index.astype(str)
    return series_value.sort_index()


def forward_return(price: Any, forward_days: int) -> pd.Series:
    """未来 `forward_days` 日收益：`price[t+h] / price[t] − 1`
    （**评价专用，唯一看未来的地方**）。

    尾部 `forward_days` 个样本没有未来数据 → NaN（不填充，避免把「不知道」当成 0 收益）。
    """
    h = int(forward_days)
    if h < 1:
        raise ValueError(f"forward_return: forward_days({forward_days}) 必须 ≥ 1")
    series_value = _clean(price)
    return series_value.shift(-h) / series_value - 1.0


def _pair(values: Any, fwd: Any, *, sort_index: bool = True) -> pd.DataFrame:
    """对齐两个序列（按索引内连接），返回两列 DataFrame（只保留双有效样本）。

    `sort_index=True`（缺省，本模块 IC 统计用）：先按索引排序再对齐——时序统计要求行序
    与时间一致；`sort_index=False`（`extreme.py` 的事件统计用）：保持入参原序，
    事件扫描只关心相邻行的先后，排序会改变「首次进入」的判定起点。**两域共用这一份**，
    差异只有这一个开关（原先是两处各写一份 3 行拷贝）。
    """
    a = pd.Series(values, dtype="float64")
    b = pd.Series(fwd, dtype="float64")
    a.index = a.index.astype(str)
    b.index = b.index.astype(str)
    if sort_index:
        a, b = a.sort_index(), b.sort_index()
    merged_df = pd.concat([a.rename("x"), b.rename("y")], axis=1, join="inner")
    return merged_df.replace([np.inf, -np.inf], np.nan).dropna()


def ic_stats(values: Any, fwd: Any, forward_days: int = 1) -> dict:
    """时间序列 IC：`{"ic", "rank_ic", "n", "t_naive", "t_overlap", "pos_ratio"}`。

    * `ic`      —— Pearson 相关（因子值/分位 vs 未来收益）
    * `rank_ic` —— Spearman（对单调性与极端值更稳健，**择时分档首选看这个**）
    * `t_naive` —— `r·√((n−2)/(1−r²))`（假设独立样本；重叠样本会虚高）
    * `t_overlap` —— `t_naive / √forward_days`（粗校正，结论以它为准）
    * `pos_ratio` —— 滚动 20 期 IC 为正的比例（稳定性；样本不足时为 None）
    """
    merged_df = _pair(values, fwd)
    n = int(len(merged_df))
    out = {"n": n, "ic": None, "rank_ic": None, "t_naive": None,
           "t_overlap": None, "pos_ratio": None}
    if n < 3:
        return out
    raw_input, year_text = merged_df["x"].to_numpy(), merged_df["y"].to_numpy()
    ic = float(np.corrcoef(raw_input, year_text)[0, 1]) if np.std(raw_input) > 0 and np.std(year_text) > 0 else float("nan")
    rk = merged_df["x"].rank().corr(merged_df["y"].rank())
    out["ic"] = None if not np.isfinite(ic) else ic
    out["rank_ic"] = None if rk is None or not np.isfinite(rk) else float(rk)
    base = out["rank_ic"] if out["rank_ic"] is not None else out["ic"]
    if base is not None and abs(base) < 1.0:
        t_naive = base * math.sqrt(max(n - 2, 1) / max(1.0 - base ** 2, 1e-12))
        out["t_naive"] = t_naive
        out["t_overlap"] = t_naive / math.sqrt(max(int(forward_days), 1))
    roll = merged_df["x"].rolling(20, min_periods=20).corr(merged_df["y"]).dropna()
    if len(roll) >= 20:
        out["pos_ratio"] = float((roll > 0).mean())
    return out


def ic_series(values: Any, fwd: Any, window: int = 252) -> pd.Series:
    """滚动 IC（默认 1 年窗口）：看因子的预测力是否**分段稳定**，而不是被某一段行情撑起来。"""
    w = int(window)
    if w < 20:
        raise ValueError(f"ic_series: window({window}) 必须 ≥ 20")
    merged_df = _pair(values, fwd)
    if len(merged_df) < w:
        return pd.Series(dtype="float64")
    return merged_df["x"].rolling(w, min_periods=w).corr(merged_df["y"]).dropna()


def quantile_stats(values: Any, fwd: Any, n_groups: int = 5, step: int = 1) -> pd.DataFrame:
    """分位分组的未来收益（阈值择时的前提：分位越高、未来收益越高才值得做多档）。

    返回列：`group`（1=最低分位）、`n`、`mean_fwd`、`median_fwd`、`hit_ratio`（未来收益 > 0 的比例）。
    分组用**当期截面内分位**（`rank(pct=True)`），因此对原始值/已归一化值都适用。

    `step` = 抽稀步长（缺省 1 = 不抽稀）。月频因子的未来收益按 20 日算，相邻 20 个交易日的
    `(因子, 未来收益)` 对高度重叠，直接分层等于把同一批样本重复 20 次——每个分位组的**有效
    观测**只剩 1/20，组间收益差基本是噪音。分层前先 `iloc[::h]` 抽成独立观测，组间比较才有意义
    （调用方 `stratify.monotonicity_gate` 传因子自己的 predict_days）。
    """
    g = int(n_groups)
    if g < 2:
        raise ValueError(f"quantile_stats: n_groups({n_groups}) 必须 ≥ 2")
    merged_df = _pair(values, fwd)
    st = int(step)
    if st > 1 and len(merged_df):
        merged_df = merged_df.iloc[::st]
    if merged_df.empty:
        return pd.DataFrame(columns=["group", "n", "mean_fwd", "median_fwd", "hit_ratio"])
    pct = merged_df["x"].rank(pct=True, method="first")
    grp = np.minimum((pct.to_numpy() * g).astype(int) + 1, g)
    out = []
    for i in range(1, g + 1):
        part = merged_df["y"].to_numpy()[grp == i]
        out.append({
            "group": i, "n": int(part.size),
            "mean_fwd": float(np.mean(part)) if part.size else None,
            "median_fwd": float(np.median(part)) if part.size else None,
            "hit_ratio": float((part > 0).mean()) if part.size else None,
        })
    return pd.DataFrame(out)


def timing_returns(pos: Any, returns: Any, cost_rate: float = 0.0) -> pd.Series:
    """择时净值口径的日收益：`仓位 × 市场收益 − |仓位变动| × 单边成本`。

    * `pos`  —— `{date: 仓位(0~1)}` 或 Series（`FactorTiming.position_series` 的产物）
    * `ret`  —— `{date: 日收益}` 或 Series（基准指数 close-to-close）
    * `cost_rate` —— **单边**成本率（真身 `config/validation/backtest/cost.yaml`；0 = 不计成本）

    注意 `pos[t]` 的口径已经是「t 日可执行仓位」（信号侧 shift(1)），所以这里直接乘 t 日收益，
    **不再位移**（再移一次就会把择时效果算晚一天）。
    """
    param_dict = _clean(pos)
    result_item = _clean(returns)
    merged_df = pd.concat([param_dict.rename("pos"), result_item.rename("ret")], axis=1, join="inner")
    if merged_df.empty:
        return pd.Series(dtype="float64")
    turn = merged_df["pos"].diff().abs().fillna(0.0)
    return (merged_df["pos"] * merged_df["ret"].fillna(0.0) - turn * float(cost_rate)).astype("float64")


def nav_stats(rets: Any) -> dict:
    """日收益 → 性能指标：`annual_return / annual_vol / sharpe / max_drawdown / calmar / n`。

    夏普不扣无风险利率（与项目其它择时对照口径一致：先看**相对**买入持有的排序）。

    **与 `s6_backtest/metrics._perf` 的关系（2026-11-13 核实，刻意不合并）**：
    两者是同一组指标定义的**两个精度口径**，不是两份互相分叉的实现——
    · 本函数（研究 / 扫描用）：**不舍入**；短段（< 30 天）给 `None`；零波动时 `sharpe=None`；
    · `_perf`（报告用）：走 `validation.metrics.PerformanceMetrics.summary()`，**round 到 4 位**；
      短段同样 `None`；零波动时 `sharpe=0.0`。
    强行合并会改 `scan.csv` 的末位数字与零波动边界语义（= 改读数），因此保留双份，
    `test/timings/test_metrics.py` 断言：年化/回撤 1e-4 等价，夏普差一个常数项
    `rf_annual / annual_vol`（2026-11-20 起报告口径扣日频无风险利率）。**新增指标请同时改两处**。
    """
    result_item = _clean(rets).dropna()
    n = int(len(result_item))
    if n < 30:
        return {"n": n, "annual_return": None, "annual_vol": None, "sharpe": None,
                "max_drawdown": None, "calmar": None}
    ann = float(ANNUALIZE)
    nav = (1.0 + result_item).cumprod()
    years = n / ann
    annual = float(nav.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else None
    vol = float(result_item.std(ddof=1) * math.sqrt(ann))
    sharpe = float(result_item.mean() / result_item.std(ddof=1) * math.sqrt(ann)) if result_item.std(ddof=1) > 0 else None
    mdd = float((nav / nav.cummax() - 1.0).min())
    calmar = float(annual / abs(mdd)) if (annual is not None and mdd < 0) else None
    return {"n": n, "annual_return": annual, "annual_vol": vol, "sharpe": sharpe,
            "max_drawdown": mdd, "calmar": calmar}


__all__ = [
    "forward_return", "ic_stats", "ic_series", "quantile_stats",
    "timing_returns", "nav_stats",
]
