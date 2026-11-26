# -*- coding: utf-8 -*-
"""timings.normalize：**归一化层**（择时因子原始值 → 0~1 滚动分位）。

**库模块**（无可执行入口）：被 `timings/factors/*`（滚动窗口最小样本）与
`timings/s5_composite/signals.py`（分位归一）import，不在文档锚点扫描范围内
（`scripts/smoke.py::_ANCHOR_SKIP`）。

## 为什么统一做滚动分位

择时因子的量纲天生不可比：`ma_dev` 是百分比（±5%）、`momentum` 是涨幅、`vol` 是年化波动、
`macro_score` 是 −3~+3 的投票分。**同一组阈值要能跨因子复用**，就必须先映射到同一个
尺度上。滚动分位（percentile rank）给出的是「**当前值在过去 `window` 个交易日里的位置**」：

    0.0 ~ 1.0，越大 = 越靠历史高位（对正向因子 = 越看多）

因此 `buckets: [{lt: 0.3, pos: 0}]` 的含义是「**因子处于近一年 30% 分位以下就空仓**」，
换成任何因子都读得通——这是本项目选择分位而非 z-score / 原始值的唯一理由。

## 防前视（硬契约）

`rolling_pct` 的窗口**右端含当日**（`t` 日收盘后可得），不做任何时间位移；
位移的唯一位置在 `signals.FactorTiming.position_series` 末尾的 `shift(1)`。
两层叠加的净效果：`pos[t]` 只由 `t−1` 及之前的收盘信息决定。
（若这里也 shift 一次，就会变成双重延迟，仓位比可执行时点晚两天。）

## 缺值与预热

窗口内有效样本 < `min_periods` 时返回 NaN（**不是 0.5**：凭空给「中性」会让预热期
意外满仓），由规则层落到 `default_pos`。最小样本口径读 `config/timings/gates.yaml`
第二段（框架常量）的 `min_periods`（ratio / floor），因子窗口与本模块共用同一份，不各写一套。
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from common.factor_operator.s2_preprocess.normalize import normalize

#: 最小样本口径真身 `timings/config/params.py::min_periods_of`（只读 `config/timings/gates.yaml`）：
#: 因子库（`timings/factors/`）与归一化层（本文件）共用同一实现，避免 s1 反向 import s2。
from timings.config.params import min_periods_of


def rolling_pct(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """滚动分位（0~1，越大越靠窗口高位）：`rolling(window).rank(pct=True)`。

    参数：
      `series`      —— 已按交易日升序排列、索引为 `YYYYMMDD` 字符串的原始因子值
      `window`      —— 分位窗口（交易日），**右端含当日**（位移由调用方统一做一次）
      `min_periods` —— 缺省走 `min_periods_of(window)`；样本不足处返回 NaN

    实现说明：`Rank(pct=True)` 是 C 实现，单序列 O(T·window) 但常数极小（T≈4000 时毫秒级），
    且天然按「有效样本数」归一，头部预热期不需要额外特判。

    边界：窗口内全为同一数值时 pandas 返回 1.0（rank ties 取最大名次）——语义上是
    「当前值不低于窗口内任何值」，对正向因子 = 偏多；该边界写进文档，不在这里改写。

    **实现位置（2026-11-13）**：算式在
    `common.factor_operator.s2_preprocess.normalize.normalize(axis="ts", method="rank_pct")`；
    本函数只负责「从 `config/timings/gates.yaml` 取 `min_periods` 并转发」——阈值不进中立层。
    """
    mp = min_periods_of(window) if min_periods is None else int(min_periods)
    return normalize(series, axis="ts", method="rank_pct", window=int(window), min_periods=mp)


def winsorize_ts(series: pd.Series, k: float, window: int,
                 min_periods: int | None = None) -> pd.Series:
    """滚动 MAD 去极值：`clip(x, 中位数 ± k·1.4826·MAD)`（与选股侧同一口径、只换维度）。

    口径：窗口内 **MAD = median(|x − median(x)|)**（真·中位绝对偏差，用
    `rolling.apply(raw=True)` 精确算；单序列 T≈4000、窗口 ≤252，单因子实测亚秒级）。
    `k <= 0` / `window < 2` 原样返回；全空窗口返回 NaN。
    """
    k = float(k)
    window = int(window)
    if k <= 0 or window < 2 or series is None or series.empty:
        return series
    mp = min_periods_of(window) if min_periods is None else int(min_periods)
    roll = series.rolling(window, min_periods=mp)
    med = roll.median()
    mad = roll.apply(lambda arr: float(np.median(np.abs(arr - np.median(arr)))), raw=True)
    lo = med - k * 1.4826 * mad
    hi = med + k * 1.4826 * mad
    return series.clip(lower=lo, upper=hi)


def apply_preprocess(series: pd.Series, cfg: Mapping[str, Any]) -> pd.Series:
    """**择时预处理的唯一编排**：`winsorize → norm`（顺序固定，与选股侧同理）。

    `cfg` = `config/factor_library/<子类>.yaml::timing.preprocess`
    （`{norm: {enabled, window, min_periods}, winsorize: {enabled, k}}`，
    由 `timings.config.sets.preprocess_of(fid)` 提供，装载期已按键集校验）。

    * `winsorize.enabled=false`（缺省）→ 跳过，数值与历史逐位一致；
    * `norm.enabled=false` → 返回去极值后的**原始值**（只允许配 `norm: raw` 的规则型因子，
      下游 buckets 阈值会因此失效——由 `signals` 装载期另做校验）。
    """
    if series is None or series.empty:
        return series
    out = series
    wins = dict(cfg.get("winsorize") or {})
    if bool(wins.get("enabled")):
        norm_cfg = dict(cfg.get("norm") or {})
        window = int(norm_cfg.get("window") or 252)
        out = winsorize_ts(out, float(wins.get("k") or 0.0), window,
                           min_periods=_min_periods_arg(norm_cfg, window))
    norm = dict(cfg.get("norm") or {})
    if bool(norm.get("enabled")):
        window = int(norm.get("window") or 252)
        if window < 2:
            raise SystemExit(f"[timings.normalize] norm.window={window} 必须 ≥ 2")
        out = rolling_pct(out, window, min_periods=_min_periods_arg(norm, window))
    return out


def _min_periods_arg(norm_cfg: Mapping[str, Any], window: int) -> int:
    raw = norm_cfg.get("min_periods", "auto")
    return min_periods_of(window) if raw == "auto" else int(raw)


__all__ = ["apply_preprocess", "rolling_pct", "winsorize_ts"]
