# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/s3_single_filter/extreme.py

timings.s3_single_filter.extreme：**极端分位事件式统计**（研究用；只读，不出任何仓位）。

## 回答什么问题

线性 IC（`evaluate.ic_stats`）衡量「整段因子值与未来收益的相关」，但极端分位择时**只在尾部下注**：
因子进入滚动分位 top/bottom `pct` 时才调仓，其余时间不动。这类规则的价值完全取决于
:「尾部样本的后验胜率是否显著高于基准」，与全段 IC 是两件事——一个 IC 0.02 的因子，
尾部 10% 的胜率仍可能明显偏离 50%。

## 口径（三条硬约束，缺一条结论就不可信）

1. **必须与基准胜率并列**：`base_win_rate` = 同一条指数的**全样本**未来 `h` 日收益方向占比
   （做多看 `>0`、做空看 `<0`）。50.2% 的胜率若基准是 49%，等于没有信息。
2. **事件必须去重叠**：极端态**首次进入**算一次事件，相邻事件间隔 ≥ `forward_days` 个交易日
   （`mode="entry"`）——未来 `h` 日收益在相邻交易日高度重叠，逐日计数等于把同一事件重复
   `h` 次，事件数虚高、置信区间被算窄（与 `ic_gate` 的独立观测口径同一理由）。
   月频因子的极端态会持续约一个月，这一点尤其重要：不按 episode 计数，10% 尾部会得到
   「事件数 1~7」这种无法下结论的样本。`mode="point"` 保留旧口径仅作对照。
3. **分位来自 `rolling_pct`**（`s2_preprocess/normalize.py`，右端含当日）：不用全样本分位，
   那是前视——全样本分位会让 2015 年的极值用到 2026 年的分布。

## 收益与赔率的方向约定

`side="top"`（分位 ≥ 1−pct）按**做多**计：胜 = 未来收益 > 0，盈利 = 正收益均值，
亏损 = 负收益绝对值均值。
`side="bottom"`（分位 ≤ pct）按**做空**计：胜 = 未来收益 < 0，盈利/亏损镜像。
两者都返回 `base_win_rate`，便于直接算 `excess_win_rate = win_rate − base_win_rate`。

本模块是**纯函数层**（无 CLI、无 `__main__`、无自检）：入口在 `test/extreme_quantile.py`。
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from timings.s3_single_filter.evaluate import _pair as _pair_impl

#: 允许的方向取值
SIDES = ("top", "bottom")


def _pair(values: Any, fwd: Any) -> pd.DataFrame:
    """对齐两条序列（索引内连接，去掉 inf / NaN），返回 `x` / `y` 两列。

    与 `evaluate._pair` 共用同一份实现（2026-11-13 去重）；**这里不排序**（`sort_index=False`）：
    事件扫描只看相邻行先后，排序会改变「极端态首次进入」的判定起点。
    """
    return _pair_impl(values, fwd, sort_index=False)


def _event_positions(mask: np.ndarray, forward_days: int, mode: str) -> np.ndarray:
    """极端态 → 事件位置（行号）。

    * `mode="entry"`（缺省）：**极端态首次进入**为一次事件（episode 起点），且相邻事件
      间隔 ≥ `forward_days` 个交易日——这样事件之间不共享未来收益窗口，事件数即独立观测数。
      为什么不用「所有极端日」：月频因子的极端态会持续约一个月，逐日计数等于把同一事件
      重复 20 次（事件数虚高 20 倍、置信区间被算窄）。
    * `mode="point"`：所有极端日（旧口径，需外部按 `step` 抽稀），仅作对照。
    """
    pos = np.flatnonzero(np.asarray(mask, dtype=bool))
    if not len(pos):
        return pos
    if str(mode).lower() == "point":
        return pos
    # 贪心去重：每组连续/邻近事件只留第一个（纯向量化，不逐日循环）
    new_group = np.insert(np.diff(pos) >= max(int(forward_days), 1), 0, True)
    return pos[new_group]


def _one_side(panel_df: pd.DataFrame, side: str, pct: float, min_events: int,
              *, forward_days: int = 20, mode: str = "entry") -> Dict[str, object]:
    """单侧（top=做多 / bottom=做空）的事件统计。"""
    n_all = int(len(panel_df))
    base_dir = float((panel_df["y"] > 0).mean()) if side == "top" else float((panel_df["y"] < 0).mean())
    mask = (panel_df["x"] >= 1.0 - pct) if side == "top" else (panel_df["x"] <= pct)
    ev_idx = _event_positions(mask.to_numpy(), forward_days, mode)
    out = _row_from_events(panel_df["y"].to_numpy(dtype="float64"), ev_idx, side,
                           n_all=n_all, base_dir=base_dir if n_all else None,
                           min_events=min_events)
    out.update({"side": side, "pct": float(pct)})
    return out


def extreme_quantile_stats(values: Any, fwd: Any, *, pct: float = 0.10, side: str = "both",
                           forward_days: int = 20, step: Optional[int] = None,
                           min_events: int = 10, mode: str = "entry") -> Dict[str, object]:
    """滚动分位 top/bottom `pct` 事件的后验统计。

    参数
    ----
    values : 已归一化的**滚动分位**（0~1）或原始值（原始值下 `pct` 会被当成分位阈值，
             结果无意义）
    fwd    : 未来 `forward_days` 日收益（`evaluate.forward_return` 的产物）
    pct    : 尾部比例（0.10 / 0.20）
    side   : `"top"` / `"bottom"` / `"both"`
    forward_days: 未来收益窗口；同时决定「相邻事件最短间隔」（entry 模式）
    step   : 抽稀步长（仅 `mode="point"` 用；缺省 = `forward_days`）
    min_events: 事件数下限，低于它时 `insufficient=True`（**不丢弃**，只是标记不可下结论）
    mode   : `"entry"`（缺省）= 极端态**首次进入**为一个事件、相邻事件间隔 ≥
             `forward_days` 天，事件数即独立观测数；`"point"` = 所有极端日
             （旧口径，需按 `step` 抽稀）。

    返回
    ----
    `side="top"/"bottom"` 时返回单个 dict；`side="both"` 时返回 `{"top": dict, "bottom": dict}`。
    每个 dict 含：`side / pct / n_events / n_all / base_win_rate / win_rate /
    excess_win_rate / mean_fwd / median_fwd / payoff / forward_days / mode / step /
    insufficient`。
    """
    pct_value = float(pct)
    if not (0.0 < pct_value < 0.5):
        raise ValueError(f"extreme_quantile_stats: pct({pct}) 必须在 (0, 0.5)")
    series_value = str(side).strip().lower()
    if series_value not in ("top", "bottom", "both"):
        raise ValueError(f"extreme_quantile_stats: side({side!r}) 只允许 {SIDES + ('both',)}")
    mask = str(mode).strip().lower()
    if mask not in ("entry", "point"):
        raise ValueError(f"extreme_quantile_stats: mode({mode!r}) 只允许 entry / point")
    h = max(int(forward_days), 1)
    st = max(int(step), 1) if step is not None else h

    panel_df = _pair(values, fwd)
    if mask == "point" and st > 1 and len(panel_df):
        panel_df = panel_df.iloc[::st]        # point 模式按 step 抽稀；entry 模式由 forward_days 去重

    def _wrap(sd: str) -> Dict[str, object]:
        row = _one_side(panel_df, sd, pct_value, min_events, forward_days=h, mode=mask)
        row["forward_days"] = h
        row["mode"] = mask
        row["step"] = st if mask == "point" else None
        return row

    if series_value == "both":
        return {"top": _wrap("top"), "bottom": _wrap("bottom")}
    return _wrap(series_value)


def _row_from_events(target_value: Any, ev_idx: Any, side: str, *, n_all: int, base_dir: Any, min_events: int) -> Any:
    """事件位置 → 一行统计（`_one_side` 与 `mask_event_stats` 共用的口径）。

    `side="top"` 按做多计（胜 = 未来收益 > 0）；`side="bottom"` 按做空/避险计
    （胜 = 未来收益 < 0，即"规则报警之后确实跌了"）。
    """
    part = pd.Series(np.asarray(target_value, dtype="float64")[ev_idx], dtype="float64")
    n_ev = int(len(part))
    out: Dict[str, object] = {
        "n_events": n_ev, "n_all": n_all, "base_win_rate": base_dir,
        "win_rate": None, "excess_win_rate": None,
        "mean_fwd": None, "median_fwd": None, "payoff": None,
        "insufficient": n_ev < int(min_events),
    }
    if n_ev == 0:
        return out
    value_array = part.to_numpy(dtype="float64")
    hit = value_array > 0 if side == "top" else value_array < 0
    win = float(hit.mean())
    out["win_rate"] = win
    out["excess_win_rate"] = win - base_dir if base_dir is not None else None
    out["mean_fwd"] = float(value_array.mean())
    out["median_fwd"] = float(np.median(value_array))
    gains = value_array[value_array > 0] if side == "top" else -value_array[value_array < 0]
    losses = -value_array[value_array < 0] if side == "top" else value_array[value_array > 0]
    if len(gains) and len(losses) and float(np.abs(losses).mean()) > 0:
        out["payoff"] = float(gains.mean() / np.abs(losses).mean())
    return out


def mask_event_stats(mask: Any, fwd: Any, *, forward_days: int = 20, min_events: int = 10,
                     side: str = "bottom") -> Dict[str, object]:
    """**任意布尔掩码** → 事件统计（供布尔规则学习器做准入门槛，2026-11-07 新增）。

    与 `extreme_quantile_stats` 的唯一区别：触发条件由调用方给定（一条学出来的
    与/或规则），而不是「分位 ≥/≤ pct」。事件计数、去重叠口径、胜率/赔率算法
    **完全复用** `_event_positions(mode="entry")` 与 `_row_from_events`。

    参数
    ----
    mask : `pd.Series`（按索引与 `fwd` 对齐）或与 `fwd` 等长的数组；非 0/1 值按
           `≥ 0.5` 判定为触发；NaN = 该日数据缺失（**不计入事件，也不计入样本**）。
    fwd  : 未来 `forward_days` 日收益（`evaluate.forward_return` 的产物）。
    side : `"bottom"`（缺省）= 避险口径（胜 = 未来收益 < 0）；`"top"` = 做多口径。

    返回
    ----
    `side / n_events / n_all / event_rate / trigger_ratio / base_win_rate / win_rate /
    excess_win_rate / mean_fwd / median_fwd / payoff / forward_days / mode / insufficient`。

    ⚠️ **`event_rate` 与 `trigger_ratio` 是两个口径，别混用**（2026-11-07 补）：

    | 键 | 定义 | 度量什么 |
    |---|---|---|
    | `event_rate` | 去重叠 episode 数 / 有效样本 | **独立事件密度**（判统计显著性要看它） |
    | `trigger_ratio` | 触发日数 / 有效样本 | **暴露**（判「会不会长期空仓/半仓」要看它） |

    两者可以差一个数量级：一段连续 200 个交易日的空仓状态 = 1 个 episode（`event_rate` ≈ 0.2%），
    却是 200 个触发日（`trigger_ratio` ≈ 16%）。2026-11-07 的实跑就栽在这里——准入只卡了
    `event_rate`（0.7%~1.7%，看起来很小），实际触发日占比 22.9%，平均仓位被压到 0.42。
    """
    series_value = str(side).strip().lower()
    if series_value not in SIDES:
        raise ValueError(f"mask_event_stats: side({side!r}) 只允许 {list(SIDES)}")
    target_value = pd.Series(fwd, dtype="float64")
    target_value.index = target_value.index.astype(str)
    if isinstance(mask, pd.Series):
        mask = pd.Series(mask, dtype="float64")
        mask.index = mask.index.astype(str)
        panel_df = pd.concat([mask.rename("x"), target_value.rename("y")], axis=1, join="inner")
        xv = panel_df["x"].to_numpy(dtype="float64")
        yv = panel_df["y"].to_numpy(dtype="float64")
    else:
        xv = np.asarray(mask, dtype="float64")
        yv = target_value.to_numpy(dtype="float64")
        if xv.size != yv.size:
            raise ValueError(
                f"mask_event_stats: mask 长度 {xv.size} 与 fwd 长度 {yv.size} 不一致"
                "（传 Series 可自动按索引对齐）")
    # 学习器每折会调上万次：数组路径不建 DataFrame，只做一次布尔掩码
    good = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[good], yv[good]

    h = max(int(forward_days), 1)
    n_all = int(yv.size)
    ev_idx = _event_positions((xv >= 0.5), h, "entry")
    base_dir = (float((yv > 0).mean()) if series_value == "top"
                else float((yv < 0).mean())) if n_all else None
    row = _row_from_events(yv, ev_idx, series_value,
                           n_all=n_all, base_dir=base_dir, min_events=min_events)
    # 暴露口径（触发日占比）：与 event_rate（去重叠 episode 密度）并列，别混用。
    # 只多一次布尔计数，学习器每折调上万次也不增加可感开销。
    trig = float((xv >= 0.5).mean()) if n_all else None
    row.update({"side": series_value, "event_rate": (row["n_events"] / n_all) if n_all else None,
                "trigger_ratio": trig,
                "forward_days": h, "mode": "entry"})
    return row


def summarize_rows(rows: Any) -> pd.DataFrame:
    """把若干 `extreme_quantile_stats` 的结果（带 `指数/因子/lookback` 等元信息）拼成表。

    单侧 dict 直接接受；`{"top":…, "bottom":…}` 会展开成两行（`side` 列区分）。
    """
    flat = []
    for row_item in rows or []:
        if not isinstance(row_item, Mapping):
            continue
        if "top" in row_item and "bottom" in row_item:
            base = {key_name: value for key_name, value in row_item.items() if key_name not in ("top", "bottom")}
            for sd in ("top", "bottom"):
                flat.append({**base, **dict(row_item[sd])})
        else:
            flat.append(dict(row_item))
    return pd.DataFrame(flat)


__all__ = ["SIDES", "extreme_quantile_stats", "mask_event_stats", "summarize_rows"]
