# -*- coding: utf-8 -*-
"""common.factor_operator.dual_form.single_asset：**单标的行情 → T×1 面板字典**。

用途：把一个择时对象的行情帧（`index=交易日`、列 `open/high/low/close/vol/amount`）装配成
与选股侧同形的 `ctx` 字典（每个键都是 **T×1 的 DataFrame**），于是「面板公式」可以直接在
单标的上跑，取唯一列就是该标的的时序值——这是双形态因子复用同一份实现的入口。

## 三条硬约束

1. **不伪造列**：缺 `high/low/amount` 就报错，不拿 `close` 顶替（会把 `range_pos` 之类
   算出「看着真实」的假信号；自建指数只有 close 时由调用方按 needs 拒跑）。
2. **不做时间位移**：只做列重命名与净值归一；防前视位置在调用方。
3. **不读配置**：`min_periods` 等阈值由调用方传入公式。

`nav` 定义为「收盘价按首个有效值归一」：与择时侧 `nav_series()`（由收益复利得到）只差一个
正的常数因子，而所有回撤类算式（`x / rolling_max(x) − 1`）对它不敏感。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Sequence

import pandas as pd

#: 行情帧的列名别名（上游不同数据源用 vol / volume 两种写法）
COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "open": ("open",),
    "high": ("high",),
    "low": ("low",),
    "close": ("close",),
    "volume": ("vol", "volume"),
    "amount": ("amount",),
}


def _pick(frames: pd.DataFrame, key: str) -> pd.Series:
    for name in COLUMN_ALIASES[key]:
        if name in frames.columns:
            return frames[name].astype("float64")
    raise SystemExit(
        f"[dual-form] 单标的行情缺列 {key!r}（可用列：{list(frames.columns)}）。\n"
        f"  自建指数（只有 close）没有 OHLCV 全列：请按 needs 拒跑该因子，"
        f"不要用 close 顶替 high/low/amount。")


def frame_columns(frames: pd.DataFrame, needs: Iterable[str]) -> Dict[str, pd.Series]:
    """按 `needs` 取列（`close/open/high/low/volume/amount`），缺一即报错。"""
    return {name: _pick(frames, name) for name in needs}


def panel_ctx(frames: pd.DataFrame, needs: Iterable[str]) -> Dict[str, pd.DataFrame]:
    """装配 T×1 面板字典：`{列名: DataFrame}`，另含 `returns` 与 `nav`。

    面板列名与选股侧 `ctx` 对齐（`close` / `volume` / `returns` / `nav` …），
    因此面板公式可以直接调用，`result.iloc[:, 0]` 即该标的的时序序列。
    """
    columns = frame_columns(frames, needs)
    index = frames.index
    panels: Dict[str, pd.DataFrame] = {
        name: value.to_frame(name=name) for name, value in columns.items()
    }
    if "close" in panels:
        close = panels["close"]["close"]
        # 与选股 ctx 同口径：`returns` 是**小数**收益（非百分数），见
        # equity_selection/multifactor/factors/runtime/factor_context.py:809
        panels["returns"] = close.pct_change(fill_method=None).to_frame(name="returns")
        first = close.dropna()
        base = float(first.iloc[0]) if len(first) else float("nan")
        panels["nav"] = (close / base if base and base == base else close).to_frame(name="nav")
    for name in ("returns", "nav"):
        panels.setdefault(name, pd.DataFrame(index=index, columns=[name], dtype="float64"))
    return panels


def describe(frames: pd.DataFrame) -> str:
    """一行可读摘要（日志用）。"""
    return f"单标的行情 {tuple(frames.shape)}｜列 {list(frames.columns)}"


__all__ = ["COLUMN_ALIASES", "describe", "frame_columns", "panel_ctx"]
