# -*- coding: utf-8 -*-
"""equity_selection/earnings_event/primitives：**A 股板块原语成员表**（只服务基准 / 现金停泊）。

2026-11-15 从 `data/store/market_feed.py` 拆出：原语表要读 `data/meta/board_pools/cn_*.parquet`
并复用 `equity_candidates.resolve.load_base` 定位/展开板块池，而**数据层不得 import
`equity_candidates`**（池口径归股票集合包，数据层只负责落盘）。因此把「板块原语」这段
（含池口径知识）留在策略侧的行情装配里，`market_feed` 只保留纯读盘与分市场分派。

口径（**不可漂移**）：

- 原语成员表**不落任何新文件**：每次由板块池面板现场派生，取每股在板块池里的
  **最后一个非空市值**（末期）；历史池口径请走 `equity_candidates.build_pool`。
- 2026-11-11 起只服务**基准曲线 / 现金停泊 / 择时对象覆盖**，不再提供 `as_of` 点-in-time 参数。
- 2026-11-12 起**美股原语表整体下线**：美股基准 / 停泊 / 择时对象改用官方指数 `spx`；
  `load_primitives(market="us")` 直接 `SystemExit` 并给修复口径，不做静默回退。

列契约（与旧美股原语表一致）：`index / ts_code / market_cap / snapshot_date / coverage`。
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

#: A 股「板块原语」列契约
PRIMITIVE_COLS = ("index", "ts_code", "market_cap", "snapshot_date", "coverage")

#: A 股原语 = 板块池（`data/meta/board_pools/cn_*.parquet`，逐日成员集且含退市）
A_SHARE_PRIMITIVES = ("cn_main", "cn_gem")

__all__ = [
    "PRIMITIVE_COLS", "A_SHARE_PRIMITIVES",
    "ashare_primitives", "load_primitives",
]


def ashare_primitives(boards: Any=None, min_mv: Any=0.0) -> Any:
    """**A 股原语成员表**：由板块池 `board_pools/cn_*.parquet` 现场派生（无新落盘文件）。

    ⚠️ 2026-11-11 起**只服务基准曲线 / 现金停泊**（候选池已改为 `equity_candidates` 的板块口径），
    因此不再提供 `as_of` 点-in-time 参数：取每股在板块池里的**最后一个非空市值**（末期），
    用它算基准/停泊指数的成员权重足够；历史池口径请走 `equity_candidates.build_pool`。

    列契约与旧美股原语表一致：`index / ts_code / market_cap / snapshot_date / coverage`。
    """
    from equity_candidates import resolve as cn_pools

    frames = []
    for board_name in (boards or A_SHARE_PRIMITIVES):
        panel = cn_pools.load_base(board_name)                 # index=日期, columns=ts_code, values=total_mv
        if panel.empty:
            raise SystemExit(f"[et-data] 板块池 {board_name} 为空，无法派生原语成员表")
        mv = panel.astype("float64")
        last_value = mv.apply(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan)
        snap = str(mv.index[-1])
        keep = val[val.notna()]
        if min_mv:
            keep = keep[keep >= float(min_mv)]
        frames.append(pd.DataFrame({
            "index": board_name, "ts_code": keep.index.astype(str),
            "market_cap": keep.to_numpy(), "snapshot_date": snap, "coverage": "full"}))
        print(f"[et-data] 基准/停泊原语 {board_name}（取值日 {snap}）：{len(keep)} 只有市值"
              f"（板块池 {panel.shape[0]} 日 × {panel.shape[1]} 只，含退市）", flush=True)
    return pd.concat(frames, ignore_index=True)


def load_primitives(path: Any=None, market: Any="us") -> Any:
    """读 A 股「板块原语」成员表（**美股原语表已于 2026-11-12 下线**）。

    · `market="a_share"` → 由 `data/meta/board_pools/cn_*.parquet` 现场派生（见 `ashare_primitives`）
    · `market="us"`      → `SystemExit`：美股基准 / 停泊 / 择时对象改用官方指数 `spx`
    """
    if str(market) == "a_share":
        return ashare_primitives()
    raise SystemExit(
        "[et-data] 美股指数原语成员表已于 2026-11-12 下线（用户决议）。\n"
        "  美股基准 / 停泊 / 择时对象改用官方指数 spx：backtest.benchmark_pool: [spx]、\n"
        "  strategy_equity_selection.para.cash.park_in: spx（或缺省 none）。")
