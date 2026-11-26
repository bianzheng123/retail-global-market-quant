# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/universe.py

universe：**给定板块的成员并集**（`board_universe`）——模块名沿用历史，职责已收窄。

> **2026-11-15 用户决议：全市场名单（`data/meta/universe_{cn,us,hk}.parquet`）整层下线。**
> 用户口径只要三层：**基础板块池（base_pools）→ 筛选后的池（pool）→ 候选股（codes）**。
> 于是本文件只剩一件事：把「策略声明的板块」翻译成**成员并集**，供
> ① 行情写入范围 / 因子面板列轴（`data/store/universe_panel.column_axis` 的板块侧）、
> ② 抓数上界（`resolve.board_union_codes` 的门面）、③ 因子面板列（`panel_builder`）使用。
>
> `build` / `build_universe` / `UNIVERSE_RULES` 已删除（红线 13：不留兼容层）；
> 日轴与「当日名单」现在由基础板块池自己的 index 与 member 给出
> （`resolve.board_pool_days` / `panels/updater._board_members_by_day`）。

用法（本模块是库，无命令行入口）：

    from equity_candidates.universe import board_universe
    codes = board_universe("cn", ["cn_main", "cn_gem"])   # 板块成员并集（含已退市）
"""
import os
from typing import Any
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.store import paths as config  # noqa: E402
from . import resolve as pools_mod  # noqa: E402
from data.contract.board import (  # noqa: E402
    MARKET_BOARDS, MARKETS, board_of, market_of_board, normalize_boards, normalize_boards_in,
)
from common.util.io import load_json  # noqa: E402


def _boards_of(market: str, boards: Any) -> tuple:
    """`boards` → 本市场全局板块名元组。

    两种写法都收：全局名（`cn_main`，内部表示）/ 市场内短名（`main` + `market`）。
    空 → `SystemExit`（没有板块就没有成员，不静默回退全市场）。
    """
    if not boards:
        raise SystemExit(
            f"[board-universe] 缺板块（market={market}）：行情写入范围与因子面板列必须由"
            f"候选池的 boards 决定（{list(MARKET_BOARDS.get(market) or ())} 之一或其组合）")
    try:
        bl = normalize_boards(tuple(boards))
    except SystemExit:
        bl = normalize_boards_in(market, boards)
    bad = [b for b in bl if market_of_board(b) != market]
    if bad:
        raise SystemExit(
            f"[board-universe] 板块 {bad} 不属于 market={market}：一个池只服务一个市场")
    return tuple(bl)


def _board_members(board: str, market: str) -> list:
    """单个板块的成员（优先清单 `meta/stock_list`，缺失回退基础板块池的列）。"""
    out: list = []
    if market == "cn":
        rec = load_json(config.STOCK_LIST, None)
        if isinstance(rec, dict) and rec:                     # code -> info
            out = [str(code_text) for code_text in rec if board_of(code_text) == board]
    else:
        rec = load_json(pools_mod.stock_list_path(market), None)
        if isinstance(rec, dict) and isinstance(rec.get("ts_code"), list):   # us/hk 列式清单
            cols = rec.get("board") or []
            out = [str(code_text) for i, code_text in enumerate(rec["ts_code"])
                   if (cols[i] if i < len(cols) else None) == board]
    if not out:
        try:
            out = [str(code_text) for code_text in pools_mod.load_base(board).columns]
        except SystemExit:
            out = []
    return out


def board_universe(market: str = "cn", boards: Any=None) -> list:
    """**给定板块的成员并集**（sorted ts_code）——行情写入范围与因子面板列的唯一来源。

    为什么需要它（2026-11-13 用户口径）：行情写入与因子面板列此前写死成全市场
    （`panel_universe()` = universe 并集），而策略的候选池只声明了 `boards: [main, gem]`。
    用户要求「池写哪些板块，就只抓 / 只算哪些板块」——所以列轴必须由**池的 boards** 派生，
    不在这里再出现任何板块常量。

    口径：`stock_list` 里归属这些板块的全部代码（含已退市，与 `registry.codes()` 同源），
    清单缺失时回退基础板块池的列；板块为空或成员为空一律报错（不允许静默回退全市场）。
    """
    market_name = str(market).strip().lower()
    if market_name not in MARKETS:
        raise SystemExit(f"[board-universe] 未知市场 {market!r}（可选 {list(MARKETS)}）")
    bl = _boards_of(market_name, boards)
    codes = set()
    for b in bl:
        codes.update(_board_members(b, market_name))
    if not codes:
        raise SystemExit(
            f"[board-universe] 板块 {list(bl)} 的成员为空：先跑 python scripts/fetch.py "
            f"build --boards {','.join(bl)}（或 stock_list / 基础板块池缺文件）")
    return sorted(codes)


__all__ = ["board_universe"]
