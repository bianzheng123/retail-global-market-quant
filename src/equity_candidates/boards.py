# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/boards.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:meta/board_pools

boards：**基础板块池构建器**（纯本地计算，无网络；可选池的唯一落盘层）。

三层关系（2026-10-29 多市场改造）：
  universe（不是池）= `equity_candidates/universe.py` 产出的**该市场全部股票**，只作因子面板列定义
                     与数据名义上界，不参与选股；
  本脚本 = 板块池：把「每个板块的股票 + 市值」落成宽表
    A 股（逐日宽表，index=交易日）：
      data/meta/board_pools/cn_main.parquet   主板（沪 600/601/603/605 + 深 000/001/002/003/004/302）
      data/meta/board_pools/cn_gem.parquet    创业板（300/301）
      data/meta/board_pools/cn_star.parquet   科创板（688/689）
      data/meta/board_pools/cn_bj.parquet     北交所（.BJ）
    美股/港股（**单行快照宽表**，index=清单快照日）：
      us_all / hk_main / hk_gem
      —— 由 `meta/{us,hk}_stock_list.parquet` 的 `board` 列派生（无逐日估值）
  实验池 = `equity_candidates.resolve.resolve_pool` 在读取时施加逻辑：
    A 股：剔 ST（st_flags 区间）→ 剔次新（交易日口径）→ 板块成员全量（**不排序、不截断**）；
    美股/港股：快照清单全量（无 ST/次新概念，同样不截断）。

为什么本脚本只做「板块 + 市值」一层：这样刷新与任何实验参数**无关**（池与策略解耦），
任意「板块组合 × 过滤开关」都不用重跑建池、也不产生派生文件。
逻辑声明在各实验 `train.yaml` 的 `pool` 块；A 股每日刷新清单 = `equity_candidates.resolve.DAILY_REFRESH_BOARDS`。

口径真身：板块边界 `src/data/contract/board.py`；建池/解析 `equity_candidates/resolve.py`；纯计算 `equity_candidates/pool_core.py`。

**三市场同一个函数（2026-11-02）**：`build_boards(boards=..., market=...)` 是唯一建池入口，
`market` 是入参、不是隐式推导——由它决定数据源（经 `data.contract.board.market_of_boards`
归一 + 与板块一致性校验）：

  market="cn"      → `宽表分片 mv_total_mv`（估值宽表，来自日线 raw 的 total_mv 列）
  market="us"/"hk" → `meta/us_stock_list.parquet` / `meta/hk_stock_list.parquet`（清单快照）

调用点（`stages.py` 第 1 步 / `equity_candidates/fetch/ingest.py` 的池步骤 / `scripts/fetch.py build`）都只调这一个函数
并把市场传进来；`market=None` 时逐板块反查（保留「一次传多市场板块」的能力，与改造前一致）。
输出（data/）：`meta/board_pools/{板块}.parquet` + `{板块}_report.parquet`

基准池（不参与每日刷新）：**2026-11-03 已整体迁到 `src/benchmark/custom/`**
（`build_benchmark("smallFreeCapLiq")` 重跑「小市值低流动指数」→ `meta/smallFreeCapLiq_pools.parquet` +
`meta/union_codes.parquet` + `meta/smallFreeCapLiq_pool_report.parquet`）。本模块只负责**基础板块池**。

用法（本模块是库，无命令行入口）：
  # 每日链路：`data/refresh.py` 的板块池步骤进程内调 build_boards(boards=..., market=...)
  # 手工重建（唯一数据入口，按策略配置推导区间与板块）：
  python scripts/fetch.py build --config experiment/keep/<主题>/<实验>/train.yaml
  python scripts/fetch.py build --config <配置> --boards cn_main,cn_gem   # 只重建指定板块
  python scripts/fetch.py build --config <配置> --limit 60 --allow-shrink # 小样本（需显式允许缩轴）
  python scripts/fetch.py build --benchmark smallFreeCapLiq                        # 重跑基准池（转调 benchmark.custom.build）
  python scripts/fetch.py build --config <配置> --no-check                # 跳过末端断言（调试用）

**严格区间（2026-11-11）**：给 `start` / `end` 时只重算该区间，**区间外的旧行原样保留**
（合并落盘，不会因为「收窄区间」把池缩成小样本）。
"""
import os
from typing import Any
import sys
import time

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.contract import board as board_mod  # noqa: E402
from . import resolve as pools_mod  # noqa: E402
from .pool_core import POOL_BOARDS  # noqa: E402


# --------------------------------------------------------------------------- #
# 一、基础板块池（默认动作）
# --------------------------------------------------------------------------- #
def _guard_shrink(board: Any, panel: Any, limit: Any=0, allow_shrink: Any=False) -> None:
    """缩轴守卫：拒绝用小样本/残缺轴覆盖正式池文件（2026-10-29 事故后加）。

    事故链：`--limit 3` → `build_base(limit=3)` → `ensure(mv_total_mv, 3 天)` 整表被截断
    → 板块池与 universe 被写成 3 期 → 线上因子面板 `SystemExit`。
    """
    if allow_shrink:
        return
    if limit:
        raise SystemExit(
            f"[pools] --limit {limit} 是小样本试跑，拒绝写正式池文件 {board}。\n"
            f"  要看一小段区间请用 --start/--end（会写入正式池，但受缩轴守卫保护）；\n"
            f"  确需写入小样本结果请显式加 --allow-shrink。")
    try:
        old = pools_mod.load_base(board)
    except SystemExit:
        return
    if old is None or old.empty:
        return
    if panel.shape[0] < old.shape[0] * pools_mod.SHRINK_TOL:
        raise SystemExit(
            f"[pools] 拒绝缩轴落盘 {board}：新 {panel.shape[0]} 期 < 旧 {old.shape[0]} 期的 "
            f"{int(pools_mod.SHRINK_TOL * 100)}%（{panel.index[0]}~{panel.index[-1]}）。\n"
            f"  常见原因：估值宽表日轴被小样本截断（查 宽表分片 mv_total_mv）。\n"
            f"  修复：python scripts/fetch.py fetch-data --task kline 重建宽表后重跑；"
            f"确需缩轴请加 --allow-shrink。")

#
def build_boards(boards: Any=None, limit: Any=0, start: Any=None, end: Any=None, check: Any=True,
                 allow_shrink: Any=False, *, market: Any=None) -> dict:
    """重建基础板块池并自检；返回 {board: 路径}。

    **三市场共用本函数**：`market` 显式指出本次建池属于哪个市场（`cn` / `us` / `hk`），
    由它决定数据源（cn → `宽表分片 mv_total_mv` 估值宽表；us/hk →
    `meta/{market}_stock_list.parquet` 清单快照，见 `pools.build_base`）。
    调用点（`stages.py` 第 1 步 / `data/refresh.py` / `scripts/fetch.py build`）只调本函数，
    不再各自按板块名前缀猜市场。

    · `market=None`（缺省）：逐板块按板块名反查市场，**保留「一次传多市场板块」的能力**，
      与本函数改造前行为逐位一致；
    · 显式 `market`：要求所有板块都属于该市场，不一致直接 `SystemExit`。
    · `start` / `end`（2026-11-11）：严格区间——只重算该区间，**区间外旧行原样保留**。

    板块可跨市场（一次传多个不同市场的板块也行），但**同一份池文件只属于一个板块**。
    自检（失败即 SystemExit，非 0 退出）：
      1. A 股板块：覆盖到最新市值交易日（防止「池悄悄停在某天」）
      2. 无空日（防止某天估值/清单缺失被静默写成空池）
      3. 缩轴守卫：新产物期数 < 旧产物的 `pools.SHRINK_TOL` 时拒绝落盘。
         `--limit`（小样本）一律拒绝写正式路径；用 `--start/--end` 收窄区间属正常运维，
         但同样受缩轴守卫约束（确需缩轴加 `--allow-shrink`）。
    """
    raw = boards if boards else pools_mod.DAILY_REFRESH_BOARDS
    boards = list(board_mod.normalize_boards(raw))
    if not boards:
        raise SystemExit(f"[pools] boards 为空（可选 {list(POOL_BOARDS)}）")
    # 市场归一 + 一致性校验的唯一入口（显式 market 优先，缺省按板块反查）
    if market:
        one = board_mod.market_of_boards(boards, market)
        board_market = {b: one for b in boards}
    else:
        board_market = {b: board_mod.market_of_boards([b]) for b in boards}
    markets = tuple(dict.fromkeys(board_market.values()))

    t0 = time.time()
    days = pools_mod.mv_days()
    if start:
        days = [day_text for day_text in days if day_text >= str(start)]
    if end:
        days = [day_text for day_text in days if day_text <= str(end)]
    if "cn" in markets and not days:
        raise SystemExit("[pools] 估值目录里没有交易日数据（检查 宽表分片 mv_total_mv）")
    latest = days[-1] if days else None
    print(f"[pools] 重建板块池 {boards}（市场 {list(markets)}）："
          f"A 股日轴 {len(days)} 天（{days[0] if days else '-'}~{latest or '-'}）", flush=True)

    out = {}
    for board in boards:
        mkt = board_market[board]
        is_cn = mkt == "cn"
        panel = pools_mod.build_base(board, days=days if is_cn else None, limit=limit,
                                     market=mkt)
        built_last = str(panel.index[-1]) if len(panel) else ""
        # 严格区间：只重算 [start, end]，区间外旧行原样保留（合并落盘）。
        if is_cn and (start or end):
            try:
                old = pools_mod.load_base(board)
            except SystemExit:
                old = None
            if old is not None and not old.empty:
                keep = old.drop(index=list(panel.index), errors="ignore")
                if len(keep):
                    import pandas as pd

                    panel = pd.concat([keep, panel]).sort_index()
                    print(f"[pools] {board}: 区间外保留 {len(keep)} 期"
                          f"（合并后 {panel.shape[0]} 期）", flush=True)
        sizes = panel.notna().sum(axis=1)
        if is_cn:
            # 空日只对 A 股逐日宽表成立（港美是清单单行快照，其日轴是交易所日历，
            # 感恩节等休市日不属「缺数据」）。
            empty = pools_mod.empty_days(board, panel)
            if empty:
                raise SystemExit(f"[pools] 板块 {board} 出现 {len(empty)} 个空日（首例 {empty[0]}）："
                                 f"该日估值/清单缺该板块数据？")
        if check and is_cn and not limit and latest:
            # 断言「本次重算的末行 == 区间末（缺省最新估值日）」；合并进来的区间外旧行不参与。
            if built_last != latest:
                raise SystemExit(f"[pools] 板块 {board} 重算末行 {built_last} != 区间末 {latest}："
                                 f"池没有按时更新")
        _guard_shrink(board, panel, limit=limit, allow_shrink=allow_shrink)
        path = pools_mod.save_base(board, panel, pools_mod.build_base_report(board, panel, limit=limit))
        out[board] = path
        print(f"[pools] {board}: {panel.shape[0]} 期 × {panel.shape[1]} 只"
              f"（每期 {int(sizes.min())}~{int(sizes.max())} 只）-> {path}", flush=True)
    print(f"[pools] 基础池重建完成，耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    return out


# --------------------------------------------------------------------------- #
# 二、说明（无入口函数）
# --------------------------------------------------------------------------- #
# `boards` 的逗号解析、`--benchmark` 分派、`--no-check` 映射与返回码都属入口层，
# 见 `scripts/fetch.py build`；进程内调用方（`data/refresh.py` 步骤表）直接调
# `build_boards(...)`。
# 基准池重跑（`--benchmark smallFreeCapLiq`）已迁到 `src/benchmark/custom/build.py::build_benchmark`
# （2026-11-03：基准指数口径与建池属中立层，不属数据层的板块池构建）。
