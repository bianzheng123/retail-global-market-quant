# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/fetch/ingest.py

ingest：**股票集合阶段的抓数入口（薄壳）**——两维计划的构建与执行都在
`equity_candidates/fetch/plan.py`，本模块只保留对外 API 与池步骤的兼容导出。

## 为什么拆出 `plan.py`（2026-11-13）

抓数被明确成两个正交维度：

| 维度 | 决定者 | 在 `plan.py` 里的字段 |
|---|---|---|
| 股票候选（横截面） | 策略候选池 `boards` | `markets` / `boards` / `codes` |
| 抓取属性（纵向） | 策略因子 `inputs` | `attrs`（`{数据集 id: 子集}`）+ `benches` |

原先 `ingest.plan()` 直接拼「数据层步骤 + 池步骤」，属性信息在
`data/requirements.py` 算完就丢（只要 ROE 也抓四张财务表）。现在：
**先 `build_plan()` 出计划（可打印 / 可落盘 / 可 gate）→ 再 `run_steps()` 执行**。

## 对外 API（签名与返回值保持不变）

    steps = equity_candidates.fetch.ingest.plan(boards=("cn_main", "cn_gem"))
    res   = equity_candidates.fetch.ingest.refresh(boards=("cn_main", "cn_gem"))

需要两维计划本身（线上链路 / `build --dry-run`）时用 `build_plan()`。

## 依赖方向

本模块 import `data.refresh`（步骤类型与执行器）与 `data.contract.board`（市场/板块口径），
这是**允许方向**（`equity_candidates → data`）。反向由 `scripts/smoke.py` 第 19 项机械禁止。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from data import refresh as data_refresh

from . import codes as codes_mod
from .plan import (
    ANCHOR_BEFORE,
    F_BUILD_POOLS,
    POOL_STEP_NAMES,
    WINDOW_UNSUPPORTED,
    FetchPlan,
    build_plan,
    pool_steps,
    print_plan as print_fetch_plan,
)

def plan(markets: Any=None, boards: Any=None, codes: Any=None, *,
         include_weekly: bool = False, weekly_only: bool = False,
         lazy_weekly: bool = False,
         needs: Optional[Iterable[str]] = None,
         window: Optional[Any] = None,
         attrs: Optional[Mapping[str, Mapping[str, Any]]] = None,
         benches: Optional[Sequence[str]] = None,
         live_codes: Optional[Iterable[str]] = None,
         online: bool = False,
         allow_universe: bool = False) -> List[data_refresh.Step]:
    """完整抓数步骤表（= `build_plan(...).steps`；参数语义见 `plan.build_plan`）。"""
    return list(build_plan(
        markets=markets, boards=boards, codes=codes, live_codes=live_codes,
        window=window, attrs=attrs, benches=benches, needs=needs,
        include_weekly=include_weekly, weekly_only=weekly_only, lazy_weekly=lazy_weekly,
        online=online, allow_universe=allow_universe,
    ).steps)


def refresh(markets: Any=None, boards: Any=None, codes: Any=None, *,
            include_weekly: bool = False, weekly_only: bool = False,
            lazy_weekly: bool = True,
            needs: Optional[Iterable[str]] = None,
            window: Optional[Any] = None,
            attrs: Optional[Mapping[str, Mapping[str, Any]]] = None,
            benches: Optional[Sequence[str]] = None,
            live_codes: Optional[Iterable[str]] = None,
            online: bool = False,
            allow_universe: bool = False,
            plan: Optional[FetchPlan] = None,
            on_step: Optional[Any] = None) -> Dict:
    """`build_plan()` + 执行；返回结构与 `data.refresh.refresh()` 一致。

    `plan=` 给定时**只执行该计划**，不再重算（「先 plan 后抓」的落地）——
    这正是线上链路与 `build --dry-run` 共用同一份计划的机制。

    线上每日链路（`predict.py` → `inference/s1_fetch.py`）与手工
    `scripts/fetch.py refresh|build` 都走这里——**这是唯一正式抓数入口**。
    """
    if plan is None:
        plan = build_plan(
            markets=markets, boards=boards, codes=codes, live_codes=live_codes,
            window=window, attrs=attrs, benches=benches, needs=needs,
            include_weekly=include_weekly, weekly_only=weekly_only,
            lazy_weekly=lazy_weekly, online=online, allow_universe=allow_universe,
        )
    dropped: List[str] = []
    if needs is not None:
        # 用**计划自己的两维参数**重建「不裁剪」版本，才能准确说出被裁了哪些步
        # （调用方传 plan= 时往往已没有原始 markets/boards/codes）。
        full = build_plan(
            markets=plan.markets or markets, boards=plan.boards or boards,
            codes=plan.codes or codes, live_codes=plan.live_codes or live_codes,
            window=plan.window if plan.window else window,
            attrs=plan.attrs or attrs, benches=plan.benches, needs=None,
            include_weekly=include_weekly, weekly_only=weekly_only,
            lazy_weekly=lazy_weekly, online=online, allow_universe=allow_universe,
        )
        dropped = [step_item.name for step_item in full.steps if step_item not in plan.steps]
    return data_refresh.run_steps(list(plan.steps), lazy_weekly=lazy_weekly,
                                  weekly_only=weekly_only, dropped=dropped,
                                  on_step=on_step)


def print_plan(steps: Sequence[data_refresh.Step]) -> None:
    """打印步骤表（复用数据层的渲染，保证两处格式一致）。"""
    data_refresh.print_plan(steps)


__all__ = ["ANCHOR_BEFORE", "F_BUILD_POOLS", "POOL_STEP_NAMES",
           "WINDOW_UNSUPPORTED", "FetchPlan", "build_plan", "plan",
           "pool_steps", "print_fetch_plan", "print_plan", "refresh"]
