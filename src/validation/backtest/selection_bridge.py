# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md「策略契约与跨线接口」章 · 选股契约桥（`validation/` 不在锚点扫描域，用章名定位）

selection_bridge：**选股契约（`Selection`）→ 回测框架唯一输入（`BacktestInput`）的桥**。

## 为什么要有它

2026-11-20 用户决议：**策略实现只写一份**，回测与线上共用。策略侧只产出
`structs/strategy::Selection`（期次 → ((代码, 权重), …)），而回测引擎只吃
`BacktestInput`（`universe` + `weights`）。两者是同一件事的两种写法，转换必须只有一份实现，
否则「回测怎么读权重、线上怎么读权重」迟早两处各说一套。

本模块是**中立域**：只 import `structs/`（契约层）与 `validation/backtest/` 内部常量，
**不 import 任何策略包**（红线 3：validation 不能反向依赖策略层）。策略实例由调用方注入。

## 转换规则（三条，全部显式）

| `Selection` | → | `BacktestInput` |
|---|---|---|
| `dates[i]`（信号日，收盘出信号） | → | `universe[信号日] = 当期持仓代码`（**空元组 = 空仓期次，当天清仓**） |
| `holdings[信号日]`（代码 → 权重） | → | `weights[执行日] = {代码: 权重}`，执行日 = 信号日 + `EXEC_OFFSET[fill_at]` |
| 权重合计 < 1 | → | 原样保留（余额 = 现金，不自动补满） |

**执行日偏移只认 `EXEC_OFFSET`**（`backtest_spec.py` 的唯一定义处）：本模块不写第二份
「哪档是 +0、哪档是 +1」的分支——那是踩过的坑（成交价改了、执行日没改）。

## 明确不做

- 不定权（权重由策略给）、不做归因（池成员裁剪、缓冲带、停泊资金都在策略侧）
- 不填满仓（缺额留现金）；不猜 `fill_at`（缺省 `next_open`，写错直接报错并列出取值）
"""
from __future__ import annotations

import warnings
from typing import Iterable, Mapping, Sequence, Tuple

from structs.strategy.strategy import Selection
from validation.backtest.backtest_spec import EXEC_OFFSET
from validation.backtest.engine import BacktestInput

__all__ = ["exec_day_of", "selection_to_input"]

#: 相对权重合计允许的偏离（浮点噪声量级；超过就告警，提示「漏归一 / 或该用 stock_weight」）
_REL_TOL = 1e-3


def exec_day_of(signal_day: str, trade_days: Sequence[str], *,
                fill_at: str = "next_open") -> str:
    """信号日 → 执行日（`fill_at` 唯一决定偏移；越界返回空串 = 该期不成交）。

    越界（信号日在数据末端、没有下一交易日）返回空串，调用方据此**丢弃该期**——
    不是「顺延到最后一天」，那会把最后一根 K 线的信号变成隔了若干天的成交。
    """
    key = str(fill_at or "").strip()
    if key not in EXEC_OFFSET:
        raise SystemExit(f"[selection-bridge] fill_at={fill_at!r} 非法（可选 {sorted(EXEC_OFFSET)}）")
    day = str(signal_day or "").strip()
    if not day:
        return ""
    days = list(trade_days)
    try:
        pos = days.index(day)
    except ValueError:
        return ""
    target = pos + int(EXEC_OFFSET[key])
    return days[target] if 0 <= target < len(days) else ""


def selection_to_input(selection: Selection, *, trade_days: Sequence[str],
                       fill_at: str = "next_open") -> BacktestInput:
    """`Selection` → `BacktestInput`（回测框架的唯一入口）。

    `universe` 只写**期次当日**：非期次日不给键（= 不约束成分股），这是引擎的既有语义；
    期次日持仓为空则写空元组（= 当天清仓，`empty_target` 语义由 `BacktestSpec` 决定）。
    """
    if not isinstance(selection, Selection):
        raise SystemExit(f"[selection-bridge] 需要 Selection，收到 {type(selection).__name__}")
    if str(fill_at or "").strip() not in EXEC_OFFSET:
        # 先校验口径再看持仓：空持仓也要报错，否则「拼错档位」会被空仓期次静默吞掉
        raise SystemExit(f"[selection-bridge] fill_at={fill_at!r} 非法（可选 {sorted(EXEC_OFFSET)}）")
    gross_of = getattr(selection, "gross_of", None)
    universe: dict = {}
    weights: dict = {}
    days = list(trade_days)
    for day in selection.dates:
        rows = selection.holdings.get(day) or ()
        codes: Tuple[str, ...] = tuple(str(code) for code, _ in rows)
        universe[str(day)] = codes
        if not codes:
            continue
        # 口径守卫：`holdings` 必须是**持仓内相对权重**（Σ≈1）。若误传「占总资产」，
        # 这里能在桥上立刻拦下——否则会静默把仓位放大 N 倍（财报 1.5x 最典型）。
        rel_sum = sum(float(weight) for _, weight in rows)
        if rel_sum <= 0.0 or rel_sum > 1.5 + 1e-6:
            raise SystemExit(
                f"[selection-bridge] {day} 的持仓相对权重合计 = {rel_sum:.6f}，不符合"
                f"「持仓内相对权重（Σ≈1）」契约：\\n"
                f"  · 若这是「占总资产」权重，请改成相对权重并把总仓位写进 `Selection.stock_weight`")
        if abs(rel_sum - 1.0) > _REL_TOL:
            # 显著偏离 1：要么漏归一（打板线曾吐 0.30），要么人为留现金却没走 stock_weight。
            # 不硬失败（允许「未满仓的相对权重」），但必须留痕——否则仓位静默缩水。
            warnings.warn(f"[selection-bridge] {day} 相对权重合计 = {rel_sum:.4f}（应≈1）",
                          RuntimeWarning, stacklevel=2)
        gross = float(gross_of(day)) if callable(gross_of) else float(
            getattr(selection, "stock_weight", 1.0))
        if not gross >= 0.0:
            raise SystemExit(f"[selection-bridge] {day} 的 stock_weight={gross!r} 非法（应 ≥ 0）")
        exec_day = exec_day_of(day, days, fill_at=fill_at)
        if not exec_day:
            continue                       # 数据末端没有下一交易日 → 该期不成交
        # **唯一的「相对权重 × 总仓位」乘法点**（全仓 = 1.0，融资 > 1，空仓 = 0）
        weights[exec_day] = {str(code): float(weight) * gross for code, weight in rows}
    return BacktestInput(universe=universe, weights=weights)


def _norm_rows(rows: Iterable[Mapping]) -> Tuple[Tuple[str, float], ...]:  # pragma: no cover
    """内部工具：把 `[{"code":…, "weight":…}]` 归一成 `((code, w), …)`（给迁移期的一次性脚本用）。"""
    out = []
    for item in rows or ():
        code = str((item or {}).get("code") or "").strip()
        if code:
            out.append((code, float((item or {}).get("weight") or 0.0)))
    return tuple(out)
