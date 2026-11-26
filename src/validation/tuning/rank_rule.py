# -*- coding: utf-8 -*-
"""validation.tuning.rank_rule：**选档规则的取值域真身**（评估/回测/预研共用，不读盘、不 import 策略包）。

「按什么排序挑出最好的一组」在两处用到：

| 消费方 | 用途 |
|---|---|
| `equity_selection/multifactor/s6_backtest/run_backtest.py` | 回测网格的定稿判定（`strategy.select.rank_by` / `tie_break`） |
| `timings`（指数择时预研） | 逐折在训练窗里选择时方案（`strategy.select` 同名同义） |

两边必须用同一份取值域，否则「预研配置能跑的 rank_by，主配置不认」——
2026-11-04 把 `RANK_KEYS` / `DEFAULT_TIE_BREAK` 从 s7 上提到这里，`s6_backtest/run_backtest.py`
仍以原名导出（`scripts/check_train_template.py` 等既有引用零改动）。

**为什么四个键**：全部来自 `validation.metrics` / `timings.evaluate.nav_stats` 都算得出的列，
且都是「越大越好」（回撤是负数，越大 = 越浅）。`max_drawdown` 是**门槛**不是排序键。

## 与 `tuning/select.py::RANK_KEYS` 的区别（**禁止合并**）

| 模块 | 键数 | 语义 |
|---|---|---|
| **本模块** `RANK_KEYS` | 4（`sharpe/annual_return/calmar/total_return`） | **网格定稿**排序白名单：只能按「越大越好」的收益风险指标排 |
| `tuning/select.py` `RANK_KEYS` | 6（多 `max_drawdown/annual_vol`） | **候选空间**排序指标：选参时允许按回撤/波动排（越小越好由策略侧取负） |

合并会让 `max_drawdown` 静默变成合法的「定稿排序键」，等于把「回撤是门槛」这条口径悄悄放宽
（2026-11-11 用户决议按此拆开）。同名不同义，靠模块路径区分：
本模块 `validation.tuning.rank_rule`，另一个 `validation.tuning.select`。

历史：2026-11-11 由 `backtest/select.py` 迁入（回测归 `validation` 时，选档规则属选参域）。
"""
from __future__ import annotations

from typing import Tuple

#: 允许作为「定稿排序键」的绩效列（白名单，防止 YAML 写错列名静默排出 NaN）
RANK_KEYS = ("sharpe", "annual_return", "calmar", "total_return")

#: 并列时的次级排序键（缺省）
DEFAULT_TIE_BREAK = ("calmar", "annual_return")


def parse_rank_rule(select_cfg: dict, default_rank: str = "sharpe",
                    where: str = "select") -> Tuple[str, list]:
    """解析「排序键 + 次级排序键」，返回 `(rank_by, tie_break)`；非法值直接报错。

    口径：`rank_by` 缺省 `default_rank`；`tie_break` 缺省 `DEFAULT_TIE_BREAK`，
    写 `null` = 不要次级键；`rank_by` 自身会从 `tie_break` 里剔除（避免重复排序键）。
    """
    select_cfg = dict(select_cfg or {})
    rank_by = str(select_cfg.get("rank_by", default_rank))
    if rank_by not in RANK_KEYS:
        raise SystemExit(
            f"[backtest] {where}.rank_by 非法：{rank_by!r}，可选 {list(RANK_KEYS)}")

    raw_tb = select_cfg.get("tie_break", list(DEFAULT_TIE_BREAK))
    if raw_tb is None:
        raw_tb = []
    tie_break = [str(item) for item in (raw_tb if isinstance(raw_tb, (list, tuple)) else [raw_tb])]
    bad = [item for item in tie_break if item not in RANK_KEYS]
    if bad:
        raise SystemExit(
            f"[backtest] {where}.tie_break 含非法列 {bad}，可选 {list(RANK_KEYS)}")
    return rank_by, [item for item in tie_break if item != rank_by]


__all__ = ["DEFAULT_TIE_BREAK", "RANK_KEYS", "parse_rank_rule"]
