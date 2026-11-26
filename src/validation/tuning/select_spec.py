# -*- coding: utf-8 -*-
"""validation/tuning/select_spec：**定稿规则**（`strategy.select` 块）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/tuning/select_spec.py

`Tuning.pick` 读它，`RankPolicy` 由它派生。

| 字段 | 语义 |
|---|---|
| `min_excess` | 训练段超额年化门槛（相对 primary_benchmark，pp）；写数组 = 敏感性分析表 |
| `max_drawdown` | 训练段最大回撤下限（如 −0.40）；写数组 = 敏感性分析表 |
| `rank_by` | 定稿排序键：`sharpe` / `annual_return` / `calmar` … |
| `tie_break` | 同分时的有序次键序列（一个值，不是网格） |

写数组只做敏感性分析，**不并列交付**：交付永远是 `Tuning.pick` 选出的那一个。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from common.util.spec_base import SpecBlock


@dataclass(frozen=True)
class SelectSpec(SpecBlock):
    """`strategy.select`：定稿规则（第 ⑧ 步按它从回测网格里挑一行交付）。"""

    min_excess: Annotated[float | list[float] | None,
                          "训练段超额年化门槛（相对 primary_benchmark，pp）；写数组=敏感性分析表（不并列交付）"] = None
    max_drawdown: Annotated[float | list[float] | None, "训练段最大回撤下限（如 -0.40）；理由同上"] = None
    rank_by: Annotated[str | list[str] | None, "定稿排序键：sharpe / annual_return / calmar …"] = None
    tie_break: Annotated[list[str] | None, "同分时的有序次键序列（一个值，不是网格）"] = None
