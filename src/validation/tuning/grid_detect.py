# -*- coding: utf-8 -*-
"""validation/tuning/grid_detect：**参数网格判定**（纯判定，不认识任何策略配置）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/tuning/grid_detect.py

一份配置的参数字典是「一组值」还是「参数网格」，只由本模块回答：`is_grid(...)` 为 True
即需要管理器展开多组候选（逐组拟合 / 逐组评估 / 定稿）。

## 两条判据（先精确、再兜底；两者是「或」而非 if/else）

1. **精确**：调用方注入 `expand`（配置侧 `grid_spec.expand_block`）——按字段注册表展开后
   组数 > 1 即网格。本模块不认识 `grid_spec`，只认「`(块参数 dict, 块名) → 配置列表`」这个形状。
2. **兜底**：块里出现「标量列表」（`list_fields` 之外的列表）即视为网格维。`list_fields`
   是**集合 / 有序序列**语义的键名（真身 `equity_selection/config/grid_spec.py::GRID_LIST_FIELDS`）。

两个参数都由调用方注入，因此本模块**不 import 任何策略包**，也不持有策略语义。

## 为什么先精确、又不早退

`expand` 成功但只展开出 1 组时**不返回 False**：块里可能还有 `expand` 不认识的键
（未登记 / 动态键 → 抛给下面的兜底判定）。提前返回 False 会让这类块漏判成「一组参数」。

## 明确不做什么

不造策略对象（`TrainSpec.resolve_strategy` / `resolve_manager` 是调用方的事）、不读行情、
不拟合、不回测、不定稿。`expand` 的失败（未登记字段 / 配置写错）在这里被吞掉并转交兜底判定，
真正的错误由随后的配置解析报出——判定阶段不抢错误信息。
"""
from __future__ import annotations

from typing import Any, Callable, Collection, Mapping

#: `expand` 的形状：`(块参数 dict, 块名) → 展开后的配置列表`
Expander = Callable[[dict, str], list]


def is_grid(blocks: Mapping[str, Any], *, expand: Expander | None = None,
            list_fields: Collection[str] = ()) -> bool:
    """该域的参数字典是否为「参数网格」。

    参数
    ----
    blocks
        `{完整块路径: 块参数 dict}`（调用方从自己的配置对象取，例如
        `TrainSpec.param_blocks("stock_selection")`）。键必须是 `expand` 认识的**完整块路径**
        （`strategy_equity_selection.para.single_filter`），短名会让精确判定查不到字段。
    expand
        可选精确展开器（`grid_spec.expand_block`）。`None` = 只做兜底判定。
    list_fields
        「本身是集合 / 有序序列」的键名，兜底判定时跳过（不当成网格维）。

    返回
    ----
    True = 出现数组（需要管理器展开多组候选）；False = 一组参数（直接造策略对象）。
    """
    if not blocks:
        return False
    if expand is not None:
        for name, block_cfg in blocks.items():
            if not isinstance(block_cfg, dict) or not block_cfg:
                continue
            try:
                if len(expand(dict(block_cfg), str(name))) > 1:
                    return True
            except (SystemExit, KeyError, ValueError):
                continue                       # 未登记 / 含动态键 → 交给下面的兜底判定
    return any(_has_grid_list(block_cfg, list_fields) for block_cfg in blocks.values())


def _has_grid_list(block_cfg: Any, list_fields: Collection[str] = ()) -> bool:
    """兜底判定：参数里出现「标量列表」即为网格维（`list_fields` 指定的集合语义键除外）。

    `neutralize` 这类布尔子映射（`{size: bool, industry: bool}`）递归进去只见到布尔标量，
    天然不命中下面的「标量列表」判定。
    """
    if not isinstance(block_cfg, dict):
        return False
    excluded = set(list_fields or ())
    for key, grid_value in block_cfg.items():
        if key in excluded:
            continue
        if isinstance(grid_value, (list, tuple)) and grid_value and all(
                not isinstance(item, (dict, list, tuple)) for item in grid_value):
            return True
        if isinstance(grid_value, dict) and _has_grid_list(grid_value, list_fields):
            return True
    return False


__all__ = ["Expander", "is_grid"]
