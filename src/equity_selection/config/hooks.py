# -*- coding: utf-8 -*-
"""hooks：**方法专属校验的注入点**（公共配置层只认这三个钩子，不认任何策略线）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR:equity_selection/config/hooks.py

## 为什么需要钩子（而不是公共层直接调三条线）

`equity_selection/config/` 是三条策略线共用的公共层，`scripts/smoke.py` 第 19 项禁止它
import 任何策略线（`multifactor` / `earnings_event` / `index`）——否则
`策略线 → config → 策略线` 成环，且「一份配置解释两次」的老问题会卷土重来。

但三条线确实有各自的语义校验与缺省值：

| 方法 | 专属校验 | 池解析 | 缺省值 |
|---|---|---|---|
| `multifactor` | `para.preprocess/single_filter/group_filter/composite` + 交付物写回字段 | `parse_pool_spec`（A 股缺 `filters` → 注入小市值低流动默认池，返回 `PoolSpec`） | 无（阈值另有真身） |
| `earnings_trend` | `para.events/rank/confirm/cash` + 止损/成本/折几何（依赖数据可用性，故在 `spec.validate` 里做） | 通用 `equity_candidates.parse_spec`（**不注入**：缺 `filters` = 无门槛） | `earnings_event/config_view.py::DEFAULTS` |
| `index` | `stock_candidates.collection` 白名单（`config/stock_candidates.py` + `index/study.py`） | 通用 `equity_candidates.parse_spec` | 无 |

因此公共 loader 只做「块拆分 + 字段可调性 + 择时档位 + 未知键」，其余通过本模块注入。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional


@dataclass(frozen=True)
class MethodHooks:
    """一个方法的完整配置适配包（由各策略线自备一份，传给 `load_train_spec`）。

    字段：

    · `expect_method`：本钩子服务的方法名。配置里 `strategy_equity_selection.method`
      与它不一致时**直接报错**（防止「用多因子入口跑财报配置」这类错配静默跑下去）；
      `None` = 不校验（通用入口/调试用）。
    · `defaults`：缺省配置树（按块深合并进原始 YAML，**合并发生在字段可调性校验之前**）。
      只有财报线需要（它依赖 `n_holdings=10` / `confirm.ma_window=50` 这类缺省）。
    · `parse_pool`：`(stock_candidates, where, method)` → 候选池对象（多因子返回 `PoolSpec`，
      其余返回 `equity_candidates.parse.candidate_fields.CandidatesSpec`）。缺省 = 通用解析、不注入。
    · `validate_para`：`(para, where, method)` → `strategy_equity_selection.para` 的
      **方法专属语义校验**。只在加载期能做的检查放这里；依赖数据可用性的检查
      留在各线的 `validate()`。`method` 传进来是为了让「通用入口」按方法分流
      （多因子适配层只在 `method == "multifactor"` 时做四步筛选校验）。
    """

    expect_method: Optional[str] = None
    defaults: Optional[Mapping[str, Any]] = None
    parse_pool: Optional[Callable[[Mapping[str, Any], str, str], Any]] = None
    validate_para: Optional[Callable[[Mapping[str, Any], str, str], None]] = None


#: 通用缺省钩子（不校验 method、不注入缺省、池走通用解析）
GENERIC = MethodHooks()


__all__ = ["MethodHooks", "GENERIC"]
