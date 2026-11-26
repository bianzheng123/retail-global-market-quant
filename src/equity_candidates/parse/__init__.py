# -*- coding: utf-8 -*-
"""equity_candidates.parse：**候选股配置的唯一解析层**（零 IO、零策略知识）。

对外只暴露三件事：

  · `parse_spec(cfg, *, where, default_start)` —— `stock_candidates` 块 → `CandidatesSpec`
    （未知键硬报错、板块短名归一、filters 单位换算、topk 校验）；
  · `CandidatesSpec` / `SPEC_KEYS` / `describe` —— 契约与展示；
  · （阶段 B 新增）`window_of(cfg)` —— 市场/板块/起止日 的唯一解析，供 `data.requirements`
    与 `equity_selection.multifactor.data_scope` 注入使用。

本层只依赖 `data.contract.board` 与 `common.util`，**不读盘、不 import 任何策略包**。
"""
from .topk import TOP_K_KEYS, TOP_K_ORDERS, parse_topk, topk_text  # noqa: F401
from .window import PoolWindow, window_of  # noqa: F401
from .candidate_fields import (  # noqa: F401
    SPEC_KEYS,
    CandidatesSpec,
    describe,
    parse_spec,
)

__all__ = [
    "CandidatesSpec",
    "PoolWindow",
    "SPEC_KEYS",
    "describe",
    "TOP_K_KEYS",
    "TOP_K_ORDERS",
    "parse_spec",
    "parse_topk",
    "topk_text",
    "window_of",
]
