# -*- coding: utf-8 -*-
"""equity_candidates.fetch：**抓取候选股所需的数据**。

三条职责：

  · `codes.py`  「该抓哪些票」的唯一口径（按市场/策略并集；线上策略代码只在这里函数内延迟 import）；
  · `plan.py`   **两维抓数计划**（范围 boards/codes × 属性 attrs）的唯一构建器；
  · `ingest.py` 把「全市场名单 / 基础板块池」两步拼进 `data.refresh` 的步骤表（薄壳转发 plan）。

⚠️ `plan` 是**子模块名**，本文件**故意不导出**同名函数——2026-11-13 踩过：
`from equity_candidates.fetch import plan` 拿到的是函数而不是模块，`plan.build_plan` 直接
AttributeError（线上链路会把它当「抓数异常」吞掉、继续用旧数据，极难发现）。
需要函数请用 `equity_candidates.fetch.ingest.plan(...)`。

本层允许 import `data.*` / `util.*`，**不得** import 任何策略包。
"""
from .codes import active_codes, fetch_codes  # noqa: F401
from .ingest import pool_steps, refresh  # noqa: F401

__all__ = ["active_codes", "fetch_codes", "pool_steps", "refresh"]
