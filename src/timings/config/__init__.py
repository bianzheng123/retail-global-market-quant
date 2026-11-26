# -*- coding: utf-8 -*-
"""timings.config：择时的两类配置装载（与选股包 `config/` 层对应）。

* `params.py` —— **筛选阈值 + 框架常量**（真身根 `config/timings/gates.yaml`；`ANNUALIZE` /
  `min_periods_of` / `cartesian` 也在这里，避免 `factors → config → s1_candidates` 的循环）；
* `spec.py`   —— 研究 spec 的类型别名与常量（`MIN_TEST_DAYS`）；编排实现见 `index/study.py`。
* `sets.py`   —— 择时因子库的分组引用（`config/timings/sets.yaml`）。

**本文件不 re-export 任何符号**：调用方一律 `from timings.config.params import ...` /
`from timings.config.study_types import ...`。这一点是硬约束——`timings.factors.*` 会 import
`timings.config.params`，若本文件连带 import 上层模块，会形成
`factors → config → s1_candidates → factors` 的环。
"""
