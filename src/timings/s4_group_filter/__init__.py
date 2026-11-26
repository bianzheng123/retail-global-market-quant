# -*- coding: utf-8 -*-
"""timings.s4_group_filter：**组合筛查（⑤共线 / ⑥增量 FMB）+ 六步漏斗汇总**。

`collinearity.py` / `fama_macbeth_filter.py` 直接调中立层 `common.factor_operator`；
`group_filtering.py::apply_group_filter` 接 s3 的产物跑后两步，`describe_funnel` 是漏斗展示语义。
**2026-11-16：原 ⑦「折外确认」（`confirm.py`）整步删除**（与选股侧同步）。
**本文件不 re-export 任何符号**：调用方直接 import 上面的具体模块。
"""
