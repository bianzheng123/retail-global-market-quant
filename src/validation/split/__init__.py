# -*- coding: utf-8 -*-
"""validation.split：数据集切分（对外入口 `DataSplitter`）+ 切分算法（`core`）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: validation/split/splitter.py

## 两层

| 文件 | 装什么 |
|---|---|
| `validation/split/core.py` | **算法**：`split_plan`（定权内部比例切分）/ `split_plan_by_months`（滚动折与终测，两段，自然月）/ `split_plan_by_years`（训练段内 CV 诊断，两段，自然年）/ `tail_holdout_plan`（训练段尾部留评估段），纯日期计算 |
| `validation/split/splitter.py` | **执行器** `DataSplitter`：读 `validation` 参数 → 编样本册 → 逐样本调 `Strategy.train()/inference()` → 落盘 |
"""
from validation.split.core import (  # noqa: F401
    SEGMENTS_2, SEGMENTS_3, WARMUP_IN_BLOCK, WARMUP_PREV_TAIL,
    day_partition, describe, parse_ratio, partition_names, plan_summary,
    split_counts, split_plan, split_plan_by_months, split_plan_by_years,
    tail_holdout_plan, year_partition,
)
from validation.split.splitter import (  # noqa: F401
    DEFAULT_SCHEMA, DataSplitter, SplitPlan, SplitResult,
)

__all__ = [
    # 算法（core）
    "parse_ratio", "partition_names", "split_counts", "year_partition", "day_partition",
    "split_plan", "split_plan_by_years", "split_plan_by_months", "tail_holdout_plan",
    "describe", "plan_summary",
    "WARMUP_IN_BLOCK", "WARMUP_PREV_TAIL", "SEGMENTS_2", "SEGMENTS_3",
    # 执行器
    "DEFAULT_SCHEMA", "DataSplitter", "SplitPlan", "SplitResult",
]
