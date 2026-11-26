# -*- coding: utf-8 -*-
"""equity_selection.collect：**原始数据采集**（训练流程第一段）。

按 `stock_candidates` 的市场 / 板块 / 区间把原始数据抓齐（行情 / 元数据 / 财务 / 事件 / 指数 /
板池 / 收益宽表），不建因子面板；抓数异常一律 `log.warning` 后继续，收尾打一行汇总。
"""
from equity_selection.collect.raw_data_collector import (  # noqa: F401
    STRUCTURAL_STEPS, RawDataCollector,
)

__all__ = ["RawDataCollector", "STRUCTURAL_STEPS"]
