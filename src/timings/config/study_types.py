# -*- coding: utf-8 -*-
"""timings.config.study_types：择时研究 spec 的**类型与常量**（占位模块，2026-11-11）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR:timings/config/study_types.py

`timings.yaml` 预研配置整体下线后，研究 spec 的唯一实现搬到
`index/study.py::IndexStudySpec`（`method: index`）。本模块只保留：

* `MIN_TEST_DAYS` —— 单折测试窗最小交易日数（引擎 `s6_backtest/scan.py` 消费）；
* `TimingStudySpec` —— 引擎侧类型别名（**typing 用**，运行期只按属性访问）。

为什么还要留一个别名：`s6_backtest/scan.py` 的 6 个函数签名标注它，但引擎本身
不该 import `index/study.py`（`timings` 在 `backtest` 之下、`index.study` 在 `backtest`
之上，反向 import 会形成循环）。别名让签名可读、又不制造依赖。
"""
from __future__ import annotations

from typing import Any

#: 单折测试窗的最小交易日数（低于它跳过该折并告警：半个自然年的统计量是噪声）
MIN_TEST_DAYS = 120

#: 引擎侧的择时研究 spec 类型（实际实现 = `index.study.IndexStudySpec`）
TimingStudySpec = Any

__all__ = ["MIN_TEST_DAYS", "TimingStudySpec"]
