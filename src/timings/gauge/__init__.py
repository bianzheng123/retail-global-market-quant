# -*- coding: utf-8 -*-
"""timings.gauge：**小微盘温度计**（只读看板）。

与 `timings.{multifactor,levels,dual_ma}` 的本质区别：那三个产出**仓位**（`{date: position}`），
本包只产出**状态读数**（`{date: 温度 0~100}`）——不接 `strategy_timings`、不进回测、不产生交易建议。

| 模块 | 职责 |
|---|---|
| `gauge.py`（文档锚点在这里） | 配置装载与校验、双载体装配、逐指标分位与温度、相对强弱、历史校准、产物落盘 |
| 入口 | `scripts/gauge.py`（`src/` 禁 CLI） |
| 阈值真身 | `config/timings/gauge.yaml` |
"""
from __future__ import annotations

from timings.gauge.gauge import (HOT_WHENS, LIGHTS, PRIVATE_NEEDS, SPEC_FILE, TargetSpec,
                                 build_temperature, calibrate, gauge_dir, load_spec,
                                 write_outputs)

__all__ = ["HOT_WHENS", "LIGHTS", "PRIVATE_NEEDS", "SPEC_FILE", "TargetSpec",
           "build_temperature", "calibrate", "gauge_dir", "load_spec", "write_outputs"]
