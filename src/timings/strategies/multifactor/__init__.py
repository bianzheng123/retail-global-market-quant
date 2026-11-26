# -*- coding: utf-8 -*-
"""timings.strategies.multifactor：择时的**因子合成档**（配置键 `composite` ↔ 目录 `multifactor`）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/multifactor/multifactor.py

| 文件 | 过程 |
|---|---|
| `single_filter_stage.py` | ③ 单因子筛选（IC / 稳定性 / 覆盖） |
| `group_filter_stage.py` | ④ 组筛选（共线 / 选取） |
| `composite_stage.py` | ⑤ 定权 + 合成（出 0~1 信号与仓位） |
| `multifactor.py` | `MultifactorTiming`：把 ③④⑤ 串成一档择时 |

`composite ↔ multifactor` 的别名只在 `timings/timing_spec.py::SIGNALS` 里写一次。
"""
from timings.strategies.multifactor.composite_stage import TimingCompositeConfig, TimingCompositeStage  # noqa: F401
from timings.strategies.multifactor.group_filter_stage import TimingGroupFilterConfig, TimingGroupFilterStage  # noqa: F401
from timings.strategies.multifactor.multifactor import MultifactorTiming  # noqa: F401
from timings.strategies.multifactor.single_filter_stage import (  # noqa: F401
    TimingSingleFilterConfig,
    TimingSingleFilterStage,
)

__all__ = ["MultifactorTiming", "TimingCompositeConfig", "TimingCompositeStage",
           "TimingSingleFilterConfig", "TimingSingleFilterStage",
           "TimingGroupFilterConfig", "TimingGroupFilterStage"]
