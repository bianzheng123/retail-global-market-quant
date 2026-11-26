# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/index/strategy.py

strategy：**指数择时线的策略实现（唯一一份）**——回测与（未来的）线上共用。

## 它与另外三条线的差别

本线**不选股**：没有 `Selection`，只有一个「期次 → 目标仓位」的序列。因此它只实现
`structs/strategy::Strategy`（`params` / `fit` / `inference`），**不实现**
`StockSelectionStrategy`，也**不进 `predict/`**（没有每日选股信号，发布到 `predict/`
会在发现阶段被判非法）。

## 一份代码两个驱动器怎么成立

| 驱动器 | 怎么用 |
|---|---|
| 回测 | `train.py` → `run_index_config(yaml)` → 逐档择时 → 引擎撮合（本类 `inference()` 就是那次调用的入口） |
| 线上 | 目前**没有**（本线只做研究/回测）；将来若上线，只需给一个「只算最后一天」的视图 |

`fit()` 是空操作：本线的「拟合」只是把档位解析成 `IndexStudySpec`（确定性、无状态），
不需要预热样本；行情序列由 `study.run_index_strategy` 在 `inference()` 内部自己装。

## 明确不做

- 不选股、不产 `Selection`（没有候选域）
- 不抓数、不落盘、不渲染（分别属 `data/`、`inference/`、`report.py`）
"""
from __future__ import annotations

from typing import Any, Mapping

from structs.strategy.strategy import Strategy

from . import study

__all__ = ["IndexTimingStrategy"]


class IndexTimingStrategy(Strategy):
    """指数择时（PE 分位 / 双均线 / 波动目标…）· 一组档位 = 一个实例。"""

    name = "index"

    #: 步骤表（数据，不是方法）：解析档位 → 取行情 → 算信号 → 输出仓位序列
    STEPS = (
        (1, "spec", "解析择时档位"),
        (2, "series", "取标的行情与信号"),
        (3, "position", "档位 → 目标仓位序列"),
    )

    def __init__(self, config: Any, params: Mapping[str, Any], folder: Any = None) -> None:
        super().__init__(config, params, folder)
        self._yaml = str(config) if isinstance(config, str) else str(
            getattr(config, "yaml_path", "") or "")
        self._result: Any = None

    @property
    def params(self) -> Mapping[str, Any]:
        """本组参数的只读快照：档位清单（`strategy_timings.items` 的入参形态）。"""
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "IndexTimingStrategy":
        """空操作：本线没有需要拟合的状态（档位解析在 `inference()` 里一次完成）。"""
        return self

    def inference(self, sample: Any, view: Any) -> Any:
        """跑一次择时研究，返回该线的 summary（含逐档仓位与指标）。

        幂等：同一实例重复调用只跑一次（结果缓存在实例上）。
        """
        if self._result is None:
            if not self._yaml:
                raise SystemExit("[index] inference：缺 yaml 路径（构造时传 `train.yaml`）")
            self._result = study.run_index_config(self._yaml)
        return self._result

    @classmethod
    def of(cls, yaml_path: str, folder: Any = None) -> "IndexTimingStrategy":
        """按 `train.yaml` 造实例（`params` 取档位清单，读不到就给空表）。"""
        from common.util.io import load_yaml

        doc = load_yaml(yaml_path) or {}
        timings = (doc.get("strategy_timings") or {}).get("items") or []
        params = {"items": [dict(item) for item in timings]} or {"items": []}
        return cls(yaml_path, params, folder=folder)
