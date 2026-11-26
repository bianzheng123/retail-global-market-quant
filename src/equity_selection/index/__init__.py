# -*- coding: utf-8 -*-
"""equity_selection.index：`method: index`（单一指数/大盘买入持有 + 可选择时）**薄编排层**。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: equity_selection/index/study.py

## 这一层有多薄

```
train.yaml ──(from_train_spec：校验 + 翻译成 IndexStudySpec)──→ timings.SingleAssetTiming(...).run()
                                                                      │
                                            benchmark/（指数怎么造）  ←──┤
                                            timings/（七步怎么择时）  ←──┘
```

本包**只有一个模块** `study.py`，内容 = 配置解析 + 一次转调；建指数在 `src/benchmark/`，
七步算法在 `src/timings/`。这里再出现算法就是分层退化的信号。

## 对外契约

* `run_index_config(yaml_path) -> dict`：根 `train.py` 的唯一转调入口；
* `run_index_strategy(spec, yaml_path) -> dict`：已拿到 `TrainSpec` 时用这个；
* `IndexStrategy` / `IndexParaSpec`：**策略对象**（`method: index` 的正式实现，`index/index.py`）；
* `from_train_spec(spec, yaml_path) -> IndexStudySpec`：配置 → 策略专有字段（供测试与调试）。

**惰性导出**：`study.py` 依赖 `equity_selection.config.train_loader`，而配置侧要 import 本包的
`IndexParaSpec`——用 `__getattr__` 延迟到首次访问，避免 `config_contract ⇄ index` 环形导入。
"""

from typing import Any

__all__ = ["STEPS", "STAGES", "MIN_TEST_DAYS", "IndexStudySpec", "IndexStrategy", "IndexParaSpec",
           "from_train_spec", "run_index_config", "run_index_strategy"]

_LAZY = {
    "STEPS": "equity_selection.index.study",
    "STAGES": "equity_selection.index.study",
    "MIN_TEST_DAYS": "equity_selection.index.study",
    "IndexStudySpec": "equity_selection.index.study",
    "from_train_spec": "equity_selection.index.study",
    "run_index_config": "equity_selection.index.study",
    "run_index_strategy": "equity_selection.index.study",
    "IndexStrategy": "equity_selection.index.index",
    "IndexParaSpec": "equity_selection.index.index",
}


def __getattr__(name: str) -> Any:
    """惰性导入（PEP 562）：`index/__init__` 不再在导入期拉起 `study.py`。"""
    import importlib

    mod_path = _LAZY.get(name)
    if mod_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(mod_path), name)


def __dir__() -> list:
    return sorted(__all__)
