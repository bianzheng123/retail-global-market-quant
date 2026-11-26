# -*- coding: utf-8 -*-
"""equity_selection.config：**三条策略线共用的配置契约**（`train.yaml` → `TrainSpec`）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR:equity_selection/config/__init__.py

## 一句话

同一份 `train.yaml`（`name` / `out` + 6 个块）在三条线上只解释一次：
`load_train_spec()` 负责读入、旧写法护栏、字段可调性、择时档位、候选池解析；
`TrainSpec` 是唯一的配置对象；方法专属语义校验与缺省值通过 `MethodHooks` 注入。

## 模块

| 模块 | 职责 |
|---|---|
| `config_contract.py` | `TrainSpec` + 6 个顶层块 + 全部子块 + `PoolSpec`（配置侧唯一类） |
| `train_loader.py` | `load_train_spec` / `parse_config_blocks` / `apply_overrides`（唯一解析入口） |
| `grid_spec.py` | 字段可调性唯一真身（`scalar` / `set` / `fixed`，谁能写数组） |
| `hooks.py` | `MethodHooks`：方法专属校验 / 池解析 / 缺省树 / 旧键护栏 |

## 依赖边界（`scripts/smoke.py` 第 19 项机械校验）

允许：`common` / `data` / `equity_candidates` / `validation` / `timings.block` / `benchmark`。
**禁止**：import 任何策略线（`equity_selection.multifactor` / `.earnings_event` / `.index`）——
否则「公共层 → 策略线 → 公共层」成环，且方法语义又会分叉成两套。

用法：

```python
from equity_selection.config import load_train_spec, MethodHooks

spec = load_train_spec("experiment/<实验>/train.yaml")            # 通用
spec = load_train_spec(path, hooks=MethodHooks(expect_method="index"))
```
"""
from equity_selection.config.hooks import GENERIC, MethodHooks
from equity_selection.config.train_loader import (
    apply_overrides, load_train_spec, load_yaml, parse_config_blocks,
)
from equity_selection.config.config_contract import (
    TRAIN_BLOCK_SPECS, TrainSpec, PoolSpec,
)

__all__ = [
    "TrainSpec", "PoolSpec", "TRAIN_BLOCK_SPECS",
    "load_train_spec", "parse_config_blocks", "apply_overrides", "load_yaml",
    "MethodHooks", "GENERIC",
]
