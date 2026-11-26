# -*- coding: utf-8 -*-
"""common：**全仓共享的中立基础层**（不依赖任何策略线、不依赖数据层）。

## 两个子包

| 子包 | 职责 | 依赖 |
|---|---|---|
| `common.util` | 参数装载（`params`）/ 跨域 IO（`io`）/ CUDA 运行时（`gpu`）/ 并行原语（`parallel`）/ 邮件（`mail`）/ 配置快照（`config_snapshot`）/ 缓存签名（`cache_key`）/ 异常族（`errors`）/ 策略方法名边界（`strategy_method`） | 只依赖标准库 + yaml + pandas + torch |
| `common.factor_operator` | 因子筛选算子（IC / 稳定性 / 换手 / 共线 / 增量 / 年折）+ Triton 热核 | 只依赖 `numpy` / `pandas` / `scipy` / `common.util` |

## 词表

`common/vocab.py`（纯标准库叶子模块）是因子库词表的唯一真身（数据集 / 频率 / 选股子类），
`common.factor_operator.dual_form` 与 `equity_selection.multifactor.factors.enums` 都直接 import 它。

## 依赖方向（硬约束）

```
equity_selection.* / benchmark / timings / data / inference / rendering / validation
        └──────────────→  common.util  ←──  common.factor_operator
```

`common/` **绝不** import 上述任何一层；反向依赖一旦出现即视为分层破坏。

## 为什么有这一层（2026-11-11 用户决议）

原来 `src/util` 与 `src/factor_operator` 平铺在 `src/` 根下，与四条策略线混在同一层，看不出
「谁是谁的基础设施」。收进 `common/` 后，`src/` 顶层只剩「基础层 / 中立层 / 策略层 / 数据层」
四类，`smoke.py` 第 19 项的层边界校验也因此能写成「策略线之间互不 import」的显式白名单。

本 `__init__` **不做任何 re-export**：`common` 只是命名空间，子包各自暴露自己的契约
（`from common.util import params`、`from common.factor_operator import ic_engine`）。
"""
