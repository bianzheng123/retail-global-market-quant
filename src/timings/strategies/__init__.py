# -*- coding: utf-8 -*-
"""timings.strategies：**择时策略层**（一档策略 = 一个独立子目录，互不引用）。

> 纯声明包（只有清单与纪律、无过程），按 `smoke.py::_ANCHOR_SKIP` 惯例不设 `DOC-ANCHOR`；
> 策略层与注册表的文档小节在 `docs/03_策略研究/训练_指数择时.md` 第 10 节（`timings/registry.py` 与各策略文件）。

## 六档策略（配置键 ↔ 目录）

| 配置 `signal` | 目录 | 包装类 | 实现位置 |
|---|---|---|---|
| `composite` | `multifactor/` | `MultifactorTiming` | 共享信号层 `timings/s5_composite/signals.py` |
| `expr` | `rules/` | `RulesTiming` | 同上（`ExprSignal`）+ `timings/expr/` |
| `levels` | `levels/` | `LevelsTiming` | 同上 |
| `dual_ma` | `dual_ma/` | `DualMaTiming` | 同上 |
| `three_stage` | `three_stage/` | `ThreeStageTiming` | **本包内**（`ThreeStageSignal`，零复用） |
| `null` / `enabled: false` | `none/` | `NoTiming` | 本包内（满仓对照，零算法） |

配置键 → 类的唯一映射在 `timings/registry.py`；**本文件不做任何 re-export**
（否则 `import timings.strategies` 会把六档全部加载进来，破坏惰性装配）。

## 隔离纪律（硬约束，`scripts/smoke.py` 机械校验）

1. 任一策略**只准依赖共享层**：`timings/timing_signal.py`、`timings/registry.py`、
   `timings/config|factors|expr|gauge`、`timings/s1_candidates`~`timings/s7_report`、
   以及 `timings/asset.py` / `timings/block.py`；
2. 策略**之间零 import**：`timings.strategies.<A>` 不得 import `timings.strategies.<B>`（A ≠ B）；
3. 共享层**不得反向 import 本包**（含函数内延迟 import）——共享层要定位策略只能读
   `registry.py` 里的字符串数据，由 `importlib` 在调用期解析。

策略自身的**完整实现**若与其它档无复用价值，放本策略目录内（如 `three_stage/`）；
若已被多档共用（四个信号实现类），则留在共享信号层 `s5_composite/signals.py`，
本层只放 `TimingStrategy` 契约适配的薄包装类。
"""
