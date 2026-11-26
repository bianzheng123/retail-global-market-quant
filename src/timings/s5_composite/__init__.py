# -*- coding: utf-8 -*-
"""timings.s5_composite：**定权 → 合成 → 仓位**（对应选股 s5，2026-11-11 起吸收原 s6_timing）。

| 文件 | 职责 |
|---|---|
| `weights.py` | 三档权重（equal / fixed / max_icir，只在训练窗学） |
| `variants.py` | 择时档位原语（`expand_timings` / `timing_position`，选股与择时研究共用） |
| `pool_screen.py` | 择时因子池的**训练窗内**七步筛选 → 冻结成 `params.factors` |
| `rule_learn.py` | 多档位布尔规则学习器（训练窗内逐折调用） |
| `signals.py` | 信号落地：`CompositeTiming` / `LevelsTiming` / 注册表 / **唯一一次 `shift(1)`** |
| `rules.py` | 仓位映射：buckets 分档 / sigmoid / linear |
| `levels.py` | 多档位仓位表 + 最小持有期（换手刹车） |
| `expr.py` | 布尔表达式内核（与/或/非 + 阈值化，`levels` 的唯一求值实现） |
| `plan.py` | 方案 → 仓位（`Data` / `Plan` / `learn_signal` / `apply_positions` / `baseline_plan`） |

**本文件不 re-export 任何符号**：调用方直接 import 上面的具体模块。
"""
