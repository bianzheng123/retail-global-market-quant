# -*- coding: utf-8 -*-
"""equity_selection：**权益选股策略层**（三条策略线并列，彼此零 import）。

## 三条线

| 子包 | 策略 | 配置入口 | 产物 |
|---|---|---|---|
| `equity_selection.multifactor` | 多因子截面选股（因子库 → 七步筛选 → 合成 → 回测 → 报告） | `train.yaml::strategy_equity_selection.method=multifactor` | `s6_backtest` / `s7_report` |
| `equity_selection.earnings_event` | 财报事件后价格确认（事件驱动，市场无关） | `method=earnings_trend` | 事件回测 + 每日信号 |
| `equity_selection.index` | 大盘 / 单指数买入持有 + 可选择时（**薄编排**：读配置 → 造资产 → 装因子 → 调 `timings.SingleAssetTiming` → 回测 → 报告） | `method=index` | 指数择时报告 |

## 两个公共子包（2026-11-12）

三条线的**输入契约**与**输出契约**各有一份共用实现，不要在策略线里再写第二份：

| 子包 | 回答什么问题 | 关键成员 |
|---|---|---|
| `equity_selection.config` | 「一份 `train.yaml` 怎么读成对象、缺省从哪来、方法专属字段怎么校验」 | `TrainSpec` / `load_train_spec` / `parse_config_blocks` / `grid_spec` / `MethodHooks` |
| `validation.experiment_folder` | 「一次运行的目录、配置快照、运行摘要落在哪」 | `RunPaths` / `resolve_run_paths` / `open_run` / `finish_run` / `RunSummary`（`result/metrics.json`） |

## 依赖方向（硬约束，`scripts/smoke.py` 第 19 项机械校验）

```
equity_selection.multifactor   ─┐
equity_selection.earnings_event├─→ config / io ─→ timings / benchmark / validation / common
equity_selection.index         ─┘
```

- 三条线**互不 import**（`multifactor` 与 `earnings_event` 之间零引用）；
- `config` / `io` 是三条线的**下层**：不得反向 import 任何策略线（否则成环、方法语义分叉成两套）；
  `io` 还不得 import `timings`（中立层不得反向依赖策略层）；
- 三条线都**不得**被 `common/` / `benchmark/` / `timings/` 反向 import；
- `timings` 不得 import `equity_selection.index`（否则形成 `timings → … → validation → timings` 环）。

## 入口

根 `train.py` 按配置分派到这里（`src/` 内零命令行入口，见红线 11）；本 `__init__` 不做 re-export。
"""
