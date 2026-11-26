# -*- coding: utf-8 -*-
"""inference：**跨策略线的统一推理层（四步流程）**。

## 定位（与「中立层」相反方向，别搞混）

- **中立层**（`src/benchmark/` / `src/timings/` / `src/rendering/html/` / `src/common/factor_operator/`）：
  **不得 import 任何策略包**——它们被策略线调用，不认识策略。
- **本包是编排层**：允许 `inference → {equity_selection.multifactor, equity_selection.earnings_event, data, util, rendering, index}`，
  **反向禁止**（任何策略包不得 import `inference`）。机械守卫见 `scripts/smoke.py` 第 19 项。

本包**不含任何策略逻辑**：不重写选股、不重算因子、不改择时口径。它只负责「什么时候按什么顺序
调用谁」，并保证每条策略的失败互不传染。

## 四步流程与类归属（每个类只属于一步）

| 步骤 | 模块 | 类 / 函数 | 角色 |
|---|---|---|---|
| **1 抓数** | `s1_fetch.py` | `FetchRequest` | 第 1 步**输入**（由第 3 步的策略声明） |
| | | `FetchReport` / `fetch()` | 第 1 步**输出**（抓了几步 / 被裁哪些 / 失败） |
| **2 给数字** | `s2_data.py` | `DataContext` / `build_data_context()` | 第 2 步**输出 = 第 3 步输入**（只读、按 asof 截断） |
| **3 调策略** | `s3_strategy.py` | `StrategyRef` / `StrategyMeta` | 第 3 步**输入**（策略身份 / 自报元数据） |
| | | `WeightResult` / `run_strategy()` | 第 3 步**输出**（目标持仓 + 总仓位） |
| **4 收仓位** | `s4_position.py` | `StrategySignal` / `finalize()` | 第 4 步**输出**（两态 + 契约自检） |
| 跨步骤 | `contract.py` | `StrategySignal` / `Holding` | 唯一对外信号契约（行情不可用异常族在 `common/error/market.py`） |
| 装配 | `orchestrator.py` | `RunReport` / `run_daily_signals()` | 串四步 + 失败隔离（无落盘 / 无打印 / 无发信） |
| 历史对比 | `history.py` | `rebalance_change()` / `model_drift()` / `load_live_ic()` | **只读**归档与在线 IC 快照，供邮件/HTML 的对比与 IC 节 |
| 触发声明 | `trigger.py` | `Trigger` / `load()` / `render()` / `check_units()` | 读 `predict/trigger.yaml`（定时触发唯一真身）、渲染预览、与 `deploy/systemd/` 逐字段校验 |

**新增一条策略线 = 在策略包内写一个 `inference_api.py` + 在 `src/inference/registry.py`
的 `METHOD_IMPL` 加一行 + 把交付物发布到 `predict/<策略名>/predict.yaml`。**
（2026-11-13 起没有登记表：`predict/` 下目录即登记，删目录即下线。）

## 公开面

| 符号 | 用途 |
|---|---|
| `StrategySignal` / `Holding` | 统一信号契约（下游只认它） |
| `FetchRequest` / `FetchReport` | 第 1 步的输入 / 输出 |
| `DataContext` | 第 2 步的只读数据上下文 |
| `StrategyRef` / `StrategyMeta` / `WeightResult` | 第 3 步的输入 / 输出 |
| `discover` / `resolve_targets` / `resolve_default` / `Registry` | 今天跑哪几条策略 |
| `run_daily_signals` / `RunReport` | 跑一轮并拿到汇总（无副作用内核） |

用法（**唯一 CLI 是根 `predict.py`**；按历史日复现 / 只读预览见 `scripts/predict_replay.py`）：

```python
from inference import run_daily_signals
report = run_daily_signals(fetch=False)     # 核心：无落盘、无打印、不发信
for sig in report.signals:
    print(sig.strategy, sig.status, sig.asof, sig.n_holdings())
```
"""
from .contract import (
    SCHEMA_VERSION,
    STATUS_FAILED,
    STATUS_OK,
    STATUSES,
    Holding,
    StrategySignal,
    failed_signal,
    status_counts,
    validate_signal,
)
from .discover import Registry, discover, resolve_default, resolve_targets
from .orchestrator import RunReport, run_daily_signals
from .s1_fetch import FetchReport, FetchRequest
from .s2_data import DataContext, build_data_context
from .s3_strategy import StrategyMeta, StrategyRef, WeightResult

__all__ = [
    "SCHEMA_VERSION", "STATUSES", "STATUS_OK", "STATUS_FAILED",
    "Holding", "StrategySignal",
    "failed_signal", "status_counts", "validate_signal",
    "FetchRequest", "FetchReport",
    "DataContext", "build_data_context",
    "StrategyRef", "StrategyMeta", "WeightResult",
    "Registry", "discover", "resolve_targets", "resolve_default",
    "run_daily_signals", "RunReport",
]
