# -*- coding: utf-8 -*-
"""equity_candidates：**股票集合的唯一封装**（声明解析 + 抓数 + 成分股；策略无关）。

2026-11-15 用户决议：原 `equity_candidates_pool` 整体并入本包（**一个扁平包、一个入口对象、三个动作**）：

    from equity_candidates import EquityCandidates

    c = EquityCandidates()
    spec = c.parser.parse(yaml["stock_candidates"], where="train.yaml")   # ① 声明解析
    plan = c.fetch(boards=("cn_main", "cn_gem"), dry_run=True)            # ② 抓数（只出计划）
    c.fetch(plan=plan)                                                   # ② 抓数（执行）
    pool = c.members(spec)                                               # ③ 找成分股（全段）
    today = c.members(spec, "20260105")                                  # ③ 找成分股（当日）

**不做越界守卫**：策略只拿得到 `members()` 给的**当期**名单，看不到上一期成分股；
「选出来的票是否都在当日候选域内」由策略层自己的断言负责
（`equity_selection.guard.require_within_scope`），见 `docs/03_策略研究/训练_建池与数据体检.md` 第 3 节。

模块地图（**除两个入口类外都是实现细节**，包内可互调、包外按需 import）：

| 模块 | 职责 |
|---|---|
| `equity_candidates.py` | `EquityCandidates`（入口）+ `EquityCandidatesParser`（解析）+ `PoolConfig` + `SignalBlocked` |
| `parse/` | `candidate_fields`（`CandidatesSpec` 字段解析）/ `filters`（门槛归一与文案）/ `topk` / `window`（`PoolWindow`）/ `emit`（回写 YAML 块） |
| `fetch/` | `codes`（抓数名单并集）/ `plan`（两维抓数计划 + 步骤表）/ `ingest`（计划 → 执行） |
| `pool_core.py` | `PoolRule` / `st_matrix` / `select_day` / `build_series`：建池**纯计算**（零 IO） |
| `resolve.py` | 基础板块池 IO + 实验池逐日解析 + 门槛施加 + universe 读取 + 池标识 |
| `boards.py` | `build_boards`：基础板块池落盘（三市场同一实现） |
| `universe.py` | `board_universe`：**给定板块的成员并集**（写入范围 / 面板列轴 / 抓数上界；2026-11-15 起不再有全市场名单） |
| `build.py` | `build_pool`：声明 → `CandidatePool` + 市值口径元信息；`snapshot_mv` |
| `pool_types.py` | `CandidatePool`：策略侧唯一可见的容器（`codes` / `by_day` / `members` / `meta`） |
| `pool_spec.py` | `PoolSpec` / `StockCandidatesSpec` / `PoolFilterSpec`：池的定义三件套 |
| `pool_guard.py` | 池最小成员守卫的**阶梯内核**（成员不足时逐级放宽 `filters`，建池内部用） |

**分层约束**（`scripts/smoke.py` 第 19 项机械校验）：

- 本包可 import `data.*` / `common.*`；
- **不得** import 任何策略包 / `timings` / `inference` / `validation` / `equity_selection`；
  `benchmark` 只允许 `resolve.py` **函数内延迟 import**（`benchmark/custom/*` 顶层 import 本包取池口径）；
- **反向禁止**：`data/` 不得 import 本包（只允许 `data/requirements.py` 函数内 import
  `equity_candidates.parse`）——抓数名单由编排层算好后以 `codes=` 传给采数脚本。

目录锚点见 `docs/03_策略研究/训练_建池与数据体检.md` 第 3 节（`DOC-ANCHOR: equity_candidates/<模块>.py`）。
"""
from __future__ import annotations

from .equity_candidates import (
    EquityCandidates,
    EquityCandidatesParser,
    PoolConfig,
    SignalBlocked,
)
from .fetch.plan import FetchPlan
from .parse.candidate_fields import CandidatesSpec
from .parse.window import PoolWindow
from .pool_core import PoolRule
from .pool_spec import PoolFilterSpec, PoolSpec, StockCandidatesSpec
from .pool_types import CandidatePool

__all__ = [
    "EquityCandidates",
    "EquityCandidatesParser",
    "PoolConfig",
    "SignalBlocked",
    "FetchPlan",
    "CandidatesSpec",
    "PoolWindow",
    "PoolRule",
    "PoolFilterSpec",
    "PoolSpec",
    "StockCandidatesSpec",
    "CandidatePool",
]
