# -*- coding: utf-8 -*-
"""benchmark：**对照基准（对照组）中立层** —— 官方指数 / 自建指数 / 运行时池的唯一入口。

## 定位（与 `src/timings/`、`src/rendering/html/`、`src/common/` 同级的中立层）

三条策略线各自 import 它，它**不 import 任何策略线**：

```
src/equity_selection/multifactor    ─┐
src/equity_selection/earnings_event ─┼─→  src/benchmark  ─→  data.store.paths（只取路径常量）+ common.util.io（parquet 读取）
src/equity_selection/index          ─┘         └─(自动补数)→ 既有取数入口（subprocess，不 import）
```

禁止依赖：`data.sources` / `validation.backtest` / `equity_selection.*` / `timings`。
**允许** import `equity_candidates`（2026-11-03 用户决议）：自建指数复用
`equity_candidates.pool_core.st_matrix`（ST 区间掩码）与 `equity_candidates.resolve.resolve_pool`
（口径守卫比对）——「中立层复用数据层的数据契约」。反向只有 `equity_candidates/resolve.py`
的几处**函数内延迟 import**（`_filters_tag` / `pool_label` 要识别默认池）。

## 定义在配置、算子在包内（2026-11-12 用户决议）

```
config/benchmark/official_index.yaml      # 所有官方指数的列表（hs300 / zz500 / zz1000 / zz2000 / spx）
config/benchmark/custom/<指数名>.yaml      # 每条自建指数一个文件（口径块 + 可选 etf 子块）
```

| 行为 | 目录 | 说明 |
|---|---|---|
| `official/` | 官方指数 | 怎么抓数（index_daily / 新浪）、**不提供成分**（`members()` 返回 `{}`） |
| `custom/` | 自建指数 + 模拟 ETF | 怎么定义（yaml）、怎么建池（整表掩码）、怎么守卫、怎么落盘、怎么派生 ETF |
| `runtime.py` | 运行时实验池 | 成分由调用方注入，不读盘 |
| `core.py` / `compute.py` / `datasource.py` / `fetch.py` | 算子 | 唯一类 + 收益算法 + 数据源声明 + 补数执行器 |
| `registry.py` | 装配 | 三类实例 → `INDEXES` + 派生表 + 查询接口 |

## 一个类 + 两个组合件（不使用继承）

```python
from benchmark import get, benchmark_choices, IndexContext

idx = get("smallFreeCapLiq")                          # 也支持 smallFreeCapLiqEtf / hs300 / zz2000 / spx / pool …
idx.family                                    # official / custom / custom_etf / runtime
idx.capabilities()                            # {close, frames, members, returns, nav, etf}
idx.spec()                                    # 数据怎么来 / 成分怎么来 / 收益怎么算
close, code = get("hs300").close(trade_days)  # 官方指数收盘价（缺数据自动补数后重试）
rets  = idx.returns(trade_days, start, IndexContext(pools=pools, ret_panel=ret_panel))
nav   = idx.nav(trade_days, start, ctx)       # 复利净值（唯一实现）
print(idx.describe(ctx))                      # 数据来源 + 成分来源 + 能力矩阵 + 覆盖率
```

* `Index`（`core.py`）——**唯一的一个类**，无 `abc`、无子类。
* `IndexDataSource`（`datasource.py`）——组合件①：声明**数据怎么获取**与**成分怎么来**
  （`kind` / `family` / `members_mode` / `interface` / `path_const` / `candidates` / `loader` / `fetcher` / `fetch_cmd`）。
* 计算函数（`compute.py`）——组合件②：`close_to_close` / `equal_weight_pool_returns` /
  `equal_weight_pool_etf_returns`（周调仓 + 逐项成本）/ `equal_weight_close_returns` / `aggregate_ohlcv`。
* 注册表（`registry.py`）——装配 + `BENCHMARK_KEYS` / `TIMING_*` / `BENCHMARK_POOLS` / 查询接口。
* 自建指数的重活（建池 / 守卫 / 落盘）在 `custom/` 下，**本 `__init__` 不导出**：
  注册表要轻，建池要重（读 60~80MB 宽表、跑整表 numpy），调用方一律显式
  `from benchmark.custom.build import build_benchmark`。

## 数据落盘与补数

数据文件与路径**唯一真身仍在数据层**（`src/data/store/paths.py` 的常量、`src/data/sources/` 的取数脚本）；
本包只引用不重定义。缺数据时 `returns()` / `close()` 会自动调**既有入口**补齐
（`scripts/fetch.py index` / `scripts/fetch.py build --benchmark <key>` / `scripts/fetch.py us-index`，
走 subprocess 以保住超时与「不在中立层 import 策略/数据源」两条约束），
可用 `allow_fetch=False` 或环境变量 `INDEX_AUTO_FETCH=0` 关闭。

## 新增一条基准（零 .py 改动）

* **官方指数**：`config/benchmark/official_index.yaml` 的 `indices:` 加一项
  （**参与规则写死**：每条自动进对照列表与择时列表，按 `market` 过滤到实验市场，顺序 = 列表序）。
  旧开关字段 `benchmark_pool` / `timing_order` 已于 2026-11-13 删除，写回即「未知键」报错。
* **自建指数**：新建 `config/benchmark/custom/<名>.yaml`（口径块 + 可选 `etf:` 子块）
  + `src/data/store/paths.py` 按 `<KEY>_POOLS` / `<KEY>_POOL_REPORT` / `<KEY>_ETF_POOLS` /
  `<KEY>_ETF_REPORT` 登记 4 个路径常量 + 台账登记数据集。

自检：`python test/benchmark/test_registry.py` / `test_benchmark_pools.py` / `test_proxy_ohlcv.py`
"""
from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../src
if _SRC not in sys.path:                                             # 支持 `import benchmark`
    sys.path.insert(0, _SRC)

from benchmark.returns import (  # noqa: E402,F401
    ETF_SIDE_COST, aggregate_ohlcv, close_to_close, equal_weight_close_returns,
    equal_weight_pool_etf_returns, equal_weight_pool_returns, etf_compute,
)
from benchmark.index import Index, IndexContext, proxy_ohlcv_frame  # noqa: E402,F401
from benchmark.data_source import IndexDataSource  # noqa: E402,F401
from benchmark.auto_fetch import FETCH_ENV  # noqa: E402,F401
from benchmark.registry import (  # noqa: E402,F401
    BENCHMARK_KEYS, BENCHMARK_POOLS, BENCH_INDEX_CANDIDATES, INDEXES, INDEX_BENCHMARKS,
    PRIMARY_BENCHMARK_DEFAULTS, TIMING_BENCHES, TIMING_BENCH_DEFAULT, TIMING_KEYS,
    TIMING_OHLCV_ALL, TIMING_OHLCV_KEYS,
    bench_close, bench_frames, bench_returns, benchmark_choices, benchmark_description,
    benchmark_keys, benchmark_label, get, primary_benchmark_default, resolve_primary_benchmark,
    canonical_timing_key, timing_bench_choices, timing_bench_label,
)

__all__ = [
    # 类与组合件
    "Index", "IndexContext", "IndexDataSource",
    # 查询
    "get", "bench_close", "bench_frames", "bench_returns", "benchmark_choices",
    "benchmark_description", "benchmark_keys", "benchmark_label",
    "primary_benchmark_default", "resolve_primary_benchmark",
    "canonical_timing_key", "timing_bench_choices", "timing_bench_label",
    # 注册表
    "INDEXES", "BENCHMARK_KEYS", "BENCHMARK_POOLS", "INDEX_BENCHMARKS", "PRIMARY_BENCHMARK_DEFAULTS",
    "TIMING_BENCHES", "TIMING_KEYS", "TIMING_OHLCV_KEYS", "TIMING_OHLCV_ALL", "TIMING_BENCH_DEFAULT",
    "BENCH_INDEX_CANDIDATES",
    # 纯计算（调用方复用同一口径；`close_to_close` 供择时链路直接用）
    "ETF_SIDE_COST", "close_to_close", "equal_weight_pool_returns",
    "equal_weight_pool_etf_returns", "etf_compute", "equal_weight_close_returns",
    "aggregate_ohlcv", "proxy_ohlcv_frame",
    "FETCH_ENV",
]
