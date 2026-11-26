# -*- coding: utf-8 -*-
"""benchmark.official：**官方指数**（指数公司发布、按代码抓指数日线）。

> 子包 `__init__.py` 故意为空（不放 re-export）：`core.py` 要读官方日线、`official` 要用
> `core.Index`，包级副作用导出会形成 `core ↔ official` 循环。调用方一律直连叶子模块，
> 或走门面 `benchmark/__init__.py`。

| 模块 | 职责 |
|---|---|
| `spec.py` | 读 `config/benchmark/official_index.yaml` → `OfficialIndexSpec` 列表 + `make_index(spec)` 工厂 |
| `fetch.py` | 补数命令与 fetcher（`scripts/fetch.py index` / `us-index`，subprocess） |
| `indexes.py` | 由规格生成的 `Index` 实例（hs300 / zz500 / zz1000 / zz2000 / spx） |

**官方指数不提供成分**（2026-11-12 用户决议）：事实源只有指数日线，本项目不落盘、不重建成分；
`idx.members()` 返回 `{}`，`strict=True` 时报错说明原因。新增一条官方指数 = 在
`config/benchmark/official_index.yaml` 的 `indices:` 列表里加一项，**不改任何 .py**。
"""
