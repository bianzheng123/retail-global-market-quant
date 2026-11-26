# -*- coding: utf-8 -*-
"""benchmark.official.index_instances：官方指数的 **Index 实例**（全部由配置生成）。

📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: benchmark/official/index_instances.py

本模块**不含任何指数定义**：`key` / `label` / `market` / `codes` 在
`config/benchmark/official_index.yaml`；数据契约（`path_const` / `path_template` /
`interface` / `fetch_cmd`）与逐指数备注（`note`）在 `index_spec.py::MARKET_DATA` / `::NOTES`
按 `market` 派生。本模块只负责把规格装配成实例并做一次集合自检。

## 官方指数怎么抓数据、怎么拿成分

| 问题 | 答案 |
|---|---|
| 数据从哪来 | A 股：tushare `index_daily` → `data/kline/ashare_daily_index/{ts_code}.parquet`（每日链路 `data/refresh.py` 的 `index` 步）；美股：新浪 → `data/kline/us_daily_index/{code}.parquet` |
| 手工补数 | `python scripts/fetch.py index --task daily --codes <ts_code>` / `python scripts/fetch.py us-index --codes spx`（存在即跳过） |
| 成分股怎么来 | **本层不提供**（2026-11-12 用户决议）：官方指数的事实源只有指数日线，本项目不落盘、不重建成分。`idx.members()` 返回 `{}`；`strict=True` 报错说明原因 |
| 收益口径 | 收盘到收盘（`compute_official`），与迁移前逐日一致 |
| 沪深300 的坑 | 本机 tushare 抓的是深交所镜像 `399300.SZ`；yaml 的 `codes` 写两个，按顺序探测 |
| yaml 里不写的字段 | `path_const` / `path_template` / `interface` / `note` / `fetch_cmd` 由 `index_spec.py::MARKET_DATA`（+ `NOTES`）按 `market` 派生，写回即「未知键」 |

## 新增一条官方指数

1. 在 `config/benchmark/official_index.yaml` 的 `indices:` 加一行
   `{key, label, market, codes}`——**参与规则写死**：每条自动进对照列表与择时列表
   （按 `market` 过滤、顺序 = 列表序）；`codes` 写**指数日线代码**（不是成分股，多写按序探测）；
2. 换一个**没见过的市场**才需要：`index_spec.py::MARKET_DATA` 加该市场的路径常量 /
   文件名模板 / 接口 / 补数命令，`src/data/store/paths.py` 加路径常量，
   并在 `docs/01_运维/数据_数据集清单_目录级.md` 登记数据集。
→ 已知市场（cn / us）加指数**不改任何 .py**。
"""
from __future__ import annotations

from typing import Dict

from benchmark.index import Index
from benchmark.official.index_spec import indexes as _build, load_specs


def _validate(instances: Dict[str, Index]) -> Dict[str, Index]:
    """集合自检：yaml 里的 key 全部造出实例、无重复、实例 key 与规格一致。"""
    specs = load_specs()
    if set(instances) != {spec_item.key for spec_item in specs}:
        raise SystemExit(
            f"[benchmark.official] 规格与实例集合不一致："
            f"规格 {sorted(spec_item.key for spec_item in specs)} vs 实例 {sorted(instances)}")
    for spec_item in specs:
        instance = instances[spec_item.key]
        if instance.key != spec_item.key or instance.label != spec_item.label:
            raise SystemExit(f"[benchmark.official] {spec_item.key} 的实例与规格不一致")
    return instances


#: 官方指数实例 `{key: Index}`（顺序 = `official_index.yaml` 列表顺序）
OFFICIAL_INDEXES: Dict[str, Index] = _validate(_build())

__all__ = ["OFFICIAL_INDEXES"]
