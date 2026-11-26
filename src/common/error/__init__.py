# -*- coding: utf-8 -*-
"""common.error：**全仓报错的唯一家**。

## 为什么集中

① **可复用性**：行情不可用是**数据获取阶段**的语义（三条选股线 + 择时共用同一套行情装配），
   不是某条策略线的私有概念；放在 `common/` 里谁都能向上抛、谁都能接。
② **依赖方向合法**：`common/` 在依赖链最底层，策略包 import 它不产生反向依赖；
   编排层因此不必再用「按模块级名字嗅探异常类」这类妥协，一次 `isinstance` 就够。
③ **只有一个家**：不允许再出现「通用工具目录一套 + 某条线自己一套」的双份异常；
   新异常先问「属于哪个族」，没有族就先加族，不新起文件散放。

## 分工

| 文件 | 装什么 | 谁抛 |
|---|---|---|
| `errors.py` | `QuantError` + `ConfigError` / `FactorSpecError` / `DataContractError` | 配置解析、因子声明、数据契约 |
| `market.py` | `MarketDataUnavailable` + `PoolEmptyNoQuotes` / `MarketFeedNotReady` | 行情装配、线上数据前置检查 |

## 接口契约

本包不 re-export，
导入一律写全路径 `from common.error.errors import QuantError`。
"""

__all__: list[str] = []
