# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/scope.py

scope：**数据层自身的抓数范围上界**（纯本地文件读取，不认识股票集合包）。

## 为什么有它（2026-11-11 用户决议）

`src/data/` 的职责只有三件事：下载更新 / 存储位置 / 新鲜度与一致性。**股票集合**
（基准池并集、线上策略代码并集、板块池派生名单）归 `src/equity_candidates/`，
`data/` 不得 import 它（含 `refresh.py` 步骤表里的模块字符串）。

于是采数脚本面临一个问题：调用方没传 `codes` 时，兜底抓什么？答案只能是
**数据层自己磁盘上就有的东西**，也就是本模块：

    self_upper_bound(market) = union_codes ∪ 清单代码（stock_list / us_stock_list / hk_stock_list）

- `meta/union_codes.parquet`：历史基准池并集（`scripts/fetch.py build` 重写）；
- `meta/stock_list.parquet`（cn）/ `us_stock_list.parquet` / `hk_stock_list.parquet`：
  交易所清单，含已退市代码。

**2026-11-15：不再有 `universe_<market>` 这一层。** 用户决议只要三层
「基础板块池 → 筛选后的池 → 候选股」，全市场名单作为第四份名单被删除；
兜底上界改由**交易所清单**承担（它本来就是清单，不是派生名单），
精确的「板块并集」由编排层用 `boards` 参数传入。

两者都只是**落盘文件**，读取不需要任何池口径。这是**兜底**而不是精确名单：
精确并集（基准池 ∪ 线上策略代码）由编排层 `equity_candidates.fetch.ingest` 算好后以
`codes=` 传入。兜底的原则是**宁可多抓，不可静默缩小范围**，并且每次兜底都要在日志里
打印口径来源——否则「某类票悄悄不更新」会表现为因子面板 NaN，事后极难定位。

历史教训（2026-11-07）：`fetch_fundamental` / `fetch_capital_flow` 只读静态 `union_codes`，
`data/fundamental/` 只覆盖 97.6% 活跃股——112 只当日有 K 线的票压根没有财务文件，
质量因子在池内缺失 11.7%。所以「兜底要宽」这件事是写进过事故报告的。
"""
from __future__ import annotations

import os
from typing import Tuple

from data.store import paths as config
from common.util.io import load_json

#: 市场 → 交易所清单路径（cn = tushare 股票清单 dict；us/hk = 富途清单列式记录）
_STOCK_LIST_OF = {"cn": config.STOCK_LIST, "us": config.US_STOCK_LIST,
                  "hk": config.HK_STOCK_LIST}


def market_codes(market: str = "cn") -> Tuple[str, ...]:
    """该市场交易所清单里的全部代码（含已退市）；清单缺失返回空元组。

    两种落盘形态都收：cn 是 `{ts_code: {...}}` 映射（取键）；
    us/hk 是列式记录 `{"ts_code": [...], ...}`。
    """
    market_name = str(market).strip().lower()
    path = _STOCK_LIST_OF.get(market_name)
    if not path or not os.path.exists(path):
        return ()
    loaded_data = load_json(path, None) or {}
    if isinstance(loaded_data, dict):
        cols = loaded_data.get("ts_code")
        if isinstance(cols, list):
            return tuple(sorted({str(stock_code) for stock_code in cols if str(stock_code or "").strip()}))
        return tuple(sorted({str(stock_code) for stock_code in loaded_data.keys()}))
    return ()


def union_codes() -> Tuple[str, ...]:
    """历史基准池并集（`meta/union_codes.parquet`）；缺失返回空元组。"""
    if not os.path.exists(config.UNION_CODES):
        return ()
    return tuple(sorted(str(stock_code) for stock_code in (load_json(config.UNION_CODES, []) or [])))


def self_upper_bound(market: str = "cn", *, verbose: bool = True) -> Tuple[str, ...]:
    """数据层自身的抓数上界 = `union_codes ∪ 清单代码`（去重升序）。

    只用于**调用方未显式传 codes** 的兜底；`verbose=True` 时打印口径来源与规模，
    让「今天抓了多少票、为什么是这个范围」在日志里可查（不允许静默兜底）。
    """
    listed = market_codes(market)
    # `union_codes` 是 A 股历史基准池并集；港美没有这个概念（各自清单快照即上界）。
    union = union_codes() if str(market).strip().lower() == "cn" else ()
    codes = sorted(set(listed) | set(union))
    if verbose:
        print(f"[scope] 未收到显式 codes，按数据层自身范围上界抓取"
              f"（market={market}：清单 {len(listed)} 只 ∪ union_codes {len(union)} 只"
              f" → {len(codes)} 只）", flush=True)
    return tuple(codes)


__all__ = ["self_upper_bound", "market_codes", "union_codes"]
