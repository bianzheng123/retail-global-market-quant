# -*- coding: utf-8 -*-
"""data/sources/sources：**取数统一入口**（数据集 → 源 + 模式 → 结果）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/sources.py

三件事各归其位：
登记表 `dataset_registry`（哪个数据集由哪个源的哪个函数抓）、
模式门面 `modes`（增量 / 存量 / 懒抓）、横切守卫 `guard`（锁 / 时段 / 退市 / 冷却）。
本类只把三者接起来，**不再另立一份清单**。
"""
from __future__ import annotations

from typing import Any

from data.sources import dataset_registry as registry
from data.sources import modes
from data.sources.fetch_contract import FetchResult
from data.sources.source_base import FetchOutcome, FetchRequest


class Sources:
    """数据源登记表：**哪个数据集由哪个源的哪个函数抓，按哪种模式抓**。

    职责
    ----
    ① 解析：「数据集 id / 登记 key」→ 源 + 模块 + 入口（→ `dataset_registry.entry`）
    ② 取数：按模式（增量 / 存量 / 懒抓）调对应入口，横切检查交给 `guard`（→ `modes.*`）
    ③ 结果：统一成 `FetchOutcome`（底层 `FetchResult`，形状不丢信息）

    输入输出
        `resolve(key)` → `(dataset, module, entry)`；`fetch(dataset, request)` → `FetchOutcome`。

    谁调用它
        `RawDataCollector.collect()`、`data.refresh` 编排、`scripts/fetch.py` 打印计划。

    明确不做什么
        不在 import 期拉起 pandas/futu（懒装配）、不做增量判断（`modes`）、不加锁（`FetchGuard`）、
        不做数据校验（`Freshness.check`）。
    """

    def resolve(self, key: str) -> tuple[str, str, str]:
        """按数据集 id 或登记 key 取「数据集 · 源模块 · 入口函数名」。

        输入：`key` = `kline/cn_daily`（数据集 id）或 `tushare.kline`（登记 key）。
        输出：`(dataset, module, entry)`；`entry` 为空串表示该条目只是被门面调用的细粒度函数。
        禁止：未登记的 key 不得猜测归属（报错并列出可用项）。
        """
        e = registry.entry(str(key))
        return (str(e.dataset), str(e.module), str(e.entry or ""))

    def fetch(self, dataset: str, request: Any = None) -> FetchOutcome:
        """按登记的模式抓一次，返回统一结果。

        输入：`dataset` = 数据集 id 或登记 key；`request` = `FetchRequest`（可空 = 按源缺省口径）；
        `request.refresh=True` 时走存量模式（整段重抓 / 覆盖写）。
        输出：`FetchOutcome`（`ok` / `rows` / `written` / `failures` / `detail` / `seconds`）。
        禁止：跨模式「猜」——登记为 `lazy` 的数据集必须过 `LazyPolicy` 的四道闸。
        """
        e = registry.entry(str(dataset))
        req = (request.normalized() if isinstance(request, FetchRequest)
               else FetchRequest(dataset=str(dataset)).normalized())
        params = req._params()
        market = e.market or None
        mode = "snapshot" if req.refresh else str(e.mode or "incremental")
        if mode == "lazy":
            fetch_result = modes.lazy(e.dataset, params, market=market, force=bool(req.refresh))
        elif mode == "snapshot":
            fetch_result = modes.full(e.dataset, params, market=market)
        else:
            fetch_result = modes.incremental(e.dataset, params, market=market)
        return self._outcome(e, fetch_result)

    @staticmethod
    def _outcome(entry: Any, fetch_result: FetchResult) -> FetchOutcome:
        """`FetchResult` → `FetchOutcome`（只装载，不重算；失败清单逐条搬过来）。"""
        detail = dict(fetch_result.detail or {})
        if fetch_result.skipped:
            detail.setdefault("skipped", fetch_result.skipped)
        return FetchOutcome(
            dataset=str(fetch_result.dataset or entry.dataset),
            source=str(getattr(entry, "source", "") or ""),
            ok=bool(fetch_result.ok), written=tuple(fetch_result.written or ()), rows=int(fetch_result.rows or 0),
            failures=tuple({"code": str(k), "reason": str(fail_reason)}
                           for k, fail_reason in (fetch_result.failures or {}).items()),
            detail=detail)

    def __str__(self) -> str:
        """一行可读摘要：数据集数 · 源数 · 登记缺口。"""
        ds = registry.datasets()
        srcs = sorted({getattr(e, "source", "") for e in registry.describe()} - {""})
        return f"Sources · 数据集 {len(ds)} · 源 {len(srcs)}（{'/'.join(srcs)}）"


__all__ = ["Sources"]
