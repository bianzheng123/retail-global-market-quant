# -*- coding: utf-8 -*-
"""benchmark.runtime_pool：**运行时实验池**（`pool`）—— 当前实验池等权，不读盘。

成分与收益面板都由调用方通过 `IndexContext` 注入（`ctx.pools` + `ctx.ret_panel`），
因此它没有配置、没有落盘文件、没有补数入口：它衡量的是「这套候选池本身」，
是策略行与基准行的共同起跑线。
"""
from __future__ import annotations

from benchmark.returns import compute_pool
from benchmark.index import Index
from benchmark.data_source import FAMILY_RUNTIME, MEMBERS_RUNTIME_INJECT, IndexDataSource, load_runtime_pool

RUNTIME_POOL = Index(
    key="pool", label="当前池等权", market="cn",
    source=IndexDataSource(
        kind="runtime",
        interface="运行时注入（当前实验池的每日成分，不落盘）",
        family=FAMILY_RUNTIME,
        members_mode=MEMBERS_RUNTIME_INJECT,
        members_note="成分来自 `IndexContext.pools`；收益面板来自 `IndexContext.ret_panel`",
        loader=load_runtime_pool,
        note="成分来自 `IndexContext.pools`；收益面板来自 `IndexContext.ret_panel`",
    ),
    compute=compute_pool,
)

__all__ = ["RUNTIME_POOL"]
