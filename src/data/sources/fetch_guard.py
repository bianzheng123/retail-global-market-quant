# -*- coding: utf-8 -*-
"""data/sources/fetch_guard：**取数守卫**（锁 / 时段 / 退市 / 冷却）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/fetch_guard.py

四项横切检查的唯一实现在
`guard.py`（`scope` / `run_entry`）；本类把它们收成一个对象，让「加锁与记账成对」
成为对象级不变量，而不是每个调用方各自 `try/finally`。
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from data.sources import guard


class FetchGuard:
    """取数守卫：**一次取数的横切检查与记账**（锁 / 时段 / 退市 / 冷却）。

    职责
    ----
    ① 加锁与释放成对：同一时刻只允许一个写者（→ `guard.scope`）
    ② 交易时段与冷却检查：不该抓的时候直接拒绝（→ `guard.scope`）
    ③ 入口执行与记账：调源函数、把失败累加进冷却清单（→ `guard.scope` 的 `GuardCtx`）

    输入输出
        `scope(market, reason)` 是上下文管理器：进入即加锁 + 时段检查 → 退出即释放并记账。

    谁调用它
        `Sources.fetch()`（每次取数，经 `modes` → `guard.run_entry`）、`RawDataCollector.collect()`（整批采集）。

    明确不做什么
        不决定抓哪些数据（`Sources` / `RawDataCollector`）、不做数据校验（`Freshness.verify`）。

    必须同对象
        锁与记账必须成对：拆成两个对象会出现「加了锁没记账 / 记了账没锁」。
    """

    @contextmanager
    def scope(self, market: str, reason: str = "") -> Iterator[Any]:
        """进入取数作用域：加锁 + 时段检查；退出时释放并记账（上下文管理器）。

        输入：`market` = `cn` / `hk` / `us`（空 = 跨市场，跳过交易时段守卫）；
        `reason` = 这次为什么抓（进锁文件与日志，缺省按市场派生）。
        输出：`guard.GuardCtx`（入口只读 `targets`，写 `fail()` / `done()`）。
        禁止：在作用域外写数据（锁与时段检查都被绕过）。
        """
        label = str(reason or f"fetch:{market or 'all'}")
        with guard.scope(label, market=str(market or ""), cmd=label) as ctx:
            yield ctx

    def __str__(self) -> str:
        """一行可读摘要：锁状态（已持锁深度 · 持有者）。"""
        from data.store import _data_lock

        return f"FetchGuard · {_data_lock.lock_status()}"


__all__ = ["FetchGuard"]
