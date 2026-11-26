# -*- coding: utf-8 -*-
"""data/freshness/lazy_policy：**懒抓策略**（这个数据集今天该不该抓）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/freshness/lazy_policy.py

判定实现在 `lazy.py`
（水位 + 最小间隔 + 今日额度 + 源侧探针四道闸），本类是低频数据集的**统一调用面**。
"""
from __future__ import annotations

import time
from typing import Any, Optional

from data.freshness import lazy


class LazyPolicy:
    """懒抓策略：**这个数据集今天该不该抓**（水位 / 间隔 / 额度 / 探针）。

    职责
    ----
    ① 判到期：按水位与最小间隔判断是否该抓（→ `lazy.due`）
    ② 记水位：抓完写 `watermark_lazy.json`（→ `lazy.write_watermark`）
    ③ 控额度：单次运行最多抓多少（避免一次拉爆源）

    输入输出
        `due(dataset, asof)` → 是否该抓（`True` / `False`）；`reason(dataset, asof)` → 原因短语。
        不判断数据内容、不判断策略是否该换仓。

    谁调用它
        `Sources.fetch()`（模式为 `lazy` 的数据集）、`data.refresh` 编排。

    明确不做什么
        不抓数、不校验数据、不做增量补段（那是源的职责）。
    """

    def due(self, dataset: str, asof: str = "") -> bool:
        """该数据集现在是否到期（水位 + 间隔 + 额度 + 探针都满足才 `True`）。

        输入：`dataset` = 数据集 id 或登记 key（`fundamental/cn_finance` / `tushare.fundamental`）；
        `asof` = 「最近已收盘交易日」`YYYYMMDD`（缺省用今天，调用方一般传
        `Freshness.required_day()` 的返回值）。
        输出：`True` = 该抓，`False` = 今天不必抓（原因由 `reason()` 给）。
        """
        return bool(lazy.due(str(dataset), expected=str(asof or "") or time.strftime("%Y%m%d"))[0])

    def _reason(self, dataset: str, asof: str = "") -> str:
        """该数据集今天为什么该抓 / 不该抓（`lazy.due` 的原因短语原样返回）。"""
        return str(lazy.due(str(dataset), expected=str(asof or "") or time.strftime("%Y%m%d"))[1])

    def _watermark(self, path: Optional[str] = None) -> dict:
        """当前懒抓水位（`{数据集: {last_fetch_day, last_data_day, ...}}`）。"""
        return dict(lazy.read_watermark(path))

    def __str__(self) -> str:
        """一行可读摘要：水位条数 · 各步最小间隔。"""
        wm = self._watermark()
        steps = getattr(lazy, "STEP_CONFIG", {}) or {}
        return f"LazyPolicy · 水位 {len(wm)} · 登记步 {len(steps)}"


__all__ = ["LazyPolicy"]
