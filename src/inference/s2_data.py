# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md @ DOC-ANCHOR: inference/s2_data.py

s2_data：**【第 2 步 · 给数字】**

## 一句话

把第 1 步抓好的落盘数据包装成**只读上下文** `DataContext`，策略从它取「数字」；
本模块**永不调用数据源**（tushare / futu / baostock），只读已落盘的宽表与元数据。

## 它在链路里的位置

| 位置 | 谁 | 说明 |
|---|---|---|
| **输入** | `orchestrator`（市场集合 + 信号日） | 由第 3 步的策略列表推出 |
| **输出** | `DataContext` | 第 3 步策略 `predict(data, ref)` 的唯一数据入口 |
| **下游** | 第 3 步 | 策略只消费，不写 |

## 时点纪律（本模块唯一的红线）

**所有访问器按 `asof` 截断，`asof` 之后的数据一律不可见。**

- `asof` 非空：读出的 DataFrame 先按 `index <= asof` 过滤再返回；
- `asof` 为空：不截断（= 现有线上行为，用最新可得数据；`predict.py` 日常就是这条）。

为什么必须集中在这里截断：截断点只要散落在各个策略里，就一定会漏一处；漏一处的表现是
「回测/复现结果比线上好」，事后极难发现。这条边界由 `test/inference/test_s2_data.py`
机械验证（构造 asof 之后的假数据，断言读不到）。

## 缓存

同一进程内按 `(市场, 表名, 代码集合, 日期集合)` 缓存解码结果——多策略共享同一份宽表时
不重复解析 parquet（实测一次 `wide_store.load` 数百毫秒级）。缓存**不做淘汰**：一次推理
进程只活几分钟，且 `predict.py` 本来就是一次性进程。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _norm_day(value: Any) -> str:
    """`2026-11-11` / `20261111` / None → `YYYYMMDD`（认不出返回空串）。"""
    day_text = str(value or "").strip().replace("-", "").replace("/", "")
    return day_text if (len(day_text) == 8 and day_text.isdigit()) else ""


def _clip(frame: Any, asof: str) -> Any:
    """把 DataFrame 的 index 裁到 `<= asof`（`asof` 为空或 frame 为空时原样返回）。"""
    if frame is None or not asof or getattr(frame, "empty", True):
        return frame
    try:
        keep = [day_text for day_text in frame.index if str(day_text) <= asof]
        return frame.loc[keep]
    except (KeyError, TypeError, ValueError):            # 轴不是日期字符串 → 不裁（调用方负责）
        return frame


@dataclass
class DataContext:
    """**第 2 步的输出 = 第 3 步的输入**：只读的「数字」访问器。

    | 方法 | 取什么 | 截断 |
    |---|---|---|
    | `trade_days(market, start=, end=)` | 该市场交易日序列 | 到 `asof` |
    | `latest_closed_day(market)` | 该市场最近已收盘交易日 | 不受 `asof` 影响（是「今天几点」的事实） |
    | `wide(name, days=, codes=, market=)` | 宽表切片（日 × 票） | 到 `asof` |
    | `field_last_day(market, field)` | 宽表某字段的末交易日 | 不受 `asof` 影响（新鲜度检查用） |
    | `status_last_day(market)` | 状态位表的末交易日 | 同上 |

    `asof` 为空 = 不截断（线上日常链路）；指定历史日时逐访问器截断（复现链路）。
    """

    asof: str = ""
    markets: Tuple[str, ...] = ()
    #: 推理层的通用配置快照（`config/inference/data_ready.yaml` 原样：当前只有
    #: `markets.*.data_ready_at`）。策略层**不再从这里取判定阈值**（2026-11-13 起
    #: `stale_lag_days_max` / `panel_force_days` 已下线）；保留 options 是为了将来
    #: 跨策略口径（如「今天是否只做只读复现」）有一个统一入口。
    options: Dict[str, Any] = field(default_factory=dict, repr=False)
    _cache: Dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

    def option(self, key: str, default: Any = None) -> Any:
        """读一项通用配置（点号路径，如 `markets.cn.data_ready_at`）。"""
        node: Any = self.options
        for part in str(key).split("."):
            if not isinstance(node, Mapping):
                return default
            node = node.get(part)
            if node is None:
                return default
        return node

    def clear_cache(self) -> None:
        """清空读缓存（`prepare` 写了派生数据之后调用，避免读到旧切片）。"""
        self._cache.clear()

    # ------------------------------------------------------------------ #
    # 时间轴
    # ------------------------------------------------------------------ #
    def latest_closed_day(self, market: str) -> str:
        """该市场最近一个已收盘交易日（口径真身 `data/freshness/session.py`）。"""
        from data.freshness import session as session_guard

        return str(session_guard.latest_closed_day(market) or "")

    def trade_days(self, market: str, *, start: str = "", end: str = "") -> List[str]:
        """该市场的交易日序列（`YYYYMMDD` 升序），**自动裁到 `asof`**。

        `end` 可以比 `asof` 更晚（调用方不必自己知道信号日）；最终上界取
        `min(end, asof)`，`asof` 为空时取 `end`。
        """
        lo = _norm_day(start)
        hi = _norm_day(end)
        cap = self.asof
        if cap and (not hi or hi > cap):
            hi = cap
        key = ("trade_days", str(market).strip().lower(), lo, hi)
        if key in self._cache:
            return list(self._cache[key])
        from data.freshness import session as session_guard

        market_name = str(market).strip().lower()
        if market_name == "cn":
            days = [str(day_text) for day_text in (session_guard.cn_trade_days() or [])]
        else:
            days = _weekdays_between(lo or "19900101", hi or self.latest_closed_day(market_name))
        out = [day_text for day_text in days if (not lo or day_text >= lo) and (not hi or day_text <= hi)]
        self._cache[key] = tuple(out)
        return list(out)

    # ------------------------------------------------------------------ #
    # 宽表（日 × 票）
    # ------------------------------------------------------------------ #
    def wide(self, name: str, *, days: Optional[Sequence[str]] = None,
             codes: Optional[Sequence[str]] = None,
             market: Optional[str] = None) -> Any:
        """读宽表切片（`data/store/wide_store.py::load`），**返回前按 `asof` 截断**。

        `days=None` = 该表全历史（读完全部年份分片后再截断，结果与「按 asof 取」等价）；
        `market` 缺省取 `self.markets[0]`（单市场推理的常见情形）。
        表不存在返回 `None`（不抛——「没抓到」由第 4 步判 `stale`/`failed`，不在这里炸）。
        """
        mk = str(market or (self.markets[0] if self.markets else "cn")).strip().lower()
        dl = tuple(str(day_text) for day_text in (days or ()) if str(day_text).strip())
        cl = tuple(str(code_text).strip().upper() for code_text in (codes or ()) if str(code_text).strip())
        key = ("wide", mk, str(name), dl, cl)
        if key in self._cache:
            return _clip(self._cache[key], self.asof)
        from data.store import wide_store

        frame = wide_store.load(name, list(dl) or None, list(cl) or None, market=mk)
        self._cache[key] = frame
        return _clip(frame, self.asof)

    # ------------------------------------------------------------------ #
    # 新鲜度（第 4 步的守卫用；是「数据到哪天」的事实，不受 asof 截断）
    # ------------------------------------------------------------------ #
    def field_last_day(self, market: str, field_name: str) -> str:
        """宽表某字段的末交易日（读分片索引，不读数据）。"""
        try:
            from data.store import wide_meta

            return str(wide_meta.read_field_index(str(market).lower(), field_name)
                       .get("last_day") or "")
        except Exception:                               # noqa: BLE001  索引不可用 → 未知
            return ""

    def status_last_day(self, market: str) -> str:
        """状态位表（`status`）的末交易日。"""
        try:
            from data.store import dataset_status as status_mod

            return str(status_mod.last_day(str(market).lower()) or "")
        except Exception:                               # noqa: BLE001
            return ""


def _weekdays_between(start: str, end: str) -> List[str]:
    """区间内的工作日（港美没有落盘交易日历，只用于「时间轴长度」类需求）。"""
    import datetime as _dt

    try:
        d0 = _dt.date(int(start[:4]), int(start[4:6]), int(start[6:8]))
        d1 = _dt.date(int(end[:4]), int(end[4:6]), int(end[6:8]))
    except (TypeError, ValueError):
        return []
    out: List[str] = []
    day_text = d0
    while day_text <= d1:
        if day_text.weekday() < 5:
            out.append(day_text.strftime("%Y%m%d"))
        day_text += _dt.timedelta(days=1)
    return out


def build_data_context(refs: Sequence[Any], *, asof: Optional[str] = None,
                       options: Optional[Mapping[str, Any]] = None) -> DataContext:
    """**第 2 步的入口**：按本次策略列表的市场集合构造上下文。

    `refs` 只用来取 `market`（`StrategyRef` 或任何带 `.market` 的对象），本模块不认识
    策略内部结构。市场为空时回退 `cn`（与改造前 `orchestrator` 的容错一致）。
    `options`：推理层通用配置（`config/inference/data_ready.yaml` 原样：各市场数据就绪时间），
    策略只读其中与自己相关的项。
    """
    markets: List[str] = []
    for row_item in refs or ():
        market_name = str(getattr(row_item, "market", "") or "cn").strip().lower()
        if market_name and market_name not in markets:
            markets.append(market_name)
    return DataContext(asof=_norm_day(asof), markets=tuple(markets or ["cn"]),
                       options=dict(options or {}))


__all__ = ["DataContext", "build_data_context"]
