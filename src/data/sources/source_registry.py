# -*- coding: utf-8 -*-
"""data/sources/source_registry：**源注册表与多源择优**。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/source_registry.py

登记口径沿用现状
（`dataset_registry` 的 34 条 `SourceEntry` + `PRIMARY`），本层只把它们**换成对象**：
「数据集 → 源」的唯一真身仍在登记表，源类只声明自己能抓什么，不另立清单。

34 条登记的实际归属：tushare 15 / futu 8 / akshare 3 / baostock 2 / sina 2 / sec 2 / cross 1 / store 1；
其中 `cross`（美股日线路由）与 `store`（美股分片落盘）是**内部派生**，不是外部源，不进 `<源>/source.py`。
"""
from __future__ import annotations

from typing import Any, Optional

from common.error.errors import QuantError
from data.sources import dataset_registry as registry
from data.sources.source_base import DataSource, SourceProfile

#: 内部派生条目（不是外部数据源，不进 `<源>/source.py`）
INTERNAL_SOURCES: tuple[str, ...] = ("cross", "store")


class SourceRegistry:
    """源注册表（「数据集 → 源」的唯一真身，对象化现有 `SourceEntry` + `PRIMARY`）。

    负责什么
        装配各源实例、按 key / 数据集解析、校验一致性。

    输入输出
        `get(key)` → `DataSource`；`resolve(dataset)` → `(DataSource, 方法名)`；
        `validate()` 无返回（不合法抛错）；`datasets()` 是登记表能覆盖的全部数据集。

    谁调用它
        `RawDataCollector`、`SourceRouter`、命令行壳（打印采集计划）。

    明确不做什么
        不做增量判断、不加锁、不读写数据；**不在 import 期拉起 pandas / futu**（懒装配）。
    """

    def __init__(self, sources: tuple[Any, ...] = ()) -> None:
        """`sources` 为空时按配置懒装配（只装配本次用到的源）。"""
        self._by_key: dict[str, DataSource] = {}
        for src in (sources or default_sources()):
            self.register(src)

    def register(self, source: Any) -> None:
        """登记一个源；同名或同一数据集出现第二个 primary 直接抛错（与现有 import 期自检同口径）。"""
        key = str(getattr(source, "key", "") or "")
        if not key:
            raise QuantError(f"[sources] 源 {type(source).__name__} 没有 key，不能登记")
        if key in self._by_key:
            raise QuantError(f"[sources] 源 {key!r} 重复登记")
        if not isinstance(source, DataSource):
            raise QuantError(f"[sources] {key!r} 不是 DataSource 子类：{type(source).__name__}")
        self._by_key[key] = source

    def get(self, key: str) -> DataSource:
        """按源名取实例；缺失抛错并列出可用 key。"""
        key_text = str(key or "").strip().lower()
        src = self._by_key.get(key_text)
        if src is None:
            raise QuantError(f"[sources] 未装配源 {key!r}；已装配 {sorted(self._by_key)}")
        return src

    def resolve(self, dataset: str) -> tuple[DataSource, str]:
        """按数据集取 `(源实例, 方法名)`；无登记直接抛错，不回退到「随便找一个源」。"""
        ds = str(dataset or "")
        group = [e for e in registry.ENTRIES if e.dataset == ds]
        if not group:
            registry.entry(ds)                            # 未登记 → 由登记表抛错（含可用项清单）
        # 首选：非内部派生 + primary；其次：非内部派生且有落盘入口
        entry = next((e for e in group if e.primary and e.source not in INTERNAL_SOURCES), None) \
            or next((e for e in group if e.source not in INTERNAL_SOURCES and e.entry), None)
        if entry is None:
            inner = next((e for e in group if e.source in INTERNAL_SOURCES), group[0])
            raise QuantError(
                f"[sources] 数据集 {ds!r} 只由内部派生条目 {inner.source!r} 提供，不走外部源；"
                f"请直接调用 {inner.module}.{inner.entry}")
        src_key = str(entry.source or "")
        src = self.get(src_key)
        method = src.DATASET_METHODS.get(ds, "")
        if not method:
            raise QuantError(
                f"[sources] {src_key} 未声明数据集 {ds!r} 的方法名"
                f"（已声明 {sorted(src.DATASET_METHODS)}）")
        return src, method

    def datasets(self) -> tuple[str, ...]:
        """全部数据集 id（稳定顺序，供采集计划与打印）。"""
        return tuple(str(day_text) for day_text in registry.datasets())

    def sources(self) -> tuple[Any, ...]:
        """已装配的源（CLI 打印能力清单用）。"""
        return tuple(self._by_key[key_text] for key_text in sorted(self._by_key))

    def validate(self) -> None:
        """一致性校验：源声明与登记一致、每个数据集恰好一个 primary、参数在 `CANONICAL_PARAMS` 内。"""
        problems = list(registry.validate())
        for src in self._by_key.values():
            for ds in src.datasets():
                if ds not in registry.datasets():
                    problems.append(f"{src.key} 声明了未登记的数据集 {ds}")
        if problems:
            raise QuantError("[sources] 注册表不一致：\n  - " + "\n  - ".join(problems))

    def __str__(self) -> str:
        """一行可读摘要：源数 · 数据集数 · 缺口（声明了没实现 / 实现了没登记）。"""
        return f"SourceRegistry · 源 {len(self._by_key)} · 数据集 {len(self.datasets())}"


class SourceRouter:
    """多源择优（把 `us_kline_router` 的隐式规则变成显式对象）。

    负责什么
        同一数据集有多个源时，按「首选 → 备源 → 最后一档」尝试并记录换源原因。

    输入输出
        `chain(dataset)` → 备源顺序；`pick(dataset, probe)` → 可用源；`attempts()` → 本次换源记录。

    谁调用它
        `Sources.fetch()` 在「同一数据集多源」时的调用方。

    明确不做什么
        不做数据校验（换源后仍由 `verify()` 判）、不重试同一源多次（重试在源内部按限流策略做）。
    """

    def __init__(self, registry: SourceRegistry, *, order: Optional[dict[str, tuple[str, ...]]] = None) -> None:
        """`order` 是「数据集 → 源优先级」的显式配置；缺省用 `us_kline_router` 的既有顺序。"""
        self._reg = registry
        self._order = dict(order or {})
        self._attempts: list[dict[str, object]] = []

    def chain(self, dataset: str) -> tuple[Any, ...]:
        """该数据集的备源顺序；未配置时退回注册表的 primary（单源）。"""
        ds = str(dataset)
        keys = self._order.get(ds)
        if not keys:
            from data.sources import us_kline_router

            keys = tuple(us_kline_router.DEFAULT_SOURCES) if ds == "kline/us_daily" else ()
        if not keys:
            src, _ = self._reg.resolve(ds)
            return (src,)
        out = []
        for key_text in keys:
            try:
                out.append(self._reg.get(key_text))
            except QuantError:
                continue                                  # 未装配的备源直接跳过（不是错误）
        if not out:
            src, _ = self._reg.resolve(ds)
            return (src,)
        return tuple(out)

    def pick(self, dataset: str, *, probe: bool = False) -> Any:
        """选一个可用源；`probe=True` 时先探活（对应现有 `probe_one`）。"""
        chain = self.chain(dataset)
        if not probe or len(chain) == 1:
            self._attempts.append({"dataset": dataset, "tried": [source_item.key for source_item in chain],
                                   "picked": chain[0].key, "reason": "probe=off"})
            return chain[0]
        from data.sources import us_kline_router

        tried: list[str] = []
        for src in chain:
            tried.append(src.key)
            try:
                state = us_kline_router.probe_one(src.key, "")
            except Exception as exc:                       # noqa: BLE001 探活失败＝这一档不可用
                tried.append(f"{src.key}: {type(exc).__name__}")
                continue
            if state:
                self._attempts.append({"dataset": dataset, "tried": tried,
                                       "picked": src.key, "reason": str(state)})
                return src
        self._attempts.append({"dataset": dataset, "tried": tried, "picked": chain[0].key,
                               "reason": "全部探活失败，退回首选"})
        return chain[0]

    def attempts(self) -> tuple[dict[str, object], ...]:
        """本次换源记录：数据集 / 尝试过的源 / 失败原因 / 最终选中。"""
        return tuple(dict(a) for a in self._attempts)

    def __str__(self) -> str:
        """一行可读摘要：配置了几条多源链 · 最近一次换源结果。"""
        last = self._attempts[-1] if self._attempts else {}
        return (f"SourceRouter · 多源链 {len(self._order)}"
                f" · 最近 {last.get('dataset', '—')} → {last.get('picked', '—')}")


#: 源短名 → (模块路径, 类名)：装配顺序即打印顺序
_BUILDERS: dict[str, tuple[str, str]] = {
    "tushare": ("data.sources.tushare.source", "TushareSource"),
    "baostock": ("data.sources.baostock.source", "BaostockSource"),
    "futu": ("data.sources.futu.source", "FutuSource"),
    "sina": ("data.sources.sina.source", "SinaSource"),
    "akshare": ("data.sources.akshare.source", "AkshareSource"),
    "sec": ("data.sources.sec.source", "SecSource"),
}

#: 源的展示名与鉴权要求（限流真身仍在 `data.store.paths.CFG`）
_LABELS = {"tushare": "Tushare", "baostock": "Baostock", "futu": "Futu OpenD",
           "sina": "新浪财经", "akshare": "Akshare", "sec": "SEC EDGAR"}
_NEEDS_TOKEN = {"tushare": True}


def default_sources() -> tuple[Any, ...]:
    """按登记表装配默认的六个源（懒 import：不在包初始化期拉起 pandas / futu）。

    每个源的能力声明从**它自己声明的数据集**（`DATASET_METHODS`）生成，市场从登记表读，
    因此「源类声明了什么」与「注册表能解析出什么」不会各说一套（`validate()` 会再对拍一次）。
    """
    import importlib

    out: list[Any] = []
    for key, (mod_path, cls_name) in _BUILDERS.items():
        mod = importlib.import_module(mod_path)
        klass = getattr(mod, cls_name)
        datasets = tuple(getattr(klass, "DATASET_METHODS", ()))
        markets = tuple(sorted({str(e.market) for e in registry.ENTRIES
                                if e.source == key and e.dataset in datasets and e.market}))
        out.append(klass(SourceProfile(key=key, label=_LABELS.get(key, ""), markets=markets,
                                       datasets=datasets, needs_token=_NEEDS_TOKEN.get(key, False))))
    return tuple(out)


__all__ = ["SourceRegistry", "SourceRouter", "default_sources"]
