# -*- coding: utf-8 -*-
"""data/sources/source_base：**数据源抽象**（一个源一个对象，对外只有 `fetch()`）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/source_base.py

三条契约沿用现有口径不变（`FetchResult` 契约 / `SourceEntry` 登记 / `run_entry` 守卫）；
本层把「源」变成对象：鉴权、限流、数据集清单、统一入口都落在对象上。

1. 入口一律 keyword-only，参数只允许 `CANONICAL_PARAMS` 的子集 + 显式登记的 `extra`；
2. 返回一律 `FetchOutcome`（底层仍是 `fetch_contract.FetchResult`，形状不丢信息）；
3. 「数据集 → 源」的登记仍是唯一真身（`dataset_registry`），本层不另立一份清单。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from common.error.errors import QuantError
from data.sources.fetch_contract import FetchResult, norm_codes, norm_window

#: 数据集 id（台账口径，如 `kline/cn_daily`、`meta/us_stock_list`）。
DatasetId = str

#: 源的唯一短名（`tushare` / `baostock` / `futu` / `sina` / `akshare` / `sec`）。
SourceKey = str

#: 取数模式：`incremental` 增量补段 / `snapshot` 覆盖写 / `lazy` 懒抓。
FetchMode = str


@dataclass
class FetchRequest:
    """一次取数请求（统一参数族的载体，替代散在各函数签名里的 6 个关键字）。

    负责什么
        把「取哪个数据集、哪些票、哪段区间、是否强制重抓、是否只试跑」装成一个对象，
        由 `DataSource.fetch()` 接收；专有参数放进 `extra` 且必须在注册表登记过。

    输入输出
        `dataset` 是台账口径 id；`codes` / `start` / `end` / `refresh` / `limit` / `dry_run`
        与 `CANONICAL_PARAMS` 一一对应；`extra` 是显式登记的专有参数。

    谁调用它
        `RawDataCollector` / `QuoteUpdater` / `SourceRouter` 构造；对应 `data/refresh.py`
        里拼 kwargs 的那一步。

    明确不做什么
        不校验数据集是否存在（`SourceRegistry.resolve` 负责）、不做代码/区间归一（`normalized()` 负责）。
    """

    dataset: DatasetId
    codes: Optional[tuple[str, ...]] = None
    start: Optional[str] = None
    end: Optional[str] = None
    refresh: bool = False
    limit: Optional[int] = None
    dry_run: bool = False
    extra: Optional[dict[str, object]] = None

    def __str__(self) -> str:
        """一行可读摘要：数据集 · 票数 · 区间 · 是否强制/试跑。"""
        n = len(self.codes or ())
        span = f"{self.start or '—'}~{self.end or '—'}"
        bits = [f"{self.dataset}", f"{n} 只" if n else "按源口径", span]
        if self.refresh:
            bits.append("强制重抓")
        if self.dry_run:
            bits.append("试跑")
        if self.limit:
            bits.append(f"limit={self.limit}")
        return " · ".join(bits)

    def normalized(self) -> "FetchRequest":
        """代码去重排序、区间补成 `YYYYMMDD`（对应现有 `norm_codes` / `norm_window`）。"""
        start, end = norm_window(self.start, self.end)
        codes = norm_codes(self.codes) or None
        return FetchRequest(dataset=str(self.dataset), codes=codes, start=start, end=end,
                            refresh=bool(self.refresh), limit=self.limit,
                            dry_run=bool(self.dry_run),
                            extra=dict(self.extra) if self.extra else None)

    def _params(self) -> dict:
        """转成入口函数认的 kwargs（`None` 一律省略，避免覆盖源自己的缺省口径）。"""
        out: dict[str, Any] = {}
        if self.codes:
            out["codes"] = tuple(self.codes)
        for key in ("start", "end", "limit"):
            attr_value = getattr(self, key)
            if attr_value not in (None, ""):
                out[key] = attr_value
        if self.refresh:
            out["refresh"] = True
        if self.dry_run:
            out["dry_run"] = True
        out.update(self.extra or {})
        return out


@dataclass
class FetchOutcome:
    """一次取数的结果（形状唯一，底层是 `fetch_contract.FetchResult`）。

    负责什么
        告诉编排层「这步算不算成功、写了什么、哪里失败、花了多久」，让它不必猜返回值类型。

    输入输出
        `ok` 是总判定；`written` 是落盘子产物名；`rows` 是行数；`failures` 是单标的失败清单；
        `detail` 放该数据集专有信息（旧返回值里的 `None` / `int` / `dict` / 裸 `DataFrame` 一律进这里）。

    谁调用它
        `DataSource.fetch()` 唯一产出；`data.refresh` 编排、`RawDataCollector` 消费。

    明确不做什么
        不重试、不决定跳过（`mode=lazy` 的判定在 `LazyPolicy`）。
    """

    dataset: DatasetId
    source: SourceKey = ""
    ok: bool = True
    written: tuple[str, ...] = ()
    rows: int = 0
    failures: tuple[dict[str, object], ...] = ()
    detail: dict[str, object] = field(default_factory=dict)
    seconds: float = 0.0

    def __str__(self) -> str:
        """一行可读摘要：源 · 数据集 · ok/失败数 · 耗时。"""
        state = "ok" if self.ok else "未达成"
        bits = [f"{self.source}·{self.dataset}", state]
        if self.rows:
            bits.append(f"{self.rows} 行")
        if self.failures:
            bits.append(f"失败 {len(self.failures)}")
        if self.seconds:
            bits.append(f"{self.seconds:.2f}s")
        return " · ".join(bits)

    def raise_if_failed(self) -> None:
        """硬失败语义：`ok=False` 且无逐票失败清单时抛异常，交给编排层停链路。

        「有个别票失败」不算整体失败（`failures` 非空且 `ok=True` 的软失败口径沿用现有）；
        真正要停链路的是「整步没达成」——此时没有可补偿的对象，继续跑只会产出空结果。
        """
        if self.ok or self.failures:
            return
        reason = str(self.detail.get("reason") or "本次目标未达成")
        raise QuantError(f"[{self.dataset}] {self.source or '源'} 取数未达成：{reason}")


@dataclass(frozen=True)
class SourceProfile:
    """源的能力声明（注册表条目 `SourceEntry` 的类化形态）。

    负责什么
        说明「这个源叫什么、覆盖哪些市场、能供哪些数据集、要不要 token、限流多少」，
        供注册表装配、CLI 打印、路由择优使用。

    输入输出
        `datasets` 是该源负责的数据集 id（与源类 docstring 的清单必须一致）；
        `markets` 是 `cn` / `hk` / `us`；`rate_limit` 为每分钟请求数（`None` = 不限）。

    谁调用它
        `DataSource.profile()`、`SourceRegistry.validate()`、`SourceRouter.pick()`。

    明确不做什么
        不含数据集参数（那是每个方法的签名）、不判断数据是否已存在。
    """

    key: SourceKey
    label: str = ""
    markets: tuple[str, ...] = ()
    datasets: tuple[DatasetId, ...] = ()
    needs_token: bool = False
    rate_limit: Optional[int] = None

    def supports(self, dataset: DatasetId) -> bool:
        """是否负责该数据集（与注册表登记一致性校验的判据）。"""
        return str(dataset) in self.datasets

    def __str__(self) -> str:
        """一行可读摘要：源 · 市场 · 数据集数 · 限流。"""
        rate = f"{self.rate_limit}/min" if self.rate_limit else "不限流"
        return (f"{self.key}{'（' + self.label + '）' if self.label else ''}"
                f" · 市场 {'/'.join(self.markets) or '—'} · 数据集 {len(self.datasets)} · {rate}")


class DataSource:
    """**数据源抽象**：一个源一个实例，对外只有 `fetch()`。

    负责什么
        把「一个数据源」的全部能力收在一个对象上：数据集清单、客户端（鉴权/限流）、
        统一取数入口、契约校验、可读描述。子类只实现 `_fetch_one()` 与 `_client()`。

    输入输出
        构造入参 `profile`；`fetch(request)` → `FetchOutcome`；
        `datasets()` → 该源负责的数据集；`verify(dataset, span)` → 缺口清单（空 = 通过）。

    谁调用它
        `SourceRegistry.get()` 装配后的调用方（`RawDataCollector` / `QuoteUpdater`）；
        `SourceRouter` 在「同一数据集多源」时择优。

    明确不做什么
        不决定抓哪些票、哪段区间（`FetchRequest` 给）、不拼计划、不写台账、
        不 import 上层（`equity_selection` / `inference`）。
    """

    #: 源唯一短名（子类覆盖）
    key: SourceKey = ""

    #: 数据集 id → 本类方法名（子类覆盖；`_fetch_one` 按它分发）
    DATASET_METHODS: dict[str, str] = {}

    def __init__(self, profile: SourceProfile) -> None:
        """只存能力声明；不建立网络连接（连接由 `_client()` 懒建并复用）。"""
        self._profile = profile
        self._client_cache: Any = None

    def profile(self) -> SourceProfile:
        """本源的能力声明（市场 / 数据集 / 限流 / 是否要 token）。"""
        return self._profile

    def datasets(self) -> tuple[DatasetId, ...]:
        """本源**能抓哪些数据**（机器可读版；人类可读版是各子类 docstring 里的表）。"""
        return tuple(self._profile.datasets)

    def supports(self, dataset: DatasetId) -> bool:
        """是否负责该数据集；不支持时 `fetch()` 直接抛错，不静默转给别的源。"""
        return self._profile.supports(dataset)

    def fetch(self, request: Any) -> FetchOutcome:
        """**统一入口**（模板方法）：校验数据集 → 归一参数 → `_fetch_one()` → 包成 `FetchOutcome`。

        输入：`request` = `FetchRequest`（也接受裸数据集 id：`fetch("kline/cn_daily")`）。
        输出：`FetchOutcome`（`ok` / `rows` / `written` / `failures` / `detail` / `seconds`）。
        禁止：不认识的数据集不得回退到「随便找个方法试一下」。
        """
        req = (request.normalized() if isinstance(request, FetchRequest)
               else FetchRequest(dataset=str(request)).normalized())
        if not self.supports(req.dataset):
            raise QuantError(
                f"[sources] {self.key} 不负责数据集 {req.dataset!r}；"
                f"本源负责 {len(self._profile.datasets)} 个（见 profile().datasets）")
        t0 = time.time()
        out = self._fetch_one(req.dataset, req)
        out.seconds = round(time.time() - t0, 3)
        return out

    def verify(self, dataset: DatasetId, span: tuple[str, str]) -> tuple[str, ...]:
        """契约校验：列名 / 单位 / 主键 / 区间覆盖的缺口清单（空 = 通过）。

        输入：`dataset` = 数据集 id；`span` = `(起, 止)`（只用于日志，体检本身按数据集口径）。
        输出：失败检查项的可读行（`✗ 检查项 读数`）；空元组 = 通过。
        实现来源：`data/freshness/verify.py::verify_data`（与 `scripts/fetch.py verify` 同一份判据）。
        """
        from data.freshness import verify as verify_mod

        report = verify_mod.verify_data()
        return tuple(count_value.line() for count_value in report.failures)

    def __str__(self) -> str:
        """一行可读摘要：源 · 市场 · 数据集数 · 是否就绪（token / 连接）。"""
        return str(self._profile)

    # ------------------------------------------------------------------ #
    # 子类实现
    # ------------------------------------------------------------------ #
    def _client(self) -> object:
        """懒建并复用客户端（鉴权 + 限流）；子类各自实现，返回类型自由。"""
        if self._client_cache is None:
            raise NotImplementedError(f"{type(self).__name__} 未实现 _client()")
        return self._client_cache

    def _fetch_one(self, dataset: DatasetId, request: FetchRequest) -> FetchOutcome:
        """子类唯一必实现的方法：把该数据集抓下来并落盘。

        缺省实现按 `DATASET_METHODS` 分发：数据集 id → 本类方法名 → 方法内部调 `_entry()`。
        """
        name = self.DATASET_METHODS.get(str(dataset))
        if not name:
            raise QuantError(f"[sources] {self.key} 未登记数据集 {dataset!r}"
                             f"（已登记 {sorted(self.DATASET_METHODS)}）")
        return getattr(self, name)(**request.params())

    def _entry(self, dataset: DatasetId, **params: object) -> FetchOutcome:
        """调登记表里的落盘入口并包成 `FetchOutcome`（横切检查由 `guard.run_entry` 负责）。"""
        from data.sources import guard

        raw = dict(params)
        result = guard.run_entry(str(dataset), {k: value for k, value in raw.items() if value is not None})
        return self._wrap(dataset, result)

    def _wrap(self, dataset: DatasetId, ok: Any = True, **detail: object) -> FetchOutcome:
        """把子类的旧式返回值包成 `FetchOutcome`（保留 `detail`，不丢信息）。

        输入：`ok` 可以是 `FetchResult`（推荐，底层统一形状）或布尔判定；
        其余关键字进 `detail`。
        """
        if isinstance(ok, FetchResult):
            result_map = ok
            extra = dict(result_map.detail or {})
            if result_map.skipped:
                extra.setdefault("skipped", result_map.skipped)
            return FetchOutcome(
                dataset=str(dataset), source=self.key, ok=bool(result_map.ok),
                written=tuple(result_map.written or ()), rows=int(result_map.rows or 0),
                failures=tuple({"code": str(k), "reason": str(value)}
                               for k, value in (result_map.failures or {}).items()),
                detail=extra)
        return FetchOutcome(dataset=str(dataset), source=self.key, ok=bool(ok),
                            detail={str(k): value for k, value in detail.items()})


__all__ = [
    "DatasetId",
    "SourceKey",
    "FetchMode",
    "FetchRequest",
    "FetchOutcome",
    "SourceProfile",
    "DataSource",
]
