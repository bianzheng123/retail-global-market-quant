# -*- coding: utf-8 -*-
"""equity_selection/index/index：**指数线**（买一条基准，逐日等权持有它的成分）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/index/index.py

这条线只有一件事：
**「买哪条指数」**（顶层 `stock_candidates.collection`，`kind: index`）。成分与净值都来自基准层（`benchmark/benchmark.py::Benchmarks`
→ `benchmark/index.py::Index.members()` / `Index.close()`），所以本包**不自己算成分、不自己建池**。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Mapping

from common.error.errors import ConfigError
from common.util.spec_base import SpecBlock
from structs.strategy.strategy import Selection, StockSelectionStrategy


class IndexStrategy(StockSelectionStrategy):
    """指数买入持有：**持有一条基准**（无候选空间、无调参空间、无择时）。

    职责
    ----
    ① `fit()`：取 loader 注入的 `params['key']`（= `stock_candidates.collection`）→ 基准对象；
    ② `inference()` / `selection()`：把逐日成分投影成等权持仓（`Selection`）；
    ③ `params()`：本组参数快照（只有一个 `key`）。

    输入输出
        `params` 至少含 `key`（基准注册表的 key）；`inference()` → `Selection`。

    谁调用它
        `TrainSpec.resolve_strategy(domain="stock_selection")`（`method: index`）、
        线上 `Inference`（只碰定稿的那一个）。

    明确不做什么
        不选股、不筛因子、不择时、不定档；**不建池**（成分是基准层的产物）；
        不自己算净值（`Index.close()` 是唯一口径）。

    必须同对象
        `fit()` 取到的基准对象与 `inference()` 用的必须是同一个：换一条指数
        会让「训练期结论」与「交付物」不是同一条线。
    """

    name = "index"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (1, "benchmark", "取基准指数（序列 + 逐日成分）"),
        (2, "selection", "逐日成分等权 → 持仓"),
    )

    @property
    def params(self) -> Mapping[str, Any]:
        """本组参数快照（`key` 唯一；只读副本）。"""
        return dict(self._params)

    def __init__(self, config: Any, params: Mapping[str, Any], folder: Any = None) -> None:
        """绑定配置与参数；`key` 缺失/未登记在这里就失败（不等到取数时）。"""
        super().__init__(config, params, folder)
        key = str(self._params.get("key") or "").strip()
        if not key:
            raise ConfigError(
                "[IndexStrategy] params 缺 key（基准指数 key，如 hs300 / zz500 / smallFreeCapLiq / spx）")
        self._index_obj: Any = None
        self._members: dict = {}

    def fit(self, sample: Any, view: Any) -> "IndexStrategy":
        """取到基准对象与逐日成分（这条线没有可学参数，`fit` 只做取数与校验）。"""
        from benchmark.benchmark import Benchmarks

        key = str(self._params["key"])
        index_obj = Benchmarks().get(key)
        self._index_obj = index_obj
        # 官方指数本层不提供成分（返回 {}）——由 `selection()` 给出可定位的报错，而不是静默空持仓
        self._members = dict(index_obj.members() or {})
        return self

    def inference(self, sample: Any, view: Any) -> Selection:
        """指数线没有「信号」这一步：推理产物就是持仓（与 `selection()` 同一份）。"""
        return self.selection(sample, view)

    def selection(self, sample: Any, view: Any) -> Selection:
        """逐日成分等权 → `Selection`（期次内等权，跨期不做任何调整）。

        输入：`view.test.days` 给出本段交易日（缺省用成分表自己的日期轴）。
        输出：`Selection(dates, holdings)`，每期权重合计 1.0（成分非空时）。
        禁止：只取某一天的成分当作全期（那是「当前成分回填历史」，属前视）。
        """
        if self._index_obj is None:
            self.fit(sample, view)
        if not self._members:
            key = str(self._params["key"])
            raise ConfigError(
                f"[IndexStrategy] 基准 {key!r} 没有逐日成分（官方指数的事实源是指数日线，"
                "请改用带成分的自建指数，如 smallFreeCapLiq / smallcap500）")

        days = _days_of(view) or tuple(sorted(self._members))
        holdings: dict[str, tuple] = {}
        for day in days:
            codes = tuple(str(code_text) for code_text in (self._members.get(str(day)) or ()))
            if not codes:
                holdings[str(day)] = ()            # 该日无成分：给空元组，不省略键
                continue
            w = 1.0 / len(codes)
            holdings[str(day)] = tuple((code_text, w) for code_text in codes)
        return Selection(dates=tuple(str(day_text) for day_text in days), holdings=holdings)

    def __str__(self) -> str:
        """一行可读摘要：基准 key · 成分期数。"""
        return (f"index·{self._params.get('key') or '-'}"
                f"·成分 {len(self._members)} 期")


@dataclass(frozen=True)
class IndexParaSpec(SpecBlock):
    """`strategy_equity_selection.para`（**method = index**）：唯一一个字段——标的指数。

    职责
    ----
    ① 声明「买哪个指数」：基准注册表的 key（`spx` / `hs300` / `zz500` / `smallFreeCapLiq` / `smallCap`…）
    ② 由 `IndexStrategy.__init__` 解析校验（未知 key 直接报错，不再有 hooks）

    输入输出
        `key` 必填；对照基准由 `backtest.primary_benchmark` 决定，不在本块。

    谁调用它
        `IndexStrategy.__init__()`、`TrainSpec`（`para.index`）。

    明确不做什么
        不含择时档位（择时在 `strategy_timings`，且本策略不择时）、不含成本与折几何。
    """

    key: Annotated[str | None,
                   "基准指数 key（spx / hs300 / zz500 / zz1000 / zz2000 / smallFreeCapLiq / smallFreeCapLiqEtf / "
                   "smallCap / smallCapEtf / smallCap500 / smallCap500Etf）"] = None


def _days_of(view: Any) -> tuple[str, ...]:
    """本段交易日：`view.test.days`（段视图）；取不到返回空（由成分表日期轴兜底）。"""
    seg = getattr(view, "test", None)
    days = getattr(seg, "days", None)
    return tuple(str(day_text) for day_text in (days or ()))


__all__ = ["IndexStrategy", "IndexParaSpec"]
