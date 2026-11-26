# -*- coding: utf-8 -*-
"""inference/inference：**线上推理三步**（fetch → inference → report）与持仓对比。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: inference/inference.py

本类是线上链路的**唯一入口对象**：
持有**定稿**的选股策略与（可选）定稿择时策略，按 `fetch → inference → report` 三步推进。

数据从哪来
----------
第 1 步 `fetch()` 只做两件事：**新鲜度守卫**（该市场收盘了没）+ **按配置抓数**
（`RawDataCollector`）。抓完把数据上下文挂在 `self._context` 上，第 2 步只读它——
所以「数据没到位就出信号」在结构上不可能发生（`inference()` 会先检查 `_context`）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from common.error.errors import ConfigError
from structs.strategy.strategy import Strategy


@dataclass(frozen=True)
class PositionDiff:
    """本次信号与上一次的持仓差异（人读 + 落盘都用它，避免两套口径）。

    职责
    ----
    ① 记「新增 / 剔除 / 权重变化 / 换手」四件事；
    ② `turnover` = 权重变化绝对值之和的一半（双边口径，与回测一致）。

    谁调用它
        `Inference.diff()` 产出；`output.write_artifacts` 写进 `signal_<asof>.json` 的 `rebalance`。
    """

    asof: str
    prev_asof: str = ""
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[tuple[str, float, float], ...] = ()
    turnover: float = 0.0

    def __str__(self) -> str:
        """一行可读摘要：新增/剔除/变动条数 · 换手。"""
        return (f"PositionDiff · {self.prev_asof or '—'}→{self.asof}"
                f" · +{len(self.added)} -{len(self.removed)} ~{len(self.changed)}"
                f" · 换手 {self.turnover * 100:.1f}%")


@dataclass(frozen=True)
class InferenceResult:
    """一次线上推理的产物：信号 + 报告 + 抓数信息。

    职责
    ----
    ① 承载 `StrategySignal`（机读契约）与 `report`（人读 HTML）；
    ② 带上 `fetch` 的返回（失败处数 / 新鲜度），便于入口决定「发不发」。

    谁调用它
        `Inference.predict()` 产出；`predict.py` 消费。
    """

    signal: Any
    report: Any = None
    fetch: Any = None

    def __str__(self) -> str:
        """一行可读摘要：信号状态 · 持仓数 · 是否带报告。"""
        sig = self.signal
        return (f"InferenceResult · {getattr(sig, 'status', '?')}"
                f" · {len(getattr(sig, 'holdings', ()) or ())} 只"
                f" · 报告 {'有' if self.report else '无'}")


class Inference:
    """线上推理：**定稿策略 → 今日目标权重 → 人读报告**。

    职责
    ----
    ① `fetch()`：新鲜度守卫 + 按配置抓数（只抓这条线要的），返回抓数信息；
    ② `inference()`：选股持仓 × 择时仓位 = 目标权重（`StrategySignal`）；
    ③ `report()`：把信号渲染成人读 HTML（调 `Rendering`）；
    ④ `diff()`：与上一次信号对比（新增 / 剔除 / 变化 / 换手）；
    ⑤ `predict()`：三步串起来，返回 `InferenceResult`。

    输入输出
        构造入参 = 定稿选股策略（已 `fit`）+ 可选定稿择时策略（已 `fit`）+ 信号日；
        `predict()` → `InferenceResult`。

    谁调用它
        根 `predict.py`（唯一调用方）。

    明确不做什么
        不拟合（定稿策略必须是已 `fit` 的对象）、不选档、不定稿、不发信、不写产物
        （落盘是 `output.write_artifacts`）；不重算指标。

    必须同对象
        一次运行一个实例：`_context` / `_signal` 都是这次运行的状态，
        拆开会把「上次的持仓」当成本次的对比基准。
    """

    def __init__(self, strategy: Strategy, timing: Optional[Strategy] = None,
                 asof: str = "") -> None:
        """持有**定稿**的选股策略与择时策略（可空）与本次信号日。"""
        if strategy is None:
            raise ConfigError("[Inference] 需要已 fit 的定稿选股策略")
        self._strategy = strategy
        self._timing = timing
        self._asof = str(asof or "")
        self._context: Any = None
        self._signal: Any = None
        self._fetch: Any = None

    # ------------------------------------------------------------------ #
    # 三步
    # ------------------------------------------------------------------ #
    def fetch(self) -> Any:
        """**第 1 步**：新鲜度守卫 + 按配置抓数，返回抓数信息（失败处数 / 市场）。"""
        from data.freshness.freshness import Freshness

        market = str(getattr(self._strategy, "market", "") or "").strip().lower()
        if not market:
            market = str((getattr(self._strategy, "params", {}) or {}).get("market") or "cn")
        fresh = Freshness()
        fresh.check([market])

        path = _config_path_of(self._strategy)
        failures = None
        if path:
            from equity_selection.collect.raw_data_collector import RawDataCollector

            failures = RawDataCollector(path).collect()
        self._fetch = {"market": market, "failures": failures, "required_day": fresh.required_day(market)}
        return self._fetch

    def inference(self) -> Any:
        """**第 2 步**：选股持仓 × 择时仓位 = 目标权重（`StrategySignal`）。"""
        if self._fetch is None:
            self.fetch()
        if self._context is None:
            raise ConfigError(
                "[Inference] 缺数据上下文：第 1 步 fetch() 只做守卫与抓数，"
                "样本/视图需由调用方在用前注入（`inference/attach.py` 尚未落地，"
                "当前请改用 `strategy.selection()` 直接取持仓）")
        sample, view = self._context
        selection = self._strategy.selection(sample, view)
        signal = _build_signal(self._strategy, selection, self._timing, sample, view,
                               self._asof or str(self._fetch.get("required_day") or ""))
        self._signal = signal
        return signal

    def report(self, signal: Any) -> Any:
        """**第 3 步**：把信号渲染成人读 HTML（调渲染域门面，不在这里拼 HTML）。"""
        from rendering.rendering import Rendering

        payload = {
            "title": f"{getattr(signal, 'strategy', '')} · {getattr(signal, 'asof', '')}",
            "sections": [
                {"title": "结论", "paragraphs": [
                    f"状态 {getattr(signal, 'status', '?')} · 持仓 {len(getattr(signal, 'holdings', ()) or ())} 只"
                    f" · 股票仓位 {getattr(signal, 'stock_weight', None) or 0:.2%}"]},
                {"title": "持仓", "table": {
                    "columns": ["代码", "名称", "权重"],
                    "rows": [[h.code, getattr(h, "name", ""), f"{h.position:.2%}"]
                             for h in (getattr(signal, "holdings", ()) or ())]}},
            ],
        }
        for note in (getattr(signal, "notes", ()) or ()):
            payload["sections"].append({"title": "提示", "paragraphs": [str(note)]})
        return Rendering().render(payload)

    def diff(self, signal: Any) -> PositionDiff:
        """与上一次信号对比（新增 / 剔除 / 权重变化 / 换手）。"""
        from inference import history

        base = history.load_archive(getattr(signal, "result_dir", "") or "")
        prev = (base or {}).get("holdings") or {}
        return _diff_of(signal, prev)

    def predict(self) -> InferenceResult:
        """三步串起来：fetch → inference → report，返回 `InferenceResult`。"""
        self.fetch()
        signal = self.inference()
        return InferenceResult(signal=signal, report=self.report(signal), fetch=self._fetch)

    def __str__(self) -> str:
        """一行可读摘要：策略 · 择时 · 信号日。"""
        return (f"Inference · {getattr(self._strategy, 'label', '') or type(self._strategy).__name__}"
                f" · 择时 {getattr(self._timing, 'label', None) or '无'}"
                f" · {self._asof or '最近已收盘日'}")


# --------------------------------------------------------------------------- #
# 内部
# --------------------------------------------------------------------------- #
def _config_path_of(strategy: Any) -> str:
    """策略配置里带的 `train.yaml` 路径（没有就返回空：抓数交给调用方）。"""
    strategy_cfg = getattr(strategy, "config", None)
    for attr in ("yaml_path", "config_path"):
        path = str(getattr(strategy_cfg, attr, "") or "")
        if path:
            return path
    return ""


def _build_signal(strategy: Any, selection: Any, timing: Any, sample: Any, view: Any,
                  asof: str) -> Any:
    """`Selection`（选股）× `Timing`（择时）→ `StrategySignal`。

    口径：`position = 个股权重 × 当日总仓位`；总仓位取择时序列当日值（缺省满仓）。
    """
    from inference.contract import Holding, StrategySignal

    days = tuple(getattr(selection, "dates", ()) or ())
    day = str(asof or (days[-1] if days else ""))
    rows = dict(getattr(selection, "holdings", {}) or {})
    weights = rows.get(day) or ()
    pos = 1.0
    if timing is not None:
        timing_result = timing.inference(sample, view)
        pos = _position_at(timing_result, day)
    holdings = [Holding(code=str(code_text), position=float(w) * pos) for code_text, w in weights]
    total = round(sum(h.position for h in holdings), 6)
    return StrategySignal(strategy=str(getattr(strategy, "label", "") or ""),
                          kind=str(getattr(strategy, "name", "") or ""),
                          asof=day, stock_weight=total, cash_weight=round(1.0 - total, 6),
                          holdings=holdings)


def _position_at(timing: Any, day: str) -> float:
    """择时序列在 `day` 的仓位（`day` 不在序列里时退化为最后一期，不猜 0）。"""
    dates = tuple(getattr(timing, "dates", ()) or ())
    positions = tuple(getattr(timing, "positions", ()) or ())
    if not dates or not positions:
        return 1.0
    if day in dates:
        return float(positions[dates.index(day)])
    return float(positions[-1])


def _diff_of(signal: Any, prev: Any) -> PositionDiff:
    """`StrategySignal` 与上一次持仓（`{code: weight}`）的对比。"""
    now = {str(h.code): float(h.position) for h in (getattr(signal, "holdings", ()) or ())}
    old = {str(k): float(value) for k, value in dict(prev or {}).items()}
    added = tuple(sorted(set(now) - set(old)))
    removed = tuple(sorted(set(old) - set(now)))
    changed = tuple((code_text, old[code_text], now[code_text]) for code_text in sorted(set(now) & set(old))
                    if abs(now[code_text] - old[code_text]) > 1e-9)
    turnover = 0.5 * (sum(abs(now.get(code_text, 0.0) - old.get(code_text, 0.0))
                          for code_text in set(now) | set(old)))
    return PositionDiff(asof=str(getattr(signal, "asof", "")), prev_asof="",
                        added=added, removed=removed, changed=changed,
                        turnover=round(turnover, 6))


__all__ = ["PositionDiff", "InferenceResult", "Inference"]
