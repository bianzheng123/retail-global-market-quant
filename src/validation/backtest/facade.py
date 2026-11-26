# -*- coding: utf-8 -*-
"""validation.backtest.facade：**回测门面 + 结果集 + 批量入口**（对外三层，内核仍只有 `BacktestEngine`）。

## 用法（两条策略线一致）

```python
from validation.backtest import Portfolio, Backtest, run_backtests

portfolio = Portfolio("小市值周频", trade_days=days, exec_signal=exec_signal,
                      pools=pools, panels=panels, ret_panel=ret, top_n=10,
                      holding_weight="vol_inverse")
bt = Backtest.from_frames(portfolio, spec=BacktestSpec(cost=0.002), trade_days=days,
                          gap=gap, intra=intra, ret=ret, unit="week")
res = bt.run()                      # → BacktestResult（净值/换手/逐笔）
print(res.perf()["annual_return"])

batch = run_backtests(
    Backtest(portfolio, market=bt.market, spec=BacktestSpec(cost=c), unit="week", name=f"cost{c}")
    for c in (0.001, 0.002, 0.003)
)
print(batch.stats())                # 策略 × 指标 表
top = batch["cost0.002"]            # 按名字取；也支持 batch[0]
```

## 三层职责（自外向内）

| 层 | 对象 | 职责 |
|---|---|---|
| 策略 | `Portfolio` | 选股链 → `BacktestInput`（唯一输入契约） |
| 门面 | `Backtest` | 一条回测 = 策略 + 行情 + 配置，`run()` 出一条结果 |
| 批量 | `run_backtests` / `Result` | 多条一起跑，能合并则一次批量推进，否则逐条降级 |

## 批量合并的真实边界（不要假装合并）

`BacktestEngine.run_batch` 的 `overrides` **只认 4 个键**：
`cost` / `margin_rate` / `max_leverage` / `stop_loss`（`api.py::_build_specs`）。
且 `start` / `position_series` / `exit_hints` / `cash_ret` 是**整批共享单值**。

因此 `run_backtests` 逐项校验后才合并：
同一 `MarketPanel` 对象 + 同一 `start` + 同一 `position_series`/`exit_hints`/`cash_ret`
+ 各 `BacktestSpec` **只在上述 4 键上不同**。任一不满足 → 逐条降级并打印一次原因。

> 跨训练/验证/测试段天然不合并：交易日不同 → 面板不同 → 只能各跑一次（这是必要成本，不是重复计算）。

## 不重复计算的三条保证

1. `Backtest.input()` **记忆化**：`Strategy.run()` 只算一次，批量合并路径与单条路径共用同一份输入；
2. 同一条策略被多条 `Backtest` 复用时（只差 `cost` 等），由第 1 条自然复用，`SignalBook` 只建一次 COO；
3. 面板由 `BacktestEngine.from_frames` 的 `_PANEL_CACHE` 复用（同 `gap`/`intra`/`ret` 对象身份），
   网格内不会反复上卡。
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from validation.backtest.engine import BacktestEngine, BacktestResult
from validation.backtest.metrics_api import MetricProvider
from validation.backtest.panel import MarketPanel
from validation.backtest.portfolio import Portfolio
from validation.backtest.backtest_spec import BacktestSpec

__all__ = ["Backtest", "Result", "run_backtests"]

#: `run_batch` 的 `overrides` 能覆盖的 spec 字段（超集会在 `api._build_specs` 报错）。
_OVERRIDABLE = ("cost", "margin_rate", "max_leverage", "stop_loss")


def _ident(obj_ref: Any) -> Any:
    """共享单值的比较键：对象按身份、None 按 None（Series 不能用 `==` 比）。"""
    return None if obj_ref is None else id(obj_ref)


def _spec_fields() -> List[str]:
    return [field_item.name for field_item in fields(BacktestSpec)]


class Backtest:
    """一条回测：策略对象 + 行情面板 + 回测配置 → `BacktestResult`。

    · `market` 可显式传入，也可用 `from_frames(...)` 一步装配（复用面板缓存）；
    · `input()` 惰性且**记忆化**：`Portfolio.run()` 只算一次；
    · `unit` 是迭代单位（`day`/`week`/`biweekly`/`month`/`event`），**不是**调仓频率名。
    """

    def __init__(self, portfolio: Portfolio, market: Optional[MarketPanel] = None,
                 spec: Optional[BacktestSpec] = None, name: Optional[str] = None,
                 unit: str = "day", *, start: Optional[str] = None,
                 position_series: Any = None, exit_hints: Optional[dict] = None,
                 cash_ret: Any = None,
                 metric_hooks: Sequence[MetricProvider] = (),
                 metric_meta: Optional[Mapping[str, Any]] = None) -> None:
        if market is None:
            raise SystemExit(
                "[validation.backtest.facade] Backtest 需要行情面板："
                "宽表请用 Backtest.from_frames(...)，已有面板请传 market=...")
        if not isinstance(portfolio, Portfolio):
            raise SystemExit("[validation.backtest.facade] 第一个参数必须是 Portfolio（策略对象）")
        self.portfolio = portfolio
        self.market = market
        self.spec = spec or BacktestSpec()
        self.name = str(name or portfolio.name)
        self.unit = str(unit or "day").strip().lower()
        self.start = start
        self.position_series = position_series
        # 事件模式：止损提示由策略对象带出（`exit_hints` 是执行侧信息，不进选股链）
        self.exit_hints = exit_hints if exit_hints is not None else portfolio.exit_hints
        self.cash_ret = cash_ret
        # 策略专属指标（2026-11-11，见 `metrics_api`）：不传 = 零开销
        self.metric_hooks: tuple = tuple(metric_hooks or ())
        self.metric_meta: Dict[str, Any] = dict(metric_meta or {})
        self._engine: Optional[BacktestEngine] = None
        self._input = None

    # ------------------------------------------------------------------ #
    @classmethod
    def from_frames(cls, portfolio: Portfolio, spec: Optional[BacktestSpec],
                    trade_days: Sequence[str], *, gap: Any, intra: Any, ret: Any=None,
                    open_px: Any=None, close_px: Any=None, prev_close: Any=None, fill_px: Any=None,
                    limit_map: Any=None, delist_map: Any=None, device: Any=None, cache: bool = True,
                    unit: str = "day", name: Optional[str] = None,
                    start: Optional[str] = None, position_series: Any = None,
                    exit_hints: Optional[dict] = None, cash_ret: Any = None,
                    metric_hooks: Sequence[MetricProvider] = (),
                    metric_meta: Optional[Mapping[str, Any]] = None) -> "Backtest":
        """一步装配：宽表 → `MarketPanel`（按对象身份缓存，网格不重复上卡）→ `Backtest`。"""
        pipe = BacktestEngine.from_frames(
            spec or BacktestSpec(), trade_days, gap=gap, intra=intra, returns=ret,
            open_px=open_px, close_px=close_px, prev_close=prev_close, fill_px=fill_px,
            limit_map=limit_map, delist_map=delist_map, device=device,
            cache=cache, unit=unit)
        backtest_item = cls(portfolio, market=pipe.market, spec=pipe.spec, name=name, unit=unit,
                 start=start, position_series=position_series,
                 exit_hints=exit_hints, cash_ret=cash_ret,
                 metric_hooks=metric_hooks, metric_meta=metric_meta)
        backtest_item._engine = pipe
        return backtest_item

    # ------------------------------------------------------------------ #
    @property
    def engine(self) -> BacktestEngine:
        """内核入口（惰性构造并缓存：同一 `Backtest` 反复 `run` 不重建）。"""
        if self._engine is None:
            self._engine = BacktestEngine(self.market, self.spec, unit=self.unit)
        return self._engine

    def input(self) -> Any:
        """策略产出（**记忆化**：只算一次）。"""
        if self._input is None:
            self._input = self.portfolio.run()
        return self._input

    # ------------------------------------------------------------------ #
    def run(self) -> BacktestResult:
        """跑这一条，返回 `BacktestResult`（策略专属指标进 `result.extras`）。"""
        return self.engine.run(
            self.input(), start=self.start,
            position_series=self.position_series,
            exit_hints=self.exit_hints, cash_ret=self.cash_ret,
            metric_hooks=self.metric_hooks or None,
            metric_meta=self.metric_meta or None)

    def __repr__(self) -> str:
        return f"Backtest({self.name!r}, unit={self.unit!r}, {self.portfolio.describe()})"


# --------------------------------------------------------------------------- #
# 结果集
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    """一批回测的结果集：按名字或序号取单条，可导出「策略 × 指标」表。"""

    backtest_list: List[Backtest]
    results: List[BacktestResult]

    def __post_init__(self) -> None:
        self.backtests: Dict[str, Backtest] = {}
        self._by_name: Dict[str, BacktestResult] = {}
        for backtest_item, result_item in zip(self.backtest_list, self.results):
            if backtest_item.name in self._by_name:
                print(f"[backtest] ⚠️ 结果集里策略名重复：{backtest_item.name!r}（按名字取会返回第一条；"
                      f"请用序号或改 name）", flush=True)
                continue
            self.backtests[backtest_item.name] = backtest_item
            self._by_name[backtest_item.name] = result_item

    # ---- 取数 ----
    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Any:
        return iter(self.results)

    def __getitem__(self, key: Any) -> Any:
        """`result["策略名"]` 或 `result[0]`。"""
        if isinstance(key, str):
            return self._by_name[key]
        return self.results[key]

    # ---- 汇总 ----
    def names(self) -> List[str]:
        return [backtest_item.name for backtest_item in self.backtest_list]

    def perf(self) -> List[Dict[str, Any]]:
        """每条的基础绩效（去掉 `nav` 这类大对象，只留标量指标）。"""
        out = []
        for result_item in self.results:
            row = {key_name: metric_value for key_name, metric_value in result_item.perf().items()
                   if isinstance(metric_value, (int, float))}
            out.append(row)
        return out

    def to_dicts(self) -> List[Dict[str, Any]]:
        """每条 `to_dict()`（旧结构，含 nav/turnover/trade_log）。"""
        return [result_item.to_dict() for result_item in self.results]

    def extras(self) -> Any:
        """「策略 × 策略专属指标」宽表（行 = 策略名；未挂 `metric_hooks` 时列为空）。"""
        import pandas as pd

        index_pos = self.names()
        rows = [dict(result_item.extras) for result_item in self.results]
        return pd.DataFrame(rows, index=index_pos) if rows else pd.DataFrame(index=index_pos)

    def stats(self, include_extras: bool = False) -> Any:
        """「策略 × 指标」宽表（行 = 策略名，列 = 标量绩效指标）。

        `include_extras=True` 时把策略专属指标（`BacktestResult.extras`）并到绩效列后面；
        缺省 `False` 保持既有输出（列集合与顺序不变，避免老调用方按下标取列）。
        同名冲突不静默合并：extras 键与绩效键重名时直接报错，请给指标列加前缀。
        """
        import pandas as pd

        rows = self.perf()
        index_pos = self.names()
        if not rows:
            return pd.DataFrame(index=index_pos)
        frame = pd.DataFrame(rows, index=index_pos)
        if include_extras:
            ex = [dict(result_item.extras) for result_item in self.results]
            if any(ex):
                clash = sorted(set(frame.columns) & set().union(*[set(e) for e in ex]))
                if clash:
                    raise SystemExit(
                        "[validation.backtest.facade] 策略指标列与通用绩效列重名 %s："
                        "请给 provider 的输出加前缀（如 test_ic_mean）" % clash)
                extra = pd.DataFrame(ex, index=index_pos)
                frame = frame.join(extra, how="left")
        return frame

    def __repr__(self) -> str:
        return f"Result({len(self.results)} 条: {self.names()})"


# --------------------------------------------------------------------------- #
# 批量入口
# --------------------------------------------------------------------------- #
def _merge_plan(bts: Sequence[Backtest]) -> Any:
    """能否合并成一次 `run_batch`？能 → `(None, 合并参数)`；不能 → `(原因, None)`。"""
    if len(bts) == 1:
        return None, None
    head = bts[0]
    for backtest_item in bts[1:]:
        if backtest_item.market is not head.market:
            return "行情面板不是同一对象（不同日期段/不同数据）", None
        if backtest_item.start != head.start:
            return f"start 不同（{head.start!r} vs {backtest_item.start!r}）", None
        if _ident(backtest_item.position_series) != _ident(head.position_series):
            return "position_series 不同（run_batch 只接受整批共享单值）", None
        if _ident(backtest_item.exit_hints) != _ident(head.exit_hints):
            return "exit_hints 不同（run_batch 只接受整批共享单值）", None
        if _ident(backtest_item.cash_ret) != _ident(head.cash_ret):
            return "cash_ret 不同（run_batch 只接受整批共享单值）", None
        # 策略指标钩子逐条绑定了各自的策略面板（网格里每个组合一个闭包），不能合并推进
        if _ident(backtest_item.metric_hooks) != _ident(head.metric_hooks) \
                or backtest_item.metric_meta != head.metric_meta:
            return "metric_hooks / metric_meta 不同（逐条指标要各自的上下文）", None
        for name in _spec_fields():
            if name in _OVERRIDABLE:
                continue
            if getattr(backtest_item.spec, name) != getattr(head.spec, name):
                return (f"spec.{name} 不同（{getattr(head.spec, name)!r} vs "
                        f"{getattr(backtest_item.spec, name)!r}，不在 overrides 支持面内）"), None
    overrides = {key_name: [getattr(backtest_item.spec, key_name) for backtest_item in bts] for key_name in _OVERRIDABLE}
    return None, overrides


def run_backtests(*bts: Backtest) -> Result:
    """跑一批回测：能合并则**一次批量推进**（共享行情张量），否则逐条降级。

    合并条件见模块 docstring「批量合并的真实边界」。降级只打印一次原因，不影响结果正确性。
    """
    items = list(bts)
    if not items:
        raise SystemExit("[validation.backtest.facade] run_backtests 至少需要一条回测")
    for backtest_item in items:
        if not isinstance(backtest_item, Backtest):
            raise SystemExit(f"[validation.backtest.facade] run_backtests 只接受 Backtest（得到 {type(backtest_item).__name__}）")

    reason, overrides = _merge_plan(items)
    if len(items) > 1 and reason is None:
        head = items[0]
        results = head.engine.run_batch(
            [backtest_item.input() for backtest_item in items], overrides=overrides,
            start=head.start, position_series=head.position_series,
            exit_hints=head.exit_hints, cash_ret=head.cash_ret, spec=head.spec,
            metric_hooks=head.metric_hooks or None,
            metric_meta=head.metric_meta or None)
        if head.spec.verbose:
            print(f"[backtest] run_backtests：{len(items)} 条合并为一次批量推进"
                  f"（共享 {head.market.shape[0]}×{head.market.shape[1]} 行情张量）", flush=True)
        return Result(items, results)

    if len(items) > 1 and bool(getattr(items[0].spec, "verbose", True)):
        print(f"[backtest] run_backtests：降级为逐条执行——{reason}", flush=True)
    return Result(items, [backtest_item.run() for backtest_item in items])
