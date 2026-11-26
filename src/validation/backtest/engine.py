# -*- coding: utf-8 -*-
"""validation.backtest.engine：**回测唯一入口**——`BacktestEngine`（策略链路调用它）+ 输入/结果对象。

## 用法（两条策略链路一致）

```python
from validation.backtest.engine import BacktestEngine, BacktestInput

pipe = BacktestEngine(panel, spec, unit="week")        # unit 来自配置：day/week/biweekly/month/event
res  = pipe.run(BacktestInput(universe={日: [code]}, weights={执行日: {code: 权重}}))
res.perf(); res.trade_stats(); res.trade_log
```

## 唯一输入：`BacktestInput`

| 字段 | 粒度 | 语义 |
|---|---|---|
| `universe` | **每个交易日** | 当日成分股（显式集合；空集 = 当日无成员 → 持仓剔除）；缺日 = 不约束 |
| `weights` | **每个迭代步** | 目标权重，键 = 执行日；空 dict = 不调仓（`empty_target` 决定是否清仓） |

旧格式 `{日: {code: w}}` 仍可传入（自动归一为 `universe` 全 True），保持一条代码路径。

## 迭代单位

`unit` 决定「哪些交易日会调仓」：`day` / `week` / `biweekly` / `month` / `event`
（见 `validation.backtest.calendar.IterationCalendar`）。**收益仍按交易日出（日频硬契约）**，
所以 `perf` / 基准 / 择时不受单位影响。

## 批量

`run_batch(inputs, overrides=...)` 把 B 组输入同时推进（共享同一份行情张量），
`overrides` 支持 `cost` / `margin_rate` / `max_leverage` / `stop_loss` 的长度 B 数组；
`run()` 就是 `run_batch([data])[0]`，不存在两套代码路径。
"""
from __future__ import annotations

import time
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from validation import metrics as metrics_mod
from validation.backtest.calendar import IterationCalendar
from validation.backtest.metrics_api import (MetricsContext, MetricProvider,  # noqa: F401
                                             format_extras, run_metric_hooks)
from validation.backtest.panel import MarketPanel
from validation.backtest.simulator import BatchSpecs, SimulationLoop
from validation.backtest.backtest_spec import BacktestSpec
from common.util import gpu

__all__ = ["BacktestEngine", "BacktestResult", "BacktestInput", "SignalBook",
           "BatchSpecs", "MarketPanel", "BacktestSpec",
           "MetricsContext", "MetricProvider"]


# --------------------------------------------------------------------------- #
# 一、输入：逐日成分股 + 逐步权重
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BacktestInput:
    """策略交给回测框架的全部信息（唯一输入契约）。

    · `universe`：每个交易日的成分股（显式集合；空集 = 当日无成员，持仓剔除；缺日 = 不约束）
    · `weights`：每个迭代步的目标权重（键 = 执行日；空 dict = 不调仓）

    **两类输入，可单独用也可同时给**（2026-11-07 用户决议）：

    | 输入 | 形态 | 由谁提供 | 语义 |
    |---|---|---|---|
    | 横截面权重（本类） | 每个执行日 `{code: 权重}` | 选股侧（`validation.backtest.portfolio.Portfolio`） | 买哪些标的、各占多少 |
    | 整体仓位（`BacktestEngine.run(position_series=...)`） | 每个交易日一个 `0~1` 的数 | 择时侧（`timings` 的仓位序列） | 总仓位缩放 |

    **同时给出时自动相乘**（`SimulationLoop` 的唯一定点）：`目标权重 × 当日仓位`，
    所以「选股 × 择时」不需要调用方自己算乘积；只给横截面权重 = 满仓运行，
    只给仓位 = 需要同时给 `weights`（否则没有标的可买）。
    """

    universe: Mapping[str, Iterable[str]]
    weights: Mapping[str, Mapping[str, float]] = field(default_factory=dict)


class SignalBook:
    """把 B 组 `BacktestInput` 压成「逐日成分股掩码 + 逐步权重 COO」。

    为什么权重用稀疏：B=100 / T=2856 / N=4227 的稠密 float32 要 4.8GB，
    而真实目标每天只有几十只票（`nnz ≈ B × 执行日数 × 持仓数`），稀疏后百 MB 量级。
    """

    def __init__(self, market: MarketPanel, batches: Sequence[Any],
                 calendar: IterationCalendar) -> None:
        torch_mod = gpu.torch()
        T, N = market.shape
        B = len(batches)
        if B == 0:
            raise SystemExit("[backtest] 输入为空")

        # 成分股掩码：`(T, N)` = 全批共享（所有批都没给 universe 时的缺省）；
        # 只要**有任何一批**给了 universe，就升级成 `(B, T, N)` 逐批独立。
        #
        # 为什么必须逐批（2026-11-21 第二轮修的**既有缺陷**）：旧实现只有一张 `(T, N)` 表，
        # 在 `for b` 里逐批写同一张表 → 后一批的结构**覆盖**前一批。单独 `run()`（B=1）看不出来，
        # 一旦把 universe 各不相同的候选合并成批，前 B-1 条会拿到最后一条的成分股。
        # 实测（`main` 原始代码，B=4 各批 universe 不同）：batch 各批净值全 = 最后一批的，
        # 与逐条 `run()` 相差 3~7%（年化差 0.3~0.6pp）。批量化本身没有错，
        # 错在这个共享表；修成 `(B,T,N)` 后 `run_batch` 与逐条**逐位等价**。
        uni_np = np.ones((T, N), dtype=bool)          # 缺日 = 不约束（全批共享缺省）
        uni_per_b: Optional[np.ndarray] = None        # 有任一批给 universe 后启用
        has = np.zeros((B, T), dtype=bool)
        rows: List[tuple[int, int, int, float]] = []
        n_ignored = 0
        # universe 掩码身份缓存：同一份建池产物的 dict 在多个候选间**是同一个对象**
        # （`run_batch_variants` 复用同一 `BacktestInput`），重建 `(T,N)` 掩码是单次 batch 的 53%。
        # 键用 `id()` + `is` 双校验（与 `_PANEL_CACHE` 同一做法，避免 id 复用误命中）。
        uni_cache: Dict[Any, Any] = {}

        for b, bars_data in enumerate(batches):
            universe, weights = _normalize_input(bars_data)
            if universe is not None:
                if uni_per_b is None:
                    # 第一次出现逐批 universe：把「共享缺省」铺成 B 份起点
                    uni_per_b = np.repeat(uni_np[None, :, :], B, axis=0)
                key = id(universe)
                cached = uni_cache.get(key)
                if cached is not None and cached[0] is universe:
                    uni_per_b[b] = cached[1]
                else:
                    row_block = np.ones((T, N), dtype=bool)
                    _fill_universe(row_block, universe, market)
                    uni_per_b[b] = row_block
                    uni_cache[key] = (universe, row_block)
            calendar.validate(weights.keys()) if hasattr(calendar, "validate") else None
            for day, wrow in (weights or {}).items():
                ti = market.day_index.get(str(day))
                if ti is None:
                    raise SystemExit(
                        f"[backtest] 目标权重的键 {day!r} 不在交易日列表里"
                        f"（区间 {market.trade_days[0]}~{market.trade_days[-1]}）")
                has[b, ti] = True
                for code, weight_value in (wrow or {}).items():
                    cj = market.code_index.get(str(code))
                    if cj is None:
                        n_ignored += 1               # 面板里没有的票（退市/未上市）静默跳过
                        continue
                    value = float(weight_value)
                    if not np.isfinite(value) or value < 0:
                        raise SystemExit(
                            f"[backtest] {day} {code} 目标权重 {weight_value!r} 非法："
                            f"必须是非负有限数（做空未实现）")
                    if value > 0:
                        rows.append((ti, b, cj, value))

        rows.sort(key=lambda row: (row[0], row[1], row[2]))
        if rows:
            t_np = np.array([row[0] for row in rows], dtype=np.int64)
            b_np = np.array([row[1] for row in rows], dtype=np.int64)
            c_np = np.array([row[2] for row in rows], dtype=np.int64)
            v_np = np.array([row[3] for row in rows], dtype=np.float64)
        else:
            t_np = b_np = c_np = np.zeros(0, dtype=np.int64)
            v_np = np.zeros(0, dtype=np.float64)

        t_ptr = np.zeros(T + 1, dtype=np.int64)
        np.add.at(t_ptr, t_np + 1, 1)
        self.t_ptr = np.cumsum(t_ptr)
        dev = market.device
        self._b = torch_mod.from_numpy(b_np).to(dev)
        self._c = torch_mod.from_numpy(c_np).to(dev)
        self._v = torch_mod.from_numpy(v_np).to(dev, torch_mod.float64)
        self.has_target = torch_mod.from_numpy(has).to(dev)
        # `universe`：`(T, N)` 全批共享 或 `(B, T, N)` 逐批独立（有任一批给了 universe 时）
        self.universe = torch_mod.from_numpy(
            uni_np if uni_per_b is None else uni_per_b).to(dev)
        self.n_batch = B
        self.n_rows = int(len(v_np))
        self.n_ignored = int(n_ignored)

    def universe_at(self, ti: int) -> Any:
        """第 `ti` 个交易日的成分股掩码：`(N,)`（全批共享）或 `(B, N)`（逐批独立）。

        调用方（`SimulationLoop`）只按 `[ti]` 取一次，然后与 `hold_mask`（`(B,N)`）做位运算——
        `(N,)` 会自动广播，`(B,N)` 则逐条生效，两条路径都不需要额外分支。
        """
        if self.universe.dim() == 3:            # (B, T, N) 逐批
            return self.universe[:, ti]
        return self.universe[ti]                # (T, N) 全批共享

    def scatter_into(self, ti: int, buffer: Any) -> None:
        """把第 `ti` 个交易日的目标权重写入 `(B, N)` 缓冲区（原地，调用方负责先清零）。"""
        lo, hi = int(self.t_ptr[ti]), int(self.t_ptr[ti + 1])
        if hi > lo:
            sl = slice(lo, hi)
            buffer[self._b[sl], self._c[sl]] = self._v[sl]

    def row_at(self, ti: int, n_batch: int, n_codes: int) -> Any:
        """取第 `ti` 日的 `(B, N)` 稠密目标权重（调试/单测用）。"""
        torch_mod = gpu.torch()
        buffer = torch_mod.zeros((n_batch, n_codes), dtype=torch_mod.float64, device=self._v.device)
        self.scatter_into(ti, buffer)
        return buffer


def _normalize_input(input_data: Any
                     ) -> tuple[Optional[Mapping], Mapping]:
    """`BacktestInput` / 旧 `{日: {code: w}}` → `(universe, weights)`。"""
    if isinstance(input_data, BacktestInput):
        return (input_data.universe or None), (input_data.weights or {})
    if isinstance(input_data, Mapping):
        return None, input_data          # 旧格式：不再做周期校验（向后兼容 wfo/旧调用）
    raise SystemExit(f"[backtest] 输入类型 {type(input_data).__name__} 非法"
                     f"（应为 BacktestInput 或 {{日: {{code: 权重}}}}）")


def _fill_universe(uni_np: np.ndarray, universe: Mapping[str, Iterable[str]],
                   market: MarketPanel) -> None:
    """把 `{日: 成分股}` 写进 `(T, N)` 掩码：命中不足一日则整行 False（= 当日无成员）。

    **向量化（2026-11-21 第二轮）**：原实现内层对每只票各做一次
    `market.code_index.get(str(code))` 再逐个写 `row[cj] = True`。真实折规模
    （974 天 × 池内 1882 只）下 `SignalBook.__init__` 实测 **2.69s / 单次
    `run_batch(9)` 总 5.07s = 53%**，而这份 universe 在建池产物相同的候选之间是**同一份**，
    却被 B 条候选各算一遍。

    现在：一次遍历收集 `(ti, cj)` 下标（内层只做 `dict.get` + `append`），
    再用 `uni_np[ti_arr, cj_arr] = True` 一次写入。**语义逐位不变**：
      · 缺日 = 跳过（等价 `day_index.get(...) is None`）；
      · 命中日先整行置 False（「显式空集合 ⇒ 当日全部 False」的剔除语义）；
      · 面板里没有的票静默忽略（等价 `code_index.get(...) is None`）。
    """
    if not universe:
        return
    day_pos, code_pos = market.day_index, market.code_index
    ti_arr: List[int] = []
    cj_arr: List[int] = []
    for day, members in universe.items():
        ti = day_pos.get(str(day))
        if ti is None:
            continue
        uni_np[ti] = False                       # 显式空集合 ⇒ 整行 False
        for code in members or ():
            cj = code_pos.get(str(code))
            if cj is not None:
                ti_arr.append(ti)
                cj_arr.append(cj)
    if ti_arr:
        uni_np[np.asarray(ti_arr, dtype=np.int64),
               np.asarray(cj_arr, dtype=np.int64)] = True


# --------------------------------------------------------------------------- #
# 二、结果对象
# --------------------------------------------------------------------------- #
@dataclass
class BacktestResult:
    """一条回测结果。净值从 **1.0** 起按日复利（不涉及金额/股数/整手）。"""

    spec: BacktestSpec
    nav: pd.Series                 # 累计净值（1.0 起）
    port_ret: pd.Series            # 日收益（**净**：已扣换手成本与利息）
    gross: pd.Series               # 每日收盘总仓位（Σ权重，可 > 1 = 用了杠杆）
    turnover: List[float]          # 每次真实换手的单边换手率
    cash_turnover: List[float]
    stats: Dict[str, Any]
    trade_log: List[dict] = field(default_factory=list)
    #: 每日换手成本 / 当日净值基数（2026-11-03）。毛收益 = `(1+port_ret)(1+cost_ratio)-1`，
    #: 与净收益**同一路径**加回，不必再跑一遍零成本回测。旧产物缺该字段 → 空 Series。
    cost_ratio: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    #: **策略专属指标**（2026-11-11）：`metric_hooks` 的返回值，键 = 落盘列名（如 `test_ic_mean`）。
    #: 与 `stats` 严格分开——`stats` 是执行计数器（`blocked_buy` / `delist_exits` …），
    #: 调用方会逐项累加成全局计数；策略指标放进去会被求和污染。
    extras: Dict[str, Optional[float]] = field(default_factory=dict)

    # ---- 绩效 ----
    def perf(self) -> dict:
        """组合级绩效（实现在 `validation.metrics.PerformanceMetrics`）。"""
        return metrics_mod.perf({str(key_name): float(value) for key_name, value in self.port_ret.items()})

    def trade_stats(self) -> dict:
        """交易级胜负（胜率 / 赔率 / 盈亏比 / 期望值，未平仓单独计数）。"""
        return metrics_mod.trade_stats(self.trade_log)

    def to_dict(self) -> Dict[str, Any]:
        """`run_portfolio` 的落盘结构（下游按这份 dict 取数）。"""
        return {"port_ret": {str(key_name): float(value) for key_name, value in self.port_ret.items()},
                "nav": {str(key_name): float(value) for key_name, value in self.nav.items()},
                "turnover": list(self.turnover),
                "gross": {str(key_name): float(value) for key_name, value in self.gross.items()},
                "cash_turnover": list(self.cash_turnover),
                # 逐日成本占比（毛收益加回用；空 Series → 空 dict，下游按 0 处理）
                "cost_ratio": {str(key_name): float(value) for key_name, value in self.cost_ratio.items()},
                "stats": dict(self.stats),
                # 策略专属指标（未传 metric_hooks 时为空 dict；与 stats 分开落盘）
                "extras": dict(self.extras),
                "trade_log": list(self.trade_log)}

    def to_triple(self) -> Any:
        """`(port_ret, turnover, stats)`——旧 `run_factor_backtest` 的返回形态。"""
        return ({str(key_name): float(value) for key_name, value in self.port_ret.items()},
                list(self.turnover), dict(self.stats))

    def __repr__(self) -> str:
        perf_metrics = self.perf()
        tail = format_extras(self.extras)
        return (f"BacktestResult({len(self.port_ret)} 天, 年化 {perf_metrics['annual_return']:.2%}, "
                f"MDD {perf_metrics['max_drawdown']:.2%}, 换手日 {len(self.turnover)}, "
                f"交易 {len(self.trade_log)} 笔"
                + (f", 策略指标 {tail}" if tail else "") + ")")


# --------------------------------------------------------------------------- #
# 三、回测唯一入口
# --------------------------------------------------------------------------- #
class BacktestEngine:
    """策略链路的回测入口（唯一）。持有行情张量 + 回测配置，接收逐日信号，产出 `BacktestResult`。

    · `market` 只装配一次（`MarketPanel` 常驻显存），可反复 `run` 不同输入；
    · `unit` 是**迭代单位**（`day`/`week`/`biweekly`/`month`/`event`），决定哪些交易日调仓；
    · `run_batch` 一次推进 B 组输入，用于参数扫描（共享行情，不重复上卡）。
    """

    _PANEL_CACHE: Dict[Any, Any] = {}

    def __init__(self, market: MarketPanel, spec: Optional[BacktestSpec] = None,
                 unit: str = "day") -> None:
        if not isinstance(market, MarketPanel):
            raise SystemExit("[backtest] 第一个参数必须是 MarketPanel"
                             "（DataFrame 请先走 BacktestEngine.from_frames）")
        self.market = market
        self.spec = spec or BacktestSpec()
        # 执行日偏移由 `fill_at` 唯一推导（`spec.EXEC_OFFSET`）：`same_close` = 当天成交，
        # 其余 = 下一交易日。日历只消费这个数字，成交价由 `fills/` 负责。
        self.calendar = IterationCalendar(market.trade_days, unit,
                                          exec_offset=self.spec.exec_offset())
        self.unit = self.calendar.unit
        if self.spec.allow_leverage:
            print(f"[backtest] 杠杆已开启：总仓位门限 {self.spec.max_leverage:.2f}x / "
                  f"融资年化 {self.spec.margin_rate:.2%}（超限等比缩放并告警，不强平）；"
                  f"迭代单位 {self.unit}", flush=True)
        else:
            print(f"[backtest] 未开杠杆：总仓位门限 1.0（目标权重 >1 会被等比缩放并告警）；"
                  f"迭代单位 {self.unit}", flush=True)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_frames(cls, spec: BacktestSpec, trade_days: Sequence[str], *,
                    gap: Any, intra: Any, returns: Any = None,
                    open_px: Any = None, close_px: Any = None,
                    prev_close: Any = None, fill_px: Any = None,
                    limit_map: Any = None, delist_map: Any = None,
                    device: Any = None, cache: bool = True,
                    unit: str = "day") -> "BacktestEngine":
        """一步装配：宽表 → `MarketPanel`（可选按对象身份缓存，网格回测不重复上卡）。"""
        if not cache:
            return cls(MarketPanel.from_frames(
                trade_days, gap, intra, ret=returns, open_px=open_px, close_px=close_px,
                prev_close=prev_close, fill_px=fill_px, limit_map=limit_map,
                delist_map=delist_map, device=device), spec, unit=unit)
        key = (id(gap), id(intra), id(returns), len(trade_days),
               str(trade_days[0]) if len(trade_days) else "",
               len(limit_map or {}), len(delist_map or {}), id(fill_px), id(delist_map))
        hit = cls._PANEL_CACHE.get(key)
        if hit is not None and hit["gap"] is gap and hit["ret"] is returns:
            return cls(hit["panel"], spec, unit=unit)
        panel = MarketPanel.from_frames(
            trade_days, gap, intra, ret=returns, open_px=open_px, close_px=close_px,
            prev_close=prev_close, fill_px=fill_px, limit_map=limit_map,
            delist_map=delist_map, device=device)
        cls._PANEL_CACHE.clear()
        cls._PANEL_CACHE[key] = {"panel": panel, "gap": gap, "ret": returns}
        return cls(panel, spec, unit=unit)

    # ------------------------------------------------------------------ #
    def _calendar_for(self, spec: BacktestSpec) -> IterationCalendar:
        """按 `spec.fill_at` 取日历（2026-11-07）。

        构造时日历按 `self.spec` 建；但 `run(..., spec=other)` / `run_batch(..., spec=other)`
        允许传入不同 `fill_at`（例如先用缺省口径做基准，再用 `same_close` 做敏感性）。
        偏移不同必须**重建**，否则权重键按旧执行日校验 → 「执行日错位却无人报错」。
        """
        if spec.exec_offset() == self.calendar.exec_offset:
            return self.calendar
        if spec.verbose:
            print(f"[backtest] 成交口径切换 fill_at={spec.fill_at}（执行日偏移 "
                  f"{self.calendar.exec_offset}→{spec.exec_offset()}），日历重建", flush=True)
        return IterationCalendar(self.market.trade_days, self.unit,
                                 exec_offset=spec.exec_offset())

    # ------------------------------------------------------------------ #
    def run(self, market_data: Any, *, start: Optional[str] = None,
            position_series: Any = None,
            exit_hints: Optional[dict] = None, cash_ret: Any = None,
            spec: Optional[BacktestSpec] = None,
            metric_hooks: Optional[Sequence[MetricProvider]] = None,
            metric_meta: Optional[Mapping[str, Any]] = None) -> BacktestResult:
        """单条回测（内部就是 `run_batch([data])[0]`，没有第二套代码路径）。"""
        return self.run_batch([market_data], start=start, position_series=position_series,
                              exit_hints=exit_hints, cash_ret=cash_ret, spec=spec,
                              metric_hooks=metric_hooks, metric_meta=metric_meta)[0]

    # ------------------------------------------------------------------ #
    def run_batch(self, data_list: Sequence, *,
                  overrides: Optional[Mapping[str, Sequence]] = None,
                  start: Optional[str] = None, position_series: Any = None,
                  exit_hints: Optional[dict] = None, cash_ret: Any = None,
                  spec: Optional[BacktestSpec] = None,
                  metric_hooks: Optional[Sequence[MetricProvider]] = None,
                  metric_meta: Optional[Mapping[str, Any]] = None) -> List[BacktestResult]:
        """B 组输入同时推进。

        `overrides`：`{"cost": [...], "margin_rate": [...], "max_leverage": [...],
        "stop_loss": [...]}`，每个值长度必须为 B（或长度 1 = 全部同值）。

        `metric_hooks`（2026-11-11）：策略专属指标的扩展点，见 `metrics_api`。
        参数名不叫 `metrics` —— 本类已有 `metrics(result, ...)` 方法返回完整绩效，同名会混淆。
        不传 = 零开销，`BacktestResult.extras` 为空、数值与引入前逐位一致。
        """
        spec0 = spec or self.spec
        market = self.market
        T, _N = market.shape
        t0 = time.time()

        calendar = self._calendar_for(spec0)
        book = SignalBook(market, list(data_list), calendar)
        B = book.n_batch
        if book.n_ignored and spec0.verbose:
            print(f"[backtest] ⚠️ 目标权重里有 {book.n_ignored} 个代码不在面板里（已忽略）",
                  flush=True)

        specs = self._build_specs(spec0, overrides, B)
        start_idx = _start_index(market, start)

        raw = SimulationLoop(
            market, book, specs, start_idx=start_idx,
            position_series=_align_position_series(position_series, market, B),
            exit_hints=exit_hints,
            cash_ret=_align_series(cash_ret, market, name="cash_ret"),
            collect_trades=spec0.collect_trades, verbose=spec0.verbose).run()

        # ---- 组装结果（每条一列）----
        days = market.trade_days[start_idx:]
        out: List[BacktestResult] = []
        for b in range(B):
            rets = pd.Series(raw["port_ret"][start_idx:, b], index=days, dtype="float64")
            navs = pd.Series(raw["nav"][start_idx:, b], index=days, dtype="float64")
            gross = pd.Series(raw["gross"][start_idx:, b], index=days, dtype="float64")
            turn_mask = raw["turnover"][start_idx:, b] > 0
            # 逐日成本占比：毛收益加回用（缺键 = 老引擎产物，给空 Series 走降级）
            cost_raw = raw.get("cost_ratio")
            costs = (pd.Series(cost_raw[start_idx:, b], index=days, dtype="float64")
                     if cost_raw is not None else pd.Series(dtype="float64"))
            out.append(BacktestResult(
                spec=spec0, nav=navs, port_ret=rets, gross=gross,
                turnover=[float(turnover_value) for turnover_value in raw["turnover"][start_idx:, b][turn_mask]],
                cash_turnover=[float(turnover_value) for turnover_value in raw["cash_turnover"][start_idx:, b]],
                stats=raw["stats"][b], trade_log=raw["trade_log"][b],
                cost_ratio=costs))

        # ---- 策略专属指标（post-processing，不参与记账）----
        # 必须在「结果对象已成形」之后算：provider 要吃 port_ret/nav/trade_log 与本次输入。
        if metric_hooks:
            meta = dict(metric_meta or {})
            trade_days = [str(day_string) for day_string in days]
            for b, batch_result in enumerate(out):
                batch_result.extras = run_metric_hooks(metric_hooks, MetricsContext(
                    result=batch_result, inputs=data_list[b], trade_days=trade_days,
                    unit=self.unit, meta=dict(meta)))

        if spec0.verbose:
            dt = time.time() - t0
            print(f"[backtest] {B} 条 × {len(days)} 天 完成：{dt:.2f}s"
                  f"（目标权重非零 {book.n_rows} 项，行情 {T}×{_N} 常驻显存）；"
                  f"迭代单位 {self.unit}", flush=True)
            _log_leverage(out, spec0)
            _log_exec(out)
            for result_item in out:
                line = format_extras(result_item.extras)
                if line:                     # 未传 metric_hooks 时一行都不打印
                    print(f"[backtest] 策略指标：{line}", flush=True)
        return out

    # ------------------------------------------------------------------ #
    def metrics(self, result: BacktestResult, *, benches: Any = None,
                trade_log: Any = None) -> dict:
        """便利方法：组合级完整指标（委托 `PerformanceMetrics.full`）。"""
        return metrics_mod.full_metrics(
            {str(key_name): float(value) for key_name, value in result.port_ret.items()},
            benches=benches, trade_log=trade_log if trade_log is not None else result.trade_log)

    # ------------------------------------------------------------------ #
    def _build_specs(self, spec0: BacktestSpec, overrides: Optional[Mapping[str, Sequence]],
                     B: int) -> BatchSpecs:
        """把 spec + overrides 展开成 `(B,)` 张量（`B=1` 是 batch 的特例）。"""
        torch_mod = gpu.torch()
        dev = self.market.device
        ov = dict(overrides or {})
        unknown = set(ov) - {"cost", "margin_rate", "max_leverage", "stop_loss"}
        if unknown:
            raise SystemExit(f"[backtest] overrides 有未知键 {sorted(unknown)}"
                             f"（可选 cost / margin_rate / max_leverage / stop_loss）")

        def _col(key: str, default: Any) -> Any:
            vals = ov.get(key)
            if vals is None:
                vals = [default] * B
            else:
                vals = list(vals)
                if len(vals) == 1 and B > 1:
                    vals = vals * B
                if len(vals) != B:
                    raise SystemExit(f"[backtest] overrides[{key!r}] 长度 {len(vals)} ≠ B={B}")
            if key == "stop_loss":
                values_array = np.array([np.nan if number_value is None else float(number_value) for number_value in vals], dtype="float64")
            else:
                values_array = np.array([float(number_value) for number_value in vals], dtype="float64")
            return torch_mod.from_numpy(values_array).to(dev, torch_mod.float64)

        max_lev = _col("max_leverage", spec0.effective_max_leverage)
        if not bool(spec0.allow_leverage):
            max_lev = torch_mod.ones(B, dtype=torch_mod.float64, device=dev)
            margin = torch_mod.zeros(B, dtype=torch_mod.float64, device=dev)
        else:
            margin = _col("margin_rate", spec0.effective_margin_rate)

        return BatchSpecs(
            cost=_col("cost", spec0.cost), margin_rate=margin, max_leverage=max_lev,
            stop_loss=_col("stop_loss", spec0.stop_loss),
            cost_plan=dict(spec0.cost_plan or {}) or None,
            fill_at=spec0.fill_at, fill_to_full=spec0.fill_to_full,
            empty_target=spec0.empty_target, no_trade_band=spec0.no_trade_band,
            position_mode=spec0.position_mode, cash_cost=spec0.cash_cost,
            delist_recovery=spec0.delist_recovery,
            extra={"collect_trades": spec0.collect_trades})


# --------------------------------------------------------------------------- #
# 四、内部工具
# --------------------------------------------------------------------------- #
def _align_series(series_obj: Any, market: MarketPanel, name: str = "series"
                  ) -> np.ndarray:
    """`{日: 值}` / `(T,)` → `(T,)` 张量（缺日 = 中性值）。

    **整体仓位序列（`position_series`）**：取值必须落在 `[0, 1]`（0 = 空仓、1 = 满仓），
    非有限值直接报错——它乘在横截面目标权重上（`SimulationLoop` 的自动缩放），
    越界会静默放大杠杆或把组合清零。映射形态里缺的交易日按 1.0（满仓）填充并计数，
    `run_batch` 在 `verbose` 下打印一次，避免「忘了写某天」变成静默的满仓假设。
    """
    if series_obj is None:
        return None
    torch_mod = gpu.torch()
    T = len(market.trade_days)
    is_pos = (name == "position_series")
    if isinstance(series_obj, Mapping):
        fill = 1.0 if is_pos else 0.0
        values_array = np.full(T, fill, dtype="float64")
        hit = 0
        for trade_date, number_value in series_obj.items():
            i = market.day_index.get(str(trade_date))
            if i is None or number_value is None:
                continue
            float_value = float(number_value)
            if not np.isfinite(float_value):
                raise SystemExit(
                    f"[backtest] {name}[{trade_date}]={number_value!r} 不是有限数：仓位/规模序列必须可数")
            if is_pos and not (-1e-9 <= float_value <= 1.0 + 1e-9):
                raise SystemExit(
                    f"[backtest] {name}[{trade_date}]={float_value} 越界：整体仓位必须在 [0, 1]"
                    "（0=空仓 / 1=满仓；杠杆由 BacktestSpec.max_leverage 统一控制）")
            values_array[i] = min(max(float_value, 0.0), 1.0) if is_pos else float_value
            hit += 1
        if is_pos and hit < T:
            print(f"[backtest] {name} 覆盖 {hit}/{T} 个交易日，其余按满仓 1.0 填充",
                  flush=True)
    else:
        values_array = np.asarray(series_obj, dtype="float64")
        if values_array.shape != (T,):
            raise SystemExit(f"[backtest] {name} 形状 {values_array.shape} ≠ {(T,)}")
        if not np.all(np.isfinite(values_array)):
            raise SystemExit(f"[backtest] {name} 含非有限值（NaN/Inf）：请先清洗")
        if is_pos and (values_array.min() < -1e-9 or values_array.max() > 1.0 + 1e-9):
            raise SystemExit(
                f"[backtest] {name} 取值 [{values_array.min():.4f}, {values_array.max():.4f}] 越界："
                "整体仓位必须在 [0, 1]")
    return torch_mod.from_numpy(values_array).to(market.device, torch_mod.float64)


def _align_position_series(series_obj: Any, market: MarketPanel, batch: int) -> Any:
    """`position_series` → `(T,)`（整批共享）或 `(T, B)`（逐条独立）。

    网格里每个候选可以有自己的择时仓位（`strategy_timings` 的每一档），旧实现只接受
    「整批共享一条」→ `_merge_plan` 必须拒绝合并、退回逐条 `run()`；A 股折内 42 条候选
    实测因此全是 `B=1`（engine 占整条链路 70%）。

    **只接受「B 条全部给出序列」或「整批一条」两种形态**，不允许 `None` 与序列混排：
    `None` 走的是「不做择时」的另一条代码路径（`p_exec is None`），与「仓位序列恰好全 1.0」
    在浮点上不等价（实测 1e-15 级差异）。混排时由调用方拆成两批，本函数直接报错，
    避免静默产生与逐条运行不同的数值。
    """
    if series_obj is None:
        return None
    torch_mod = gpu.torch()
    per_batch = (isinstance(series_obj, Sequence) and not isinstance(series_obj, (str, bytes, Mapping))
                 and len(series_obj) == batch and batch > 1
                 and all(isinstance(item, (Mapping, list, tuple)) for item in series_obj))
    if (isinstance(series_obj, Sequence) and not isinstance(series_obj, (str, bytes, Mapping))
            and len(series_obj) == batch and batch > 1
            and any(isinstance(item, (Mapping, list, tuple)) for item in series_obj)
            and any(item is None for item in series_obj)):
        raise SystemExit(
            "[backtest] position_series 不能混排 None 与序列：\n"
            "  None = 该条不择时（走 `p_exec is None` 的另一条路径），与「全 1.0 序列」\n"
            "  在浮点上不等价。请把同一批里不带择时的候选单独成一批。")
    if not per_batch:
        return _align_series(series_obj, market, name="position_series")
    columns = []
    for item in series_obj:
        aligned = _align_series(item, market, name="position_series")
        if aligned is None:
            raise SystemExit(
                "[backtest] position_series 不能混排 None 与序列：\n"
                "  None = 该条不择时（走 `p_exec is None` 的另一条路径），与「全 1.0 序列」\n"
                "  在浮点上不等价。请把同一批里不带择时的候选单独成一批。")
        columns.append(aligned)
    return torch_mod.stack(columns, dim=1)


def _start_index(market: MarketPanel, start: Optional[str]) -> int:
    """起始日 → 交易日索引（早于它的交易日不计净值）。"""
    if not start:
        return 0
    start_index = bisect_left(market.trade_days, str(start))
    if start_index >= len(market.trade_days):
        raise SystemExit(f"[backtest] start={start} 超出回测区间"
                         f"（{market.trade_days[0]}~{market.trade_days[-1]}）")
    return start_index


def _log_leverage(results: Iterable[BacktestResult], spec: BacktestSpec) -> None:
    """杠杆超限告警汇总（超门限要 log 提醒并按比例降杠杆）。"""
    rows = [result_item for result_item in results if result_item.stats.get("leverage_clipped")]
    if not rows:
        return
    lim = spec.effective_max_leverage
    print(f"[backtest] ⚠️ 目标权重超门限（{lim:.2f}x）：共 {len(rows)} 条序列发生等比缩放",
          flush=True)
    for result_item in rows[:10]:
        stats_dict = result_item.stats
        days = "、".join(stats_dict.get("leverage_clip_sample_days") or [])
        print(f"    · {stats_dict['leverage_clipped']} 次 / 最大原始 Σw "
              f"{stats_dict['leverage_clip_max_raw']:.4f} / 累计削减 {stats_dict['leverage_clip_sum']:.4f}"
              f"（示例 {days}）", flush=True)
    if len(rows) > 10:
        print(f"    … 另有 {len(rows) - 10} 条序列同样发生缩放（明细见各条 stats）", flush=True)


def _log_exec(results: Iterable[BacktestResult]) -> None:
    """执行统计汇总（买不进 / 卖不出 / 退市计数 + 换手率）。"""
    results = list(results)
    keys = ("blocked_buy", "blocked_sell", "no_open", "delist_exits", "n_trades")
    tot = {key_name: sum(int(result_item.stats.get(key_name, 0) or 0) for result_item in results) for key_name in keys}
    if any(tot.values()):
        print(f"[backtest] 执行：买不进 {tot['blocked_buy']} 次 / 卖不出 {tot['blocked_sell']} 次 / "
              f"停牌缺数据 {tot['no_open']} 次 / 退市归零 {tot['delist_exits']} 笔 / "
              f"真实换手日 {tot['n_trades']}", flush=True)
    # 换手汇总（2026-11-03）：与成本同源的单边换手，独立于「不可成交」计数打印
    turns = [float(turnover_value) for result_item in results for turnover_value in (result_item.turnover or ())]
    n_days = max((len(result_item.port_ret) for result_item in results), default=0)
    ts = metrics_mod.turnover_stats(turns, n_days)
    if ts["avg_turnover"] is not None:
        print(f"[backtest] 换手：平均单边 {ts['avg_turnover']:.1%}/次 / 年化 "
              f"{ts['annual_turnover']:.1f}x（真实换手 {ts['n_rebalance']} 次 / "
              f"{n_days} 个交易日）", flush=True)
    over = sum(int(result_item.stats.get("gross_over_limit", 0) or 0) for result_item in results)
    if over:
        print(f"[backtest] ⚠️ {over} 个「交易日·序列」收盘总仓位超过门限"
              f"（卖不出导致，按无强平口径保留）", flush=True)
