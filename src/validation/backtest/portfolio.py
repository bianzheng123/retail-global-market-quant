# -*- coding: utf-8 -*-
"""validation.backtest.portfolio：**一条策略 = 一个对象**（选股链的唯一表达处）。

2026-11-07 用户决议：「这八个算法合并成为一个，他们是一个有机的整体，而不是可以分拆的个体」。
因此本模块**不提供** Algo / AlgoStack 这类可拼装零件，只有 `Portfolio` 一个类 + **六段固定阶段**。

## 为什么必须是一个对象（不可拆的理由）

选股链的数据流是**单向且连续**的一条：

```
① 池成员(pools[signal_day])
   → ② 剔已退市
   → ③ 截面排序（全序 ranked）
   → ④ 缓冲带（需要上一期的 picks）
   → ⑤ 取前 top_n
   → ⑥ 定权（需要 picks + 当日市值/波动）
   → ⑦ 槽位缩放
```

- ④ 依赖 ③ 的**完整有序名单**，⑤ 依赖 ④ 的输出，⑥ 依赖 ⑤ 的最终名单；
- ④ 的 `_last_picks` 是**跨期状态**，拆成外部零件后「谁持有状态」就说不清；
- bt 式 `temp["selected"]` / `temp["ranked"]` 用**字典键当接口**：顺序错、漏一步、键名拼错
  都只在运行时静默出错，没有类型约束。

所以六段写成私有方法、顺序写死、状态留在实例上。代价：将来加「行业中性」「单票上限」
这类新步骤**只能改本类内部**，不能外部插拔（用户已确认接受）。

## 两种模式（同一个类）

| `mode` | 走哪几段 | 谁提供候选 |
|---|---|---|
| `composite`（多因子） | ①→⑦ 全走 | `pools[signal_day]` + 因子面板排序 |
| `event`（美股财报） | 跳过 ③④⑤，直接吃 `targets` | 调用方预算好的事件调度产物 |

**事件扫描逻辑不在这里**：`equity_selection/earnings_event/signals.py::build_schedule` 含市场分支
（A 股 T+1），属策略专属，搬进中立层会违反「两条策略线互不 import」与「策略代码与市场解耦」。
本类只接收它的产出（`targets` / `exit_hints`）。

## 择时仓位为什么不在这里

`position_series`（组合择时仓位）由 `Backtest` 传给内核 `SimulationLoop` **统一施加**
（`BacktestEngine.run(position_series=...)`）。本类若再乘一次就会双重缩放——
「一笔乘数只允许有一个施加点」是硬约定；因此 `_scale` 只做**槽位缩放**。

## 与旧 `TargetBuilder` 的关系（已被本类取代）

`TargetBuilder` 的 ①~⑥ 与本类**逐位等价**（同一个 `CrossSectionSelector` / `WeightScheme` /
`trailing_vol` / `delisted_by`），只是从「参数平铺」变成「一个对象」。等价性由
`test/validation/backtest/test_backtest_equivalence.py` 的 golden 断言守住。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from validation.backtest.engine import BacktestInput
from validation.backtest.delist import delisted_by
from validation.backtest.weighting import CrossSectionSelector, WeightScheme, trailing_vol

__all__ = ["Portfolio"]


class Portfolio:
    """一条策略（选股链）。`run()` 产出回测框架的唯一输入 `BacktestInput`。

    **六段固定阶段**（顺序不可调换，见模块 docstring）：

    | 段 | 方法 | 做什么 |
    |---|---|---|
    | ① | `_members(signal_day)` | 当期池成员（`composite` 模式） |
    | ② | `_tradable(codes, exec_day)` | 剔除已退市 |
    | ③ | `_rank(signal_day, codes)` | 因子面板 z-score 合成打分 → 全序名单 |
    | ④ | `_pick(ranked)` | 缓冲带状态机（跨期状态 `_last_picks` 在实例上） |
    | ⑤ | `_weigh(picks, exec_day)` | 定权（`equal` / `inverse_market_cap` / `vol_inverse`） |
    | ⑥ | `_scale(weights, exec_day)` | 槽位缩放（空槽 = 现金，事件模式用） |

    构造参数分三组：**数据**（只持引用，不复制面板）、**选股**、**定权**。
    所有参与判定的数值**不设缺省**（阈值真身在 `config/` 与 `train.yaml`）。
    """

    MODES = ("composite", "event")

    def __init__(self, name: str, *, mode: str = "composite",
                 trade_days: Sequence[str], exec_signal: Mapping[str, str],
                 holding_weight: str = "equal",
                 pools: Optional[Mapping[str, Iterable[str]]] = None,
                 delist_map: Optional[Mapping[str, str]] = None,
                 panels: Optional[Sequence[Any]] = None,
                 ret_panel: Any = None,
                 top_n: Optional[int] = None,
                 hold_buffer: Optional[float] = None,
                 hw_params: Optional[Mapping[str, Any]] = None,
                 mv_loader: Any = None,
                 targets: Optional[Mapping[str, Mapping[str, float]]] = None,
                 exit_hints: Optional[Mapping[str, Mapping[str, str]]] = None,
                 universe_codes: Optional[Iterable[str]] = None,
                 n_slots: Optional[int] = None) -> None:
        mode = str(mode or "composite").strip().lower()
        if mode not in self.MODES:
            raise SystemExit(f"[portfolio] mode={mode!r} 非法（可选 {list(self.MODES)}）")
        self.name = str(name)
        self.mode = mode
        self.trade_days: List[str] = [str(day_text) for day_text in trade_days]
        self.exec_signal: Dict[str, str] = {str(day_key): str(value)
                                            for day_key, value in (exec_signal or {}).items()}
        self.pools = pools or {}
        self.delist_map = delist_map
        self.panels = list(panels or ())
        self.ret_panel = ret_panel
        self.hw_params = hw_params
        self.mv_loader = mv_loader
        self.scheme = WeightScheme.from_name(holding_weight, **(hw_params or {}))
        self.exit_hints = exit_hints

        # ---- 缓冲带（④）：1.0 = 关闭，等价「每期直接取前 top_n」----
        self.hold_buffer = float(1.0 if hold_buffer is None else hold_buffer)
        if self.hold_buffer < 1.0:
            raise SystemExit(
                f"[portfolio] hold_buffer={self.hold_buffer} 非法：应 ≥ 1.0"
                "（1.0 = 关闭缓冲带，等价「每期重选前 top_n」）")

        # ---- 分模式校验：缺参数在构造期就失败，不要等到跑到一半 ----
        if mode == "composite":
            if top_n is None:
                raise SystemExit("[portfolio] composite 模式必须给 top_n（持仓数，来自 train.yaml）")
            self.top_n = int(top_n)
            if self.top_n <= 0:
                raise SystemExit(f"[portfolio] top_n={top_n!r} 非法：必须为正整数")
            if not self.panels:
                raise SystemExit("[portfolio] composite 模式必须给 panels（因子面板序列）")
            if not pools:
                raise SystemExit(
                    "[portfolio] composite 模式必须给 pools（逐日候选成员 {日期: [代码]}）：\n"
                    "  缺池 ≠ 当日无成员：没有候选域时回测会静默空仓（或把全市场当候选），\n"
                    "  两种都不是策略口径。来源 = train.yaml 的 stock_candidates 逐日解析"
                    "（s6_backtest/market.py::build_shared_market → resolve_pool）。")
            self.targets: Dict[str, Dict[str, float]] = {}
        else:
            if not targets:
                raise SystemExit(
                    "[portfolio] event 模式必须给 targets（事件调度产物 {执行日: {code: 权重}}）")
            self.top_n = int(top_n) if top_n else 0
            self.targets = {str(day_key): {str(stock_code): float(value) for stock_code, value in (weight_value or {}).items()}
                            for day_key, weight_value in targets.items()}
            if not self.exec_signal:
                # event 单位：执行日即信号日（与 `run.py` 的 `{d: d}` 一致）
                self.exec_signal = {day_text: day_text for day_text in self.targets}
        self.universe_codes = [str(stock_code) for stock_code in (universe_codes or ())]
        self.n_slots = int(n_slots) if n_slots else 0

        self._keep_k = int(math.ceil(self.hold_buffer * self.top_n)) if self.top_n else 0
        self._last_picks: List[str] = []
        self._pos = {day_text: i for i, day_text in enumerate(self.trade_days)}
        self._input: Optional[BacktestInput] = None

    # ------------------------------------------------------------------ #
    # ① 池成员
    # ------------------------------------------------------------------ #
    def _members(self, signal_day: Optional[str]) -> List[str]:
        """当期可选范围：`pools[signal_day]`；缺池 = 空列表（当日无成员）。"""
        if not self.pools or not signal_day:
            return []
        return [str(stock_code) for stock_code in (self.pools.get(signal_day) or ())]

    # ------------------------------------------------------------------ #
    # ② 剔已退市
    # ------------------------------------------------------------------ #
    def _tradable(self, codes: Iterable[str], exec_day: str) -> List[str]:
        """剔除在执行日已退市的票（`delist_date <= exec_day`）。

        ⚠️ 判据用的是**执行日**而非信号日：与 `TargetBuilder.weights()` 逐位一致
        （信号日尚未退市、执行日已退市的票不应再买）。
        """
        if not self.delist_map:
            return list(codes)
        return [stock_code for stock_code in codes if not delisted_by(self.delist_map, stock_code, exec_day)]

    # ------------------------------------------------------------------ #
    # ③ 截面排序
    # ------------------------------------------------------------------ #
    def _rank(self, signal_day: str, codes: Sequence[str]) -> List[str]:
        """因子面板合成打分 → 降序名单（全序，供缓冲带使用）。"""
        return CrossSectionSelector(self.panels, self.ret_panel, self.top_n).rank(
            signal_day, list(codes))

    # ------------------------------------------------------------------ #
    # ④ 缓冲带
    # ------------------------------------------------------------------ #
    def _pick(self, ranked: List[str]) -> List[str]:
        """从完整降序名单里选出本期 top_n（跨期状态 `_last_picks` 在实例上）。

        `buffer = 1.0`（K = top_n）时：`keep ⊆ ranked[:top_n]`，再按排名补齐 →
        结果恒等于 `ranked[:top_n]`（与旧实现逐位一致）。
        """
        if not ranked:
            return []
        last = set(self._last_picks)
        keep = [stock_code for stock_code in ranked[:self._keep_k] if stock_code in last]      # 老票：仍在缓冲区内就留
        keep_set = set(keep)
        picked = set((keep + [stock_code for stock_code in ranked if stock_code not in keep_set])[:self.top_n])
        # 输出恒按**当日排名**排序（与「直接取前 top_n」同序；等权/市值/波动加权都与顺序无关，
        # 但保持同序能让 buffer=1.0 与旧实现逐位相等，便于回归断言）
        return [stock_code for stock_code in ranked if stock_code in picked]

    # ------------------------------------------------------------------ #
    # ⑤ 定权
    # ------------------------------------------------------------------ #
    def _weigh(self, picks: Sequence[str], exec_day: str) -> Dict[str, float]:
        """按 `holding_weight` 方案定权（Σ=1）。市值/波动**懒加载**：只有对应方案才读盘。"""
        if self.scheme.name == "equal":
            return self.scheme.weights(list(picks), None, None)
        i = self._pos.get(exec_day, 0)
        mv_of_day = (self.mv_loader(exec_day)
                     if (self.scheme.name != "equal" and self.mv_loader) else None)
        vol_of_day = (trailing_vol(self.ret_panel, self.trade_days, i, list(picks),
                                   self.hw_params)
                      if self.scheme.name == "vol_inverse" else None)
        return self.scheme.weights(list(picks), mv_of_day, vol_of_day)

    # ------------------------------------------------------------------ #
    # ⑥ 槽位缩放
    # ------------------------------------------------------------------ #
    def _scale(self, weights: Mapping[str, float], exec_day: str) -> Dict[str, float]:
        """槽位缩放：`× 已持仓只数 / 槽位数`（空槽 = 现金，事件策略的语义）。

        只在 `event` 模式且给了 `n_slots` 时生效；`composite` 模式不做（满仓语义）。
        择时仓位**不在这里**加乘——见模块 docstring「择时仓位为什么不在这里」。
        """
        weight_value = dict(weights or {})
        if self.mode != "event" or not self.n_slots or not weight_value:
            return weight_value
        if self.scheme.name == "equal":
            # 等权时事件日程已按 `1/n_slots` 给定目标，再缩放会重复；原样返回（逐位一致）
            return weight_value
        scale = len(weight_value) / max(int(self.n_slots), 1)
        return {stock_code: value * scale for stock_code, value in weight_value.items()}

    # ------------------------------------------------------------------ #
    # 组装
    # ------------------------------------------------------------------ #
    def _universe(self) -> Dict[str, set]:
        """逐日成分股：`composite` 用池；`event` 用静态名单（每日相同集合）。

        缺池/缺名单 → 返回 `{}`（框架语义「不约束」），与旧 `universe_of_day=None` 等价。
        """
        if self.mode == "composite":
            if not self.pools:
                return {}
            return {day_text: set(map(str, (self.pools.get(day_text) or ()))) for day_text in self.trade_days}
        if not self.universe_codes:
            return {}
        members = set(self.universe_codes)
        return {day_text: set(members) for day_text in self.trade_days}

    def _weights(self) -> Dict[str, Dict[str, float]]:
        """逐步目标权重：键 = 执行日（`hold_buffer` 状态机逐期串行推进）。"""
        out: Dict[str, Dict[str, float]] = {}
        self._last_picks = []
        for day_key, sig_day in self.exec_signal.items():
            if self.mode == "event":
                base = dict(self.targets.get(day_key) or {})
                if not base:
                    out[day_key] = {}
                    continue
                out[day_key] = self._scale(base, day_key) if self.scheme.name == "equal" \
                    else self._scale(self._weigh([stock_code for stock_code in base], day_key), day_key)
                continue
            codes_sig = self._tradable(self._members(sig_day), day_key)
            picks = self._pick(self._rank(sig_day, codes_sig))
            if not picks:
                out[day_key] = {}
                continue
            # 候选域守卫（2026-11-13 用户口径）：本期选出必须 ⊆ **当期**候选池成员。
            # 基准是 `codes_sig`（当期 `pools[sig_day]` 剔退市后），不是全期并集、不是最新一期；
            # 缓冲带只在 ranked 内保留老票，所以「漂出池的持仓」天然不会被选中。
            _scope = {str(stock_code) for stock_code in codes_sig}
            _bad = sorted({str(stock_code) for stock_code in picks} - _scope)
            if _bad:
                raise SystemExit(
                    f"[portfolio] {self.name} 在信号日 {sig_day} 选出 {len(_bad)} 只不在当期候选池内："
                    f"{_bad[:8]}\n"
                    f"  候选域 = stock_candidates 的**当日成员**（逐日重算、条件取 t-1），共 "
                    f"{len(_scope)} 只；不得扩到全市场 / 全期并集 / 最新一期。\n"
                    f"  修复：核对 s6_backtest 注入的 pools 是否来自 resolve_pool 的逐日结果。")
            # 只有真的给出目标时才更新「上一期持仓」：无目标日（空池/全停牌）不动状态，
            # 与引擎的 `empty_target="noop"`（保持现有持仓）语义一致。
            self._last_picks = list(picks)
            out[day_key] = self._scale(self._weigh(picks, day_key), day_key)
        return out

    def run(self) -> BacktestInput:
        """逐日成分股 + 逐步权重 → `BacktestInput`（**记忆化**：重复调用不再计算）。"""
        if self._input is None:
            self._input = BacktestInput(universe=self._universe(), weights=self._weights())
        return self._input

    # ---- 分段访问（供测试与薄壳调用方；每次调用都重跑，状态机从零开始）----
    def universe(self) -> Dict[str, set]:
        """逐日成分股（不触发权重计算）。"""
        return self._universe()

    def weights(self) -> Dict[str, Dict[str, float]]:
        """逐步目标权重（每次调用都从零重跑缓冲带状态机，幂等）。"""
        return self._weights()

    # ------------------------------------------------------------------ #
    def describe(self) -> str:
        """一行自述（写日志用）：模式 + 决策链 + 关键参数，便于从日志复现。"""
        if self.mode == "event":
            chain = (f"事件 → 定权({self.scheme.name})"
                     f"{f' → 槽位×{self.n_slots}' if self.n_slots else ''}")
        else:
            chain = (f"池 → 剔退市 → 打分排序 → 缓冲带×{self.hold_buffer:g}"
                     f"(K={self._keep_k}) → 前 {self.top_n} → 定权({self.scheme.name})")
        return (f"Portfolio({self.name!r}, mode={self.mode}, "
                f"{len(self.exec_signal)} 个执行日, {chain})")

    def __repr__(self) -> str:
        return self.describe()
