# -*- coding: utf-8 -*-
"""validation.backtest.simulator：**回测循环**（`SimulationLoop`）——按迭代步调仓、按交易日记账。

整个回测只有这一处「时间循环」：外层按 `IterationCalendar` 的步推进（`unit` 决定
一周/一月/事件一步），步内仍逐交易日推进收益与记账（**日频输出契约**）。

## 账户模型（为什么用市值而不是权重）

状态只有两个：`mv (B, N)` = 各票持仓市值（以起始资金 1.0 为单位），`cash (B,)` = 现金
（**可为负 = 融资借款**）。净值 `V = Σmv + cash`，权重 `w = mv / V`。见 `validation.backtest.account`。

## 一天的推进顺序（**不允许调换**）

1. **退市结算**：持仓股 `delist_date <= t` → 按 `delist_recovery` 结算（缺省 0 = 归零）；
2. **成分股过滤**：掉出当期名单 → 结算为 `universe_drop`，**不计成本**，市值按比例免费分给剩余持仓；
3. **收益**（按 `FillPolicy` 的口径推进）；
4. **调仓**（执行日 / 有待卖 / 择时调整日）：`rebalance.plan` 从开盘时刻的实际权重生成新权重；
5. **融资利息**：`max(0, 调仓后总仓位 − 1) × margin_rate / 252`，从现金扣；
6. **换手成本**：`max(卖出权重, 买入权重) × cost`，成交当日一次性扣；
7. **止损判定**（收盘）：`entry_px_idx − 1 <= −stop_loss` → 进待卖集合，次日开盘卖。

**成分股来源**：`SignalBook.universe`（逐日），不是面板——面板只持有「证券与市场的事实」
（退市/封板/停牌/价格）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from validation.backtest import rebalance as rb
from validation.backtest.account import Account, DailyStats, PositionBook, TradeLedger
from validation.backtest.fills import FillPolicy
from common.util import gpu

__all__ = ["SimulationLoop", "BatchSpecs"]

_EPS = 1e-12
TRADING_DAYS_PER_YEAR = 252.0


@dataclass
class BatchSpecs:
    """`spec + overrides` 展开后的批量配置（`B=1` 只是内建 batch 的特例）。

    张量字段长度均为 `B`；标量字段对所有序列相同。
    """

    cost: Any
    margin_rate: Any
    max_leverage: Any
    stop_loss: Any
    #: 逐项成本计划（2026-11-03）：`{comm_rate, reg_rate, stamp_rate, min_commission}`；
    #: None = 旧标量对称费率路径（`cost`）。逐票计费见 `SimulationLoop._itemized_cost`。
    cost_plan: Optional[Dict[str, Any]] = None
    fill_at: str = "next_open"
    fill_to_full: bool = True
    empty_target: str = "noop"
    no_trade_band: float = 0.0
    position_mode: str = "rebalance"
    cash_cost: bool = True
    delist_recovery: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        return (f"BatchSpecs(B={int(self.cost.shape[0])}, fill_at={self.fill_at}, "
                f"empty_target={self.empty_target}, position_mode={self.position_mode})")


class SimulationLoop:
    """GPU 逐日推进（batch 维 B）：`run()` 返回与旧 `simulate()` 完全一致的结构。"""

    def __init__(self, panel: Any, signals: Any, specs: BatchSpecs, *, start_idx: int = 0,
                 position_series: Any=None, exit_hints: Optional[dict] = None,
                 cash_ret: Any=None, collect_trades: bool = True, verbose: bool = True) -> None:
        torch_mod = gpu.torch()
        self.t = torch_mod
        self.panel = panel
        self.signals = signals
        self.specs = specs
        self.dev = panel.device
        self.T, self.N = panel.shape
        self.B = int(signals.n_batch)
        self.start_idx = int(start_idx)
        self.collect = bool(collect_trades)
        self.verbose = bool(verbose)

        f64 = dict(dtype=torch_mod.float64, device=self.dev)
        self.f64 = f64
        self.zero_b = torch_mod.zeros(self.B, **f64)
        self.cost = specs.cost.to(**f64)
        self.margin = specs.margin_rate.to(**f64)
        self.max_lev = specs.max_leverage.to(**f64)
        self.stop_loss = specs.stop_loss.to(**f64)          # NaN = 关闭
        self.fill = FillPolicy.of(specs.fill_at)
        self.fill.prepare(panel)
        self.day_rate = self.margin / TRADING_DAYS_PER_YEAR
        self.band = float(specs.no_trade_band or 0.0)
        self.recovery = float(specs.delist_recovery or 0.0)
        self.cash_cost = bool(specs.cash_cost)
        self.pos_mode = str(specs.position_mode or "rebalance")
        # 逐项 A 股成本（2026-11-03）：None = 旧标量对称费率；否则逐票计费
        self.plan = dict(specs.cost_plan or {}) or None
        if self.plan:
            self.c_comm = float(self.plan["comm_rate"])
            self.c_reg = float(self.plan["reg_rate"])
            self.c_stamp = float(self.plan["stamp_rate"])
            self.c_min_comm = float(self.plan["min_commission"])
            # 只对「真实订单」（清仓 / 建仓）计最低佣金，权重微调不计（美股按笔复现口径，
            # 见 `cost.us_cost_plan`）。A 股逐项口径不带这个键 → 行为不变。
            self.c_orders_only = bool(self.plan.get("orders_only"))
            # 账户本金（元）：把「权重」换算成「成交金额」的基数（净值 1.0 ↔ 本金 C 元）
            self.c_capital = float(self.plan.get("capital") or 100000.0)

        # ---- 状态对象 ----
        self.acct = Account(panel, self.B, self.N, self.dev)
        self.book = PositionBook(self.B, self.N, self.dev)
        self.ledger = TradeLedger(panel, self.B, collect=self.collect, exit_hints=exit_hints)
        self.ledger.px_exit = self.fill.px_exit
        self.stats = DailyStats(self.B, self.dev)
        self.clip_days: List[List[str]] = [[] for _ in range(self.B)]

        # ---- 输出 ----
        self.nav_out = torch_mod.full((self.T, self.B), float("nan"), **f64)
        self.ret_out = torch_mod.full((self.T, self.B), float("nan"), **f64)
        self.gross_out = torch_mod.zeros((self.T, self.B), **f64)
        self.turn_out = torch_mod.zeros((self.T, self.B), **f64)
        self.cturn_out = torch_mod.zeros((self.T, self.B), **f64)
        # 每日换手成本**占当日净值基数的比例**（2026-11-03）：毛收益 = (1+净)(1+该值)-1，
        # 同一路径上加回成本，不必再跑一遍零成本回测。无成交日恒为 0。
        self.cost_out = torch_mod.zeros((self.T, self.B), **f64)
        self.tgt_buf = torch_mod.zeros((self.B, self.N), **f64)
        self.turn = self.zero_b
        self.c_turn = self.zero_b

        # ---- 择时仓位 / 现金停泊 ----
        self.pos_tsr = self._align_position(position_series)
        self.cash_ret = self._align_cash(cash_ret)
        # `uni_all` = 「整批所有交易日、所有候选都无约束」。逐批形态 `(B,T,N)` 同样适用。
        self.uni_all = bool(signals.universe.all())
        self.dl_active = bool(panel.delist.any())

    # ------------------------------------------------------------------ #
    def _align_position(self, series: Any) -> Any:
        torch_mod = self.t
        if series is None:
            return None
        if not isinstance(series, torch_mod.Tensor):
            series = torch_mod.as_tensor(np.asarray(series, dtype="float64"))
        series = gpu.to_dev(series, dtype=torch_mod.float64, device=self.dev)
        if series.dim() == 1:
            series = series[:, None].expand(self.T, self.B)
        if tuple(series.shape) != (self.T, self.B):
            raise SystemExit(f"[backtest] position_series 形状 {tuple(series.shape)} "
                             f"≠ {(self.T, self.B)}")
        return series

    def _align_cash(self, series: Any) -> Any:
        torch_mod = self.t
        if series is None:
            return None
        if not isinstance(series, torch_mod.Tensor):
            series = torch_mod.as_tensor(np.asarray(series, dtype="float64"))
        return gpu.to_dev(series, dtype=torch_mod.float64, device=self.dev)

    # ------------------------------------------------------------------ #
    def _settle(self, mask: Any, ti: int, reason: str, *,
                forced_ret: Optional[float] = None, px_mult: Any=None) -> Any:
        """结算 `mask` 命中的持仓：写台账 → 清零市值 → 返回被清零的市值。"""
        torch_mod = self.t
        if not bool(mask.any()):
            return self.zero_b
        book, acct = self.book, self.acct
        if px_mult is not None:
            book.apply_price_mult(mask, px_mult)
        lost = (acct.mv * mask.to(acct.mv.dtype)).sum(dim=1)
        self.ledger.record(mask, ti, reason, book=book, mv=acct.mv, forced_ret=forced_ret)
        acct.mv = acct.mv * (~mask).to(acct.mv.dtype)
        if forced_ret is None:
            book.clear(mask)
        return lost

    # ------------------------------------------------------------------ #
    def run(self) -> Dict[str, Any]:
        torch_mod = self.t
        acct, book, stats = self.acct, self.book, self.stats
        # 止损是否启用是**面板/配置级常量**，与交易日无关：旧实现每个交易日都跑
        # `isnan(stop_loss).all()` + `bool(...)`，即每交易日一次主机同步；这里只算一次。
        sl_active = not bool(torch_mod.isnan(self.stop_loss).all())
        for ti in range(self.start_idx, self.T):
            day = self.panel.trade_days[ti]
            up, down = self.panel.up[ti], self.panel.down[ti]
            no_open = self.panel.no_open[ti]
            uni = self.signals.universe_at(ti)   # (N,) 全批共享 或 (B,N) 逐批
            hold_mask = acct.mv > _EPS

            # ---- 1) 退市结算（先于成分股过滤）----
            if self.dl_active and bool(hold_mask.any()):
                de = hold_mask & self.panel.delist[ti][None, :]
                if bool(de.any()):
                    lost = self._settle(de, ti, "delist", forced_ret=self.recovery)
                    acct.cash = acct.cash + lost * self.recovery
                    stats["delist_exits"] += de.sum(dim=1)
                    stats["delist_loss_sum"] += lost * (1.0 - self.recovery)
                    hold_mask = acct.mv > _EPS

            # ---- 2) 成分股过滤（不计成本，市值免费分给剩余持仓）----
            if not self.uni_all and bool(hold_mask.any()):
                # `uni` 形状：`(N,)` 全批共享 → 广播；`(B, N)` 逐批独立 → 直接对齐 `hold_mask`
                drop = hold_mask & ~(uni if uni.dim() == 2 else uni[None, :])
                if bool(drop.any()):
                    lost = self._settle(drop, ti, "universe_drop")
                    rest = acct.mv.sum(dim=1)
                    share = torch_mod.where(rest > _EPS, lost / torch_mod.clamp(rest, min=_EPS), self.zero_b)
                    acct.mv = acct.mv + acct.mv * share[:, None]
                    acct.cash = acct.cash + torch_mod.where(rest > _EPS, self.zero_b, lost)
                    hold_mask = acct.mv > _EPS

            # ---- 3) 今日是否调仓 ----
            has_tgt = (self.signals.has_target[:, ti]
                       if self.signals.has_target is not None
                       else torch_mod.zeros(self.B, dtype=torch_mod.bool, device=self.dev))
            is_exec = has_tgt
            liquidate = (is_exec if self.specs.empty_target == "liquidate"
                         else torch_mod.zeros(self.B, dtype=torch_mod.bool, device=self.dev))
            p_exec = (torch_mod.clamp(self.pos_tsr[ti], min=0.0, max=1.0)
                      if self.pos_tsr is not None else None)

            need_pos_adj = torch_mod.zeros(self.B, dtype=torch_mod.bool, device=self.dev)
            if p_exec is not None and self.pos_mode == "rebalance":
                v_now = acct.total()
                gross_now = acct.mv.sum(dim=1) / torch_mod.clamp(v_now, min=_EPS)
                need_pos_adj = (~is_exec) & (acct.mv.sum(dim=1) > _EPS) & \
                    ((p_exec - gross_now).abs() > 1e-6)

            do_trade = bool(is_exec.any()) or bool(need_pos_adj.any()) or \
                bool((book.pending & hold_mask).any())

            # ---- 4) 收益与调仓 ----
            self.turn = self.zero_b
            self.c_turn = self.zero_b
            self.fill.apply_before_fill(acct, book, ti)
            v_use = acct.total()
            cur_w = acct.mv / torch_mod.clamp(v_use, min=_EPS)[:, None]

            if do_trade:
                self._rebalance(ti, cur_w, v_use, hold_mask, is_exec, liquidate,
                                p_exec, need_pos_adj, up, down, no_open)
            else:
                self.fill.advance_no_trade(acct, book, ti)

            # ---- 5) 融资利息 + 现金停泊 + 净值 ----
            v_close, daily = self._mark(ti, p_exec)

            # ---- 6) 收盘判定止损（t 触发 → t+1 开盘卖）----
            if sl_active:
                book.hit_stop_loss(self.stop_loss, acct.mv)

        self.ledger.record_open(book, acct.mv, self.T - 1)
        return self._export()

    # ------------------------------------------------------------------ #
    def _rebalance(self, ti: Any, cur_w: Any, v_use: Any, hold_mask: Any, is_exec: Any, liquidate: Any,
                   p_exec: Any, need_pos_adj: Any, up: Any, down: Any, no_open: Any) -> None:
        torch_mod = self.t
        acct, book, stats = self.acct, self.book, self.stats

        # ---- 4.1 目标行（稀疏 scatter → (B, N)）----
        self.tgt_buf.zero_()
        self.signals.scatter_into(ti, self.tgt_buf)
        has_target_row = is_exec.clone()
        # ---- 4.1b 空目标语义（2026-11-06 修回 22d7d7f 口径）----
        # `empty_target="liquidate"` 的语义是「**当日目标行为空**时清仓」，不是「每个有目标的
        # 日子都清仓」。`EmptyTarget` 的调用方（事件调度）每个调仓日都会给完整目标集合，
        # 若在这里不区分「目标非空 / 空」，就会变成「每个调仓日全平仓再按目标重建」：
        # 实测把「持仓 35 天 / 864 笔」打成「持仓 3 天 / 5805 笔 / 换手 52.6x」。
        # ⚠️ 必须在 `p_exec` 缩放与 `alive` 置零**之前**取原始行：
        #    · 缩放后（择时仓位=0）全零 = 「清到现金」，不是「空目标」；
        #    · alive=False（净值归零）时另行由 has_target_row 拦下。
        raw_any = (self.tgt_buf > 0).any(dim=1)
        liquidate = liquidate & ~raw_any
        hold_current = None
        # 账户被成本磨平（净值 ≈ 0，典型：日频 + 单笔最低佣金）→ 不再下单。
        # 否则权重 = 持仓/净值 会被 clamp 放大到 1e6 量级，换手率出现 58 万倍这种假数字。
        alive = v_use > 1e-8
        if not bool(alive.all()):
            self.tgt_buf = torch_mod.where(alive[:, None], self.tgt_buf, torch_mod.zeros_like(self.tgt_buf))
            has_target_row = has_target_row & alive

        if p_exec is not None and self.pos_mode == "rebalance":
            scale = torch_mod.where(is_exec, p_exec, torch_mod.ones_like(p_exec))
            self.tgt_buf = self.tgt_buf * scale[:, None]
            # 非执行日的择时调整：目标 = 当前权重等比缩放；涨跌停不可动
            if bool(need_pos_adj.any()):
                g_cur = cur_w.sum(dim=1)
                k_pos = torch_mod.where(g_cur > _EPS, p_exec / torch_mod.clamp(g_cur, min=_EPS),
                                torch_mod.ones_like(g_cur))
                tgt_pos = cur_w * k_pos[:, None]
                self.tgt_buf = torch_mod.where(is_exec[:, None], self.tgt_buf, tgt_pos)
                has_target_row = has_target_row | need_pos_adj
                cutting = (k_pos < 1.0)[:, None]
                fixed = torch_mod.where(cutting, (down | no_open)[None, :],
                                (up | no_open)[None, :])
                hold_current = fixed & need_pos_adj[:, None]
                stats["timing_blocked_sell"] += (hold_current & cutting).sum(dim=1)
                stats["timing_blocked_buy"] += (hold_current & ~cutting).sum(dim=1)

        # ---- 4.2 杠杆超限：等比缩放 + 统计（不报错、不强平）----
        tsum = self.tgt_buf.sum(dim=1)
        over_t = is_exec & (tsum > self.max_lev + 1e-12)
        if bool(over_t.any()):
            k_lev = torch_mod.where(over_t, self.max_lev / torch_mod.clamp(tsum, min=_EPS),
                            torch_mod.ones_like(tsum))
            self.tgt_buf = self.tgt_buf * k_lev[:, None]
            excess = torch_mod.where(over_t, tsum - self.max_lev, self.zero_b)
            stats["leverage_clipped"] += over_t.long()
            stats["leverage_clip_sum"] += excess
            stats["leverage_clip_max_raw"] = torch_mod.maximum(
                stats["leverage_clip_max_raw"], torch_mod.where(over_t, tsum, self.zero_b))
            if self.collect:
                day = self.panel.trade_days[ti]
                for b_i in gpu.to_host(torch_mod.nonzero(over_t)[0]).astype(np.int64).tolist():
                    if len(self.clip_days[b_i]) < 5:
                        self.clip_days[b_i].append(day)

        # ---- 4.3 生成订单 ----
        pl = rb.plan(cur_w, self.tgt_buf, hold_mask=hold_mask & (acct.mv > _EPS),
                     has_target=has_target_row, liquidate=liquidate, raw_any=raw_any,
                     pending_exit=book.pending, up=up[None, :], down=down[None, :],
                     no_open=no_open[None, :],
                     max_leverage=float(self.max_lev.max().item()) + 1e-9,
                     fill_to_full=bool(self.specs.fill_to_full), band=self.band,
                     hold_current=hold_current)
        self.turn = pl.turn
        self.c_turn = (pl.sell_n - pl.buy_n).abs() if self.cash_cost else self.zero_b

        stats["blocked_sell"] += (pl.pending & hold_mask).sum(dim=1)
        stats["blocked_buy"] += pl.blocked_buy.sum(dim=1)
        stats["no_open"] += (pl.blocked_buy & no_open[None, :]).sum(dim=1) + \
            (pl.pending & no_open[None, :]).sum(dim=1)
        stats["realloc"] += pl.blocked_buy.any(dim=1).long()
        stats["liquidate"] += liquidate.long()

        # ---- 4.4 成交（口径由 FillPolicy 决定）----
        self.fill.fill(acct, book, self.ledger, pl, ti, v_use, self._settle)

        # ---- 4.5 换手成本（利息在每日末尾统一计提）----
        if self.plan is not None:
            cost_amt, _min_hits, _tickets = self._itemized_cost(
                pl.new_w, cur_w, v_use,
                orders=(pl.sold | pl.bought) if getattr(self, "c_orders_only", False) else None)
            stats["min_comm_hit"] += _min_hits
            stats["n_ticket"] += _tickets
        else:
            cost_amt = (self.turn + self.c_turn) * self.cost * v_use
        acct.cash = acct.cash - cost_amt
        # 成本占比（毛收益加回的唯一来源，2026-11-03）：分母与 cost_amt 同源（当日净值基数），
        # 所以「毛 = (1+净)(1+成本占比)-1」是同一路径上的加回，不是另跑一遍零成本回测。
        self.cost_out[ti] = cost_amt / torch_mod.clamp(v_use, min=_EPS)
        stats["cash_turnover"] += self.c_turn
        stats["timing_turnover"] += torch_mod.where(is_exec, self.zero_b, self.turn)

        noop = (self.turn + self.c_turn) <= _EPS
        stats["skipped_no_change"] += (noop & is_exec).long()
        stats["n_trades"] += (~noop).long()
        book.pending = pl.pending

    # ------------------------------------------------------------------ #
    def _itemized_cost(self, new_w: Any, cur_w: Any, v_use: Any, orders: Any=None) -> Any:
        """逐票计费（A 股逐项口径）→ `(成本金额 (B,), 触发最低佣金的笔数 (B,))`。

        `dw = new_w - cur_w` 就是本日每只票的成交权重（>0 买 / <0 卖），
        `|dw| × 当日净值 = 成交金额`；单笔：
          `max(金额 × 佣金率, 最低佣金) + 金额 × 双向规费 + (卖出 ? 金额 × 印花税 : 0)`
        最低佣金折成权重阈值 `min_comm / v_use`（随净值增长自动缩小），全程 (B,N) 张量，无 CPU 回读。
        现金腿（`c_turn`）没有「单票委托」概念，按比例 `comm + reg` 收，不设最低。

        `orders`（`(B, N)` bool，可选）：**只对命中的票计费**。美股按笔口径用它把
        「清仓 / 建仓」与「权重微调」分开 —— 小额账户里每次微调都会触发 $1.99 最低佣金，
        而真实下单不会为 1% 的再平衡付这笔钱（历史口径：873 笔 round trip × 2 边 × $1.99 = $3,474）。
        `None` = 所有权重变化都计费（A 股逐项口径的现行行为，保持不变）。
        """
        torch_mod = self.t
        dw = new_w - cur_w
        amt = dw.abs()
        live = amt > 1e-12
        if orders is not None:
            live = live & orders
        zero = torch_mod.zeros_like(amt)
        # 净值从 1.0 起算，权重 × 账户本金(C) = 成交金额（元）；最低佣金阈值同理折算：
        # `min_comm / (v_use × C)`，随净值增长自动缩小（绝对 5 元不变、仓位变大）。
        min_w = (self.c_min_comm / torch_mod.clamp(v_use * self.c_capital, min=_EPS))[:, None]
        comm = torch_mod.maximum(amt * self.c_comm, min_w)
        fee = torch_mod.where(live, comm + amt * self.c_reg, zero)
        fee = fee + torch_mod.where(dw < 0, amt * self.c_stamp, zero)
        hits = (live & (amt * self.c_comm < min_w)).sum(dim=1)
        tickets = live.sum(dim=1)
        cash_fee = self.c_turn * (self.c_comm + self.c_reg)
        cost_amt = (fee.sum(dim=1) + cash_fee) * v_use
        # 兜底：费用不可能超过账户净值（否则净值变负 → 权重被 clamp 放大 → 数值发散）。
        # 留 0.1% 余量而非扣到恰为 0：净值 = 0 会让「日收益 = 净值/昨净值 − 1」除零。
        # 触发这条说明「成本把账户磨平了」——本身是有意义的结果（见报告成本账），不该炸。
        cost_amt = torch_mod.minimum(cost_amt, v_use * 0.999)
        return cost_amt, hits, tickets

    def _mark(self, ti: int, p_exec: Any) -> Any:
        torch_mod = self.t
        acct, stats = self.acct, self.stats
        acct.accrue_margin(self.day_rate)
        if self.cash_ret is not None:
            acct.park_cash(1.0 + self.cash_ret[ti])
        v_close, daily = acct.mark()

        if self.pos_mode == "scale_returns" and p_exec is not None:
            # 旧口径：只把日收益乘一个仓位系数，持仓与成本都不变（仅用于复现历史结论）
            daily = daily * p_exec
            v_close = acct.nav_prev * (1.0 + daily)

        gross_now = acct.mv.sum(dim=1) / torch_mod.clamp(v_close, min=_EPS)
        # 门限告警只看「明显超出」（> 门限 + 0.5pp）
        over_gross = gross_now > self.max_lev + 5e-3
        if bool(over_gross.any()):
            stats["gross_over_limit"] += over_gross.long()

        self.nav_out[ti] = v_close
        self.ret_out[ti] = daily
        self.gross_out[ti] = gross_now
        self.turn_out[ti] = self.turn
        self.cturn_out[ti] = self.c_turn
        acct.commit_nav(v_close)
        return v_close, daily

    # ------------------------------------------------------------------ #
    def _export(self) -> Dict[str, Any]:
        stats_list = self.stats.export(self.ledger)
        for b, day_text in enumerate(stats_list):
            day_text["leverage_clip_sample_days"] = list(self.clip_days[b])
        host = {k: gpu.to_host(value) for k, value in
                (("nav", self.nav_out), ("port_ret", self.ret_out), ("gross", self.gross_out),
                 ("turnover", self.turn_out), ("cash_turnover", self.cturn_out),
                 ("cost_ratio", self.cost_out))}
        host["stats"] = stats_list
        host["trade_log"] = self.ledger.logs
        return host
