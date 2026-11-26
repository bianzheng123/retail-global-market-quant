# -*- coding: utf-8 -*-
"""validation.backtest.account：回测的**状态对象**（账户 / 建仓簿 / 逐笔台账 / 统计），只持张量、不做 IO。

拆自原 `simulator.simulate()` 里的 30 个局部变量与两个 `nonlocal` 闭包：

| 类 | 持有 | 职责 |
|---|---|---|
| `Account` | `mv (B,N)` 持仓市值、`cash (B,)`（可为负=融资）、`nav_prev (B,)` | 收益推进、扣成本、计提融资利息、收盘估值 |
| `PositionBook` | `entry_i` / `entry_px_idx` / `entry_w` / `entry_px` / `pending` | 建仓登记、价格基准倍数、待卖集合、止损判定 |
| `TradeLedger` | 逐笔 `trade_log` + `exit_hints` | 卖出/退市/掉出成分股/未平仓的逐笔记录（合并原先两段重复组装） |
| `DailyStats` | 13 项整型计数 + 5 项浮点累加 | 执行统计（买不进/卖不出/退市/杠杆缩放…），`export()` 出 dict |

**账户模型（不变）**：净值 `V = Σmv + cash`，权重 `w = mv / V`；`cash < 0` 即融资借款。
本模块不打印、不读盘，全部是设备张量上的就地更新。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from common.util import gpu

__all__ = ["Account", "PositionBook", "TradeLedger", "DailyStats",
           "INT_STATS", "FLOAT_STATS"]

_EPS = 1e-12

#: 统计项：整型计数 / 浮点累加（顺序即落盘键顺序）
INT_STATS = ("blocked_buy", "blocked_sell", "no_open", "n_trades", "realloc",
             "skipped_no_change", "delist_exits", "delist_buy_skip",
             "leverage_clipped", "gross_over_limit", "timing_blocked_sell",
             "timing_blocked_buy", "liquidate",
             # 逐项成本口径（2026-11-03）：委托笔数 / 其中触发「单笔最低佣金」的笔数
             "min_comm_hit", "n_ticket")
FLOAT_STATS = ("delist_loss_sum", "leverage_clip_sum", "leverage_clip_max_raw",
               "timing_turnover", "cash_turnover")


class Account:
    """账户：持仓市值 + 现金 + 上一日净值。"""

    def __init__(self, panel: Any, batch: int, n_codes: int, device: Any) -> None:
        torch_mod = gpu.torch()
        self.panel = panel
        self.batch = int(batch)
        self.n_codes = int(n_codes)
        self.mv = torch_mod.zeros((batch, n_codes), dtype=torch_mod.float64, device=device)
        self.cash = torch_mod.ones(batch, dtype=torch_mod.float64, device=device)
        self.nav_prev = torch_mod.ones(batch, dtype=torch_mod.float64, device=device)

    # ---- 估值 ----
    def total(self) -> Any:
        """净值 `Σmv + cash`。"""
        return self.mv.sum(dim=1) + self.cash

    def gross(self, value: Any=None) -> Any:
        """总仓位 `Σmv / V`（V 缺省取当前净值）。"""
        torch_mod = gpu.torch()
        nav_value = self.total() if value is None else value
        return self.mv.sum(dim=1) / torch_mod.clamp(nav_value, min=_EPS)

    def value_at(self, cap: Any="mv") -> Any:
        """`cap="mv"` 取持仓市值合计，否则取净值。"""
        return self.mv.sum(dim=1) if cap == "mv" else self.total()

    # ---- 推进 / 记账 ----
    def apply_step(self, step: Any) -> Any:
        """持仓市值乘以价格倍数 `step (N,)`（收益推进）。"""
        self.mv = self.mv * step[None, :]

    def charge(self, amount: Any) -> Any:
        """从现金扣成本/利息（金额单位与净值一致）。"""
        self.cash = self.cash - amount

    def accrue_margin(self, day_rate: Any) -> Any:
        """融资利息：`max(0, 总仓位 − 1) × 日利率 × 净值`，从现金扣。"""
        torch_mod = gpu.torch()
        v_pre = self.total()
        gross_pre = self.mv.sum(dim=1) / torch_mod.clamp(v_pre, min=_EPS)
        self.cash = self.cash - torch_mod.clamp(gross_pre - 1.0, min=0.0) * day_rate * v_pre

    def park_cash(self, factor: Any) -> Any:
        """现金停泊收益：`cash *= factor`。"""
        self.cash = self.cash * factor

    def mark(self) -> Any:
        """收盘估值：返回 `(V_close, daily_ret)` 并更新 `nav_prev`。"""
        torch_mod = gpu.torch()
        v_close = self.total()
        daily = v_close / torch_mod.clamp(self.nav_prev, min=_EPS) - 1.0
        return v_close, daily

    def commit_nav(self, v_close: Any) -> None:
        """把当日净值记为次日基准。"""
        self.nav_prev = v_close


class PositionBook:
    """建仓簿：成本基准、建仓日、建仓权重、建仓价、待卖集合。"""

    def __init__(self, batch: int, n_codes: int, device: Any) -> None:
        torch_mod = gpu.torch()
        self.entry_i = torch_mod.full((batch, n_codes), -1, dtype=torch_mod.long, device=device)
        self.entry_px_idx = torch_mod.ones((batch, n_codes), dtype=torch_mod.float64, device=device)
        self.entry_w = torch_mod.zeros((batch, n_codes), dtype=torch_mod.float64, device=device)
        self.entry_px = torch_mod.zeros((batch, n_codes), dtype=torch_mod.float64, device=device)
        self.pending = torch_mod.zeros((batch, n_codes), dtype=torch_mod.bool, device=device)

    def apply_price_mult(self, mask: Any, mult: Any) -> Any:
        """把命中持仓的成本基准乘以价格倍数（盘中成交价结算用）。"""
        torch_mod = gpu.torch()
        self.entry_px_idx = torch_mod.where(mask, self.entry_px_idx * mult[None, :], self.entry_px_idx)

    def apply_step(self, step: Any) -> Any:
        """成本基准随价格推进（与 Account.apply_step 同步）。"""
        self.entry_px_idx = self.entry_px_idx * step[None, :]

    def register_new(self, mask: Any, base_idx: Any, new_w: Any, ti: int, px_row: Any=None) -> None:
        """登记新建仓：成本基准 / 建仓日 / 建仓权重 / 建仓价。"""
        torch_mod = gpu.torch()
        if not bool(mask.any()):
            return
        b, n = self.entry_i.shape
        self.entry_px_idx = torch_mod.where(mask, base_idx, self.entry_px_idx)
        self.entry_i = torch_mod.where(mask, torch_mod.full_like(self.entry_i, int(ti)), self.entry_i)
        self.entry_w = torch_mod.where(mask, new_w, self.entry_w)
        if px_row is not None:
            self.entry_px = torch_mod.where(mask, px_row[None, :].expand(b, n), self.entry_px)

    def clear(self, mask: Any, keep_pending: bool = True) -> None:
        """清空命中持仓（市值由调用方负责清零）。"""
        if keep_pending:
            self.pending.copy_(self.pending & ~mask)

    def hit_stop_loss(self, stop_loss: Any, mv: Any) -> Any:
        """收盘判定止损：累计跌幅触发 → 进待卖集合（次日开盘卖）。"""
        torch_mod = gpu.torch()
        dd = self.entry_px_idx - 1.0
        hit = (self.entry_i >= 0) & (~torch_mod.isnan(stop_loss)[:, None]) & \
            (dd <= (-stop_loss)[:, None]) & (mv > _EPS)
        self.pending = self.pending | hit


class TradeLedger:
    """逐笔台账：卖出 / 退市 / 掉出成分股 / 收尾未平仓，全部组装在这里。"""

    def __init__(self, panel: Any, batch: int, collect: bool = True,
                 exit_hints: Optional[dict] = None) -> None:
        self.panel = panel
        self.collect = bool(collect)
        self.hints = exit_hints or {}
        self.logs: List[List[dict]] = [[] for _ in range(batch)]
        self.px_exit = None

    def record(self, mask: Any, ti: int, reason: str, *, book: PositionBook, mv: Any,
               forced_ret: Optional[float] = None) -> None:
        """记录命中 `mask` 的平仓逐笔（调用方负责清零市值）。"""
        if not self.collect or not bool(mask.any()):
            return
        torch_mod = gpu.torch()
        day = self.panel.trade_days[ti]
        bi, ci = torch_mod.nonzero(mask, as_tuple=True)
        bi_np = gpu.to_host(bi).astype(np.int64)
        ci_np = gpu.to_host(ci).astype(np.int64)
        pidx = gpu.to_host(book.entry_px_idx[bi, ci])
        w_np = gpu.to_host(book.entry_w[bi, ci])
        px_np = gpu.to_host(book.entry_px[bi, ci])
        eidx = gpu.to_host(book.entry_i[bi, ci]).astype(np.int64)
        ex_np = (gpu.to_host(self.px_exit[ti])
                 if (self.px_exit is not None and forced_ret is None) else None)
        for loop_index in range(len(bi_np)):
            b_i, c_i = int(bi_np[loop_index]), int(ci_np[loop_index])
            ei = int(eidx[loop_index])
            returns_value = (float(forced_ret) - 1.0) if forced_ret is not None else (float(pidx[loop_index]) - 1.0)
            self.logs[b_i].append({
                "code": self.panel.codes[c_i],
                "weight": round(float(w_np[loop_index]), 6),
                "entry_date": self.panel.trade_days[ei] if ei >= 0 else day,
                "entry_price": float(px_np[loop_index]) if px_np[loop_index] > 0 else None,
                "exit_date": day,
                "exit_price": (0.0 if forced_ret is not None else
                               (float(ex_np[c_i]) if (ex_np is not None
                                                      and np.isfinite(ex_np[c_i])
                                                      and ex_np[c_i] > 0) else None)),
                "ret": round(returns_value, 6),
                "hold_days": int(ti - ei) if ei >= 0 else 0,
                "exit_reason": (self.hints.get(day) or {}).get(self.panel.codes[c_i]) or reason,
            })

    def record_open(self, book: PositionBook, mv: Any, last_ti: int) -> None:
        """收尾登记未平仓（`exit_reason="open_position"`，不计入胜率/赔率）。"""
        if not self.collect:
            return
        torch_mod = gpu.torch()
        hold = mv > _EPS
        if not bool(hold.any()):
            return
        bi, ci = torch_mod.nonzero(hold, as_tuple=True)
        bi_np = gpu.to_host(bi).astype(np.int64)
        ci_np = gpu.to_host(ci).astype(np.int64)
        pidx = gpu.to_host(book.entry_px_idx[bi, ci])
        w_np = gpu.to_host(book.entry_w[bi, ci])
        px_np = gpu.to_host(book.entry_px[bi, ci])
        eidx = gpu.to_host(book.entry_i[bi, ci]).astype(np.int64)
        for loop_index in range(len(bi_np)):
            ei = int(eidx[loop_index])
            self.logs[int(bi_np[loop_index])].append({
                "code": self.panel.codes[int(ci_np[loop_index])],
                "weight": round(float(w_np[loop_index]), 6),
                "entry_date": self.panel.trade_days[ei] if ei >= 0 else None,
                "entry_price": float(px_np[loop_index]) if px_np[loop_index] > 0 else None,
                "exit_date": None, "exit_price": None,
                "ret": round(float(pidx[loop_index]) - 1.0, 6),
                "hold_days": int(last_ti - ei) if ei >= 0 else 0,
                "exit_reason": "open_position",
            })


class DailyStats:
    """执行统计：整型计数 + 浮点累加，全部是 `(B,)` 张量。"""

    def __init__(self, batch: int, device: Any) -> None:
        torch_mod = gpu.torch()
        self.int_stats: Dict[str, Any] = {
            loop_index: torch_mod.zeros(batch, dtype=torch_mod.long, device=device) for loop_index in INT_STATS}
        self.float_stats: Dict[str, Any] = {
            loop_index: torch_mod.zeros(batch, dtype=torch_mod.float64, device=device) for loop_index in FLOAT_STATS}

    def __getitem__(self, key: str) -> Any:
        return self.int_stats[key] if key in self.int_stats else self.float_stats[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self.int_stats:
            self.int_stats[key] = value
        else:
            self.float_stats[key] = value

    def export(self, ledger: TradeLedger) -> List[Dict[str, Any]]:
        """逐条导出为 dict（含 `n_closed_trades`）。"""
        out = []
        for b in range(self.int_stats[INT_STATS[0]].shape[0]):
            stat_row: Dict[str, Any] = {loop_index: int(gpu.to_host(self.int_stats[loop_index][b])) for loop_index in INT_STATS}
            stat_row.update({loop_index: round(float(gpu.to_host(self.float_stats[loop_index][b])), 8)
                      for loop_index in FLOAT_STATS})
            stat_row["n_closed_trades"] = len([ledger_row for ledger_row in ledger.logs[b]
                                        if ledger_row["exit_reason"] != "open_position"])
            out.append(stat_row)
        return out
