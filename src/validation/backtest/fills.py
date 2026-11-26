# -*- coding: utf-8 -*-
"""validation.backtest.fills：**成交口径**（一个类 + 工厂 + 私有实现方法）。

三种口径（`BacktestSpec.fill_at`）：

| 口径 | 成交时点 | 当日收益构成 | 新仓成本基准 |
|---|---|---|---|
| `next_open`（A 股缺省） | 信号日 + 1 的**开盘** | 隔夜段用**旧仓**、日内段用**新仓** | `1 + intra` |
| `same_close` | **信号日当天收盘**（执行日偏移 0） | 全天用**旧仓** `(1+gap)(1+intra)`，收盘后调仓 | `1.0` |
| `breakout_close` | 信号日 + 1 的收盘 | 同上 | `1.0` |
| `intraday` | 信号日 + 1 的盘中触发价 | 逐票：保留 `close/prev_close`、新买 `close/fill_px`、卖出 `fill_px/prev_close` | `close/fill_px` |

⚠️ `same_close` 与 `breakout_close` 的**算式完全相同**，差别只在执行日偏移
（`0` vs `1`，由 `spec.EXEC_OFFSET` 决定，`calendar` 消费）。本模块只管「成交价与收益归属」，
**不管执行日**——不要在 `self.mode` 里再判断「是不是当天」，否则同一档位会有两种含义。

**设计**：不为每种口径声明子类；`FillPolicy.of(fill_at)` 是工厂，
四个钩子内部按 `self.mode` 分派到私有方法。核心循环只调钩子，不出现 `if fill_at == ...`。

钩子（顺序即回测推进顺序）：

1. `prepare(panel)` —— 选定卖出/买入价面板（`open_px` / `close_px` / `fill_px`）；
2. `apply_before_fill(acct, book, ti)` —— 调仓前的收益推进（隔夜段 / 全天段）；
3. `fill(acct, book, ledger, plan, ti, v_use, settle)` —— 卖出结算 + 买入建仓；
4. `advance_no_trade(acct, book, ti)` —— 非调仓日的收益推进。
"""
from __future__ import annotations

from typing import Any
from common.util import gpu

__all__ = ["FillPolicy"]

_EPS = 1e-12

#: 「按收盘价成交」的档位（`same_close` 与 `breakout_close` 算式完全相同，
#: 区别只在执行日偏移——那由 `spec.EXEC_OFFSET` + `calendar` 负责，本模块不判）。
_CLOSE_MODES = ("breakout_close", "same_close")


class FillPolicy:
    """成交口径（唯一类）：工厂 `of()` 决定口径，内部私有方法承载算式。"""

    MODES = ("next_open", "same_close", "breakout_close", "intraday")

    def __init__(self, mode: str = "next_open") -> None:
        self.mode = str(mode or "next_open").strip().lower()
        self.px_exit = None
        self.px_entry = None

    # ------------------------------------------------------------------ #
    @classmethod
    def of(cls, fill_at: str = "next_open") -> "FillPolicy":
        """工厂：校验口径名并装配。"""
        mode_name = str(fill_at or "next_open").strip().lower()
        if mode_name not in cls.MODES:
            raise SystemExit(f"[validation.backtest.fills] fill_at={fill_at!r} 非法"
                             f"（可选 {list(cls.MODES)}）")
        return cls(mode_name)

    # ------------------------------------------------------------------ #
    def prepare(self, panel: Any) -> None:
        """选价：卖出与买入都按同一口径的价格面板。"""
        if self.mode in _CLOSE_MODES:
            price_value = panel.close_px
        elif self.mode == "intraday":
            price_value = panel.fill_px
        else:
            price_value = panel.open_px
        self.px_exit = price_value
        self.px_entry = price_value

    # ------------------------------------------------------------------ #
    def apply_before_fill(self, acct: Any, book: Any, ti: int) -> None:
        """调仓前的收益推进（`next_open` 只走隔夜段；收盘档走全天段）。"""
        panel = acct.panel
        if self.mode == "next_open":
            self._apply(acct, book, 1.0 + panel.gap[ti])
        elif self.mode in _CLOSE_MODES:
            step = (1.0 + panel.gap[ti]) * (1.0 + panel.intra[ti])
            self._apply(acct, book, step)

    def _apply(self, acct: Any, book: Any, step: Any) -> None:
        acct.apply_step(step)
        book.apply_step(step)

    # ------------------------------------------------------------------ #
    def fill(self, acct: Any, book: Any, ledger: Any, plan: Any, ti: int, v_use: Any, settle: Any) -> None:
        """按口径成交：卖出结算 → 买入建仓 → （`next_open`）补日内段。"""
        if self.mode == "intraday":
            self._fill_intraday(acct, book, ledger, plan, ti, v_use, settle)
        else:
            self._fill_uniform(acct, book, ledger, plan, ti, v_use, settle)

    def _fill_uniform(self, acct: Any, book: Any, ledger: Any, plan: Any, ti: int, v_use: Any, settle: Any) -> None:
        """`next_open` / `same_close` / `breakout_close`：全组合按同一价格成交。"""
        torch_mod = gpu.torch()
        panel = acct.panel
        settle(plan.sold, ti, "target_out")
        acct.mv = plan.new_w * v_use[:, None]
        acct.cash = v_use - acct.mv.sum(dim=1)
        px_row = self.px_entry[ti] if self.px_entry is not None else None
        book.register_new(plan.bought, torch_mod.ones_like(acct.mv), plan.new_w, ti, px_row=px_row)
        if self.mode == "next_open":
            step = 1.0 + panel.intra[ti]
            self._apply(acct, book, step)

    def _fill_intraday(self, acct: Any, book: Any, ledger: Any, plan: Any, ti: int, v_use: Any, settle: Any) -> None:
        """盘中触发价：逐票保留/买/卖各用不同价格比。"""
        torch_mod = gpu.torch()
        panel = acct.panel
        pc = panel.prev_close
        if pc is None:
            raise SystemExit("[backtest] fill_at='intraday' 需要 prev_close（收盘价面板）")
        price_value = panel.fill_px
        if price_value is None:
            raise SystemExit("[backtest] fill_at='intraday' 需要 fill_px（盘中触发价面板）")
        pc_t = torch_mod.clamp(pc[ti], min=_EPS)[None, :]
        sell_r = torch_mod.where(pc_t > _EPS, price_value[ti][None, :] / pc_t, torch_mod.ones_like(acct.mv))
        acct.mv = torch_mod.where(plan.sold, acct.mv * sell_r, acct.mv)
        lost = settle(plan.sold, ti, "target_out", px_mult=sell_r)
        acct.cash = acct.cash + lost
        keep_r = torch_mod.where(pc_t > _EPS, panel.close_px[ti][None, :] / pc_t, torch_mod.ones_like(acct.mv))
        acct.mv = acct.mv * keep_r
        book.entry_px_idx = book.entry_px_idx * keep_r
        fp_t = torch_mod.clamp(price_value[ti], min=_EPS)[None, :]
        buy_r = torch_mod.where(fp_t > _EPS, panel.close_px[ti][None, :] / fp_t, torch_mod.ones_like(acct.mv))
        new_mv = torch_mod.where(plan.bought, plan.new_w * v_use[:, None], torch_mod.zeros_like(acct.mv))
        acct.mv = acct.mv + new_mv * buy_r
        acct.cash = v_use - acct.mv.sum(dim=1) + lost.sum(dim=1) - new_mv.sum(dim=1)
        book.register_new(plan.bought, buy_r, plan.new_w, ti, px_row=price_value[ti])

    # ------------------------------------------------------------------ #
    def advance_no_trade(self, acct: Any, book: Any, ti: int) -> None:
        """非调仓日：按口径推进收益。"""
        panel = acct.panel
        if self.mode == "next_open":
            self._apply(acct, book, 1.0 + panel.intra[ti])
        elif self.mode == "intraday":
            torch_mod = gpu.torch()
            pc = panel.prev_close
            if pc is None:
                raise SystemExit("[backtest] fill_at='intraday' 需要 prev_close（收盘价面板）")
            pc_t = torch_mod.clamp(pc[ti], min=_EPS)[None, :]
            keep_r = torch_mod.where(pc_t > _EPS, panel.close_px[ti][None, :] / pc_t,
                             torch_mod.ones_like(acct.mv))
            self._apply(acct, book, keep_r)

    def __repr__(self) -> str:
        return f"FillPolicy({self.mode!r})"
