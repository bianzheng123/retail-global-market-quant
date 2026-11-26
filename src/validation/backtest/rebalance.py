# -*- coding: utf-8 -*-
"""validation.backtest.rebalance：**调仓规划器**（从「昨日实际持仓」到「今日目标持仓」的订单生成）。

用户要求「今天的持仓根据过去的持仓进行智能调仓，调仓代码写在回测文件夹中」——
本模块就是那部分代码：它不猜收益、不读行情价格，只做**权重层面的算术与可成交性判断**，
输出「新的持仓权重 + 哪些票被清仓/新建仓 + 哪些卖不出去要次日重试」。

## 规则（顺序即优先级）

1. **卖出优先**：目标里没有的持仓先卖；卖出的钱才能拿来买。
2. **卖不出就续持**：开盘跌停 / 停牌（`no_open`）卖不掉的票**保留原权重**，
   记入 `pending`，次日开盘继续尝试（不因为「目标里没有」就假装卖掉）。
3. **买不进就摊满或留现金**：开盘涨停 / 停牌买不进的票，其权重按目标比例
   **摊给当日可买的票**（`fill_to_full=True`，A 股满仓口径）；或原样留现金
   （`fill_to_full=False`，美股等权 N 只）。
4. **预算封顶**：可分配预算 = `min(目标总仓位, 门限 − 卖不出的旧仓权重)`，
   卖不出的旧仓仍占用仓位，不能再借同样的钱去买新票（否则是虚增杠杆）。
5. **no-trade band**（可选，缺省关闭）：`|目标 − 当前| < band` 的持仓不动，
   避免为了 0.3% 的偏离反复付双边成本。只对**已持有**的票生效，新建仓不受影响。

## 为什么是纯张量函数

`(B, N)` 入参、`(B, N)` 出参、无状态、无行情依赖 —— 可以脱离引擎单测
（`test/test_rebalance.py` 的五条断言），也可以被未来的实盘下单层复用。
`B=1` 只是 batch 维为 1，不存在「单条 / 批量」两套实现。
"""
from __future__ import annotations

from typing import Any
from dataclasses import dataclass

from common.util import gpu

__all__ = ["RebalancePlan", "plan"]


@dataclass
class RebalancePlan:
    """调仓结果（全部为设备张量）。"""

    new_w: "object"      # (B, N) float64 调仓后的持仓权重（Σ 可 > 1，但受门限约束）
    sold: "object"       # (B, N) bool    当日**完全清仓**的票（记 trade_log 的依据）
    bought: "object"     # (B, N) bool    当日**新建仓**的票
    pending: "object"    # (B, N) bool    卖不掉，进待卖集合（次日开盘重试）
    blocked_buy: "object"  # (B, N) bool  涨停/停牌买不进
    turn: "object"       # (B,)   float64 单边换手 = max(卖出权重, 买入权重)
    sell_n: "object"     # (B,)   float64 卖出权重合计
    buy_n: "object"      # (B,)   float64 买入权重合计
    stuck_w: "object"    # (B,)   float64 卖不出的旧仓权重合计


def plan(cur_w: Any, tgt_w: Any, *, hold_mask: Any, has_target: Any, liquidate: Any, pending_exit: Any,
         up: Any, down: Any, no_open: Any, max_leverage: float, fill_to_full: bool = True,
         band: float = 0.0, hold_current: Any=None, raw_any: Any=None) -> RebalancePlan:
    """生成调仓计划（纯计算，不修改入参）。

    参数（除标量外均为 `(B, N)` / `(B,)` 设备张量）
    ----
    cur_w       : 当前持仓权重（**开盘时刻**、已含隔夜涨跌的绝对权重；Σ ≤ max_leverage）
    tgt_w       : 目标权重（已按门限缩放；当日无信号时为全 0）
    hold_mask   : 当前是否持仓（`cur_w > 0`）
    has_target  : 当日是否有目标（`(B,)` bool）。False = 当日无信号（noop），只处理待卖
    liquidate   : **已收窄**的清仓掩码 —— 只在「当日目标行为空」时为 True
                  （`empty_target="liquidate"` 且该日目标是空 dict）。调用方负责收窄，
                  见 `simulator._rebalance` 的 `liquidate & ~raw_any`。
    pending_exit: 已触发卖出但未成交的票（止损/前日跌停）
    up/down/no_open : 买不进 / 卖不出 / 不可成交 掩码
    max_leverage    : 总仓位门限（预算封顶用）
    fill_to_full    : 买不进的权重是否摊给可买标的
    band            : no-trade band 阈值（0 = 关闭）
    hold_current    : `(B, N)` bool，命中的票**强制保持当前权重**（择时调整时
                      涨停买不进 / 跌停卖不出的票走这里，与 band 同一条实现路径）
    raw_any         : `(B,)` bool，**缩放前**目标行是否非空（`None` = 直接用 `tgt_w`）。
                      为什么要它：择时把仓位缩到 0 时 `tgt_w` 会全零，但那不是「空目标」，
                      而是「清到现金」，`has_eff` 必须仍为 True，否则会退回「保持持仓」。
    """
    torch_mod = gpu.torch()
    dtype = cur_w.dtype

    # 当日无有效目标（键不存在，或键存在但权重全 0 且语义非 liquidate）：
    # 目标是「保持当前持仓」，只有待卖列表会被卖出 —— 这是 `empty_target="noop"` 的口径。
    target_any = (tgt_w > 0).any(dim=1)
    if raw_any is None:
        raw_any = target_any
    has_eff = has_target & (liquidate | raw_any)
    in_target = (tgt_w > 0) | (~has_eff)[:, None]
    base_target = torch_mod.where(has_eff[:, None], tgt_w, cur_w)

    # 当日要卖的：目标里没有 / 此前已触发卖出 / 清仓语义
    sell_intent = hold_mask & ((has_eff[:, None] & ~in_target)
                               | pending_exit | liquidate[:, None])
    can_sell = sell_intent & ~down & ~no_open
    stuck = sell_intent & ~can_sell
    sold = can_sell

    # 保留在目标里的持仓（止损待卖的票即使还在目标里也要卖，故排除 pending_exit）
    kept = hold_mask & in_target & ~pending_exit & ~liquidate[:, None]

    # 新建仓：目标里**确实有正权重**、当前没有的票
    buy_intent = (tgt_w > 0) & ~hold_mask
    buy_ok = buy_intent & ~up & ~no_open
    blocked_buy = buy_intent & ~buy_ok

    # no-trade band：只对已持有的票生效（新建仓必须建）
    if band and float(band) > 0:
        no_trade = kept & ((base_target - cur_w).abs() < float(band))
    else:
        no_trade = torch_mod.zeros_like(kept)
    if hold_current is not None:
        no_trade = no_trade | (kept & hold_current)

    # ---- 组装新权重 ----
    hold_part = torch_mod.where(kept & ~no_trade, base_target, torch_mod.zeros_like(base_target))
    hold_part = torch_mod.where(no_trade, cur_w, hold_part)          # band 内保持原权重
    buy_part = torch_mod.where(buy_ok, tgt_w, torch_mod.zeros_like(tgt_w))
    stuck_part = torch_mod.where(stuck, cur_w, torch_mod.zeros_like(cur_w))

    alloc = hold_part + buy_part                              # 可分配（按目标权重）
    stuck_w = stuck_part.sum(dim=1)
    target_total = base_target.sum(dim=1)

    if fill_to_full:
        # 预算 = 目标总仓位 与 「门限 − 卖不出的旧仓」取小：卖不出的旧仓已经占着仓位，
        # 不能再借同一笔钱去买新票（否则 gross 会突破门限，等于虚增杠杆）。
        budget = torch_mod.clamp(target_total - stuck_w, min=0.0)
        alloc_sum = alloc.sum(dim=1)
        k = torch_mod.where(alloc_sum > 1e-12, budget / torch_mod.clamp(alloc_sum, min=1e-12),
                    torch_mod.zeros_like(alloc_sum))
        # 只在「有票买不进」时才摊（否则 k 应恰为 1，浮点误差不该放大权重）
        k = torch_mod.where(blocked_buy.any(dim=1) | stuck.any(dim=1), k, torch_mod.ones_like(k))
        new_w = alloc * k[:, None] + stuck_part
    else:
        new_w = alloc + stuck_part

    # 门限兜底：目标已缩放，理论上不会超；卖不出的旧仓可能把它顶过门限 —— 不强制卖
    # （无强平口径），只把「可分配部分」按比例压回门限，缺口留现金。
    gross = new_w.sum(dim=1)
    # 只在「今日确实有调仓目标」的序列上兜底：无目标的序列今日不做任何交易，
    # 杠杆漂移超过门限是**持仓涨出来的**，按无强平口径必须原样保留（否则等于隐性强平）。
    over = (gross > float(max_leverage) + 1e-12) & has_eff
    if bool(over.any()):
        free_part = new_w - stuck_part                       # 可动的那部分（不含卖不出的旧仓）
        free = free_part.sum(dim=1)
        room = torch_mod.clamp(float(max_leverage) - stuck_w, min=0.0)
        k2 = torch_mod.where(free > 1e-12, torch_mod.clamp(room / torch_mod.clamp(free, min=1e-12), max=1.0),
                     torch_mod.ones_like(free))
        new_w = torch_mod.where(over[:, None], free_part * k2[:, None] + stuck_part, new_w)

    # ---- 换手（相对开盘时刻权重；卖不出的票权重没变，自然不计） ----
    delta = new_w - cur_w
    sell_n = torch_mod.clamp(-delta, min=0.0).sum(dim=1)
    buy_n = torch_mod.clamp(delta, min=0.0).sum(dim=1)
    turn = torch_mod.maximum(sell_n, buy_n)

    bought = buy_ok & ~hold_mask
    return RebalancePlan(new_w=new_w.to(dtype), sold=sold, bought=bought,
                         pending=stuck, blocked_buy=blocked_buy,
                         turn=turn, sell_n=sell_n, buy_n=buy_n, stuck_w=stuck_w)
