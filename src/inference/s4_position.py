# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md @ DOC-ANCHOR: inference/s4_position.py

s4_position：**【第 4 步 · 收最终仓位】**

## 一句话

把第 3 步的 `WeightResult` 定稿成对外唯一的 `StrategySignal`：判数据新鲜度、跑策略自己的
后置检查、按该策略声明的杠杆上限校验、做契约自检，并给出 `ok` / `failed` 两态。

## 它在链路里的位置

| 位置 | 谁 | 说明 |
|---|---|---|
| **输入** | `WeightResult` + `StrategyRef` + `StrategyMeta` | 第 3 步的输出与策略元数据 |
| **输出** | `StrategySignal` | **落盘 / 报告 / 邮件消费的唯一结构** |
| **下游** | `output` / `report` / 根 `predict.py` | 都不再认识具体策略 |

## 两态是怎么判出来的（顺序固定，不许调换）

2026-11-13 起**只有 `ok` / `failed`**（原 `stale` 已删除）：数据落后与守卫不通过本质上都是
「今天没有可执行信号」，一律判 `failed`，避免下游把「过期」误读成「今天不用动」。

1. **无信号**：第 3 步抛异常 → `failed`；抛 `MarketDataUnavailable` → `failed`
   （「今天没有可靠数据」也属于没有可执行信号，error 里写原因与补数命令）；
2. **新鲜度（零容忍，无参数）**：`asof` 落后该市场「最近**必须**有数据的交易日」**哪怕 1 个交易日**
   → `failed`，并给该策略自己的补数命令。
   这是 2026-11-13 用户口径：**线上每天推理，日频 / 周频因子过期就必须报错**，
   不再有「允许落后 N 天」的开关（原 `config/inference/data_ready.yaml::stale_lag_days_max: 0`
   已随该字段一起下线——它的值本来就是 0，留着只会让人以为可以放松）；
   基准日由 `data.freshness.freshness.Freshness.required_day` 决定：日频 / 无 `rebalance.mode` / 美股 / 日历缺失
   → 就是「最近已收盘交易日」；周频 / 双周频 / 月频 → **最近一个周期末交易日**（信号日）。
   例：周频策略在周二跑，数据只到周一，目标组合仍是上周五收盘定的那套，
   缺周二收盘不会改变目标，因此不判失败（2026-11-12 修：此前会误报「数据落后 1 个交易日」，
   与同一条里的「今日是否换仓 是」自相矛盾）；周期末那天缺数据仍必须报落后；
3. **策略后置检查**：策略的 `post_check(ref, result)` 返回非空 → `failed`
   （多因子的宽表守卫走这条：`asof` 看着新鲜，但它依赖的其它字段可能没写进去）；
4. **杠杆上限**：`stock_weight > StrategyMeta.max_stock_weight` → 契约自检判 `failed`
   （多因子 1.0、美股财报线 1.5；硬上限 3.0 仍是兜底闸门）；
5. **契约自检**：`validate_signal()` 发现恒等式/排序/范围问题 → `failed`
   （写错了就降级，绝不让下游拿到不合规结构）。

## 本模块不认识任何具体策略

宽表守卫、补数命令、杠杆上限全部由策略自己声明（`post_check` / `stale_hint` /
`STRATEGY.max_stock_weight`）。这里只有「通用两态链」这一份实现。
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import s3_strategy
from .contract import (
    STATUS_FAILED,
    STATUS_OK,
    StrategySignal,
    validate_signal,
)
from .s3_strategy import StrategyMeta, StrategyRef, WeightResult

#: 市场 → 时区（判断「今天是否已收盘」用；收盘时刻真身在 `config/data/session.yaml`）
_TZ = {"cn": "Asia/Shanghai", "hk": "Asia/Shanghai", "us": "America/New_York"}


def _now(market: str, now: Optional[_dt.datetime] = None) -> _dt.datetime:
    if now is not None:
        return now
    from zoneinfo import ZoneInfo

    return _dt.datetime.now(ZoneInfo(_TZ.get(market, "Asia/Shanghai")))


def _latest_closed_day(market: str, *, now: Optional[_dt.datetime] = None,
                       trade_days: Optional[Sequence[str]] = None) -> str:
    """该市场**最近一个已收盘交易日**（口径真身 `data/freshness/session.py`）。"""
    market_name = market if market in _TZ else "cn"
    try:
        from data.freshness import session as session_guard

        return str(session_guard.latest_closed_day(market_name, now=_now(market_name, now),
                                                   trade_days=trade_days) or "")
    except Exception:                                   # noqa: BLE001  守卫不可用 → 不判新鲜度
        return ""


def _cn_trade_days() -> List[str]:
    """A 股交易日历（`data/meta/trade_cal`）；缺失返回 []（退化「不判」）。"""
    try:
        from data.freshness import session as session_guard

        return [str(day_text) for day_text in (session_guard.cn_trade_days() or [])]
    except Exception:                                   # noqa: BLE001
        return []


# --------------------------------------------------------------------------- #
# 第 4 步的入口
# --------------------------------------------------------------------------- #
def finalize(result: WeightResult, ref: StrategyRef, meta: StrategyMeta, *,
             params: Optional[Mapping[str, Any]] = None,
             now: Optional[_dt.datetime] = None) -> StrategySignal:
    """**第 4 步的入口**：`WeightResult` → 定稿的 `StrategySignal`（两态 + 契约自检）。

    `params`：推理层参数快照，**当前没有任何判定项**（新鲜度已改成零容忍的固定口径，
    2026-11-13 用户决议）。保留入参是为了「门槛集中在第 4 步」——将来若加跨策略门槛，
    加在这里而不是散到调用方。
    """
    sig = s3_strategy.to_signal(result, ref, meta)
    sig.provenance.setdefault("market_inferred", bool(ref.market_inferred))
    # 人读标签由策略自己声明（报告直接取它，不需要认识具体策略）
    sig.provenance.setdefault("label", meta.label or meta.kind)

    # 1) 新鲜度：ok 落后即判 failed（已是 failed 的不改）
    expected = _latest_closed_day(sig.market, now=now)
    if expected:
        sig.latest_trade_day = expected
        if sig.status == STATUS_OK:
            mode = str((sig.rebalance or {}).get("mode") or "")
            # 周期型策略的尺子是「最近一个信号日」，不是「今天」：口径在数据层
            from data.freshness.freshness import Freshness

            fresh = Freshness()
            required = fresh.required_day(sig.market, mode, now=now)
            lag = fresh.lag(sig.asof, market=sig.market, mode=mode, now=now)
            if lag > 0:
                sig.status = STATUS_FAILED
                hint = s3_strategy.stale_hint(ref) or f"python predict.py --strategy {ref.name}"
                sig.error = (
                    f"数据落后 {lag} 个交易日（信号日 {sig.asof}，最近必须有数据的交易日 "
                    f"{required}，最近已收盘 {expected}）：零容忍，本次无可用信号\n"
                    f"  补数：{hint}")
            elif required != expected and sig.asof and sig.asof < expected:
                _labels = {"weekly": "周频", "biweekly": "双周频", "monthly": "月频"}
                sig.add_note(
                    f"{_labels.get(mode, mode)}策略：目标组合按 {required} 收盘确定，"
                    f"非信号日不要求 {expected} 的收盘数据（数据已更新到 {sig.asof}）")

    # 2) 策略自己的后置检查（如多因子的宽表守卫）：原因里必须自带修复命令
    if sig.status == STATUS_OK:
        why = s3_strategy.post_check(ref, result)
        if why:
            sig.status = STATUS_FAILED
            sig.error = why

    # 3) 契约自检（kind 词表 + 杠杆上限都由策略元数据决定）
    problems = validate_signal(sig, known_kinds=[meta.kind],
                              max_stock_weight=meta.max_stock_weight)
    if problems:
        sig.status = STATUS_FAILED
        sig.error = "契约自检失败：" + "；".join(problems[:3]) + (
            "" if len(problems) <= 3 else f"（共 {len(problems)} 项）")
    return sig


__all__ = ["finalize"]
