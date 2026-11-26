# -*- coding: utf-8 -*-
"""equity_selection.guard：**策略层的候选域断言**（越界即失败，不静默剔除）。

为什么在策略层而不是 `equity_candidates`：候选股包的职责是「算出当期成分股并交出去」；
「选出来的票是否真的落在当期成分股内」是**策略自己的责任**——策略只拿得到 `members()`
给出的当期名单，看不到上一期成分股，越界就说明口径被破坏。

本模块是这份断言的**唯一实现**（多因子线上持仓 / 财报线上建议 / 财报每日买入共用），
不放进 `equity_candidates`（那里已无任何越界判断），也不放进任一条策略线（三条线互不引用）。

用法：

    from equity_selection.guard import require_within_scope

    scope = EquityCandidates().members(block, asof, where="predict.yaml")
    require_within_scope([p["code"] for p in picks], scope, asof=asof,
                         where="[live] 目标持仓", allow=carry)
"""
from __future__ import annotations

from typing import Any, Iterable, List

from equity_candidates import SignalBlocked


def violations_of(codes: Iterable[Any], members: Iterable[Any], *,
                  allow: Iterable[Any] = ()) -> List[str]:
    """返回越界代码（升序）；空列表 = 全部在当日候选域内（或命中 `allow` 豁免）。"""
    scope = {str(code_text) for code_text in (members or ())}
    exempt = {str(code_text) for code_text in (allow or ())}
    return sorted({str(code_text) for code_text in (codes or ())} - scope - exempt)


def require_within_scope(codes: Iterable[Any], members: Iterable[Any], *,
                         asof: str, where: str = "",
                         allow: Iterable[Any] = ()) -> None:
    """断言 `codes ⊆ members(asof) ∪ allow`；越界即 `SignalBlocked(kind="scope")`。

    `members` 必须是**解 day 的当日成员**（逐日 PIT）；`allow` 只放「上一期已持有、本期继续
    持有」的结转仓位（持有期漂出池的合法豁免），**新买入不得借 `allow` 绕过当日候选域**。
    """
    tag = str(where or "<predict>")
    scope = [str(code_text) for code_text in (members or ())]
    exempt = [str(code_text) for code_text in (allow or ())]
    bad = violations_of(codes, scope, allow=exempt)
    if not bad:
        return
    sample = "、".join(bad[:8]) + ("…" if len(bad) > 8 else "")
    raise SignalBlocked(
        f"[候选域] {tag} 在 {asof} 选出 {len(bad)} 只不在当日候选池内：{sample}\n"
        f"  当日候选域 = stock_candidates 的**当日成员**（逐日重算、条件取 t-1），"
        f"共 {len(scope)} 只；不得扩到全市场 / 全期并集 / 最新一期。\n"
        f"  结转豁免 allow = {len(exempt)} 只（只允许「上一期已持有」的仓位）。\n"
        f"  修复：① 选股只在 members(...) 返回的名单内做；"
        f"② 若确实是口径变更，用新版 train.py 重出 predict.yaml。",
        kind="scope")


__all__ = ["require_within_scope", "violations_of"]
