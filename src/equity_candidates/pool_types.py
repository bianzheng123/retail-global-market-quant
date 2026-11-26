# -*- coding: utf-8 -*-
"""equity_candidates.pool_types：`CandidatePool` —— 策略侧唯一可见的池对象（不透明门面）。

策略只问两个问题：**「全期可能出现的票有哪些」（预加载行情/事件用）** 与 **「某一天池里是谁」**。
板块并集、范围条件、topk 截断、t-1 时点这些内部细节全部封装在 `equity_candidates.build`
与 `equity_candidates.resolve` 里，策略不得也不需要知道。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Tuple


@dataclass(frozen=True)
class CandidatePool:
    """一次候选池构建的产物（只读）。

    `codes`    全期**并集**（逐日名单会变，行情/事件只能按并集预加载）
    `by_day`   `{YYYYMMDD: 当日成员元组}`；**逐日重算**，成员每天可能不同
    `meta`     口径说明（`boards` / `topk` / `filters` / `mv_field` / `mv_date` /
               `mv_lookahead` / `snapshot_degraded` / `n_codes` …），供日志与报告渲染
    """

    market: str = ""
    codes: Tuple[str, ...] = ()
    by_day: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)

    # ---- 策略侧唯一需要的两个查询 ----
    def members(self, day: str) -> Tuple[str, ...]:
        """某日的池成员；该日不在池区间内 → 空元组（调用方自己决定怎么处理）。"""
        return tuple(self.by_day.get(str(day), ()))

    def __contains__(self, item: Any) -> bool:            # `"AAPL" in pool` = 全期并集里有没有它
        return str(item) in self.codes

    # ---- 便于日志/调试 ----
    def days(self) -> Tuple[str, ...]:
        return tuple(sorted(self.by_day))

    def __len__(self) -> int:                        # 并集大小（不是某日成员数）
        return len(self.codes)

    def __iter__(self) -> Iterator[str]:
        return iter(self.codes)

    def __repr__(self) -> str:                       # 避免打印上千个代码
        return (f"CandidatePool(market={self.market!r}, days={len(self.by_day)}, "
                f"codes={len(self.codes)}, topk={self.meta.get('topk')})")


__all__ = ["CandidatePool"]
