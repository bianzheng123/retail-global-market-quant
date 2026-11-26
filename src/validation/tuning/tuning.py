# -*- coding: utf-8 -*-
"""validation/tuning/tuning：**定稿**（在候选组里按规则挑一组）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/tuning/tuning.py

`select.py::pick`（`RankPolicy` + 门槛）负责排序；本类只把「候选组 + 逐组读数」这层契约立起来：
外部给候选与读数，本类返回**定稿一组 + 达标集档名 + 原样透传的读数 + 生效规则快照**。

**硬约束**：传入的 `readings` 必须是训练段（或无独立验证段时的训练段尾部）读数；
测试段只评估、绝不参与排序。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from common.error.errors import ConfigError
from validation.tuning import select as select_mod


class Tuning:
    """**定稿**：在候选组里按规则挑一组（只允许训练段读数，禁止测试段）。

    职责
    ----
    ① 读候选组与逐组读数（都由外部传入，本类不展开候选、不跑回测）
    ② 按 `SelectSpec` 排序：`rank_by` 降序 → `tie_break` 逐个降序 → 门槛（超额 / 回撤）
    ③ 返回「定稿一组 + 达标集 + 全候选读数」，无达标组时如实标注退而取排序首行

    输入输出
        `pick(candidates, readings)` → `{chosen, qualified, candidates, readings, rule}`：
        `chosen` 是定稿的**一个**候选；`qualified` 是达标集档名（可能多组，只留读数）；
        `readings` 原样透传（供落盘与报告）；`rule` 是本次生效规则的快照。

    谁调用它
        外部编排（步骤编排 / 折循环）调用；报告只读其返回值。

    明确不做什么
        不展开候选（`StrategyManager.train`）、不跑回测（`Backtesting`）、不算指标、
        不做折串行（`loop.run_folds` / `WalkForward`）、不落盘（`ExperimentFolder` / `RunSummary`）。

    硬约束
    ----
    ① **禁止在测试段挑档**：`readings` 必须是训练段读数；
    ② 候选数超上限在入口报错，禁止静默截断（静默截断等于悄悄换了搜索空间，结论不可复现）；
    ③ `qualified` 只留读数与档名，**不并列交付多套线上策略**——交付永远是 `chosen` 一个。
    """

    def __init__(self, select: Optional[Mapping[str, Any]] = None, **policy_kw: Any) -> None:
        """`select` = `strategy_equity_selection.select`（`rank_by` / `tie_break`）；
        `policy_kw` 透传 `RankPolicy` 的其余字段（地板 / 边际 / 平手偏好）。"""
        self._select = dict(select or {})
        self._policy_kw = dict(policy_kw)

    def pick(self, candidates: Sequence[Any],
             readings: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        """按 `SelectSpec` 从候选组里定稿一组。

        输入：`candidates` = 候选（已拟合）序列；`readings` = 同序的训练段读数
        （每项至少含档名与排序所需指标；失败的组只留档名与错因 `error=True`）。
        输出：`{chosen, qualified, candidates, readings, rule}`；`chosen` 必非空。
        禁止：测试段读数参与排序；候选与读数错序；无达标组时谎称达标（必须带 `fallback`）。
        """
        cands = list(candidates or ())
        rows = [dict(row_dict) for row_dict in (readings or ())]
        if len(cands) != len(rows):
            raise ConfigError(
                f"[Tuning] 候选 {len(cands)} 组与读数 {len(rows)} 条不匹配（禁止错序/丢读）")
        cap = int(getattr(select_mod, "MAX_CANDIDATES", 0) or 0)
        if cap and len(cands) > cap:
            raise ConfigError(
                f"[Tuning] 候选 {len(cands)} 组超过上限 {cap}："
                "搜索空间过大会让结论不可复现（先收窄参数网格）")

        for cand, row in zip(cands, rows):
            row.setdefault("label", self._label_of(cand))

        policy = select_mod.RankPolicy.from_select(self._select, **self._policy_kw)
        best = select_mod.pick(rows, policy)
        if best is None:
            raise ConfigError("[Tuning] 全部候选都失败（读数里没有可用行），无法定稿")

        chosen = cands[best.index]
        qualified = [] if getattr(best, "fallback", False) else [self._label_of(chosen)]
        return {
            "chosen": chosen,
            "qualified": tuple(qualified),
            "candidates": tuple(cands),
            "readings": tuple(rows),
            "rule": {"rank_by": policy.rank_by, "tie_break": tuple(policy.tie_break),
                     "annual_floor": policy.annual_floor,
                     "fallback": bool(getattr(best, "fallback", False)),
                     "kept_baseline": bool(getattr(best, "kept_baseline", False))},
        }

    @staticmethod
    def _label_of(cand: Any) -> str:
        """候选的档名（日志 / 报告 / 落盘溯源用；缺省类名）。"""
        return (str(getattr(cand, "label", "") or getattr(cand, "name", ""))
                or type(cand).__name__)

    def __str__(self) -> str:
        """一行可读摘要（排序规则 · 平手键 · 年化地板）。"""
        floor = self._policy_kw.get("annual_floor")
        tb = self._select.get("tie_break") or ()
        if isinstance(tb, str):
            tb = (tb,)
        return (f"Tuning · rank_by={self._select.get('rank_by') or 'sharpe'}"
                f" · tie_break={'/'.join(str(item) for item in tb) or '—'}"
                f" · 年化地板={floor if floor is not None else '不限'}")


__all__ = ["Tuning"]
