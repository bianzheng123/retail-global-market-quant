# -*- coding: utf-8 -*-
"""validation.tuning.select：**选参的唯一实现**（候选空间展开 + 排序指标 + 平手规则 + 门槛）。

> 本模块的 `RANK_KEYS`（6 键，候选排序）与 `tuning/rank_rule.py` 的 `RANK_KEYS`
> （4 键，网格定稿白名单）**同名不同义，禁止合并**——后者不允许按 `max_drawdown` / `annual_vol` 定稿排序。

## 为什么有它

「怎么从一堆候选里挑一个」此前被复制了三份，且分住在两个域：

| 位置 | 规则 |
|---|---|
| `tuning/method.py::pick_from_val` | 验证年化 ≥ 下限的组里取夏普最大；无达标组则全体取最大并标 `fallback` |
| `tuning/method.py::pick_hps` | 验证年化 ≥ `max(target, base)` 且夏普 ≥ `base + margin` 里取最大；无满足者保留基线并标 `kept_baseline` |
| `equity_selection/earnings_event/wfo.py::select_variant` | `rank_by` 降序 → 逐级 `tie_break` → 平手优先「不择时」→ 再优先因子更少 |

三条规则本质是同一个东西：**在候选池里按一组指标做字典序排序，只是「先按什么筛、平手怎么破」不同**。
本模块用一个 `RankPolicy` 把三者参数化，规则数学一行未变（数字可与旧实现逐位对齐）。

## 与「策略」的分界

本模块只吃**纯指标**（年化 / 夏普 / 回撤 / 卡玛 / 总收益）与任意键值对，不认识因子、择时、持仓数。
候选空间由策略域展开成 `[{...}, ...]` 再传进来；本模块负责「挑哪一个」。

## 候选空间上限

`expand_space` 展开笛卡尔积时按 `cap` 拦截：超限**开跑前报错**，绝不静默截断
（静默截断等于悄悄换了一个搜索空间，出来的结论无法复现）。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: 候选空间展开上限（超过即报错；WFO 逐折逐候选跑回测，网格越大越慢）
MAX_CANDIDATES = 512

#: 可选排序指标（其余键按「原样取值」处理）
RANK_KEYS = ("sharpe", "calmar", "annual_return", "total_return",
             "max_drawdown", "annual_vol")


# --------------------------------------------------------------------------- #
# 一、指标归一
# --------------------------------------------------------------------------- #
def _f(raw_value: Any) -> Optional[float]:
    """任意值 → 有限 float；缺失 / NaN / 非数 → None。"""
    if raw_value is None:
        return None
    try:
        float_value = float(raw_value)
    except (TypeError, ValueError):
        return None
    return float_value if math.isfinite(float_value) else None


def metrics_of(row: Mapping[str, Any], prefix: str = "val") -> Dict[str, Optional[float]]:
    """候选行 → 统一指标字典（年化 / 夏普 / MDD / 总收益 / 卡玛）。

    支持三种行形态（三种旧实现各自的行）：
      · `{"val_annual":…, "val_sharpe":…, "val_mdd":…}`（三段式网格）
      · `{"annual":…, "sharpe":…, "mdd":…}`（`perf_window` 平铺）
      · `{"perf": {…}}`（`equity_selection.earnings_event` 的逐档结果，嵌套 `perf_window` 输出）
    """
    row_dict = dict(row or {})
    perf = row_dict.get("perf")
    src = dict(perf) if isinstance(perf, Mapping) else row_dict

    def pick(*keys: str) -> Optional[float]:
        for key_name in keys:
            if key_name in src:
                raw_value = _f(src[key_name])
                if raw_value is not None:
                    return raw_value
        return None

    annual = pick(f"{prefix}_annual", "annual_return", "annual")
    sharpe = pick(f"{prefix}_sharpe", "sharpe")
    mdd = pick(f"{prefix}_mdd", "max_drawdown", "mdd")
    total = pick(f"{prefix}_total", "total_return", "total")
    calmar = None
    if annual is not None and mdd is not None and abs(mdd) > 1e-12:
        calmar = annual / abs(mdd)
    return {"annual_return": annual, "sharpe": sharpe, "max_drawdown": mdd,
            "total_return": total, "calmar": calmar}


def _value(metrics: Mapping[str, Optional[float]], key: str) -> float:
    """取排序指标值；缺失视为最差（-inf）。"""
    raw_value = metrics.get(str(key))
    return -math.inf if raw_value is None else float(raw_value)


# --------------------------------------------------------------------------- #
# 二、选参规则
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RankPolicy:
    """选参规则（三条旧规则都是它的参数特例）。

    rank_by                 主排序指标（`sharpe` / `calmar` / `annual_return` / `total_return`）
    tie_break               平手时依次比较的指标（降序）
    annual_floor            年化地板（`min_annual` / `target`）；None = 不卡线
    sharpe_margin           夏普相对基线的边际要求（只有配合 `base_sharpe` 才生效）
    prefer_disabled         完全平手时优先 `enabled=False`（= 不择时）
    prefer_fewer_factors    再平手时优先因子更少
    keep_baseline_when_empty 无候选达标时保留基线（而不是退回全体取最大）
    fallback_flag           结果里标记「兜底」的键名
    """

    rank_by: str = "sharpe"
    tie_break: Tuple[str, ...] = ()
    annual_floor: Optional[float] = None
    sharpe_margin: float = 0.0
    prefer_disabled: bool = False
    prefer_fewer_factors: bool = False
    keep_baseline_when_empty: bool = False
    fallback_flag: str = "fallback"

    # ---- 解析 ----
    @classmethod
    def from_select(cls, select_cfg: Optional[Mapping[str, Any]], **kw: Any) -> "RankPolicy":
        """从 `strategy.select`（`rank_by` / `tie_break`）派生；其余字段由调用方给。"""
        select_cfg = dict(select_cfg or {})
        tb = select_cfg.get("tie_break") or ()
        if isinstance(tb, str):
            tb = (tb,)
        return cls(rank_by=str(select_cfg.get("rank_by") or kw.pop("rank_by", "sharpe")),
                   tie_break=tuple(str(float_value) for float_value in tb), **kw)

    @property
    def keys(self) -> Tuple[str, ...]:
        return (str(self.rank_by), *(key_name for key_name in self.tie_break if key_name != self.rank_by))

    def describe(self) -> str:
        bits = [f"按 {self.rank_by} 降序"]
        if self.tie_break:
            bits.append(f"平手看 {' > '.join(self.tie_break)}")
        if self.annual_floor is not None:
            bits.append(f"年化 ≥ {self.annual_floor:.2%}")
        if self.sharpe_margin:
            bits.append(f"夏普需比基线高 {self.sharpe_margin:+.2f}")
        if self.prefer_disabled:
            bits.append("平手优先不择时")
        if self.prefer_fewer_factors:
            bits.append("再平手优先因子更少")
        if self.keep_baseline_when_empty:
            bits.append("无达标者保留基线")
        return "；".join(bits)


@dataclass
class Pick:
    """选参结果（索引 + 原行 + 指标 + 兜底标记）。"""

    index: int
    row: Dict[str, Any]
    metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    fallback: bool = False
    kept_baseline: bool = False
    gap_vs_2nd: float = 0.0
    considered: int = 0

    def get(self, key: str, default: Any = None) -> Any:
        return self.row.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return {"index": int(self.index), "row": dict(self.row), "metrics": dict(self.metrics),
                "fallback": bool(self.fallback), "kept_baseline": bool(self.kept_baseline),
                "gap_vs_2nd": float(self.gap_vs_2nd), "considered": int(self.considered)}


def pick(rows: Sequence[Mapping[str, Any]], policy: RankPolicy, *,
         prefix: str = "val", base_annual: Optional[float] = None,
         base_sharpe: Optional[float] = None,
         is_baseline: Any=None) -> Optional[Pick]:
    """在候选行里按 `policy` 选一个（唯一实现）。

    `base_annual` / `base_sharpe`：门槛相对某个基线（`pick_hps` 的语义），
    只有给了 `base_sharpe` 时 `sharpe_margin` 才生效。
    `is_baseline(row)`：无候选达标且 `keep_baseline_when_empty` 时保留的那一行；
    缺省取「`timings == "none"` 且 `stop` 为空」的行，再缺省取第一行。
    """
    # 单候选失败（`error=True`）不参与排序（旧 `equity_selection.earnings_event` 的 `ok = [r for r in … if not error]`）
    items = [dict(row_dict) for row_dict in (rows or ()) if not row_dict.get("error")]
    if not items:
        return None
    mets = [metrics_of(row_dict, prefix) for row_dict in items]

    def eligible(item_index: int) -> bool:
        metrics_map = mets[item_index]
        if base_sharpe is not None:
            # 风控档（pick_hps）语义：年化卡 max(floor, base)、夏普卡 base + margin
            need = (max(float(policy.annual_floor), float(base_annual))
                    if policy.annual_floor is not None else float(base_annual or 0.0))
            ann = metrics_map.get("annual_return")
            shr = metrics_map.get("sharpe")
            if ann is None or ann < need:
                return False
            return shr is not None and shr >= float(base_sharpe) + float(policy.sharpe_margin)
        if policy.annual_floor is None:
            return True
        ann = metrics_map.get("annual_return")
        return ann is not None and ann >= float(policy.annual_floor)

    keep = [i for i in range(len(items)) if eligible(i)]
    fallback = not keep
    kept_baseline = False
    if fallback:
        if policy.keep_baseline_when_empty:
            item_index = _baseline_index(items, is_baseline)
            kept_baseline = True
            return Pick(index=item_index, row=items[item_index], metrics=mets[item_index], fallback=True,
                        kept_baseline=True, gap_vs_2nd=0.0, considered=0)
        keep = list(range(len(items)))

    def sort_key(i: int) -> Any:
        keys = [-_value(mets[i], key_name) for key_name in policy.keys]
        tie = []
        if policy.prefer_disabled:
            # 升序：值小者优先 → 「不择时」(enabled=False → 0) 排在启用档(1)前面
            tie.append(1 if items[i].get("enabled") else 0)
        if policy.prefer_fewer_factors:
            nf = items[i].get("n_factors")
            try:
                tie.append(int(nf or 0))
            except (TypeError, ValueError):
                tie.append(0)
        return (*keys, *tie)

    best = sorted(keep, key=sort_key)[0]
    top = sorted((_value(mets[i], policy.rank_by) for i in keep), reverse=True)
    gap = float(top[0] - top[1]) if len(top) > 1 else 0.0
    return Pick(index=best, row=items[best], metrics=mets[best], fallback=bool(fallback),
                kept_baseline=bool(kept_baseline), gap_vs_2nd=gap, considered=len(keep))


def _baseline_index(items: Sequence[Mapping[str, Any]], is_baseline: Any) -> int:
    """基线行下标（`pick_hps` 的「none + off」）。"""
    if callable(is_baseline):
        for i, row_dict in enumerate(items):
            try:
                if is_baseline(row_dict):
                    return i
            except (TypeError, ValueError):
                continue
    for i, row_dict in enumerate(items):
        stop = row_dict.get("stop")
        if str(row_dict.get("timings") or "") == "none" and (stop is None or stop == ""):
            return i
    return 0


# --------------------------------------------------------------------------- #
# 三、候选空间展开
# --------------------------------------------------------------------------- #
def expand_space(space: Mapping[str, Any], *, cap: int = MAX_CANDIDATES,
                 label: str = "") -> List[Dict[str, Any]]:
    """`{键: 标量或列表}` → 候选清单（笛卡尔积）；超过 `cap` 直接报错。

    标量视为单元素列表，因此「只有一个候选」的场景（原 `incremental` 固定
    monthly/top10、原 `fixed` 只挑择时档）不需要单独的方法，写一个值即可。
    """
    if not space:
        return [{}]
    keys = list(space)
    cols: List[List[Any]] = []
    for key_name in keys:
        raw_value = space[key_name]
        cols.append(list(raw_value) if isinstance(raw_value, (list, tuple)) else [raw_value])
    n = 1
    for column_name in cols:
        n *= max(len(column_name), 1)
    if n > int(cap):
        detail = " × ".join(f"{key_name}={len(column_name)}" for key_name, column_name in zip(keys, cols))
        raise SystemExit(
            f"[select] 候选空间展开后 {n} 个 > 上限 {cap}（{detail}）"
            f"{f'｜{label}' if label else ''}\n"
            f"  改法：减少某个维度的取值（WFO 逐折逐候选跑回测，网格越大越慢），"
            f"或显式调大 `validation.tuning.select.MAX_CANDIDATES`")
    return [dict(zip(keys, combo)) for combo in itertools.product(*cols)] if cols else [{}]


def by_prefix(rows: Iterable[Mapping[str, Any]], prefix: str = "val"
              ) -> List[Dict[str, Any]]:
    """把 `perf_window` 的平铺结果改写成 `{prefix}_annual / _sharpe / _mdd` 形态（便于统一读法）。"""
    out = []
    for row_dict in rows or ():
        metrics_map = metrics_of(row_dict, prefix)
        out.append({**dict(row_dict), f"{prefix}_annual": metrics_map["annual_return"],
                    f"{prefix}_sharpe": metrics_map["sharpe"], f"{prefix}_mdd": metrics_map["max_drawdown"],
                    f"{prefix}_calmar": metrics_map["calmar"]})
    return out


__all__ = ["MAX_CANDIDATES", "RANK_KEYS", "RankPolicy", "Pick",
           "metrics_of", "pick", "expand_space", "by_prefix"]
