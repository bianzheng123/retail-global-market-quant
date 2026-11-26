# -*- coding: utf-8 -*-
"""equity_candidates.pool_guard：**池最小成员守卫**的通用内核（阶梯放宽）。

📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/pool_guard.py

## 它解决什么

绝对门槛不是尺度无关的：普涨 / 高换手年份几乎没有股票满足「市值 < X 且 日均额 < Y」，
池会塌缩（实测 2015 年 `smallFreeCapLiq` 中位只剩 14 只、最少 1 只）。守卫的语义是**逐日**：

1. 从第 0 级（= 池定义里的 `filters` 原值）往上试；
2. **第一个成员数 ≥ `min_members` 的级即当日口径，命中即停**（不多放宽一级）；
3. 走完全部级仍不足 → 用**最后一级**（最宽）、成员全量，**不截断、不凑数**；
4. 每一级仍是「条件」（AND），不是排序截断（红线 6）。

## 阶梯怎么表达（`guard.relax`）

**有序列表 + 部分覆盖**：每一级只写「相对上一级要变的字段」，未写的沿用上一级；
第 0 级（基准口径）可省略。顺序 = 优先级（先放宽哪个字段由列表顺序决定）。

```yaml
guard:
  min_members: 200          # 0 = 关闭守卫
  relax:
    - {avg_amount: {value: 1,  unit: 亿元}}   # 第 1 级：只抬成交额上界
    - {avg_amount: {value: 10, unit: 亿元}}   # 第 5 级：成交额到顶
    - {circ_mv:    {value: 30, unit: 亿元}}   # 第 6 级：开始抬市值（成交额沿用 10 亿）
    - {circ_mv:    {value: 50, unit: 亿元}}   # 第 10 级：最宽
```

校验（违反即 `SystemExit`，不静默）：
  · `relax` 的字段必须在 `filters` 的**纯 AND 叶子**里出现且**只出现一次**；
  · 该条件的算符必须能「放宽」（`<` / `<=` 抬高上界，`>` / `>=` 压低下界；`=` 类不支持）；
  · 同一字段的取值必须**逐级单调变宽**（严格递增 / 严格递减），且每级至少改一个字段；
  · 非 A 股池不支持守卫（没有同口径的逐日市值/成交额宽表）。

## 本模块不做什么

不读宽表、不认识策略与基准：掩码由调用方（`equity_candidates/resolve.py`）用同一份 `filters`
求值后传进来（`counts`），本模块只负责「选级 + 出报告」。
基准指数侧（`benchmark/custom/guard.py`）调同一份 `choose_rungs` / `guard_summary`，
因此全仓库只有一份选级逻辑。
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from equity_candidates.parse.filters import FILTER_FIELDS, flatten_all, normalize_filters

#: 算符 → 放宽方向（+1 = 抬高阈值即放宽；-1 = 压低阈值即放宽）
_WIDEN_SIGN: Dict[str, int] = {"<": 1, "<=": 1, ">": -1, ">=": -1}


def guard_enabled(guard: Optional[Mapping]) -> bool:
    """守卫是否启用（`min_members > 0` 且至少一级阶梯）。"""
    if not guard:
        return False
    return int(guard.get("min_members") or 0) > 0 and bool(guard.get("relax"))


def _guard_value(field: str, raw: Any, market: str, where: str,
                 window: Any=None) -> Tuple[str, float]:
    """`{value, unit}` → `(op, 落盘单位的值)`；算符取自该字段在 filters 里的那条。

    幂等：已经是规范化形态 `{op, value}`（无 `unit`，落盘单位）时原样返回——`pool_block()`
    派生出的 guard 就是这一形态，二次归一不能再要求 unit。
    """
    if isinstance(raw, Mapping):
        if "unit" not in raw and raw.get("op") in _WIDEN_SIGN and raw.get("value") is not None:
            return str(raw["op"]), float(raw["value"])
        guard_value = raw.get("value")
        unit = raw.get("unit")
        if guard_value is None:
            raise SystemExit(f"[pools] {where} 的 {field} 缺 value")
        if unit in (None, ""):
            raise SystemExit(
                f"[pools] {where} 的 {field} 缺 unit：必须显式写单位（如 {{value: 1, unit: 亿元}}），"
                "否则「1 亿」会被当成落盘单位（万元）而把池放大 1 万倍")
        leaf = {"field": field, "op": "<", "value": guard_value, "unit": unit}
        if window:
            leaf["window"] = int(window)      # avg_amount 的「N 日日均」窗口跟随原条件
    else:
        raise SystemExit(
            f"[pools] {where} 的 {field} 必须写成 {{value: ..., unit: ...}}"
            f"（显式单位，得到 {raw!r}）")
    norm = normalize_filters([leaf], market=market, where=where)
    flat = flatten_all(norm) or ()
    if not flat:
        raise SystemExit(f"[pools] {where} 的 {field} 无法归一（{raw!r}）")
    return str(flat[0].get("op") or "<"), float(flat[0]["value"])


def normalize_guard(guard: Any, filters: Any, market: str = "cn", where: str = "guard") -> Optional[dict]:
    """YAML 的 `guard` 块 → 规范化结构（落盘单位，幂等）。

    返回 `{"min_members": int, "relax": [{"field": {"op": str, "value": float}}, ...]}`，
    `relax` 是**逐级累计**后的全量覆盖表（第 k 项 = 第 k 级的全部覆盖字段）。
    `guard` 为空 / `min_members: 0` → `None`（= 不启用）。
    """
    if not guard:
        return None
    if not isinstance(guard, Mapping):
        raise SystemExit(f"[pools] {where} 必须是映射 {{min_members, relax}}，得到 {type(guard).__name__}")
    unknown = [key_name for key_name in guard if str(key_name) not in ("min_members", "relax")]
    if unknown:
        raise SystemExit(
            f"[pools] {where} 含未知字段 {unknown}；只允许 min_members / relax")
    try:
        min_members = int(guard.get("min_members") or 0)
    except (TypeError, ValueError):
        raise SystemExit(f"[pools] {where}.min_members 必须是整数，得到 {guard.get('min_members')!r}") from None
    if min_members < 0:
        raise SystemExit(f"[pools] {where}.min_members 不能为负（0 = 关闭守卫）")
    if min_members == 0:
        return None
    if market and market != "cn":
        raise SystemExit(
            f"[pools] {where}：守卫只支持 A 股池（market=cn）——{market} 没有同口径的"
            "逐日市值/成交额宽表；请删掉 guard 块")

    raw_relax = guard.get("relax")
    if not raw_relax:
        return None
    if not isinstance(raw_relax, (list, tuple)):
        raise SystemExit(f"[pools] {where}.relax 必须是有序列表（每级一个映射），得到 {type(raw_relax).__name__}")

    flat = flatten_all(filters)
    if flat is None:
        raise SystemExit(
            f"[pools] {where}：filters 含 any / not 逻辑节点时无法放宽（守卫只支持纯 AND 条件列表）")
    by_field: Dict[str, List[dict]] = {}
    for leaf in flat:
        by_field.setdefault(str(leaf.get("field")), []).append(dict(leaf))

    rungs: List[Dict[str, Dict]] = []
    cum: Dict[str, Tuple[str, float]] = {}
    for key_name, one in enumerate(raw_relax, start=1):
        if not isinstance(one, Mapping) or not one:
            raise SystemExit(
                f"[pools] {where}.relax 第 {key_name} 级必须是非空映射（如 {{avg_amount: {{value: 1, unit: 亿元}}}}）")
        for field, raw_val in one.items():
            field = str(field)
            if field not in FILTER_FIELDS:
                raise SystemExit(
                    f"[pools] {where}.relax 第 {key_name} 级的字段 {field!r} 不是门槛字段"
                    f"（可选 {sorted(FILTER_FIELDS)}）")
            leaves = by_field.get(field) or []
            if len(leaves) != 1:
                raise SystemExit(
                    f"[pools] {where}.relax 第 {key_name} 级要放宽 {field!r}，但它在该池的 filters 里出现 "
                    f"{len(leaves)} 次；守卫要求每个放宽字段恰好一条条件（区间请改写成单条上界）")
            op = str(leaves[0].get("op") or "<")
            if op not in _WIDEN_SIGN:
                raise SystemExit(
                    f"[pools] {where}.relax 第 {key_name} 级：{field} 的条件算符 {op!r} 不支持放宽"
                    f"（只支持 {sorted(_WIDEN_SIGN)}）")
            _, value = _guard_value(field, raw_val, market or "cn", f"{where}.relax 第 {key_name} 级",
                                    window=leaves[0].get("window"))
            base = float(leaves[0]["value"])
            sign = _WIDEN_SIGN[op]
            prev = cum.get(field)
            prev_v = float(prev[1]) if prev else base
            # 允许「本级不改这个字段」（等于上一级）——累计形态的每级会重复带上未变字段；
            # 但**绝不允许变窄**（那会让「越放宽成员越少」，是最隐蔽的口径错误）。
            if sign * (value - prev_v) < 0:
                raise SystemExit(
                    f"[pools] {where}.relax 第 {key_name} 级：{field} 从 {prev_v:g} 变成 {value:g} 收窄了"
                    f"（算符 {op!r} 要求逐级{'递增' if sign > 0 else '递减'}，落盘单位）")
            cum[field] = (op, value)
        rungs.append({field_name: {"op": o, "value": guard_value} for field_name, (o, guard_value) in cum.items()})
    if not rungs:
        return None
    return {"min_members": min_members, "relax": rungs}


def rung_filters(filters: Any, guard: Mapping, key_name: int) -> dict:
    """第 k 级（k≥1）的**有效条件树**：把 `filters` 里被覆盖的叶子换成阶梯值。

    返回 `{"all": [...]}`（与 `normalize_filters` 的输出同形），可直接喂 `_eval_filters`。
    """
    flat = flatten_all(filters) or ()
    override = (guard.get("relax") or [])[key_name - 1]
    out = []
    for leaf in flat:
        one = dict(leaf)
        ov = override.get(str(one.get("field")))
        if ov is not None:
            one["op"] = str(ov["op"])
            one["value"] = float(ov["value"])
        out.append(one)
    return {"all": out}


def choose_rungs(counts: np.ndarray, min_members: int) -> np.ndarray:
    """`counts`（R×T，第 0 级 = 基准口径）→ 每日选中的级（`np.int64`，T 个）。

    规则：第一个 `counts[k] >= min_members` 的 k 即当日级，命中即停；全不满足 → 末级（R-1）。
    """
    counts = np.asarray(counts, dtype="int64")
    if counts.ndim != 2 or counts.shape[0] == 0:
        raise SystemExit(f"[pools] guard counts 形状非法：{counts.shape}")
    hit = counts >= int(min_members)
    return np.where(hit.any(axis=0), np.argmax(hit, axis=0), counts.shape[0] - 1)


def guard_summary(days: Sequence[str], rung: np.ndarray, ladder_len: int,
                  sizes_before: np.ndarray, sizes_after: np.ndarray,
                  min_members: int, guard: Optional[Mapping] = None) -> Dict:
    """守卫报告（字段名与 `benchmark/custom/guard.py` 的历史 report 逐字一致）。"""
    day_list = [str(day_text) for day_text in days]
    rung = np.asarray(rung, dtype="int64")
    by_year: Dict[str, Dict[str, int]] = {}
    for i, day_text in enumerate(day_list):
        rec = by_year.setdefault(day_text[:4], {"days": 0, "relaxed": 0, "max_rung": 0})
        rec["days"] += 1
        if rung[i] > 0:
            rec["relaxed"] += 1
        rec["max_rung"] = max(rec["max_rung"], int(rung[i]))
    report = {
        "enabled": True,
        "min_members": int(min_members),
        "ladder": (list(guard.get("relax") or []) if guard else []) and [
            {"rung": key_name, "caps": dict(guard_value)} for key_name, guard_value in enumerate(guard.get("relax") or [], start=1)
        ],
        "n_days": len(day_list),
        "n_relaxed_days": int(np.count_nonzero(rung > 0)),
        "rung_days": {str(key_name): int(np.count_nonzero(rung == key_name)) for key_name in range(int(ladder_len))},
        "by_year": by_year,
        "size_before": {"min": int(sizes_before.min()), "median": int(np.median(sizes_before)),
                        "max": int(sizes_before.max())},
        "size_after": {"min": int(sizes_after.min()), "median": int(np.median(sizes_after)),
                       "max": int(sizes_after.max())},
    }
    return report


__all__ = ["choose_rungs", "guard_enabled", "guard_summary", "normalize_guard",
           "rung_filters"]
