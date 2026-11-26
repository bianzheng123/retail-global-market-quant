# -*- coding: utf-8 -*-
"""panel_diff：数据产物（池名单 / 因子面板 / 报告 JSON）的**等价比对原语**。

被 `scripts/smoke.py` 第 9 项（等价校验自测）内联调用，避免「三份比对实现」：
原调用方 `scripts/check_pool_equivalence.py` / `scripts/pool_snapshot.py` 已于 2026-11-11 下线
（池时效与合法性由 `scripts/check_pool_freshness.py` 覆盖），本模块因「比较原语」仍被保留并自测。

本模块**只比较、不计算**：不 import 任何业务模块、不认 `data/` 固定路径（路径全由调用方传）。
判定口径与历史校验脚本一致，不改变任何语义：

| kind | 输入形态 | 判定 |
|---|---|---|
| `members` | `{YYYYMMDD: [ts_code, ...]}` | 逐日比对；分「成员集合不同」与「纯顺序不同」；可用 `classify` 回调把「截断边界并列」单独归类 |
| `rows` | `{日期: [{...}, ...]}`（明细，含市值+名次） | 逐日整条目比较（顺序敏感） |
| `set` | `[ts_code, ...]`（并集） | 排序后集合比较 |
| `mapping` | `{key: {...}}`（入池区间等） | 整份相等 |
| `scalars` | 报告类 JSON | 只比指定键；**旧产物缺某键时不算差异** |
| `panel` | `DataFrame`（index=交易日 × columns=code） | float32 逐值比较，NaN 视为相等 |

用法：

```python
from common.util.io import panel_diff as pdiff
r = pdiff.compare_members(old, new, classify=my_tie_classifier)
print(pdiff.format_result(r))
if pdiff.has_diff([r1, r2]):
    ...
```
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

# kind 常量（避免调用方拼字符串拼错）
MEMBERS = "members"
ROWS = "rows"
SET = "set"
MAPPING = "mapping"
SCALARS = "scalars"
PANEL = "panel"

_TIE_NOTE = ("截断处排序值相同，新旧实现各取一只，成员随之变化——旧实现按 Python set 迭代兜底、"
             "本身逐次不确定；新实现按 (值, ts_code) 确定排序，属预期差异")
_ORDER_NOTE = "池按集合参与掩码/选股，纯顺序差异不影响下游"


@dataclass
class DiffResult:
    """一次比对的结论。`same=False` 时 `member_diff` / `n_diff` 才非空。"""

    label: str
    kind: str
    same: bool
    n_days: int = 0
    n_diff: int = 0
    first: str = ""
    member_diff: List = field(default_factory=list)   # [(day, only_old:set, only_new:set)]
    order_only: List[str] = field(default_factory=list)
    ties: List[str] = field(default_factory=list)
    shape: str = ""
    note: str = ""


# --------------------------------------------------------------------------- #
# 单类产物比对
# --------------------------------------------------------------------------- #
def compare_members(old: Dict[str, Sequence[str]], new: Dict[str, Sequence[str]],
                    limit: Optional[int] = None,
                    classify: Optional[Callable[[str, set, set], Optional[str]]] = None) -> DiffResult:
    """`{日期: [ts_code]}` 逐日比对。

    classify(day, only_old, only_new) 返回 'tie' 时归入 ties（可接受的边界并列），
    返回其它非空字符串时归入 member_diff 并带上该说明，返回 None 时按普通成员差异计。
    """
    old = old or {}
    new = new or {}
    days = sorted(new)
    if limit:
        days = days[:limit]
    member_diff: List = []
    order_only: List[str] = []
    ties: List[str] = []
    for day_text in days:
        a = list(old.get(day_text) or [])
        b = list(new.get(day_text) or [])
        if a == b:
            continue
        only_old, only_new = set(a) - set(b), set(b) - set(a)
        if not only_old and not only_new:
            order_only.append(day_text)
            continue
        cls = classify(day_text, only_old, only_new) if classify else None
        if cls == "tie":
            ties.append(day_text)
        else:
            member_diff.append((day_text, only_old, only_new))
    n_diff = len(member_diff) + len(order_only) + len(ties)
    return DiffResult(
        label="", kind=MEMBERS, same=not member_diff,
        n_days=len(days), n_diff=n_diff,
        first=(member_diff or [("",)])[0][0] if member_diff else (ties[0] if ties else ""),
        member_diff=member_diff, order_only=order_only, ties=ties,
    )


def compare_rows(old: Dict[str, list], new: Dict[str, list],
                 limit: Optional[int] = None) -> DiffResult:
    """明细类产物（`[{code,total_mv,rank}, ...]`）逐日整条目比较（顺序敏感）。"""
    old, new = old or {}, new or {}
    days = sorted(new)
    if limit:
        days = days[:limit]
    diff = [day_text for day_text in days if old.get(day_text) != new.get(day_text)]
    return DiffResult(label="", kind=ROWS, same=not diff, n_days=len(days),
                      n_diff=len(diff), first=diff[0] if diff else "")


def compare_set(old: Iterable, new: Iterable) -> DiffResult:
    """纯列表（并集等）按集合比较。"""
    a, b = sorted(old or []), sorted(new or [])
    return DiffResult(label="", kind=SET, same=a == b, n_days=len(b), n_diff=0,
                      shape=f"{len(a)} / {len(b)} 只")


def compare_mapping(old: Any, new: Any) -> DiffResult:
    """`{key: {...}}`（入池区间等）整份相等。"""
    a, b = old or {}, new or {}
    return DiffResult(label="", kind=MAPPING, same=a == b, n_days=len(b), n_diff=0,
                      shape=f"{len(a)} / {len(b)} 只")


def compare_scalars(old: Dict, new: Dict, keys: Sequence[str]) -> DiffResult:
    """报告类 JSON：只比 `keys` 中**旧产物已有**的键（缺键不算差异，兼容历史产物）。"""
    old, new = old or {}, new or {}
    keys = [k for k in keys if k in old]
    bad = [k for k in keys if old.get(k) != new.get(k)]
    return DiffResult(label="", kind=SCALARS, same=not bad, n_diff=len(bad),
                      first=bad[0] if bad else "", note=f"比对 {keys}")


def compare_panel(old_df: pd.DataFrame, new_df: pd.DataFrame,
                  limit: Optional[int] = None) -> DiffResult:
    """因子面板：float32 逐值比较，NaN 与 NaN 视为相等。"""
    if new_df is None or old_df is None:
        return DiffResult(label="", kind=PANEL, same=False, note="一侧缺失")
    days = [day_text for day_text in new_df.index if day_text in old_df.index]
    if limit:
        days = days[:limit]
    o = old_df.reindex(index=days, columns=new_df.columns)
    n = new_df.reindex(index=days)
    shape = f"{len(days)} 期 × {len(new_df.columns)} 列"
    if o.shape != n.shape:
        return DiffResult(label="", kind=PANEL, same=False, shape=shape,
                          note=f"形状不同 {o.shape} vs {n.shape}")
    same_nan = (o.isna().to_numpy() == n.isna().to_numpy()).all()
    if same_nan:
        ov = o.fillna(0.0).to_numpy(dtype="float64")
        nv = n.fillna(0.0).to_numpy(dtype="float64")
        diff_mask = ov != nv
        if not diff_mask.any():
            return DiffResult(label="", kind=PANEL, same=True, n_days=len(days), shape=shape)
        rows = np.flatnonzero(diff_mask.any(axis=1))
        first = days[int(rows[0])] if len(rows) else ""
        return DiffResult(label="", kind=PANEL, same=False, n_days=len(days),
                          n_diff=int(diff_mask.sum()), first=first, shape=shape)
    # NaN 位不同：给出首个差异日
    neq = o.isna().to_numpy() != n.isna().to_numpy()
    rows = np.flatnonzero(neq.any(axis=1))
    first = days[int(rows[0])] if len(rows) else ""
    return DiffResult(label="", kind=PANEL, same=False, n_days=len(days),
                      n_diff=int(neq.sum()), first=first, shape=shape, note="NaN 位置不同")


def compare_products(kind: str, old: Any, new: Any, label: str, limit: Optional[int] = None,
                     classify: Optional[Callable] = None,
                     keys: Optional[Sequence[str]] = None) -> DiffResult:
    """按 kind 分派到上面的具体实现，并回填 label。"""
    fn = {
        MEMBERS: lambda: compare_members(old, new, limit=limit, classify=classify),
        ROWS: lambda: compare_rows(old, new, limit=limit),
        SET: lambda: compare_set(old, new),
        MAPPING: lambda: compare_mapping(old, new),
        SCALARS: lambda: compare_scalars(old, new, keys or ()),
        PANEL: lambda: compare_panel(old, new, limit=limit),
    }.get(kind)
    if fn is None:
        raise SystemExit(f"[panel_diff] 未知比对类型: {kind}（可选 {MEMBERS}/{ROWS}/{SET}/{MAPPING}/{SCALARS}/{PANEL}）")
    row_item = fn()
    row_item.label = label
    return row_item


# --------------------------------------------------------------------------- #
# 摘要输出
# --------------------------------------------------------------------------- #
def format_result(row_item: DiffResult) -> str:
    """把一次比对渲染成一行中文摘要（含「是否影响下游」的说明）。"""
    tag = "✓" if row_item.same else "✗"
    if row_item.kind in (SET, MAPPING):
        tail = row_item.shape or ("；" + row_item.note if row_item.note else "")
        return f"    {row_item.label}: {tag} {'一致' if row_item.same else '不一致'}（{tail}）"
    if row_item.kind == SCALARS:
        return f"    {row_item.label}: {tag} {'一致' if row_item.same else '不一致'}（{row_item.note}）"
    if row_item.kind == PANEL:
        if row_item.same:
            return f"    {row_item.label}: ✓ 逐值一致（{row_item.shape}）"
        extra = f"，首个差异日 {row_item.first}" if row_item.first else ""
        return f"    {row_item.label}: ✗ 不同（{row_item.shape}，差异 {row_item.n_diff} 格{extra}{'；' + row_item.note if row_item.note else ''}）"
    if row_item.kind == ROWS:
        return (f"    {row_item.label}: 比对 {row_item.n_days} 期，差异 {row_item.n_diff} 期"
                + (f"（首个 {row_item.first}）" if row_item.n_diff else ""))
    # members
    if row_item.same:
        return f"    {row_item.label}: ✓ 一致（比对 {row_item.n_days} 期）"
    return (f"    {row_item.label}: ✗ 比对 {row_item.n_days} 期，差异 {row_item.n_diff} 期"
            f"（成员集合不同 {len(row_item.member_diff)} / 截断边界并列 {len(row_item.ties)} / "
            f"纯顺序不同 {len(row_item.order_only)}）")


def format_detail(row_item: DiffResult, max_samples: int = 3) -> str:
    """补充说明（多行）：差异样本 + 「是否影响下游」的判断依据。"""
    lines = []
    if row_item.kind != MEMBERS:
        return ""
    for day_text, only_old, only_new in row_item.member_diff[:max_samples]:
        lines.append(f"      {day_text} old-only={sorted(only_old)[:5]} new-only={sorted(only_new)[:5]}")
    if row_item.ties:
        lines.append(f"      ⓘ 边界并列 {len(row_item.ties)} 期（例 {row_item.ties[:3]}）：{_TIE_NOTE}")
    if row_item.order_only:
        lines.append(f"      ⓘ {_ORDER_NOTE}")
    return "\n".join(lines)


def has_diff(results: Iterable[DiffResult]) -> bool:
    """任一结果 `same=False` 即视为整体不一致。"""
    return any(not row_item.same for row_item in results)
