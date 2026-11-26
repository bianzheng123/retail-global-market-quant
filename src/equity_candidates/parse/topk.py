# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/parse/topk.py

parse.topk：`stock_candidates.topk` 的**唯一解析**（`{field, n, order}`，零 IO）。

## 为什么必须显式写排序指标

2026-11-11 用户指出：`topk: 533` 只说「取前 533」，没说**按什么指标**——而「按总市值」只是
当时的隐式约定。现在排序字段必须显式给出，且与 `filters` 共用同一份字段字典
（`parse.filters.FILTER_FIELDS`：`circ_mv` / `total_mv` / `avg_amount` / `turnover_rate`），
所以「按什么取前 N」在配置里一眼可读、可校验、可生成人话。

## 语义

```yaml
topk: {field: total_mv, n: 533, order: desc}   # 逐日按 t-1 总市值降序取前 533
```

  · `field`：排序指标（`avg_amount` 需带 `window`，与 filters 同规则）；
  · `n`    ：取前 N（正整数）；超过当日合格成员数按实际数量取，不报错；
  · `order`：`desc`（取最大 N，缺省）/ `asc`（取最小 N）；
  · `null` / 不写 = **不截断**。
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from .filters import FILTER_FIELDS

TOP_K_KEYS = ("field", "n", "order")
TOP_K_ORDERS = ("desc", "asc")


def parse_topk(raw: Any, *, market: str = "cn",
               where: str = "stock_candidates") -> Optional[dict]:
    """`topk` 原值 → `{field, n, order[, window]}`；`None` = 不截断。"""
    if raw is None or raw == "" or raw == {}:
        return None
    if not isinstance(raw, Mapping):
        raise SystemExit(f"[equity-candidates] {where} 的 topk 必须是映射 "
                         f"{{field, n, order}} 或 null，得到 {type(raw).__name__}")
    bad = sorted(str(k) for k in raw if str(k) not in (*TOP_K_KEYS, "window"))
    if bad:
        raise SystemExit(f"[equity-candidates] {where} 的 topk 含未知键 {bad}；"
                         f"允许 {list(TOP_K_KEYS)}（avg_amount 另需 window）")
    field = str(raw.get("field") or "").strip()
    if not field:
        raise SystemExit(f"[equity-candidates] {where} 的 topk 缺少 field（排序指标）："
                         f"可选 {sorted(FILTER_FIELDS)}")
    if field not in FILTER_FIELDS:
        raise SystemExit(f"[equity-candidates] {where} 的 topk.field={field!r} 不支持："
                         f"可选 {sorted(FILTER_FIELDS)}")
    meta = FILTER_FIELDS[field]
    out = {"field": field}
    if meta.get("window"):
        win = raw.get("window")
        if win in (None, "", 0):
            raise SystemExit(f"[equity-candidates] {where} 的 topk 用 {field} 排序时必须写 "
                             f"window（N 日日均口径，如 window: 60）")
        try:
            win_n = int(win)
        except (TypeError, ValueError):
            raise SystemExit(f"[equity-candidates] {where} 的 topk.window={win!r} 不是整数") from None
        if win_n < 2:
            raise SystemExit(f"[equity-candidates] {where} 的 topk.window={win_n} 太小（至少 2 个交易日）")
        out["window"] = win_n
    elif raw.get("window") not in (None, "", 0):
        raise SystemExit(f"[equity-candidates] {where} 的 topk.field={field} 不需要 window")
    n = raw.get("n")
    if n is None:
        raise SystemExit(f"[equity-candidates] {where} 的 topk 缺少 n（取前几只）")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise SystemExit(f"[equity-candidates] {where} 的 topk.n 必须是正整数，当前 {n!r}")
    out["n"] = int(n)
    order = str(raw.get("order") or "desc").strip().lower()
    if order not in TOP_K_ORDERS:
        raise SystemExit(f"[equity-candidates] {where} 的 topk.order={order!r} 不合法"
                         f"（可选 {list(TOP_K_ORDERS)}）")
    out["order"] = order
    return out


def topk_text(topk: Optional[Mapping[str, Any]], market: str = "cn") -> str:
    """`topk` 的人话（日志/报告/describe 用）：`按总市值取前 533（降序）`。"""
    if not topk:
        return "不截断"
    field = str(topk.get("field") or "")
    desc = FILTER_FIELDS.get(field, {}).get("desc") or field
    win = topk.get("window")
    if win:
        desc = f"近{win}日{desc}"
    arrow = "降序（取最大）" if str(topk.get("order") or "desc") == "desc" else "升序（取最小）"
    return f"按{desc}取前 {topk.get('n')}（{arrow}）"


__all__ = ["TOP_K_KEYS", "TOP_K_ORDERS", "parse_topk", "topk_text"]
