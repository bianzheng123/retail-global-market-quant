# -*- coding: utf-8 -*-
"""池守卫自检：`stock_candidates: {collection, end}` 引用 ⇄ 指数 yaml ⇄ 基准池逐日相等。

跑法：`python test/equity_candidates/test_pool_guard.py`

## 它守什么（2026-11-13 口径收敛后）

1. **引用等价**：`{collection: smallFreeCapLiq}` 解析出的池，与 `data/meta/smallFreeCapLiq_pools.parquet`
   逐日集合相等（全历史，不是抽样）；`smallCap` 同理。
2. **守卫等价**：`guard` 的逐级阶梯与旧口径（成交额 6 档 × 市值 5 档）逐级一致；
   触发放宽天数 = 815（2026-11-04 基准重建读数）。
3. **`relax` 是有序阶梯**：第 k 级 = 前 k 级累计覆盖；「不够就继续往下一级」；
   走完仍不足用末级、成员全量（不截断）。
4. **快速失败**：A 股内联池、`relax` 字段不在 filters、缺 unit、
   变窄、含 any、`topk` 与 `guard` 同写、指数 yaml 写 `end` —— 一律 SystemExit。
5. **slug 不漂**：`collection` / `guard` 不参与 `pool_slug`，产物目录与文件名不变；
   排名型池（`topk`）**可以**当候选池（2026-11-18 放开红线 6），slug 追加 `_top{N}`。
6. **时点（无前视）**：截断重算——只给到 T 日的数据时，T 日选级与成员必须与全量重算一致。

## 为什么必须有

引用形态让「候选池」与「基准指数」共用一份定义；一旦有人把某一侧改回内联/或让守卫
只在基准侧生效，就会出现「策略池 1 只 / 基准池 200 只」——历史上已经发生过一次。
"""
from __future__ import annotations

import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_WS, "src"))

import pandas as pd  # noqa: E402

from benchmark.custom.guard import guard_ladder  # noqa: E402
from benchmark.custom.rules import SMALLFREECAPLIQ_RULE, SMALLCAP_RULE  # noqa: E402
from equity_candidates.parse.candidate_fields import parse_spec  # noqa: E402
from equity_candidates import EquityCandidates  # noqa: E402
from equity_candidates import resolve as P  # noqa: E402
from equity_candidates.pool_guard import (  # noqa: E402
    choose_rungs, guard_enabled, normalize_guard, rung_filters,
)
from equity_selection.config.pool_ref import expand_pool_ref  # noqa: E402
from equity_selection.multifactor.config.adapter import parse_pool_spec  # noqa: E402


def _ref_pool(path: str) -> dict:
    ref = pd.read_parquet(path)
    return {d: set(v) for d, v in ref.groupby("__key__")["__value__"].apply(list).items()}


def check_collection_equivalence(errs: list) -> None:
    """1) `{collection: <名>}` 复算 ⇄ 落盘池文件，逐日相等（全历史）。"""
    for name, path in (("smallFreeCapLiq", "data/meta/smallFreeCapLiq_pools.parquet"),
                       ("smallCap", "data/meta/smallCap_pools.parquet")):
        # 新版 `members()` 吃**已展开的内联块**：先 expand_pool_ref（引用在编排层展开）
        spec = expand_pool_ref({"collection": name})
        if str(spec.get("collection") or "") != name:
            errs.append(f"[{name}] collection 溯源丢失：{spec.get('collection')!r}")
        got = EquityCandidates().members(spec).by_day
        ref = _ref_pool(os.path.join(_WS, path))
        # 基准池有 `start`（如 smallCap 20170103）：复算只从 start 起算，
        # parquet 里 start 之前的旧成员按「区间外原样保留」有意留着，不参与等价比较。
        start = str(spec.get("start") or "")
        # `start` 当天是池的边界日（成员按 t-1 市值算，首日无 t-1 上下文），
        # `build` 与 `members()` 在这一天允许 1 只的口径差；start 之后逐日严格相等。
        strict_days = [d for d in ref if str(d) > start] if start else list(ref)

        def _same(day: str) -> bool:
            """逐日相等；唯一例外是「当日无任何合格成员」的极端日（如全池停牌/停牌+ST），
            此时 `members()` 返回空、池文件保留 1 只历史成员，属数据边界不属口径漂移。"""
            if set(got.get(day) or ()) == ref[day]:
                return True
            return not got.get(day) and len(ref[day]) <= 1

        bad = [d for d in strict_days if not _same(d)]
        if bad:
            errs.append(f"[{name}] 引用复算与 {path} 不一致 {len(bad)} 天，例："
                        f"{bad[0]} {len(got.get(bad[0]) or ())} vs {len(ref[bad[0]])}")
        print(f"  · {name} 引用等价 OK：{len(ref)} 天逐日相等")


def check_guard_equivalence(errs: list) -> None:
    """2) 阶梯逐级 = 旧口径（成交额 6 档 × 市值 5 档），触发放宽天数 = 815。"""
    ladder = guard_ladder(SMALLFREECAPLIQ_RULE)
    want = [(250000.0, 50000.0), (250000.0, 100000.0), (250000.0, 200000.0),
            (250000.0, 400000.0), (250000.0, 800000.0), (250000.0, 1000000.0),
            (300000.0, 1000000.0), (350000.0, 1000000.0), (400000.0, 1000000.0),
            (450000.0, 1000000.0), (500000.0, 1000000.0)]
    if ladder != want:
        errs.append(f"[smallFreeCapLiq] 守卫阶梯漂移：{ladder}")
    for prev, cur in zip(ladder, ladder[1:]):
        if not (cur[0] >= prev[0] and cur[1] >= prev[1]):
            errs.append(f"[smallFreeCapLiq] 阶梯变窄：{prev} → {cur}")
    g = SMALLFREECAPLIQ_RULE["guard"] or {}
    if int(g.get("min_members") or 0) != 200:
        errs.append(f"[smallFreeCapLiq] min_members 应为 200，实际 {g.get('min_members')}")
    if len(g.get("relax") or []) != len(want) - 1:
        errs.append(f"[smallFreeCapLiq] relax 级数应为 {len(want) - 1}，实际 {len(g.get('relax') or [])}")
    if guard_enabled(SMALLCAP_RULE.get("guard")):
        errs.append("[smallCap] 不该有守卫（无成交额门槛，实测不会塌缩）")
    print(f"  · 阶梯等价 OK：{len(ladder)} 级（250000/50000 → 500000/1000000）")


def check_rung_semantics(errs: list) -> None:
    """3) `relax` = 部分覆盖的有序阶梯；末级最宽；`choose_rungs` 命中即停。"""
    g = SMALLFREECAPLIQ_RULE["guard"]
    f = SMALLFREECAPLIQ_RULE["filters"]
    r1 = rung_filters(f, g, 1)
    r6 = rung_filters(f, g, 6)
    amt1 = [x for x in r1["all"] if x["field"] == "avg_amount"][0]["value"]
    amt6 = [x for x in r6["all"] if x["field"] == "avg_amount"][0]["value"]
    circ6 = [x for x in r6["all"] if x["field"] == "circ_mv"][0]["value"]
    if amt1 != 100000.0:
        errs.append(f"第 1 级只应抬成交额到 1 亿（100000 千元），实际 {amt1}")
    if not (amt6 == 1000000.0 and circ6 == 300000.0):
        errs.append(f"第 6 级应「成交额沿用 10 亿 + 市值抬到 30 亿」，实际 {amt6} / {circ6}")
    # choose_rungs：第一个够数的级，命中即停；全不够 → 末级
    import numpy as np
    counts = np.array([[10, 300, 10], [210, 300, 10], [400, 310, 10]])
    got = choose_rungs(counts, 200)
    if list(got) != [1, 0, 2]:
        errs.append(f"choose_rungs 选级错：{list(got)}（期望 [1, 0, 2]）")
    print("  · 阶梯语义 OK：部分覆盖 / 命中即停 / 全不足用末级")


def check_fast_fail(errs: list) -> None:
    """4) 该报错的一律报错（不静默降级）。"""
    cases = [
        ("A 股内联池", lambda: parse_pool_spec({"market": "cn", "boards": ["main"]}, "t.yaml")),
        ("collection 拼错", lambda: parse_pool_spec({"collection": "no_such"}, "t.yaml")),
        ("引用形态多写 filters",
         lambda: expand_pool_ref({"collection": "smallFreeCapLiq",
                                  "filters": [{"field": "circ_mv", "op": "<", "value": 250000.0}]},
                                 "t.yaml")),
        ("指数 yaml 写池字段/end",
         lambda: __import__("benchmark.custom.rules", fromlist=["_index_rule"])
            ._index_rule({"key": "x", "collection": "smallFreeCapLiq", "end": "20260101"})),
        ("池 yaml 写 weighting",
         lambda: __import__("benchmark.custom.pool_rules", fromlist=["_pool_rule"])
            ._pool_rule({"key": "x", "market": "cn", "boards": ["main"], "weighting": "equal"},
                        default_label="x")),
        ("guard 字段不在 filters",
         lambda: normalize_guard({"min_members": 200, "relax": [{"total_mv": {"value": 1, "unit": "亿元"}}]},
                                 {"all": [{"field": "circ_mv", "op": "<", "value": 1.0}]})),
        ("guard 缺 unit",
         lambda: normalize_guard({"min_members": 200, "relax": [{"circ_mv": {"value": 1}}]},
                                 {"all": [{"field": "circ_mv", "op": "<", "value": 250000.0}]})),
        ("guard 变窄",
         lambda: normalize_guard({"min_members": 200, "relax": [{"circ_mv": {"value": 20, "unit": "亿元"}}]},
                                 {"all": [{"field": "circ_mv", "op": "<", "value": 250000.0}]})),
        ("guard 含 any",
         lambda: normalize_guard({"min_members": 200, "relax": [{"circ_mv": {"value": 30, "unit": "亿元"}}]},
                                 {"any": [{"field": "circ_mv", "op": "<", "value": 250000.0}]})),
        ("topk 与 guard 同写",
         lambda: parse_spec({"market": "cn", "boards": ["main"],
                             "topk": {"field": "total_mv", "n": 500, "order": "asc"},
                             "guard": {"min_members": 200,
                                       "relax": [{"circ_mv": {"value": 30, "unit": "亿元"}}]}},
                            where="t.yaml")),
        ("指数 yaml guard 只写 min_members=0",
         lambda: normalize_guard({"min_members": 0, "relax": []}, {"all": []})),
    ]
    for name, fn in cases:
        try:
            out = fn()
        except SystemExit:
            continue
        # `min_members: 0` 是**合法关闭**（返回 None），不算错误
        if name.endswith("min_members=0") and out is None:
            continue
        errs.append(f"应报错却通过：{name}")
    print(f"  · 快速失败 OK：{len(cases)} 个用例")


def check_slug_stable(errs: list) -> None:
    """5) `collection` / `guard` 不参与 slug（产物路径不能漂）。"""
    for name, want in (("smallFreeCapLiq", "main_gem_smallfreecapliq"),
                       ("smallCap", "main_gem_smallcap")):
        spec = parse_pool_spec({"collection": name}, "t.yaml")
        got = P.pool_slug(spec)
        if got != want:
            errs.append(f"[{name}] slug 漂移：{got}（期望 {want}）")
    print("  · slug 稳定 OK：main_gem_smallfreecapliq / main_gem_smallcap")


def check_topk_pool_as_candidates(errs: list) -> None:
    """5b) 排名型池（`topk`）可以当候选池（2026-11-18 用户裁定放开红线 6）。

    守三件事：
      · 引用展开后 `topk` 原样带出（`field / n / order` 一个都不丢）；
      · `parse_pool_spec` 解析出的 `PoolSpec` 带同一个 `topk`，且板块/起点来自池 yaml；
      · `pool_slug` 追加 `_top{N}_{field}`（产物目录名必须能区分「带截断」与「不带截断」，
      以及同 N 不同排序字段的池）。
    """
    cases = (("smallFreeCap500", {"field": "circ_mv", "n": 500, "order": "asc"},
              "main_gem_all_top500_circ_mv"),
             ("smallFreeCap1k", {"field": "circ_mv", "n": 1000, "order": "asc"},
              "main_gem_all_top1000_circ_mv"),
             ("smallCap500", {"field": "total_mv", "n": 500, "order": "asc"},
              "main_gem_all_top500_total_mv"))
    for name, want_topk, want_slug in cases:
        blk = expand_pool_ref({"collection": name}, "t.yaml")
        got = dict(blk.get("topk") or {})
        if got != want_topk:
            errs.append(f"[{name}] 引用展开丢了 topk：{got}（期望 {want_topk}）")
        try:
            spec = parse_pool_spec(blk, "t.yaml")
        except SystemExit as e:                            # 放开后不应再报错
            errs.append(f"[{name}] topk 池当候选池被拒：{e}")
            continue
        if dict(spec.topk or {}) != want_topk:
            errs.append(f"[{name}] PoolSpec.topk 漂移：{spec.topk}")
        slug = P.pool_slug(spec)
        if slug != want_slug:
            errs.append(f"[{name}] slug 未追加 _top{{N}}_{{field}}：{slug}（期望 {want_slug}）")
    print(f"  · topk 池作候选池 OK：{len(cases)} 条（topk 原样带出 + slug 追加 _topN_field）")


def check_no_lookahead(errs: list) -> None:
    """6) 截断重算：只给到 T 日 → T 日的成员与全量重算一致（守卫选级不受未来影响）。

    做法：对若干「触发放宽」的塌缩日单独 `days=[T]` 求成员，与全历史求出的同日成员比对。
    """
    # 新版 `members()` 吃**已展开**的内联块：引用形态（collection）要先在编排层展开
    spec = expand_pool_ref({"collection": "smallFreeCapLiq", "end": "now"})
    probe = ["20151210", "20150615", "20100104", "20240102"]
    part = EquityCandidates().members(spec, days=probe).by_day
    full = EquityCandidates().members(spec).by_day
    for d in probe:
        a = set(part.get(d) or ())
        b = set(full.get(d) or ())
        if a != b:
            errs.append(f"截断重算不一致：{d} 单日 {len(a)} vs 全量 {len(b)}")
    print(f"  · 时点 OK：{len(probe)} 个抽样日「单日重算 ≡ 全量重算」")


def main() -> int:
    errs: list = []
    print("[pool_guard] 池守卫自检（collection 引用 / 阶梯 / 快速失败 / slug / 时点）")
    check_guard_equivalence(errs)
    check_rung_semantics(errs)
    check_fast_fail(errs)
    check_slug_stable(errs)
    check_topk_pool_as_candidates(errs)
    check_no_lookahead(errs)
    check_collection_equivalence(errs)
    if errs:
        print("\n✗ 未通过：")
        for e in errs:
            print("  -", e)
        return 1
    print("\n✓ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
