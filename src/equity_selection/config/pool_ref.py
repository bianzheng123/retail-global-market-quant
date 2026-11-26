# -*- coding: utf-8 -*-
"""equity_selection.config.pool_ref：`stock_candidates` 的**引用解析**（唯一实现）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: equity_selection/config/pool_ref.py

## 一句话

`stock_candidates` 只剩两种形态（2026-11-13 用户定稿）：

1. **引用**（A 股唯一合法写法）：`{collection: smallFreeCapLiq, start: "20170103", end: "20261026"}`
   → 读 `config/benchmark/custom/smallFreeCapLiq.yaml`，把池块展开成
   `{market, boards, exclude_st, exclude_new_days, filters, guard, topk, start, label, collection, end}`；
2. **内联**（仅非 A 股：`market: us` / `hk`）：那些市场没有自建指数，原样透传。

A 股写内联池（没有 `collection`）→ 直接 `SystemExit`。

## 区间归属（2026-11-18 用户口径）

`start` / `end` **都是实验区间**，不是池口径：`end` 缺省 `now`（数据末端）；
`start` **显式写就覆盖**池 yaml 的起点，缺省继承池值。池 yaml 的 `start` 只表示
「这条池口径最早可取到哪天」，不限制实验把窗口往后挪——
「同一套池口径、不同时间窗口」的多臂对照（如四池统一 2017 起）靠这一条才做得出来。

**排名型池（`topk`）也可以当候选池**（2026-11-18 用户裁定放开红线 6 的旧禁令）：
`{collection: smallFreeCap500}` 展开后带 `topk: {field: circ_mv, n: 500, order: asc}`，
候选域 = 合格成员里按 **t-1** 该字段排序的前 N 只，**每天随市值进出**。
代价（写进手册 §3 与红线 6 正文）：换手口径与门槛型池不同，指数本身每日重选、零成本、
不可投资——比较策略要用对应的 `*_etf`。

## 为什么不在 `equity_candidates/` 里做

展开要读 `benchmark.custom.rules`（中立层），而数据层不得正向依赖中立层
（`scripts/smoke.py` 第 19 项层边界）。本模块在**编排层**（`equity_selection/config/`），
可以合法依赖中立层；`equity_candidates.parse` 只负责「已展开的池块 → 字段解析」。
"""
from __future__ import annotations

from typing import Any, Mapping

#: 引用形态允许的键（多写一律报错：池字段必须写在指数 yaml；`start` / `end` 是实验区间）
REF_KEYS: tuple = ("kind", "collection", "start", "end")

#: 已提示过的指数名（「候选池 = 自建指数 X」只打一次）
_NOTICED: set = set()

_MIGRATE_HINT = (
    "  现在 A 股的候选池**只准引用自建指数**（口径唯一真身 = `config/benchmark/custom/<名>.yaml`）：\n"
    "    stock_candidates: {collection: smallFreeCapLiq, start: \"20170103\", end: \"20261026\"}\n"
    "      collection  必填，`config/benchmark/custom/` 下的指数名（smallFreeCapLiq / smallcap）\n"
    "      start       可选，缺省 = 池 yaml 的起点；**写了就覆盖**（实验窗口往后挪用）\n"
    "      end         可选，缺省 now；**只在 train.yaml 写**（predict.yaml 不写）\n"
    "  池的 market / boards / exclude_* / filters / guard / label 一律由该指数 yaml 提供。")


def expand_pool_ref(pool_cfg: Any, where: str = "stock_candidates",
                    *, strict: bool = True, method: str = "") -> dict:
    """`stock_candidates` 原值 → 可交给 `parse_spec` 的池块（引用已展开）。

    `strict=True`（训练配置入口 `load_train_spec`）要求引用形态**只有**
    `kind` / `collection` / `start` / `end` 四个键——多写任何池字段都是「两个真身」，直接报错；
    `strict=False`（交付物/已展开块）允许带全量池字段，原样透传。

    **区间**：`start` 显式写就覆盖池 yaml 的起点（缺省继承池值），`end` 缺省 `now`。
    两者都是实验轴，池 yaml 的 `start` 只表示「该池口径最早可取到哪天」。

    `method="index"` 的例外（2026-11-18）：指数线**不选股**，`stock_candidates` 只承载
    **时间轴**（`start` / `end`）。当目标是官方指数（`hs300` / `hsi` / `hstech` …）时
    没有自建指数可引用，所以允许不写 `collection`；但仍**禁止**写 `filters` / `guard` /
    `topk`（指数线没有候选域，写了就是误解语义）。
    """
    if isinstance(pool_cfg, str):
        pool_cfg = {"collection": pool_cfg}
    pool_config = dict(pool_cfg or {})
    if "collection" not in pool_config:
        mkt = str(pool_config.get("market") or "").strip().lower()
        if mkt in ("", "cn"):
            raise SystemExit(f"[pools] {where} 的 stock_candidates 没有 collection"
                             "（旧的内联池写法已下线）。\n" + _MIGRATE_HINT)
        return pool_config                     # 非 A 股：保留内联池（无自建指数体系）

    # 引用形态只写 `kind` / `collection` / `start` / `end`：池字段的真身只有一个（指数 yaml）。
    # 例外：`market` / `boards` / `start` / `label` 等**出现在块的缺省树里**（模板渲染、
    # 旧配置残留）不算「第二个真身」——真正决定池范围的是 `filters` / `guard` / `topk`，
    # 只有它们带非空值时才报错。
    unknown = [k for k in pool_config if str(k) not in REF_KEYS]
    if unknown:
        if not strict:
            return pool_config                 # 已展开的池块（或 predict.yaml 冻结快照）
        real = [k for k in unknown
                if str(k) in ("filters", "guard", "topk")
                and pool_config.get(k) not in (None, "", [], (), {})]
        if real:
            raise SystemExit(
                f"[pools] {where} 的 stock_candidates 写了 {real}：引用形态下池范围只由"
                " `config/benchmark/custom/<名>.yaml` 决定（唯一真身），不要在配置里再写一份。\n"
                f"  引用形态只允许 {list(REF_KEYS)}。")

    from benchmark.custom.pool_rules import POOL_RULES, pool_block  # noqa: PLC0415 破环

    key = str(pool_config.get("collection") or "").strip()
    if not key:
        raise SystemExit(f"[pools] {where} 的 stock_candidates.collection 为空")
    if key not in POOL_RULES:
        raise SystemExit(
            f"[pools] {where} 的 stock_candidates.collection={key!r} 不存在。\n"
            f"  可用的候选池：{sorted(POOL_RULES)}（目录 config/equity_candidates/）")
    rule = POOL_RULES[key]
    if key not in _NOTICED:
        _NOTICED.add(key)
        topk = rule.get("topk") or None
        if topk:
            # 排名型池（2026-11-18 用户裁定放开）：候选域 = 资格集里按 **t-1** 该字段排序的前 N 只，
            # 成员每天随市值进出 → 换手口径与「门槛型池」不同，必须在日志里说清。
            from equity_candidates.parse.topk import topk_text   # noqa: PLC0415
            cond = f"{topk_text(topk)}，排名截断：候选域每日随市值进出"
            tail = "；排名型无池守卫（成员数 = min(N, 当日合格数)）"
        else:
            from equity_candidates import resolve as _pools   # noqa: PLC0415
            from equity_candidates.parse.filters import normalize_filters
            cond = " 且 ".join(_pools.filter_report(normalize_filters(rule.get("filters"))))
            g = rule.get("guard") or {}
            tail = (f"；池守卫 min_members={g.get('min_members')}"
                    f"（{len(g.get('relax') or [])} 级阶梯）") if g else "；无池守卫"
        print(f"[pools] {where}：候选池 = 「{rule.get('label') or key}」"
              f"（{cond}；剔 ST、剔上市不足 {rule.get('exclude_new_days') or 0} 个交易日{tail}）",
              flush=True)
    blk = pool_block(rule)
    blk["collection"] = key
    # 区间两端都是**实验**的：`start` 显式写就覆盖池 yaml 里的起点（缺省仍继承池值），
    # `end` 缺省 = 数据末端。池 yaml 的 start 只是「该池口径的默认起点」（历史最早可取），
    # 不是实验不能挪的边界——否则「四池统一窗口」这类对照实验无法在同一套池口径上做。
    if str(pool_config.get("start") or "").strip():
        blk["start"] = str(pool_config["start"]).strip()
    blk["end"] = str(pool_config.get("end") or "now")
    return blk


__all__ = ["REF_KEYS", "expand_pool_ref"]
