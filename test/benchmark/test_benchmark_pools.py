# -*- coding: utf-8 -*-
"""自建指数自检（`src/benchmark/custom/` 的口径装载 / 默认池派生 / 成分一致）。

跑法：`python test/benchmark/test_benchmark_pools.py`（本目录不放 `__init__.py`，按脚本直跑；
`python test/run_all.py` 会自动按 `test/**/test_*.py` 收集本文件）。

覆盖两条指数（`smallFreeCapLiq` 小市值低流动 / `smallCap` 小市值，2026-11-04 起）——全部只读，
不重写 `data/meta/` 任何产物：
  1. `SMALLFREECAPLIQ_RULE` / `SMALLCAP_RULE` 与 `config/benchmark/custom/<名>.yaml` 逐键一致
     （阈值唯一真身，禁止代码里另有数字；`smallCap` 缺 `max_amt_avg`/`amt_avg_days` = 无成交额门槛）；
  2. 默认池派生：`smallfreecapliq_pool_block()` → `spec_dict` → `is_smallfreecapliq_pool` 为真，
     slug 恒为 `main_gem_smallfreecapliq`（结果目录名不能变）、展示名取指数中文名；
     `smallcap_pool_block()` 同理 slug = `main_gem_smallcap`（**不是**默认池）；
  3. 阈值零漂移：改动任一门槛后 `is_*_pool` 必须为假（防止「看起来像」）；
  4. 成分一致性：现成 `data/meta/{smallFreeCapLiq,smallCap}_pools.parquet` vs
     `members(..., days=抽样日)` 逐日集合相等（池文件缺失时跳过，只提示）；
  5. 快速失败：未知基准池名直接 `SystemExit`（不静默走 smallFreeCapLiq）；
  6. 模拟 ETF 口径（2026-11-03 改口径；2026-11-04 两条 ETF 共用一套检查）：
     `*_ETF_RULE` 与 YAML 一致、`cost` 与 `config/validation/backtest/cost.yaml` 同值；
     现成 `*_etf_pools` 的持仓 ⊆ 当日指数成分、规模 = top_n、调仓日 = 流通市值 t-1 最小的 top_n 只。

> 2026-11-03：口径与建池自 `src/equity_candidates/{resolve,build}.py` 迁到 `src/benchmark/`；
> 2026-11-12：拆为 `src/benchmark/custom/*`，配置拆为 `config/benchmark/custom/<指数名>.yaml`，
> 本文件随迁移新建，守住「迁移前后成分逐日不变」；同日 ETF 改为「指数成分内流通市值最小的
> top_n 只、周换名单」，第 6 项守住这条新口径。
> 2026-11-04：新增 `smallCap`（流通市值≤25亿、无成交额门槛）与其 ETF，检查按「指数对」循环。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_candidates.resolve import pool_label, pool_slug, resolve_pool, spec_dict  # noqa: E402
from data.store import paths as data_config  # noqa: E402
from benchmark.returns import ETF_SIDE_COST, week_last_flags  # noqa: E402
from benchmark.custom.build import build_benchmark  # noqa: E402
from benchmark.custom.guard import guard_enabled, guard_ladder  # noqa: E402
from benchmark.custom.members import (  # noqa: E402
    members, smallcap500_members, smallcap_members,
)
from benchmark.custom.rules import (  # noqa: E402
    BENCHMARK_RULES, ETF_INDEX_RULES, INDEX_RULES, SMALLFREECAPLIQ_ETF_RULE, SMALLFREECAPLIQ_RULE,
    SMALLCAP500_ETF_RULE, SMALLCAP500_RULE, SMALLCAP_ETF_RULE, SMALLCAP_RULE,
    is_smallfreecapliq_pool, is_pool, is_smallcap_pool,
    smallfreecapliq_filters, smallfreecapliq_pool_block, pool_block, pool_filters, smallcap_pool_block,
)
from common.util import params  # noqa: E402
from common.util.io import load_json  # noqa: E402

#: 规则字典的键集（2026-11-13 拆层后：池字段 + 指数元数据合并视图）
_NUM_KEYS = ("max_circ_mv", "max_amt_avg", "amt_avg_days", "rank_top", "exclude_new_days",
             "min_members")
_STR_KEYS = ("key", "mode", "market", "circ_op", "rank_field", "rank_dir", "start", "label",
             "description", "collection", "weighting", "pool_description")
_STRUCT_KEYS = ("filters", "guard", "topk")

#: 指数 yaml 允许的键（池字段一律不许出现；`benchmark_pool` / `timing_order` 已于 2026-11-13 删除）
_INDEX_KEYS = {"key", "label", "collection", "weighting", "description", "etf"}
#: 池 yaml 允许的键
_POOL_KEYS = {"key", "label", "market", "boards", "exclude_st", "exclude_new_days",
              "filters", "guard", "topk", "start", "description"}


def _check_rule(errs: list, key: str, rule: dict) -> None:
    """单条指数规则 ⇄ `config/benchmark/custom/*.yaml` + `config/equity_candidates/*.yaml`。

    2026-11-13 拆层后有两个真身：**池 yaml**（选什么票）与**指数 yaml**（引用哪条池 + 加权）。
    本函数检查两件事：
      ① 文件职责不越界（指数 yaml 不写池字段、池 yaml 不写 end/weighting/etf）；
      ② 合并视图与 yaml 自洽（collection / weighting / mode / boards / guard / topk / 键集）。
    """
    from data.contract.board import same_market  # noqa: PLC0415
    from benchmark.returns import ETF_WEIGHTINGS, POOL_WEIGHTINGS  # noqa: PLC0415

    raw = params.load(f"benchmark/custom/{key}.yaml")
    if str(raw.get("key") or "") != key:
        errs.append(f"[{key}] 指数 yaml key 与文件名不一致：{raw.get('key')!r}")
    extra = sorted(set(raw) - _INDEX_KEYS)
    if extra:
        errs.append(f"[{key}] 指数 yaml 出现非指数键 {extra}（池字段应在 equity_candidates/）")

    pool_key = str(raw.get("collection") or "")
    if not pool_key:
        errs.append(f"[{key}] 指数 yaml 缺 collection")
        return
    praw = params.load(f"equity_candidates/{pool_key}.yaml")
    pbad = sorted(set(praw) - _POOL_KEYS)
    if pbad:
        errs.append(f"[{pool_key}] 池 yaml 出现非池键 {pbad}")
    if str(praw.get("key") or "") != pool_key:
        errs.append(f"[{pool_key}] 池 yaml key 与文件名不一致：{praw.get('key')!r}")

    w = str(raw.get("weighting") or "equal").lower()
    if w not in POOL_WEIGHTINGS:
        errs.append(f"[{key}] weighting={w!r} 未实现（{list(POOL_WEIGHTINGS)}）")
    if str(rule.get("weighting")) != w:
        errs.append(f"[{key}] weighting 未透传到规则字典")
    if str(rule.get("collection")) != pool_key:
        errs.append(f"[{key}] collection 未透传到规则字典")

    if str(praw.get("market") or "") not in ("cn", "us", "hk"):
        errs.append(f"[{pool_key}] market 缺失或非法：{praw.get('market')!r}")
    if same_market(tuple(rule["boards"])) != str(rule["market"]):
        errs.append(f"[{key}] market={rule['market']} 与 boards={rule['boards']} 不一致")
    want_mode = "rank" if rule.get("topk") else "filter"
    if str(rule["mode"]) != want_mode:
        errs.append(f"[{key}] mode 应由 topk 派生为 {want_mode}，实际 {rule['mode']}")
    if rule.get("topk"):
        tk = rule["topk"]
        if not {"field", "n", "order"} <= set(tk):
            errs.append(f"[{key}] topk 形状非法：{tk}")
        elif str(praw.get("topk", {}).get("field")) != str(tk["field"]):
            errs.append(f"[{key}] topk.field 漂移：yaml={praw.get('topk')} code={tk}")
        if str(rule.get("rank_field")) != str(tk.get("field")):
            errs.append(f"[{key}] rank_field 未跟随 topk.field")
        if int(rule.get("rank_top") or 0) != int(tk.get("n") or 0):
            errs.append(f"[{key}] rank_top 未跟随 topk.n")
    g = rule.get("guard") or {}
    if g:
        if str(rule["market"]) != "cn":
            errs.append(f"[{key}] 守卫只允许 A 股，market={rule['market']}")
        if int(g.get("min_members") or 0) != int(rule["min_members"]):
            errs.append(f"[{key}] min_members 与 guard 不一致：{rule['min_members']} vs {g}")
        if not g.get("relax"):
            errs.append(f"[{key}] guard 缺 relax 阶梯")
    elif int(rule["min_members"]) != 0:
        errs.append(f"[{key}] 无 guard 时 min_members 必须为 0，实际 {rule['min_members']}")
    for k in ("start", "label", "description"):
        if not str(rule.get(k) or "").strip():
            errs.append(f"[{key}] 缺 {k}（报告 §1 直接读它）")
    if bool(praw.get("exclude_st", True)) != bool(rule["exclude_st"]):
        errs.append(f"[{key}] exclude_st 漂移")
    if int(praw.get("exclude_new_days") or 0) != int(rule["exclude_new_days"]):
        errs.append(f"[{key}] exclude_new_days 漂移")

    # ETF：weight 必须已实现，且 sort 与池的 topk.field 一致（排名型）
    etf = raw.get("etf") or {}
    if etf:
        ew = str(etf.get("weight") or "equal").lower()
        if ew not in ETF_WEIGHTINGS:
            errs.append(f"[{key}] etf.weight={ew!r} 未实现（{list(ETF_WEIGHTINGS)}）")
        tk_field = str((rule.get("topk") or {}).get("field") or "")
        if tk_field and str(etf.get("sort")) != tk_field:
            errs.append(f"[{key}] etf.sort={etf.get('sort')} 与池 topk.field={tk_field} 不一致")

    if set(rule) != set(_NUM_KEYS) | set(_STR_KEYS) | set(_STRUCT_KEYS) | {"boards", "exclude_st"}:
        errs.append(f"[{key}] 规则键集变化：{sorted(rule)}")


def check_rule_matches_yaml(errs: list) -> None:
    """1) 代码里的规则字典必须与 `config/benchmark/custom/*.yaml` 逐键一致（全部自建指数）。

    2026-11-18 起不再逐条列举：`INDEX_RULES` 由目录扫描装配，新指数自动进本项检查。
    """
    for key, rule in INDEX_RULES.items():
        _check_rule(errs, key, rule)
    expect = ["smallCap", "smallCap500", "smallFreeCap1k", "smallFreeCap2k",
              "smallFreeCap500", "smallFreeCapLiq"]
    if list(BENCHMARK_RULES) != expect:
        errs.append(f"BENCHMARK_RULES 应恰为 {expect}：{sorted(BENCHMARK_RULES)}")
    print(f"  · 口径装载 OK：{len(INDEX_RULES)} 条自建指数"
          f"（{' / '.join(INDEX_RULES)}）与 config/benchmark/custom/*.yaml 一致")


def check_default_pool(errs: list) -> None:
    """2) 默认池派生：条件与指数同一份数字，slug / 展示名不变。"""
    blk = smallfreecapliq_pool_block()
    sp = spec_dict(blk)
    if not is_smallfreecapliq_pool(sp):
        errs.append("smallfreecapliq_pool_block() 规范化后未被 is_smallfreecapliq_pool 识别")
    from equity_candidates.parse.filters import flatten_all as _flat
    if tuple(_flat(sp["filters"]) or ()) != tuple(smallfreecapliq_filters()):
        errs.append("pool 块条件与 smallfreecapliq_filters() 不一致")
    slug = pool_slug(blk)
    if slug != "main_gem_smallfreecapliq":
        errs.append(f"默认池 slug 变了（结果目录会错位）：{slug}")
    if pool_label(blk) != SMALLFREECAPLIQ_RULE["label"]:
        errs.append(f"默认池展示名不是指数名：{pool_label(blk)}")
    if blk["exclude_new_days"] != SMALLFREECAPLIQ_RULE["exclude_new_days"]:
        errs.append("默认池次新口径未跟随 SMALLFREECAPLIQ_RULE")
    if not blk["exclude_st"]:
        errs.append("默认池应剔 ST")
    print(f"  · 默认池 OK：slug={slug}，条件 {len(sp['filters'])} 条，"
          f"label={SMALLFREECAPLIQ_RULE['label']}")


def check_smallcap_pool(errs: list) -> None:
    """2b) 小市值指数派生：只有一条市值条件（`circ_mv <= 25 亿`）、slug/展示名可读、**不是默认池**。"""
    blk = smallcap_pool_block()
    sp = spec_dict(blk)
    if not is_smallcap_pool(sp):
        errs.append("smallcap_pool_block() 规范化后未被 is_smallcap_pool 识别")
    if is_smallfreecapliq_pool(sp):
        errs.append("小市值指数被误判成 A 股默认池（两条口径必须可区分）")
    filt = pool_filters(SMALLCAP_RULE)
    if len(filt) != 1:
        errs.append(f"小市值指数应只有 1 条门槛条件（无成交额门槛），实际 {len(filt)} 条：{filt}")
    elif filt[0]["field"] != "circ_mv" or filt[0]["op"] != "<=":
        errs.append(f"小市值指数条件应为 circ_mv <= …，实际 {filt[0]}")
    slug = pool_slug(blk)
    if slug != "main_gem_smallcap":
        errs.append(f"小市值池 slug 不是 main_gem_smallcap：{slug}")
    if pool_label(blk) != SMALLCAP_RULE["label"]:
        errs.append(f"小市值池展示名不是指数名：{pool_label(blk)}")
    # 阈值 / 比较符漂移：改任一项都必须失去 smallCap 身份
    mutated = dict(sp)
    from equity_candidates.parse.filters import flatten_all as _fa
    mf = [dict(f) for f in (_fa(sp["filters"]) or ())]
    mf[0]["value"] = float(mf[0]["value"]) * 1.01
    mutated["filters"] = tuple(mf)
    if is_smallcap_pool(mutated):
        errs.append("改流通市值阈值后仍被判成小市值指数（阈值零漂移失效）")
    mutated2 = dict(sp)
    mf2 = [dict(f) for f in (_fa(sp["filters"]) or ())]
    mf2[0]["op"] = "<"
    mutated2["filters"] = tuple(mf2)
    if is_smallcap_pool(mutated2):
        errs.append("把 circ_op 改成 '<' 后仍被判成小市值指数（比较符未参与口径）")
    print(f"  · 小市值指数 OK：slug={slug}，条件 {len(sp['filters'])} 条，"
          f"label={SMALLCAP_RULE['label']}")


def check_smallCap500(errs: list, sample: int = 6) -> None:
    """2c) 排名型指数（`smallCap500`）：不可用 pool.filters 表达 + 池文件逐日等于「t-1 最小 500」。

    守三件事：① `pool_filters` / `pool_block` 必须**报错**（否则它会被误当成可复现的策略池）；
    ② `is_pool` 恒 False（不参与池命名）；③ 现成池文件 vs `smallcap500_members()` 抽样逐日相等
    （池文件缺失时跳过，只提示）。
    """
    # 2026-11-13 拆层后：池允许带 topk（smallCap500 就是这种），基准侧照常用；
    # 但**策略侧**引用它必须被拦（红线 6）——这里断言池投影仍如实带出 topk，
    # 拒绝发生在 `equity_selection.config.pool_ref.expand_pool_ref`（见 test_pool_guard.py）。
    blk500 = pool_block(SMALLCAP500_RULE)
    if not blk500.get("topk"):
        errs.append("pool_block(SMALLCAP500_RULE) 应带出 topk（截断在池里，不丢）")
    if pool_filters(SMALLCAP500_RULE):
        errs.append("smallCap500 池不应有 filters（只有 topk 截断）")
    sp = spec_dict(smallfreecapliq_pool_block())
    if is_pool(sp, SMALLCAP500_RULE):
        errs.append("smallCap500 被误判成 smallFreeCapLiq 的池（排名型必须恒 False）")
    old = load_json(data_config.SMALLCAP500_POOLS, {}) or {}
    if not old:
        print(f"  · 跳过 smallCap500 成分比对：{data_config.SMALLCAP500_POOLS} 不存在"
              "（先跑 python scripts/fetch.py build --benchmark smallCap500）")
        return
    start500 = str(SMALLCAP500_RULE.get("start") or "")
    days = [d for d in sorted(old) if not start500 or str(d) >= start500]
    step = max(1, len(days) // sample)
    probe = days[::step][:sample]
    fresh, report = members(SMALLCAP500_RULE, days=probe, verbose=False)
    bad = [(d, len(fresh.get(d) or ()), len(old.get(d) or ()))
           for d in probe if set(fresh.get(d) or ()) != set(old.get(d) or ())]
    if bad:
        errs.append("[smallCap500] 成分与现成池文件不一致：" + str(bad[:3]))
        return
    print(f"  · 小市值500指数 OK：{len(probe)} 个抽样日逐日集合相等"
          f"（池文件 {len(days)} 期 / 并集 {report['n_codes']} 只基线；排名型不可用 pool.filters）")


def check_threshold_drift(errs: list) -> None:
    """3) 任一门槛改动后必须不再被识别为默认池（防「看起来像」）。"""
    base = spec_dict(smallfreecapliq_pool_block())
    mutated = dict(base)
    from equity_candidates.parse.filters import flatten_all as _fa2
    filt = [dict(f) for f in (_fa2(base["filters"]) or ())]
    filt[0]["value"] = float(filt[0]["value"]) * 1.01       # 流通市值上界 +1%
    mutated["filters"] = tuple(filt)
    if is_smallfreecapliq_pool(mutated):
        errs.append("改流通市值阈值后仍被判成默认池（阈值零漂移失效）")
    mutated2 = dict(base)
    mutated2["exclude_new_days"] = None
    if is_smallfreecapliq_pool(mutated2):
        errs.append("去掉次新剔除后仍被判成默认池")
    print("  · 阈值漂移检测 OK：改阈值 / 改次新口径都会失去 smallFreeCapLiq 身份")


def check_members(errs: list, sample: int = 6) -> None:
    """4) 现成池文件 vs 新实现（抽样日）；池文件缺失时跳过。两条指数各查一遍。"""
    for key, path, rule, cmd in (
            ("smallFreeCapLiq", data_config.SMALLFREECAPLIQ_POOLS, SMALLFREECAPLIQ_RULE, "smallFreeCapLiq"),
            ("smallCap", data_config.SMALLCAP_POOLS, SMALLCAP_RULE, "smallCap")):
        old = load_json(path, {}) or {}
        if not old:
            print(f"  · 跳过 {key} 成分比对：{path} 不存在"
                  f"（先跑 python scripts/fetch.py build --benchmark {cmd}）")
            continue
        start = str(rule.get("start") or "")
        days = [d for d in sorted(old) if not start or str(d) >= start]
        step = max(1, len(days) // sample)
        probe = days[::step][:sample]
        fresh, report = members(rule, days=probe, verbose=False)
        bad = [(d, len(fresh.get(d) or ()), len(old.get(d) or ()))
               for d in probe if set(fresh.get(d) or ()) != set(old.get(d) or ())]
        if bad:
            errs.append(f"[{key}] 成分与现成池文件不一致（口径变了）："
                        + "；".join(f"{d} {a} vs {b}" for d, a, b in bad[:3]))
            continue
        print(f"  · {key} 成分比对 OK：{len(probe)} 个抽样日逐日集合相等"
              f"（池文件 {len(days)} 期 / 并集 {report['n_codes']} 只基线）")


def check_pool_guard(errs: list) -> None:
    """4b) 池最小成员守卫：阶梯合法性 + 塌缩年份成员数下限 + 指数池 ⇄ 策略池同口径。"""
    if not guard_enabled(SMALLFREECAPLIQ_RULE):
        print("  · 池守卫未启用（min_members=0），跳过")
        return
    min_members = int(SMALLFREECAPLIQ_RULE["min_members"])
    ladder = guard_ladder(SMALLFREECAPLIQ_RULE)
    base = (float(SMALLFREECAPLIQ_RULE["max_circ_mv"]), float(SMALLFREECAPLIQ_RULE["max_amt_avg"]))
    if ladder[0] != base:
        errs.append(f"守卫阶梯首项 {ladder[0]} ≠ 基准口径 {base}")
    circs = [c for c, _ in ladder]
    amts = [a for _, a in ladder]
    if any(b < a for a, b in zip(circs, circs[1:])) or any(b < a for a, b in zip(amts, amts[1:])):
        errs.append(f"守卫阶梯必须单调不减：{ladder}")

    # 池塌缩年份（2015/2016）+ 池最小的近端年份：成员数必须达到 min_members
    start_liq = str(SMALLFREECAPLIQ_RULE.get("start") or "")
    probe = [d for d in ("20150630", "20151210", "20160104", "20160630", "20251231")
             if not start_liq or d >= start_liq]
    mem, report = members(SMALLFREECAPLIQ_RULE, days=probe, verbose=False)
    guard = report.get("guard") or {}
    if not guard.get("enabled"):
        errs.append("[smallFreeCapLiq] 守卫未生效：report.guard.enabled=False")
    short = [(d, len(mem.get(d) or ())) for d in probe
             if len(mem.get(d) or ()) < min_members]
    if short:
        errs.append(f"[smallFreeCapLiq] 守卫后成员数仍低于 min_members={min_members}：{short}")

    # 基准指数成分 ⇄ 策略候选池 必须逐日同口径（不同则「池塌缩」会从策略侧复现）
    pool = resolve_pool(smallfreecapliq_pool_block(), days=probe)
    diff = [d for d in probe if list(pool.get(d) or ()) != list(mem.get(d) or ())]
    if diff:
        errs.append(f"[smallFreeCapLiq] 守卫后「基准指数成分」≠「策略候选池」：{diff}")

    before, after = guard.get("size_before") or {}, guard.get("size_after") or {}
    print(f"  · 池守卫 OK：min_members={min_members}，阶梯 {len(ladder)} 级"
          f"（{base[0]:.0f}/{base[1]:.0f} → {ladder[-1][0]:.0f}/{ladder[-1][1]:.0f}），"
          f"抽样 {len(probe)} 天成员数 {before.get('min')}~{before.get('max')} → "
          f"{after.get('min')}~{after.get('max')}，触发级分布 {guard.get('rung_days')}")


def check_fast_fail(errs: list) -> None:
    """5) 未知基准池名必须报错（且不写任何文件）。"""
    try:
        build_benchmark("microcap")
    except SystemExit as e:
        if "未知基准池" not in str(e):
            errs.append(f"未知基准池的报错文案不含「未知基准池」：{e}")
    else:
        errs.append("build_benchmark('microcap') 应报错但没报错")
    print("  · 快速失败 OK：未知基准池名直接 SystemExit")


def check_etf_rule(errs: list) -> None:
    """6a) ETF 口径装载：YAML ⇄ `*_ETF_RULE` ⇄ 成本真身（两条 ETF 同套检查）。"""
    cost = params.load("validation/backtest/cost.yaml")
    # ETF 单边成本与策略同源（2026-11-03 起默认口径 = `itemized`）：佣金 + 规费 + 印花税/2，
    # 与 `index/compute.py::ETF_SIDE_COST` 同一派生式；这里独立重算，防止常量漂移。
    # （旧写法 `a_share_flat[default_a_share]` 在 default 改为 itemized 后会 KeyError。）
    item = cost["a_share_itemized"]
    want_cost = (float(item["commission"]) + float(item["transfer_fee"])
                 + float(item["handling_fee"]) + float(item["supervision_fee"])
                 + float(item["stamp_duty_sell"]) / 2.0)
    if abs(want_cost - float(ETF_SIDE_COST)) > 1e-12:
        errs.append(f"ETF 单边成本与 config/validation/backtest/cost.yaml 不一致："
                    f"{ETF_SIDE_COST} != {want_cost}")
    for key, rule in ETF_INDEX_RULES.items():
        base = str(rule["base"])
        raw = params.load(f"benchmark/custom/{base}.yaml")["etf"]
        if int(raw["top_n"]) != int(rule["top_n"]):
            errs.append(f"[{key}] top_n 漂移：yaml={raw['top_n']} code={rule['top_n']}")
        # `benchmark_pool` / `timing_order` 已于 2026-11-13 删除（参与规则写死），写回即报错
        allowed = {"key", "label", "top_n", "sort", "weight", "description"}
        if set(raw) - allowed:
            errs.append(f"{key} 块含未知键（多写即口径漂移）：{sorted(set(raw) - allowed)}"
                        f"（允许 {sorted(allowed)}）")
        if not str(raw.get("description") or "").strip():
            errs.append(f"[{key}] 缺 description（报告 §1「基准构造口径」直接读它）")
        elif str(raw["description"]) != str(rule["description"]):
            errs.append(f"[{key}] description 漂移：yaml={raw['description']!r} "
                        f"code={rule['description']!r}")
        if abs(float(rule["cost"]) - float(ETF_SIDE_COST)) > 1e-12:
            errs.append(f"{key}['cost'] 未跟随 ETF_SIDE_COST")
        if rule["rebalance"] != "weekly":
            errs.append(f"[{key}] 调仓单位变了：{rule['rebalance']}（用户口径 = weekly）")
        if str(rule.get("base")) != base:
            errs.append(f"[{key}] 基础池不是 {base}：{rule.get('base')}")
    # ETF 排序字段必须与基础指数的排序字段一致（否则「指数内最小 N 只」是另一个东西）
    if str(SMALLCAP500_ETF_RULE.get("sort")) != str(SMALLCAP500_RULE.get("rank_field")):
        errs.append(f"smallCap500Etf.sort={SMALLCAP500_ETF_RULE.get('sort')} 与指数的 "
                    f"rank_field={SMALLCAP500_RULE.get('rank_field')} 不一致")
    for key, rule in (("smallFreeCapLiqEtf", SMALLFREECAPLIQ_ETF_RULE), ("smallCapEtf", SMALLCAP_ETF_RULE),
                      ("smallFreeCap500Etf", ETF_INDEX_RULES["smallFreeCap500Etf"]),
                      ("smallFreeCap1kEtf", ETF_INDEX_RULES["smallFreeCap1kEtf"]),
                      ("smallFreeCap2kEtf", ETF_INDEX_RULES["smallFreeCap2kEtf"])):
        if str(rule.get("sort")) != "circ_mv":
            errs.append(f"[{key}] 缺省排序字段应变回 circ_mv：{rule.get('sort')}")
    print(f"  · ETF 口径装载 OK：{len(ETF_INDEX_RULES)} 条 ETF（smallFreeCapLiq/smallCap=20 只、"
          f"smallFreeCap*=30 只；排序字段除 smallCap500Etf 用 total_mv 外均为 circ_mv），"
          f"单边成本 {ETF_SIDE_COST:.1%}")


def _check_one_etf(errs: list, base_path: str, etf_path: str, rule: dict,
                   sample: int = 6) -> None:
    """单条 ETF 持仓文件 vs 新口径（⊆ 指数成分 / = 流通市值最小的 top_n / 期数一致）。"""
    base = load_json(base_path, {}) or {}
    etf = load_json(etf_path, {}) or {}
    name = os.path.basename(etf_path)
    if not base or not etf:
        print(f"  · 跳过 {name} 持仓比对：{etf_path} 或指数成分不存在"
              f"（先跑 python scripts/fetch.py build --benchmark {str(rule.get('base'))}）")
        return
    top_n = int(rule["top_n"])
    days = sorted(etf)
    if set(days) != set(base):
        errs.append(f"{name} 持仓期数与指数不一致：{len(days)} != {len(base)}")
        return

    flags = week_last_flags(days)
    flags[0] = True
    reb = [d for d, f in zip(days, flags) if f]
    # 只在调仓日换名单（非调仓日持仓必须与前一交易日相同）；调仓日 ⊆ 当日指数成分且恰为 top_n
    bad_hold = [days[i] for i in range(1, len(days))
                if not flags[i] and etf[days[i]] != etf[days[i - 1]]]
    not_sub = [d for d in reb if base.get(d) and not set(etf[d]) <= set(base.get(d) or ())]
    over = [d for d in reb
            if len(base.get(d) or ()) >= top_n and len(etf[d]) != top_n]
    if bad_hold:
        errs.append(f"{name} 在非调仓日换了名单：{len(bad_hold)} 天（例 {bad_hold[:2]}）")
    if not_sub:
        errs.append(f"{name} 调仓日持仓不在当日指数成分内：{len(not_sub)} 天（例 {not_sub[:2]}）")
    if over:
        errs.append(f"{name} 调仓日持仓只数不等于 top_n={top_n}：{len(over)} 天（例 {over[:2]}）")

    # 调仓日抽样：持仓必须 = 当日成分内「sort 字段（缺省流通市值）t-1」最小的 top_n 只
    from data.store import wide_store
    from benchmark.custom.panel_columns import MV_PANELS
    sort_field = str(rule.get("sort") or "circ_mv")
    sort_panel = MV_PANELS[sort_field]
    probe = reb[::max(1, len(reb) // max(sample, 1))][:max(sample, 1)]
    try:
        circ = wide_store.load(sort_panel)
    except Exception as e:                                        # noqa: BLE001
        print(f"  · 跳过 {name} 调仓日比对：宽表 {sort_panel} 读取失败（{e}）")
        return
    pos_of = {d: i for i, d in enumerate(days)}
    bad = []
    for d in probe:
        i = pos_of[d]
        prev = days[i - 1] if i else d
        if prev not in circ.index:
            continue
        sub = circ.loc[prev].reindex(base.get(d) or ()).dropna()
        sub = sub[sub > 0].sort_values()
        if set(sub.index[:top_n]) != set(etf[d]):
            bad.append((d, len(sub)))
    if bad:
        errs.append(f"{name} 调仓日持仓 ≠ 流通市值最小的 top_n：" + str(bad[:3]))
        return
    sizes = [len(v) for v in etf.values()]
    print(f"  · {name} 持仓 OK：{len(days)} 期 × {min(sizes)}~{max(sizes)} 只（top_n={top_n}），"
          f"抽样 {len(probe)} 个调仓日 = {sort_field}(t-1) 最小 top{top_n}")


def check_etf_members(errs: list, sample: int = 6) -> None:
    """6b) 现成 ETF 持仓文件 vs 新口径（两条 ETF 各查一遍）。"""
    _check_one_etf(errs, data_config.SMALLFREECAPLIQ_POOLS, data_config.SMALLFREECAPLIQ_ETF_POOLS,
                   SMALLFREECAPLIQ_ETF_RULE, sample=sample)
    _check_one_etf(errs, data_config.SMALLCAP_POOLS, data_config.SMALLCAP_ETF_POOLS,
                   SMALLCAP_ETF_RULE, sample=sample)
    _check_one_etf(errs, data_config.SMALLCAP500_POOLS, data_config.SMALLCAP500_ETF_POOLS,
                   SMALLCAP500_ETF_RULE, sample=sample)


def main() -> int:
    print("[index] 自建指数自检（smallFreeCapLiq / smallCap / smallCap500 三条指数 + 各自的模拟 ETF）")
    errs: list = []
    check_rule_matches_yaml(errs)
    check_default_pool(errs)
    check_smallcap_pool(errs)
    check_smallCap500(errs)
    check_threshold_drift(errs)
    check_pool_guard(errs)
    check_members(errs)
    check_fast_fail(errs)
    check_etf_rule(errs)
    check_etf_members(errs)
    if errs:
        print("\n[index] ✗ 失败项：")
        for e in errs:
            print(f"  - {e}")
        return 1
    print("[index] ✓ 口径装载 / 默认池派生 / 小市值指数 / 成分一致 / 快速失败 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
