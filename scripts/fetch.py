#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`scripts/fetch.py`：**手工取数 / 数据层运维的唯一命令行入口**。

📌 文档: docs/01_运维/数据_采集手册_编排与存储.md（第九章「采集脚本手册」按模块列能力；本文件是命令壳）

## 为什么有它（2026-11-02 去 CLI）

`src/` 下不再存在任何命令行入口，**也不再放「入口壳函数」**：`--task` 分派、`--limit`
切片、缺省值、范围打印、退出码、`--check` 这类「看一眼就退出」的短路，全部在本文件；
`src/` 只提供**持取数锁的功能函数**（`fetch_meta` / `build_boards` / `ensure` …）。
判据：删掉这段代码后，进程内调用方（`refresh` / `predict` / `stages`）不受影响 → 属入口层。

## 分工（不要在这里算数、也不要在这里写业务规则）

| 场景 | 走哪 |
|---|---|
| 每日/线上按需抓数 | 根 `predict.py`（内部 `data.refresh.refresh()`，逐市场按板块/代码裁剪；默认只跑一个线上策略） |
| **建池 / 重建面板（按策略区间）** | `python scripts/fetch.py build --config <配置>`（train.yaml / predict.yaml 两种都行） |
| 手工补一段历史 / 小样本试跑 / 探针 | 本脚本的对应子命令 |
| 重出报告 | `python test/report.py` |
| 宽表运维 | `python scripts/fetch.py cache [--check] [--prune-boards cn_main,cn_gem]` |
| 一次性把宽表列裁到策略板块 | `python scripts/fetch.py cache --prune-boards cn_main,cn_gem` |
| 取数锁状态 | `python scripts/fetch.py lock-status` |

**`build` 是唯一数据构建入口（2026-11-11）**：原「重建板块池 / 重建基准指数池 / 重建收益宽表 /
重建因子面板」四个手工脚本全部并进 `build`，且**区间与范围由策略配置自己解析**
（`data.requirements.config_spec` + `equity_selection.multifactor.data_scope.scope_of_config`）：

| 配置 | 判据 | 区间来源 |
|---|---|---|
| `train.yaml` | 顶层 `stock_candidates` | `stock_candidates.start/end` |
| 财报事件 `train.yaml` | 顶层 `screen`（+ `stock_candidates`） | `stock_candidates.start/end`（`now` = 最新已收盘日） |
| `predict.yaml`（线上交付物） | 顶层 `stock_candidates`（与 train.yaml 同构） | `stock_candidates.start/end` |

解析结果逐项打印（市场/板块/区间/池口径/因子数/需财务表/被裁步骤），`--dry-run` 只打印不写盘。

## 收盘守卫（2026-11-09 用户规则）

**盘中一律不抓数**：`main()` 在分派前按「子命令 → 市场」表过
`data/freshness/session.py::guard`，该市场此刻还在交易时段就 `SystemExit`
（口径真身 `config/data/session.yaml`）。只读子命令
（`cache` / `screen-cache` / `prep-cache` / `lock-status` / `index-list` /
`trigger-list` / `trigger-render` / `refresh --list`）
不拦；`refresh` 由 `data.refresh.refresh()` 内部按真实市场再拦一次。
盘中只补历史缺口的例外走环境变量 `QUANT_ALLOW_INTRADAY_FETCH=1`。
**新增取数子命令必须在 `_CMD_MARKETS` 登记**，否则盘中不会被拦。
唯一例外是 `build`：它的市场来自策略配置（不在命令行），所以不登记，改在 `_h_build` 内
按解析出的市场调 `session.guard(...)`；`--dry-run` 不拦（不写盘）。这类「自己拦自己」的子命令
必须在 `_SELF_GUARDED_CMDS` 登记（`security --market all` 则由 `_CMD_MARKET_ARG` 展开成三市场）。

## 退出码

`0` 成功；`2` 取数锁被另一个进程占用（等价于重构前的脚本退出码 2，见
`src/data/store/_data_lock.py::DataLockBusy`）；其它非 0 = 该步骤硬失败。

## 用法

  python scripts/fetch.py --help                      # 看全部子命令
  python scripts/fetch.py build --config experiment/keep/<主题>/<实验>/train.yaml   # 建池+抓数+面板
  python scripts/fetch.py build --benchmark smallFreeCapLiq    # 只重跑小市值低流动指数（含模拟 ETF）
  python scripts/fetch.py build --config <配置> --dry-run   # 只打印解析结果与计划
  python scripts/fetch.py fetch-data --task meta      # A 股元数据
  python scripts/fetch.py refresh --list              # 只打印抓数计划（不联网不写盘）
  python scripts/fetch.py cache                       # 宽表缓存占用统计（只读）
  python scripts/fetch.py us-kline-sina --what raw    # 美股日线（新浪）
  python scripts/fetch.py us-index                    # 美股指数日线（·spx 标普500，择时训练用）
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))          # scripts/
_WS = os.path.dirname(_HERE)                                 # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


# --------------------------------------------------------------------------- #
# 通用小工具（入口层：逗号串解析）
# --------------------------------------------------------------------------- #
def _split(text):
    """逗号串 → 去空白元组（None 表示未给）。"""
    return tuple(x.strip() for x in str(text or "").split(",") if x.strip()) or None


def _mod(key):
    """数据集 key → 已 import 的源模块（`data.sources.dataset_registry` 是唯一真身）。

    入口层不再自己写 `from data.sources.tushare import fetch_xxx`：模块名会随重构变，
    而数据集 key（`tushare.kline` / `cross.us_kline_router` …）是稳定的。
    """
    from data.sources import dataset_registry as registry

    return registry.module(key)


def _rc(res) -> int:
    """取数入口返回值 → 进程退出码（`FetchResult` 契约，见 `data.sources.fetch_contract`）。"""
    from data.sources.fetch_contract import FetchResult

    if isinstance(res, FetchResult):
        print(f"[fetch] {res.dataset}：{res.describe()}", flush=True)
        return res.exit_code
    return 0 if res is None else (res if isinstance(res, int) else 0)


# --------------------------------------------------------------------------- #
# A 股：基础数据 / 日线 / 指数 / 财务 / 辅助
# --------------------------------------------------------------------------- #
def _h_us_treasury(a):
    """美国 10Y 国债（akshare 中美利差页；与中债 10Y 合成 `cn_us_spread`）。"""
    rc = _rc(_mod("akshare.us_treasury").fetch_us_treasury(start=a.start, refresh=a.refresh))
    print("[us-treasury] 再跑 `credit` 才会把 cn_us_spread 合并进 credit 表", flush=True)
    return rc

# --------------------------------------------------------------------------- #
# 港美：日线 / 清单 / 财报 / 成分池
# --------------------------------------------------------------------------- #
def _h_us_kline(a):
    return _rc(_mod("futu.us_kline").fetch_us_kline(
        codes=a.codes, adjust=a.adjust, refresh=a.refresh, limit=a.limit,
        skip_quota_check=a.skip_quota_check, dry_run=a.check))

def _h_hk_kline(a):
    return _rc(_mod("futu.hk_kline").fetch_hk_kline(
        codes=a.codes, adjust=a.adjust, refresh=a.refresh, limit=a.limit,
        skip_quota_check=a.skip_quota_check, dry_run=a.check))


def _h_hk_index(a):
    """港股**指数**日线（东财）：HSI / HSTECH → data/kline/hk_index_daily/{code}.parquet。"""
    return _rc(_mod("akshare.hk_index").fetch_hk_index_daily(codes=a.codes, refresh=a.refresh))


def _h_hk_index_pe(a):
    """港股指数估值：默认两条都抓；`--monthly` 只抓恒指月度静态 PE（乐咕）。"""
    if a.monthly:
        return _rc(_mod("akshare.legulegu_pe").fetch_legulegu_pe(refresh=a.refresh))
    return _rc(_mod("akshare.danjuan_pe").fetch_danjuan_pe(codes=a.codes, refresh=a.refresh))


def _futu_security(market):
    """按**池内代码**查富途 `get_stock_basicinfo`，取上市/退市状态。

    为什么不能一次查全市场（2026-11-10 实测）：`get_stock_basicinfo(Market.US,
    SecurityType.STOCK)` 只返回**在市**标的（13086 只，`delisting` 全 False），
    已退市的票根本不在结果里 —— 实测 `US.INDV` 只有按 `code_list` 点名查才返回
    `delisting=True`。所以必须拿池内清单逐批点名（200 只/批，约 20 秒）。
    """
    from futu import RET_OK, Market, OpenQuoteContext, SecurityType

    from data.store import paths as c
    from data.store import securities as sec
    from common.util.io import load_json

    if market == "us":
        rec = load_json(c.US_POOL_CODES, {}) or {}
        codes = [str(x) for x in (rec.get("ts_code") or [])]
        mk, pfx = Market.US, "US."
    else:
        rec = load_json(c.HK_STOCK_LIST, {}) or {}
        codes = [str(x) for x in (rec.get("ts_code") or [])]
        mk, pfx = Market.HK, "HK."
    if not codes:
        print(f"[security] {market}: 本地清单为空，无法点名查询（跳过）", flush=True)
        return {}, f"futu:basicinfo({market})"

    out = {}
    q = OpenQuoteContext(host=c.CFG["futu_host"], port=c.CFG["futu_port"])
    try:
        for i in range(0, len(codes), 200):
            chunk = codes[i:i + 200]
            ret, data = q.get_stock_basicinfo(mk, SecurityType.STOCK,
                                             code_list=[pfx + x for x in chunk])
            if ret != RET_OK:
                raise SystemExit(f"[security] {market} 查询失败：{str(data)[:120]}")
            out.update(sec.build_from_basicinfo(data, market=market))
    finally:
        q.close()
    return out, f"futu:basicinfo({market})"


def _h_security(a):
    """刷新「证券状态表」（上市/退市）：三市场统一落 `data/meta/security_status/`。

    us/hk 连 FutuOpenD 取 `delisting` + `listing_date`（实测单市场全量约 20 秒）。

    这张表是三市场抓数的**前置条件**：不刷新就只能退回「池里有就抓」——
    美股实测 `INDV`（已退市）每轮都被请求、每轮都失败。
    """
    from data.store import securities as sec

    markets = list(sec.MARKETS) if a.market == "all" else [a.market]
    for m in markets:
        if m not in ("us", "hk"):
            continue
        state, src = _futu_security(m)
        if not state:
            print(f"[security] {m}: 取到 0 只，跳过落盘（检查上游清单是否为空）", flush=True)
            continue
        fp = sec.save(m, state, source=src)
        print(f"[security] {m}: {sec.describe(m)} -> {fp}", flush=True)
    return 0


def _h_us_earnings(a):
    from data.sources.futu import us_earnings as fe

    codes = fe.load_codes(a.codes)
    if a.limit:
        codes = codes[:a.limit]
    if a.events_only:
        fe.build_events(codes)
        return 0
    return _rc(fe.fetch_earnings(start=a.start, end=a.end, codes=codes, refresh=a.refresh,
                                 calendar_only=a.calendar_only, by_code_only=a.by_code_only))

def _h_us_shares(a):
    """SEC 历史股本（增量；`--refresh` 全量重抓；`--bulk` 走批量包，全市场推荐）。"""
    from data.sources.sec import shares as sec_shares

    codes = [c.strip() for c in str(a.codes).split(",") if c.strip()] if a.codes else None
    if a.bulk:
        return _rc(sec_shares.build_shares_bulk(codes=codes, start=a.start,
                                               all_codes=a.all or not codes, dry_run=a.check))
    return _rc(sec_shares.build_shares(codes=codes, start=a.start, refresh=a.refresh,
                                      limit=a.limit, all_codes=a.all, dry_run=a.check))


def _h_us_mv(a):
    """派生美股逐日总市值宽表（股本 × 不复权收盘）。"""
    from data.sources import us_mv

    return _rc(us_mv.build_us_mv(start=a.start, end=a.end, dry_run=a.check))


def _h_us_delisted(a):
    """美股退市缺口调查（免费源不可得，落可审计披露件 `log/reports/us_delisted_gap.json`）。"""
    from data.sources.sec import delisted as dl

    return _rc(dl.survey(dry_run=a.check))


def _h_us_pool(a):
    """重建美股抓数名单（市值前 N，取自 us_stock_list 的市值快照；纯离线）。"""
    from data.sources.futu import us_pool

    return _rc(us_pool.build_pool_codes(top_n=a.top_n, dry_run=a.check))

def _h_us_stock_list(a):
    return _rc(_mod("futu.us_stock_list").fetch_us_stock_list(
        no_cap=a.no_cap, limit=a.limit, dry_run=a.check))

def _h_hk_stock_list(a):
    return _rc(_mod("futu.hk_stock_list").fetch_hk_stock_list(
        no_cap=a.no_cap, limit=a.limit, dry_run=a.check))

def _h_us_kline_sina(a):
    return _rc(_mod("sina.us_kline").fetch_kline(codes=a.codes, what=a.what,
                                                 refresh=a.refresh, limit=a.limit,
                                                 dry_run=a.check))

def _h_us_index(a):
    """美股指数日线（新浪）：`--list` 只看已落盘区间；`--check` 只打印待抓清单。"""
    mod = _mod("sina.us_index")

    if a.list:
        rows = mod.local_ranges(a.codes)
        print(f"[us-index] 已落盘 {sum(1 for r in rows if r['rows'])}/{len(rows)} 个指数"
              f"（目录 {mod.INDEX_DIR}）", flush=True)
        for r in rows:
            if r["rows"]:
                print(f"  {r['key']:<6} {r['symbol']:<6} {r['rows']:>5} 行 "
                      f"{r['first']}~{r['last']}  {r['path']}", flush=True)
            else:
                print(f"  {r['key']:<6} {r['symbol']:<6} 未落盘"
                      f"（python scripts/fetch.py us-index）", flush=True)
        return 0
    return _rc(mod.fetch_index(codes=_split(a.codes), refresh=a.refresh, dry_run=a.check))


# --------------------------------------------------------------------------- #
# 分钟线 / 名单 / 缓存
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 构建（唯一数据入口：按策略配置推导区间与范围）
# --------------------------------------------------------------------------- #
#: `build` 必须跑的**结构性步骤**（因子 `inputs` 不会声明它们，但建池/回测离不开）：
#: 清单与日历 → 全市场名单 → 板块池 → 日线 → 估值 → 收益宽表 → 基准指数
#: → 状态位 → 宽表收口 → 体检。周频三步（财务/资金流/基差）不在其中，仍按策略引用裁剪。
#:
#: `bench_pools` **不在**这里（2026-11-13）：它建哪个指数由策略基准声明决定
#: （`spec.benches`：非空 = 建这些、`()` = 明确不建、`None` = 旧缺省 smallFreeCapLiq），
#: 写死在结构性步骤里会让「策略用 smallcap500 却只建 smallFreeCapLiq」永远无法纠正。
_BUILD_STRUCTURAL_STEPS = (
    "meta", "pools", "kline", "mv", "ret", "index",
    "status", "wide_store", "verify",
)


# --------------------------------------------------------------------------- #
# 编排 / 状态 / 清单
# --------------------------------------------------------------------------- #
def _scope_from_strategy(spec):
    """按策略交付物推导抓数范围（`--from-strategy`）；取不到就报错，不静默全跑。"""
    from equity_selection.multifactor import data_scope as scope_mod

    path = _strategy_path(spec)
    scope = scope_mod.scope_of_paths([path])
    if scope is None:
        raise SystemExit(f"[fetch] 交付物 {path} 无法推导抓数范围（见上方说明）")
    return scope


def _h_refresh(a):
    """按市场/板块/代码跑数据层编排（手工补数的「整市场」场景）。

    `--from-strategy` 时按该策略交付物推导「本次必需步骤」（`equity_selection.multifactor.data_scope` →
    `data/requirements.py`），与线上 18:30 链路同一套判据；不给则**不裁剪**（手工补数保持全跑）。
    """
    from equity_candidates.fetch import ingest as ec_ingest
    from equity_selection.multifactor import data_scope as scope_mod

    markets, boards, codes = _split(a.market), _split(a.boards), _split(a.codes)
    weekly = bool(getattr(a, "weekly", False))
    needs, attrs, benches = None, None, None
    if getattr(a, "from_strategy", None):
        scope = _scope_from_strategy(a.from_strategy)
        needs = scope.needs()
        print(f"[fetch] 按策略 {a.from_strategy} 推导抓数范围：{scope.reason}", flush=True)
        for line in scope_mod.describe_lines(scope):
            print(line, flush=True)
        # 属性 / 基准同样从交付物推（`StepScope` 只有步骤，基准在 ConfigSpec 侧）
        info = scope_mod.fetch_scope_of_paths([_strategy_path(a.from_strategy)])
        attrs = info.get("attrs") or scope.attrs or None
        benches = info.get("benches")
    common = dict(markets=markets, boards=boards, codes=codes,
                  include_weekly=not weekly, weekly_only=weekly, needs=needs,
                  attrs=attrs, benches=benches, allow_universe=True)
    if a.list_only:
        ec_ingest.print_fetch_plan(ec_ingest.build_plan(**common))
        return 0
    plan = ec_ingest.build_plan(**common)
    ec_ingest.print_fetch_plan(plan)
    try:
        print(f"[refresh] 抓数计划 JSON {plan.save()}", flush=True)
    except Exception as e:                          # noqa: BLE001 落盘失败不阻断
        print(f"[refresh] ⚠️ 计划落盘失败：{type(e).__name__}: {e}", flush=True)
    res = ec_ingest.refresh(plan=plan, needs=needs,
                            include_weekly=not weekly, weekly_only=weekly)
    print(f"[refresh] 完成：执行 {res['done']}/{res['steps']} 步"
          + (f"，锁占用跳过市场 {res['skipped_markets']}" if res["skipped_markets"] else ""),
          flush=True)
    if res["failures"]:
        f = res["failures"][0]
        print(f"[refresh] ✗ 失败：{f['market']}·{f['step']}（{f['func']}，exit={f['exit_code']}）",
              flush=True)
        return 1
    return 0


def _h_lock_status(a):
    from data.store import _data_lock
    print(_data_lock.lock_status())
    return 0


def _h_trigger_list(a):
    """打印线上策略的定时触发声明 + 与 `deploy/systemd/` 的一致性（只读）。"""
    from inference import trigger

    rows = trigger.describe()
    print(f"共 {len(rows)} 条触发（真身 predict/trigger.yaml）\n")
    for r in rows:
        print(f"- {r['strategy']}（{r['market']}）")
        print(f"    timer    : {r['timer']}  {r['on_calendar']}")
        print(f"    service  : {r['service']}")
        print(f"    ExecStart: {r['exec']}")
        print(f"    超时/日志 : {r['timeout_start_sec']}s / {r['log'] or '—'}")
    errs = trigger.check_units()
    if errs:
        print(f"\n⚠️ 与 deploy/systemd 有 {len(errs)} 处不一致（smoke 第 22 项会报红）：")
        for e in errs:
            print("  - %s" % e)
        return 1
    print("\n✓ 与 deploy/systemd 逐字段一致。")
    return 0


def _h_trigger_render(a):
    """打印两个 unit 的渲染文本（**不写盘**；覆盖由人工 diff 后执行）。"""
    from inference import trigger

    for t in trigger.load():
        svc, tm = trigger.render(t)
        print(f"===== deploy/systemd/{t.unit_file} =====")
        print(svc)
        print(f"===== deploy/systemd/{t.timer_file} =====")
        print(tm)
    print("（以上为渲染预览，本命令不写盘。覆盖 unit 后需："
          "systemctl --user daemon-reload && systemctl --user restart <timer>）")
    return 0


def _h_index_list(a):
    """打印对照基准清单（统一自描述：行为类别 / 数据怎么来 / 成分怎么来 / 补数命令）。"""
    from benchmark.registry import BENCHMARK_KEYS, INDEXES, TIMING_KEYS

    print(f"共 {len(INDEXES)} 个基准（同属 Index 一个类，差异由数据源组件 + 计算函数组合）")
    print("定义在 config/benchmark/{official_index.yaml, custom/*.yaml}；本清单只读装配结果\n")
    for idx in INDEXES.values():
        spec = idx.spec()
        caps = idx.capabilities()
        data, members, compute = spec["data"], spec["members"], spec["compute"]
        print(f"- {idx.key:<16} {idx.label:<14} market={idx.market:<2} family={spec['family']}")
        print(f"    数据  : {data['interface']}")
        if idx.path():
            print(f"    路径  : {idx.path()}" + ("（已冻结）" if data["frozen"] else ""))
        if data["candidates"]:
            print(f"    候选  : {list(data['candidates'])}")
        print(f"    成分  : {members['mode']} —— {members['note']}")
        if members["fetch_cmd"]:
            print(f"    成分补数: {members['fetch_cmd']}")
        if data["fetch_cmd"]:
            print(f"    数据补数: {data['fetch_cmd']}")
        print(f"    收益  : {compute['name']}"
              + (f"（{compute['params']}）" if compute["params"] else ""))
        print(f"    能力  : " + " / ".join(f"{k}={v}" for k, v in caps.items()))
    print(f"\nbenchmark_pool 可选：{list(BENCHMARK_KEYS)}")
    print(f"timing_bench 可选：{list(TIMING_KEYS)}")
    return 0


# --------------------------------------------------------------------------- #
# 收盘守卫：子命令 → 市场（2026-11-09 用户规则：只允许收盘后抓数）
# --------------------------------------------------------------------------- #
#: 取数子命令 → 它会写哪些市场。**新增取数子命令必须在这里登记**。
#: 只读子命令**不登记**（`cache` / `screen-cache` / `prep-cache` / `lock-status` / `index-list`）；
#: `refresh` 也不登记——它由 `data.refresh.refresh()` 按真实市场内部再拦一次。
_CMD_MARKETS = {
    # 美股
    "us-treasury": ("us",), "us-kline": ("us",), "us-kline-sina": ("us",),
    "us-index": ("us",), "us-earnings": ("us",), "us-pool": ("us",),
    "us-shares": ("us",), "us-mv": ("us",),
    "us-delisted": ("us",), "us-stock-list": ("us",),
    # 港股
    "hk-kline": ("hk",), "hk-stock-list": ("hk",),
    # 2026-11-18：港股指数（东财日线 / 蛋卷 PE-TTM / 乐咕月度静态 PE）
    "hk-index": ("hk",), "hk-index-pe": ("hk",),
}

#: 只读子命令（不写库、可盘中随时跑）
_READ_ONLY_CMDS = {"cache", "screen-cache", "prep-cache", "lock-status", "index-list",
                   # 触发声明查看（2026-11-12）：只读 predict/trigger.yaml 与 deploy/systemd
                   "trigger-list", "trigger-render"}

#: 市场不由子命令决定、而由命令行参数给出的子命令：子命令 → 参数名（取值 cn/hk/us/all）
_CMD_MARKET_ARG = {"security": "market"}

#: **自己拦自己**的子命令：市场来自策略配置（不在命令行），故不登记 `_CMD_MARKETS`；
#: 由 handler 内按解析出的市场调 `session.guard(...)`（`build`；`--dry-run` 不拦——不写盘）。
#: 新增这类子命令必须同时登记到这里：`test/data/test_session_guard.py` 的
#: 「子命令 → 市场」覆盖用例会拿它兜底，漏登记即红。
_SELF_GUARDED_CMDS = frozenset({"build"})

#: 「全部市场」参数值 → 需要逐个拦的市场
_ALL_MARKETS = ("us", "hk")


def _markets_of_args(args) -> tuple:
    """该子命令会写的市场（空 = 不拦）。"""
    cmd = str(getattr(args, "cmd", "") or "")
    if not cmd or cmd in _READ_ONLY_CMDS:
        return ()
    if cmd == "refresh":                                  # 内部按真实市场再拦
        return ()
    if cmd in _SELF_GUARDED_CMDS:                         # handler 内自己拦（市场来自配置）
        return ()
    if cmd in _CMD_MARKET_ARG:
        m = str(getattr(args, _CMD_MARKET_ARG[cmd], "us") or "us").strip().lower()
        return _ALL_MARKETS if m == "all" else (m,)
    return tuple(_CMD_MARKETS.get(cmd, ()))


# --------------------------------------------------------------------------- #
# 参数表
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/fetch.py",
        description="手工取数 / 数据层运维入口（src/ 下无命令行、也无入口壳函数）",
        epilog="锁被占用时退出码 2（等价于重构前取数脚本的 sys.exit(2)）。"
               "盘中抓数一律被拒（config/data/session.yaml），"
               "只补历史缺口时用 QUANT_ALLOW_INTRADAY_FETCH=1 放行。")
    sub = ap.add_subparsers(dest="cmd", metavar="<子命令>")

    def add(name, func, help_text):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(func=func)
        return p

    p = add("us-treasury", _h_us_treasury,
            "美国 10Y 国债收益率（中美利差的一半；另一半中债 10Y 由 credit 提供）")
    p.add_argument("--start", default=None, help="起始日（缺省 19901219）")
    p.add_argument("--refresh", action="store_true", help="忽略已有文件重抓")

    p = add("security", _h_security,
            "证券状态表（上市/退市）：三市场统一落 data/meta/security_status/")
    p.add_argument("--market", default="all", choices=("all", "us", "hk"),
                   help="刷新哪个市场（缺省 all；cn 零网络，us/hk 连 FutuOpenD）")

    p = add("us-kline", _h_us_kline, "美股日线（富途：raw / hfq / adj_factor）")
    p.add_argument("--limit", type=int, default=None, help="只抓前 N 只")
    p.add_argument("--codes", default=None, help="指定标的，逗号分隔")
    p.add_argument("--adjust", default=None, help="要抓的序列（逗号分隔；缺省 adj）")
    p.add_argument("--refresh", action="store_true", help="忽略已有文件全部重抓")
    p.add_argument("--skip-quota-check", action="store_true", help="不查额度")
    p.add_argument("--check", action="store_true", help="只打印待抓清单（不连富途、不落盘）")

    p = add("us-earnings", _h_us_earnings, "美股财报公布日（日历 + 精确时刻 + 事件表）")
    p.add_argument("--start", default=None, help="日历扫描起点 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="日历扫描终点（缺省今天）")
    p.add_argument("--limit", type=int, default=None, help="by_code 只处理前 N 只")
    p.add_argument("--codes", default=None, help="指定标的，逗号分隔")
    p.add_argument("--calendar-only", action="store_true", help="只扫财报日历")
    p.add_argument("--by-code-only", action="store_true", help="只拉个股精确时刻")
    p.add_argument("--events-only", action="store_true", help="只重建事件表（不联网）")
    p.add_argument("--refresh", action="store_true", help="by_code 已存在也重抓")

    p = add("us-shares", _h_us_shares, "美股历史股本（SEC XBRL，按公告日生效）")
    p.add_argument("--codes", default=None, help="逗号分隔的票列表（缺省=美股抓数名单）")
    p.add_argument("--start", default=None, help="只保留该日之后公告的披露（缺省 config 的 us_shares.start）")
    p.add_argument("--refresh", action="store_true", help="忽略已有记录、全部重抓")
    p.add_argument("--all", action="store_true",
                   help="用全市场清单（meta/us_stock_list，约 6500 只）当宇宙（真 PIT 口径）")
    p.add_argument("--bulk", action="store_true",
                   help="走 SEC 批量包 companyfacts.zip（1.4GB 一次下载，约 12 分钟；全市场推荐）")
    p.add_argument("--limit", type=int, default=None, help="只抓前 N 只（试跑）")
    p.add_argument("--check", action="store_true", help="只打印计划，不联网")

    p = add("us-mv", _h_us_mv, "美股逐日总市值宽表（股本 × 不复权收盘）")
    p.add_argument("--start", default=None, help="起点 YYYYMMDD（缺省=spx 起始）")
    p.add_argument("--end", default=None, help="终点 YYYYMMDD")
    p.add_argument("--check", action="store_true", help="只统计覆盖，不落盘")

    p = add("us-delisted", _h_us_delisted,
            "美股退市缺口调查（只读 companyfacts.zip 目录，落 log/reports 披露件）")
    p.add_argument("--check", action="store_true", help="只打印统计，不落盘")

    p = add("us-pool", _h_us_pool, "美股抓数名单（市值前 N；日线与财报事件的默认范围）")
    p.add_argument("--top-n", type=int, default=None,
                   help="名单只数（缺省 config/data 的 us_top_n = 600）")
    p.add_argument("--check", action="store_true", help="只打印名单统计，不落盘")

    p = add("us-stock-list", _h_us_stock_list, "美股全市场正股清单（us_all 成员真身）")
    p.add_argument("--no-cap", action="store_true", help="不取市值（只落清单）")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 只")
    p.add_argument("--check", action="store_true", help="只打印统计，不落盘")

    p = add("hk-kline", _h_hk_kline, "港股日线（富途：raw / hfq / adj_factor）")
    p.add_argument("--limit", type=int, default=None, help="只抓前 N 只")
    p.add_argument("--codes", default=None, help="指定标的，逗号分隔")
    p.add_argument("--adjust", default=None, help="要抓的序列（逗号分隔；缺省全部）")
    p.add_argument("--refresh", action="store_true", help="忽略已有文件全部重抓")
    p.add_argument("--skip-quota-check", action="store_true", help="不查额度")
    p.add_argument("--check", action="store_true", help="只打印待抓清单（不连富途、不落盘）")

    p = add("hk-index", _h_hk_index, "港股**指数**日线（HSI / HSTECH，东财）")
    p.add_argument("--codes", default=None, help="只抓这些指数（HSI,HSTECH；缺省两条都抓）")
    p.add_argument("--refresh", action="store_true", help="忽略已存在文件重抓")

    p = add("hk-index-pe", _h_hk_index_pe,
            "港股指数估值（蛋卷 PE-TTM 周频 / --monthly 乐咕恒指月度静态 PE）")
    p.add_argument("--codes", default=None, help="只抓这些指数（hsi,hstech 或 HKHSI,HKHSTECH）")
    p.add_argument("--monthly", action="store_true",
                   help="改抓恒指月度静态 PE + 股息率（乐咕，1973-05 起；只有 HSI）")
    p.add_argument("--refresh", action="store_true", help="忽略已存在文件重抓")

    p = add("hk-stock-list", _h_hk_stock_list, "港股全市场正股清单（主板 / GEM）")
    p.add_argument("--no-cap", action="store_true", help="不取市值（只落清单）")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 只")
    p.add_argument("--check", action="store_true", help="只打印板块分布，不落盘")

    p = add("us-kline-sina", _h_us_kline_sina, "美股日线（新浪不复权 + 本地后复权）")
    p.add_argument("--limit", type=int, default=None, help="只抓前 N 只")
    p.add_argument("--codes", default=None, help="指定标的，逗号分隔")
    p.add_argument("--what", default="raw,hfq", help="要处理的序列：raw,hfq（缺省全部）")
    p.add_argument("--refresh", action="store_true", help="忽略已有文件全部重抓")
    p.add_argument("--check", action="store_true", help="只打印待抓数量，不发请求")

    p = add("us-index", _h_us_index, "美股指数日线（spx 标普500；择时训练对象）")
    p.add_argument("--codes", default=None, help="指数 key，逗号分隔（缺省全部；当前只有 spx）")
    p.add_argument("--refresh", action="store_true", help="忽略已有文件全部重抓")
    p.add_argument("--list", action="store_true", help="只看已落盘区间，不发请求")
    p.add_argument("--check", action="store_true", help="只打印待抓清单，不发请求")

    p = add("refresh", _h_refresh,
            "按市场/板块/代码跑数据层抓数编排（整市场补数；--list 只打印计划）")
    p.add_argument("--market", default=None, help="逗号分隔的 cn/hk/us（= 该市场全部板块）")
    p.add_argument("--boards", default=None, help="逗号分隔的全局板块名（cn_main/cn_gem/us_all…）")
    p.add_argument("--codes", default=None, help="逗号分隔的 ts_code（港美日线按此裁剪）")
    p.add_argument("--list", dest="list_only", action="store_true",
                   help="只打印计划，不执行（不联网、不写盘）")
    p.add_argument("--force-weekly", action="store_true",
                   help="在每日链路里强制跑周频三步（绕过懒判定；日常不需要）")
    p.add_argument("--weekly", action="store_true",
                   help="只跑周频步骤（fundamental / capital_flow / futures；"
                        "这些是因子库的财务/资金/基差数据，线上 small_cap_total_mv 策略不读）")
    p.add_argument("--from-strategy", default=None,
                   help="按该策略交付物（predict/<策略> 名或 predict.yaml 路径）推导本次抓数范围；"
                        "缺省不裁剪 = 手工补数全跑")

    add("lock-status", _h_lock_status, "查看取数锁最近持有者")
    add("index-list", _h_index_list, "打印对照基准清单与补数命令")
    add("trigger-list", _h_trigger_list,
        "打印线上策略的定时触发声明（predict/trigger.yaml）与 unit 一致性（只读）")
    add("trigger-render", _h_trigger_render,
        "打印 deploy/systemd 的渲染文本（只读，不写盘）")
    return ap


def main(argv=None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 1

    # 收盘守卫：盘中不抓数（口径 config/data/session.yaml；只读子命令不拦）
    from data.freshness import session as session_guard
    session_guard.guard(_markets_of_args(args), reason=f"scripts/fetch.py {args.cmd}")

    from data.store._data_lock import DataLockBusy
    try:
        return int(args.func(args) or 0)
    except DataLockBusy as e:  # 与重构前的「退出码 2 = 锁被占用」一致
        print(str(e), flush=True)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
