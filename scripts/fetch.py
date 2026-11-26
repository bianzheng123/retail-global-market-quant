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
def _h_fetch_data(a):
    """A 股基础数据：`--task` 分派到三个**独立数据集模块**（2026-11-12 拆文件）。"""
    key = {"meta": "tushare.meta", "mv": "tushare.valuation",
           "kline": "tushare.kline"}[a.task]
    mod = _mod(key)
    if a.task == "meta":
        return _rc(mod.fetch_meta(limit=a.limit,
                                  refresh_namechange=bool(a.refresh_namechange)))
    if a.task == "mv":
        return _rc(mod.fetch_mv(limit=a.limit))
    return _rc(mod.fetch_kline(limit=a.limit))

def _h_status(a):
    """行情状态位掩码回算（改 `st_flags` / 池口径后必须跑：池解析优先读这张表）。"""
    from common.util.io import load_json
    from data.store import _data_lock, dataset_status as status_mod, paths as data_config

    days = None
    if a.start or a.end:
        cal = [str(day_text) for day_text in (load_json(data_config.TRADE_CAL, []) or [])]
        if not cal:
            print("[fetch:status] 交易日历为空（先跑 meta 步）", flush=True)
            return 1
        start = a.start or cal[0]
        end = a.end or cal[-1]
        days = [day_text for day_text in cal if start <= day_text <= end]
    _data_lock.acquire("status_rebuild")
    try:
        res = status_mod.refresh_daily(days=days, lookback=int(a.days or 5),
                                       boards=_split(a.boards) or None)
    finally:
        _data_lock.release()
    print(f"[fetch:status] 完成：回算 {len(res.get('days') or [])} 个交易日，"
          f"列 {res.get('codes')} 只", flush=True)
    return 0


def _h_index(a):
    """指数日线 + ETF→指数映射：`--task` 分派。"""
    from data.sources.tushare.client import pro_limiter
    from data.store import paths as data_config

    mod = _mod("tushare.index_daily")
    pro, limiter = pro_limiter()
    if a.task in ("map", "all") and not a.codes:
        mod.build_index_map(pro, limiter)
    if a.task in ("daily", "all"):
        # `--start` 2026-11-05 新增：样本补足（`target.extend_back: auto`）要把指数日线
        # 补到比 `CFG.index_start` 更早的日期；缺省仍用配置起点（旧行为逐位不变）。
        start = data_config.d2c(a.start or data_config.CFG["index_start"])
        mod.fetch_index_daily(pro, limiter, start, limit=a.limit,
                              refresh=a.refresh, codes=_split(a.codes))
    print("[fetch:index] 完成。", flush=True)
    return 0

def _h_fundamental(a):
    mod = _mod("tushare.fundamental")
    codes = list(_split(a.codes) or ()) or None
    if codes and a.limit:
        codes = codes[:a.limit]
    return _rc(mod.fetch_fundamental(
        codes=codes, tasks=a.task, force=a.force, dry_run=a.dry_run,
        only_missing=bool(getattr(a, "only_missing", False))))

def _h_capital_flow(a):
    mod = _mod("tushare.capital_flow")
    codes = list(_split(a.codes) or ()) or None
    if codes and a.limit:
        codes = codes[:a.limit]
    return _rc(mod.fetch_capital_flow(tasks=a.task, codes=codes, start=a.start, end=a.end,
                                      limit=a.limit or 0, refresh=a.refresh))

def _h_fama(a):
    return _rc(_mod("tushare.fama").fetch_fama(task=a.task, limit=a.limit))

def _h_fund_sentiment(a):
    if a.only_list and a.only_share:
        raise SystemExit("[fund-sentiment] --only-list 与 --only-share 互斥，只能选一个")
    return _rc(_mod("tushare.fund_sentiment").fetch_fund_sentiment(
        only_list=a.only_list, only_share=a.only_share,
        include_delisted=a.include_delisted, limit=a.limit))

def _h_sync_daily_basic(a):
    """把 daily_basic 估值写穿进日线：`--policy` → 列集 → 区间 → 写穿（口径在模块内）。"""
    return _rc(_mod("tushare.valuation_sync").fetch_valuation_sync(
        day=a.day, start=a.start, end=a.end, days=a.days,
        policy=a.policy, dry_run=a.dry_run))

def _h_breadth(a):
    return _rc(_mod("tushare.breadth_industry").fetch_breadth(task=a.task))

def _h_sw_industry(a):
    """申万一级行业归属（point-in-time）：抓全 31 类当前 + 历史成分，覆盖写 + 落盘自检。"""
    return _rc(_mod("tushare.sw_industry").fetch_sw_industry(
        limit=a.limit, dry_run=a.dry_run))

def _h_index_quote(a):
    """指数当日实时快照（富途 OpenD）：`--list` 只看已落盘，否则抓一次并追加。"""
    from data.store import paths as data_config
    from common.util.io import read_panel_str

    if a.list:
        panel = read_panel_str(data_config.INDEX_QUOTE, default=None)
        if panel is None or panel.empty:
            print(f"[quote] 尚无快照（{data_config.INDEX_QUOTE}）；"
                  f"先跑 python scripts/fetch.py index-quote", flush=True)
            return 0
        print(f"[quote] 累计 {len(panel)} 笔 -> {data_config.INDEX_QUOTE}", flush=True)
        print(panel.groupby("ts_code")["snapshot_time"].max().to_string(), flush=True)
        return 0
    return _rc(_mod("futu.index_quote").fetch_quote(codes=_split(a.codes), strict=True))

def _h_index_basic(a):
    """指数每日估值（PE / PE_TTM / PB / 换手率）。"""
    return _rc(_mod("tushare.index_valuation").fetch_index_basic(
        codes=_split(a.codes), start=a.start, end=a.end,
        refresh=a.refresh, limit=a.limit))

def _h_breadth_daily(a):
    """日频市场宽度 + 微观结构（默认走本地宽表全量重建；--from-network 才联网）。"""
    return _rc(_mod("tushare.breadth_daily").fetch_breadth_daily(
        start=a.start, end=a.end, limit=a.limit, from_network=a.from_network))


def _h_limit_up_state(a):
    """日频涨停图谱本地重建（不联网；触板明细 / 情绪序列 / 申万二级行业共振）。"""
    return _rc(_mod("cross.limit_up_state").fetch_limit_up_state(
        start=a.start, end=a.end, refresh=a.refresh, limit=a.limit, dry_run=a.dry_run))


def _h_limit_up_pool(a):
    """东财涨停/炸板/强势/跌停四池当日快照（接口只回溯约 2 周，靠每日增量积累）。"""
    return _rc(_mod("akshare.limit_up_pool").fetch_limit_up_pool(
        start=a.start, end=a.end, kind=a.kind, days=a.days,
        refresh=a.refresh, limit=a.limit, dry_run=a.dry_run))

def _h_macro(a):
    return _rc(_mod("tushare.macro").fetch_macro())

def _h_futures_basis(a):
    """股指期货基差（tushare fut_basic + fut_daily；当月合约 vs 现货）。

    `--limit` 是手工补数的粒度控制，只在「逐合约」的细粒度函数上存在，
    因此这里直接调 `fetch_futures(pro, limiter, ...)` 而不是契约入口 `fetch_basis`。
    """
    from data.sources.tushare.client import pro_limiter

    pro, limiter = pro_limiter()
    n = _mod("tushare.futures_basis").fetch_futures(pro, limiter, start=a.start, limit=a.limit)
    print(f"[futures-basis] 基差 {n} 行", flush=True)
    return 0

def _h_futures_holding(a):
    """股指期货会员持仓（tushare fut_holding；前 20 名会员多空 → 净持仓占比）。"""
    return _rc(_mod("tushare.futures_holding").fetch_fut_holding(start=a.start, limit=a.limit))

def _h_us_treasury(a):
    """美国 10Y 国债（akshare 中美利差页；与中债 10Y 合成 `cn_us_spread`）。"""
    rc = _rc(_mod("akshare.us_treasury").fetch_us_treasury(start=a.start, refresh=a.refresh))
    print("[us-treasury] 再跑 `credit` 才会把 cn_us_spread 合并进 credit 表", flush=True)
    return rc

def _h_credit(a):
    """信用利差（akshare 中债收益率曲线；AAA 中短票 5Y − 国债 5Y）。"""
    return _rc(_mod("akshare.credit").fetch_credit(start=a.start, refresh=a.refresh))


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


def _h_qvix(a):
    """期权隐含波动率指数 QVIX（50ETF / 300ETF）→ data/sentiment/qvix/{code}.parquet。"""
    return _rc(_mod("akshare.qvix").fetch_qvix(codes=a.codes, refresh=a.refresh))


def _h_southbound(a):
    """南向资金日频净买入 → data/capital/southbound/daily.parquet（单位亿元）。"""
    return _rc(_mod("akshare.southbound").fetch_southbound(refresh=a.refresh))


def _h_repurchase(a):
    """A 股回购明细 → data/meta/repurchase/detail.parquet（研究侧只做月度聚合）。"""
    return _rc(_mod("akshare.repurchase").fetch_repurchase(refresh=a.refresh))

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

    cn 读本地 `stock_list`（tushare `stock_basic`，**零网络**）；us/hk 连 FutuOpenD
    取 `delisting` + `listing_date`（实测单市场全量约 20 秒）。

    这张表是三市场抓数的**前置条件**：不刷新就只能退回「池里有就抓」——
    美股实测 `INDV`（已退市）每轮都被请求、每轮都失败。
    """
    from data.store import securities as sec

    markets = list(sec.MARKETS) if a.market == "all" else [a.market]
    for m in markets:
        if m == "cn":
            state, src = sec.build_cn(), "tushare:stock_basic"
        else:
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
def _h_minute_kline(a):
    """baostock 分钟线：`--probe` / `--verify-only` 两个查看分支在这里分派。"""
    mod = _mod("baostock.minute_kline")

    if a.probe:
        mod.probe(a.freq, a.start or mod.START_MARKET, a.end)
        return 0
    if a.verify_only:
        start = a.start or mod.START_MARKET
        days = mod.trade_days(start, a.end)
        targets, _ = mod.load_universe(start, a.universe)
        mod.write_coverage(targets, days, {c: mod.kline_range(c) for c in targets}, a.freq)
        mod.verify_scale(targets, a.freq)
        return 0
    return _rc(mod.fetch_minute_kline(
        freq=a.freq, universe=a.universe, start=a.start, end=a.end,
        codes=list(_split(a.codes) or ()) or None, limit=a.limit,
        refresh=a.refresh, retry_failed=not a.no_retry))

def _h_cache(a):
    """宽表运维：无参数 = 打印统计；`--check` = 校验齐全（缺则报错）；`--prune-boards` = 一次性真实缩列。

    `--prune-boards`（2026-11-15）：把各年分片的列裁到「板块成员 ∩ 现有列」，并自动重建
    `universe_by_year` 缓存。这是唯一能缩列的路径（日常 `append_wide` 只会补回旧列）。
    **没有「重建」入口**：宽表只能由抓数写，缺表/落后请跑 `fetch-data --task kline|mv`。
    """
    from data.store import wide_store

    if a.prune_boards:
        boards = [b.strip() for b in str(a.prune_boards).split(",") if b.strip()]
        names = (list(wide_store.TABLES) if not a.fields
                 else [n.strip() for n in str(a.fields).split(",") if n.strip()])
        print(f"[prune] 目标 {len(names)} 张表，列轴 = 板块 {'∪'.join(boards)}", flush=True)
        res = wide_store.prune_columns(boards=boards, fields=names)
        if not res:
            print("[prune] 全部表已在目标列轴内（无需缩列）", flush=True)
        for name, per in res.items():
            print(f"  {name:14s} " + "，".join(f"{y}:{n} 列" for y, n in sorted(per.items())),
                  flush=True)
        return 0

    if a.check:
        from data.store import paths as data_config
        from common.util.io import load_json

        days = [str(d) for d in (load_json(data_config.TRADE_CAL, []) or [])]
        names = (None if not a.fields
                 else [n.strip() for n in str(a.fields).split(",") if n.strip()])
        res = wide_store.ensure(names, days, verbose=True)
        print(f"[wide-store] 校验通过：{len(res)} 张表")
        return 0

    for name, s in wide_store.stats().items():
        flag = "OK  " if s["exists"] else "MISS"
        print(f"[{flag}] {name:14s} {s['rows']}×{s['cols']} 末 {s['last_day']} "
              f"{s['size_mb']}MB  {s.get('updated_at') or ''}")
    return 0


def _h_screen_cache(a):
    """筛选结果缓存：`--table` 校验 → `--clear` 清理 / 否则打印占用统计。"""
    from data.store import screen_cache as screen_cache

    if a.table is not None and a.table not in screen_cache.TABLES:
        raise SystemExit(f"[screen_cache] 未知表 {a.table!r}，可选 {list(screen_cache.TABLES)}")
    if a.clear:
        n = screen_cache.clear(table=a.table, sig=a.sig)
        print(f"[screen_cache] 已清理 {n} 个缓存目录（root={screen_cache.cache_root()}）")
        return 0
    rows = screen_cache.stats()
    if not rows:
        print(f"[screen_cache] 空（root={screen_cache.cache_root()}）")
        return 0
    tot = 0.0
    print(f"{'表':<6}{'签名':<18}{'条目':>6}{'占用MB':>10}")
    for r in rows:
        tot += r["mb"]
        print(f"{r['table']:<6}{r['sig']:<18}{r['entries']:>6}{r['mb']:>10.2f}")
    print(f"[screen_cache] 合计 {tot:.1f}MB（root={screen_cache.cache_root()}）")
    return 0


def _h_prep_cache(a):
    """预处理结果缓存：占用统计 / 按签名·因子清理。

    与 `screen-cache` 的分工：那个缓存的是**统计结果**（IC 序列 / 分层判定 / 相关矩阵），
    这里缓存的是**预处理后的因子数值本身**（`data/cache/prep/`）。
    两者都可随时重建，删掉只影响下次耗时。
    """
    from data.store import panel_cache as dc

    if a.clear:
        n = dc.clear(base_sig=a.sig, fid=a.fid)
        unit = "文件" if a.fid is not None else "目录"
        print(f"[prep_cache] 已清理 {n} 个{unit}（root={dc.cache_root()}）")
        return 0
    rows = dc.stats()
    if not rows:
        print(f"[prep_cache] 空（root={dc.cache_root()}；默认开启，首次筛选会自动写入）")
        return 0
    tot = 0.0
    print(f"{'签名':<18}{'因子数':>6}{'占用MB':>10}  窗口 / 列数 / 预处理")
    for r in rows:
        tot += r["mb"]
        print(f"{r['base_sig']:<18}{r['entries']:>6}{r['mb']:>10.2f}  "
              f"{r.get('window')} / {r.get('n_columns')} / {r.get('prep')}")
    print(f"[prep_cache] 合计 {tot:.1f}MB（root={dc.cache_root()}；"
          f"硬上限 {dc.DEFAULT_MAX_GB:g}GB，超限只停写不删文件）")
    return 0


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


def _fmt_pool(spec_dict) -> str:
    """池口径的一句话摘要（`filters` 逐条展开；没有就写「板块全量」）。"""
    if not isinstance(spec_dict, dict):
        return "—"
    parts = []
    for f in (spec_dict.get("filters") or ()):
        if not isinstance(f, dict):
            continue
        win = f.get("window") or 0
        parts.append(f"{f.get('field')}{f.get('op')}{f.get('value')}"
                     + (f"({win}日)" if win else ""))
    if spec_dict.get("exclude_st"):
        parts.append("剔ST")
    if spec_dict.get("exclude_new_days"):
        parts.append(f"剔次新{spec_dict.get('exclude_new_days')}日")
    return " & ".join(parts) or "板块全量"


def _print_spec(spec, cfg_arg: str) -> None:
    """打印解析出的关键参数（逐项标注来源）——`build` 的可核对输出。"""
    from data import requirements as req_mod

    lb = req_mod.lookback_years()
    print(f"[build] 配置 {cfg_arg} → kind={spec.kind}（{spec.reason}）", flush=True)
    print(f"[build]   市场 {spec.market or '?'} ｜ 板块 {','.join(spec.boards) or '（未声明）'}",
          flush=True)
    print(f"[build]   区间 {spec.start}~{spec.end}"
          f"（起点 = 声明起点回溯 {lb} 年；终点 = min(声明终点, 最新已收盘交易日)）", flush=True)
    if spec.pool_spec:
        print(f"[build]   池口径 {_fmt_pool(spec.pool_spec)}", flush=True)
    if spec.factors:
        print(f"[build]   因子 {len(spec.factors)} 个 ｜ 需财务表 "
              f"{'/'.join(spec.tables) or '无'}", flush=True)
    for ds, rec in (getattr(spec, "attrs", None) or {}).items():
        subs = {k: v for k, v in rec.items() if k != "_why"}
        detail = ("；".join("%s=%s" % (k, list(v) if isinstance(v, (list, tuple)) else v)
                           for k, v in subs.items()) or "整表")
        print(f"[build]   属性 {ds}：{detail}", flush=True)
    if getattr(spec, "benches", None) is None:
        print("[build]   自建指数：未声明（按历史缺省 smallFreeCapLiq）", flush=True)
    elif not spec.benches:
        print("[build]   自建指数：策略明确不建", flush=True)
    else:
        print(f"[build]   自建指数：{'、'.join(spec.benches)}", flush=True)
    if spec.needs is not None:
        effective = sorted(set(spec.needs) | set(_BUILD_STRUCTURAL_STEPS))
        print(f"[build]   按策略引用裁剪：保留 {len(effective)} 步 "
              f"{'/'.join(effective)}（结构性步骤始终跑）", flush=True)


def _h_build(a):
    """`build`：**唯一数据构建入口**（原 rebuild_pools / build_shared_panels 的全部能力）。

    三种用法，参数互不冲突：

    1. `--config <train.yaml|predict.yaml>`：一站式建池 + 抓数 + 面板；
    2. `--panel ret` / `--factors <token>`：只重建某一类本地产物（区间取自 `--config`）；
    3. `--benchmark <名>`：只重跑自建基准池（含模拟 ETF），不需 `--config`。

    `--market/--boards/--start/--end` 只作覆盖（默认全部来自配置）；
    `--dry-run` 只打印解析结果与抓数计划，不联网、不写盘。
    """
    from data import requirements as req_mod
    from equity_candidates.fetch import ingest as ec_ingest

    spec = None
    if a.config:
        from equity_selection.multifactor import data_scope as scope_mod

        spec = scope_mod.scope_of_config(a.config)
        _print_spec(spec, a.config)

    market = (a.market or "").strip().lower() or (spec.market if spec else "")
    boards = [b.strip() for b in str(a.boards or "").split(",") if b.strip()] or (
        list(spec.boards) if spec else [])
    start = a.start or (spec.start if spec else None)
    end = a.end or (spec.end if spec else None)
    # **结构性步骤不能被因子引用裁掉**：池 / 收益宽表 / 基准指数是「建」的对象本身，
    # 因子 `inputs` 里当然不会出现它们。因此 needs = 策略引用 ∪ 结构性步骤；
    # 策略完全没说清（needs=None）= 不裁剪、全跑。
    # `bench_pools` 由基准声明决定（2026-11-13）：非空 / None（旧缺省）要跑，`()` 明确不跑。
    attrs = getattr(spec, "attrs", None) if spec is not None else None
    benches = getattr(spec, "benches", None) if spec is not None else None
    needs = None
    if spec is not None and spec.needs is not None:
        structural = set(_BUILD_STRUCTURAL_STEPS)
        if benches is None or len(benches or ()) > 0:
            structural.add("bench_pools")
        needs = frozenset(set(spec.needs) | structural)

    # ---- 收盘守卫：市场来自配置（故 `build` 不登记 `_CMD_MARKETS`），dry-run 不拦 ----
    markets = tuple({b.split("_")[0] for b in boards}) if boards else ()
    if market and market not in markets:
        markets = tuple(sorted(set(markets) | {market}))
    if a.benchmark:
        markets = tuple(sorted(set(markets) | {"cn"}))
    if not a.dry_run:
        from data.freshness import session as session_guard

        session_guard.guard(markets or ("cn",), reason="scripts/fetch.py build")

    # ---- 1) 只重建基准池 ----
    if a.benchmark:
        from benchmark.custom.build import build_benchmark

        if a.dry_run:
            print(f"[build] dry-run：将重跑基准池 {a.benchmark}"
                  f"（区间 {start or '全历史'}~{end or '最新'}）", flush=True)
            return 0
        out = build_benchmark(a.benchmark, start=start, end=end)
        print(f"[build] 基准池 {a.benchmark} -> {out.get('pools')}"
              f"（ETF {out.get('etf_pools')}）", flush=True)
        return 0

    # ---- 2) 只重建收益宽表 ----
    if a.panel:
        if a.panel != "ret":
            raise SystemExit(f"[build] 未知 --panel {a.panel!r}（当前只支持 ret）")
        from data.store import ret_panel as ret_mod

        report = ret_mod.build(start=start, end=end, clean=not a.no_clean,
                               tolerance=a.tolerance, dry_run=a.dry_run,
                               allow_shrink=a.allow_shrink, limit=a.limit,
                               boards=tuple(boards) or None)
        if a.dry_run:
            print(f"[build] ret_panel：dry-run 未落盘（区间 {start}~{end}）", flush=True)
        else:
            print(f"[build] ret_panel：{report.get('start')}~{report.get('end')}"
                  f" 重建 {report.get('rows_rebuilt')} 行 / 合并后 {report.get('rows')} 行",
                  flush=True)
        # 旧 `build_shared_panels.py --panel ret --factors X` 的组合语义保留：
        # 改清洗口径后要顺带把吃 ret 的因子面板强制重建。
        if a.factors:
            return _build_factors(a, spec, start=start, end=end)
        return 0

    # ---- 3) 只重建因子面板 ----
    if a.factors:
        return _build_factors(a, spec, start=start, end=end)

    # ---- 4) 一站式：抓数编排（+ 因子面板）----
    if not (market or boards):
        raise SystemExit(
            "[build] 需要 --config <策略配置>（推荐），或显式给 --market/--boards 之一；"
            "只重建某类产物用 --panel / --factors / --benchmark")
    if not a.dry_run and not (start and end):
        raise SystemExit(
            "[build] 缺区间：请用 --config <策略配置> 让脚本自己解析（推荐），"
            "或显式给 --start/--end")
    if start and end:
        print(f"[build] 严格区间 {start}~{end}：区间外的历史数据不抓、不改、不删", flush=True)
    # 抓数入口在股票集合层（池步骤插在 kline 之前、名单在这里算好），执行仍走 data.refresh.run。
    # **先 plan 后抓**（2026-11-13）：两维计划先构建 → 打印 → 落盘 JSON，再由 refresh 只执行它。
    plan = ec_ingest.build_plan(
        markets=(market,) if market else None,
        boards=boards or None, needs=needs,
        include_weekly=True, window=(start, end) if start else None,
        attrs=attrs, benches=benches, allow_universe=True,
        sources={"range": f"策略配置 {a.config or '<命令行>'}（stock_candidates）",
                 "attrs": "策略因子 inputs（data_scope 推导）",
                 "benches": "strategy_timings.bench / backtest.primary_benchmark"},
    )
    ec_ingest.print_fetch_plan(plan)
    try:
        print(f"[build] 抓数计划 JSON {plan.save()}", flush=True)
    except Exception as e:                          # noqa: BLE001 落盘失败不阻断
        print(f"[build] ⚠️ 计划落盘失败：{type(e).__name__}: {e}", flush=True)
    if a.dry_run:
        return 0
    res = ec_ingest.refresh(plan=plan, needs=needs,
                            include_weekly=True, lazy_weekly=False)
    print(f"[build] 抓数：执行 {res['done']}/{res['steps']} 步"
          + (f"，锁占用跳过市场 {res['skipped_markets']}" if res["skipped_markets"] else ""),
          flush=True)
    if res["failures"]:
        f = res["failures"][0]
        print(f"[build] ✗ 失败：{f['market']}·{f['step']}（{f['func']}，exit={f['exit_code']}）",
              flush=True)
        return 1

    # 因子面板必须在 kline/pools/mv 之后（面板读的是宽表与池名单）
    if spec is not None and spec.factors:
        return _build_factors(a, spec, start=start, end=end)
    return 0


def _build_factors(a, spec, *, start=None, end=None, boards=None):
    """重建因子面板（`--factors <token>` 或一站式流程的收尾步）。

    `--factors` 取值同 `strategy_equity_selection.para.preprocess.candidates`：`all` / `set:weekly5` / `kind:<大类>` / 具体 id。
    不给 `--factors` 时用配置里声明的候选（`strategy_equity_selection.para.preprocess.candidates`，已由 `scope_of_config` 展开）。
    """
    from equity_selection.multifactor.config import presets
    from equity_selection.multifactor.factors.panels import panel_builder as builder

    if not start:
        raise SystemExit("[build] 重建因子面板需要起点（--start 或 --config 的 stock_candidates.start）")
    if a.factors and str(a.factors).strip().lower() not in ("auto", "config"):
        tokens = [t.strip() for t in str(a.factors).split(",") if t.strip()]
        ids = presets.resolve_candidates(tokens)
    else:
        ids = list(getattr(spec, "factors", ()) or ())
        if not ids:
            raise SystemExit("[build] 配置里没有因子候选（strategy_equity_selection.para.preprocess.candidates），"
                             "请显式给 --factors all|set:<名>|kind:<大类>")
    if a.dry_run:
        print(f"[build] dry-run：将重建 {len(ids)} 个因子面板（{start}~{end or '最新'}，"
              f"force={bool(a.full)}）", flush=True)
        return 0
    # 面板列轴 = 策略候选池的板块（2026-11-13）：不再固定全市场；缺声明才退回全市场。
    scope_boards = list(boards or ()) or list(getattr(spec, "boards", ()) or ())
    print(f"[build] 重建因子面板 {len(ids)} 个（区间 {start}~{end or '最新'}，"
          f"force={bool(a.full)}，板块 {'∪'.join(scope_boards) or '全市场'}）", flush=True)
    paths = builder.build_panels(ids=ids, start=start, end=end, force=bool(a.full),
                                 boards=scope_boards or None)
    print(f"[build] 因子面板完成 {len(paths)} 个", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# 编排 / 状态 / 清单
# --------------------------------------------------------------------------- #
def _strategy_path(spec) -> str:
    """`--from-strategy` 的取值 → 交付物路径（目录名 / 相对路径 / 绝对路径）。"""
    import os as _os

    path = str(spec)
    if not path.endswith((".yaml", ".yml")):
        path = _os.path.join("predict", path, "predict.yaml")
    if not _os.path.exists(path):
        raise SystemExit(f"[fetch] 找不到策略交付物：{path}")
    return path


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
    # A 股（tushare / baostock / 富途 A 股标的）
    "fetch-data": ("cn",), "index": ("cn",),
    "fundamental": ("cn",), "capital-flow": ("cn",), "fama": ("cn",),
    "fund-sentiment": ("cn",), "sync-daily-basic": ("cn",),
    "breadth": ("cn",), "breadth-daily": ("cn",), "index-basic": ("cn",),
    "sw-industry": ("cn",),
    "index-quote": ("cn",), "macro": ("cn",), "credit": ("cn",),
    "futures-basis": ("cn",), "futures-holding": ("cn",),
    "minute-kline": ("cn",),
    # 2026-11-24：东财涨停池 / 涨停图谱 / QVIX / 回购 / 南向资金都写 A 股侧数据集（此前漏登记）
    "limit-up-pool": ("cn",), "limit-up-state": ("cn",), "qvix": ("cn",),
    "repurchase": ("cn",), "southbound": ("cn",),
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
_ALL_MARKETS = ("cn", "us", "hk")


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
        m = str(getattr(args, _CMD_MARKET_ARG[cmd], "cn") or "cn").strip().lower()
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

    p = add("fetch-data", _h_fetch_data, "Tushare 基础数据（meta / mv / kline）")
    p.add_argument("--task", default="meta", choices=("meta", "mv", "kline"))
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 个目标（小样本）")
    p.add_argument("--refresh-namechange", action="store_true", dest="refresh_namechange",
                   help="meta 任务：忽略本地记录全量重拉名称变更（一次性校正历史 ST 缺口；"
                        "约 5900 次调用，受限流节流）")

    p = add("status", _h_status, "行情状态位掩码回算（改 st_flags / 池口径后必须跑）")
    p.add_argument("--days", type=int, default=None,
                   help="最近 N 个交易日（缺省 5；给了 --start/--end 则以区间为准）")
    p.add_argument("--start", default=None, help="区间起点 YYYYMMDD（含）")
    p.add_argument("--end", default=None, help="区间终点 YYYYMMDD（含）")
    p.add_argument("--boards", default=None,
                   help="写入列轴（逗号分隔的全局板块名；缺省=行情表现有全部列）")

    p = add("index", _h_index, "指数日线 + ETF→指数映射（map / daily / all）")
    p.add_argument("--task", default="all", choices=("map", "daily", "all"))
    p.add_argument("--limit", type=int, default=None, help="daily 只抓前 N 只指数")
    p.add_argument("--codes", default=None, help="只抓这些指数代码（逗号分隔）")
    p.add_argument("--refresh", action="store_true", help="忽略已存在文件")
    p.add_argument("--start", default=None,
                   help="起点 YYYYMMDD（缺省 config.CFG.index_start；样本补足往前补数时用）")

    p = add("fundamental", _h_fundamental, "财务四表（income / fina / balance / cashflow）")
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 只股票")
    p.add_argument("--task", action="append", default=None,
                   help="只补指定表（可重复）；缺省四表都补")
    p.add_argument("--codes", default=None, help="只处理这些标的（逗号分隔）")
    p.add_argument("--force", action="store_true", help="忽略已有数据强制重抓")
    p.add_argument("--dry-run", action="store_true", help="只统计缺哪些表，不发请求")
    p.add_argument("--only-missing", action="store_true",
                   help="只补「连文件都没有」的股票（每日增量用；字段补齐仍需全量）")

    p = add("capital-flow", _h_capital_flow,
            "资金行为（个股两融 margin / 个股资金流 moneyflow / 股东户数 holder）")
    p.add_argument("--task", action="append", default=None,
                   help="只补指定数据集（可重复）：margin / moneyflow / holder；缺省三个都跑")
    p.add_argument("--codes", default=None, help="holder 任务只处理这些标的（逗号分隔）")
    p.add_argument("--start", default=None, help="起始日 YYYYMMDD（缺省 trade_cal 首日）")
    p.add_argument("--end", default=None, help="结束日 YYYYMMDD（缺省最近交易日）")
    p.add_argument("--limit", type=int, default=None,
                   help="日频集只补 N 个交易日；holder 任务只处理前 N 只")
    p.add_argument("--refresh", action="store_true", help="holder 任务忽略已有数据强制重抓")

    p = add("fama", _h_fama, "Fama 辅助数据（pb / index / rf）")
    p.add_argument("--task", default="all", choices=("pb", "index", "rf", "all"))
    p.add_argument("--limit", type=int, default=None, help="pb 任务只拉前 N 个交易日")

    p = add("fund-sentiment", _h_fund_sentiment, "基金列表 / ETF 份额（数据集已下线，保留重抓）")
    p.add_argument("--only-list", action="store_true", help="只抓基金列表")
    p.add_argument("--only-share", action="store_true", help="只抓 ETF 份额")
    p.add_argument("--include-delisted", action="store_true", help="含退市 ETF")
    p.add_argument("--limit", type=int, default=None, help="只抓前 N 只 ETF")

    p = add("sync-daily-basic", _h_sync_daily_basic, "把 daily_basic 估值写穿进日线文件")
    p.add_argument("--day", default=None, help="单个交易日 YYYYMMDD")
    p.add_argument("--start", default=None, help="区间起点 YYYYMMDD")
    p.add_argument("--end", default=None, help="区间终点 YYYYMMDD")
    p.add_argument("--days", type=int, default=None, help="最近 N 个交易日（缺省 1）")
    p.add_argument("--policy", default="all", choices=("all",),
                   help="写哪些估值列：all=全部 6 列（VALUATION_COLS）")
    p.add_argument("--dry-run", action="store_true", help="只统计不写盘")

    p = add("breadth", _h_breadth, "行业分类 / 全市场周度广度")
    p.add_argument("--task", default="all", choices=("industry", "breadth", "all"))

    p = add("sw-industry",
            _h_sw_industry,
            "申万一级行业归属（point-in-time，仅 A 股；行业中性用；覆盖写 + 体检）")
    p.add_argument("--limit", type=int, default=None, help="只抓前 N 个一级行业（小样本试跑）")
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不联网不写盘")

    p = add("index-quote", _h_index_quote, "指数当日实时快照（富途 OpenD；盘中未收盘 bar）")
    p.add_argument("--codes", default=None, help="指数代码，逗号分隔（缺省官方宽基 6 只）")
    p.add_argument("--list", action="store_true", dest="list", help="只打印已落盘快照的最新时刻")

    p = add("index-basic", _h_index_basic, "指数每日估值（index_dailybasic：PE / PB / 换手率）")
    p.add_argument("--codes", default=None, help="指数代码，逗号分隔（缺省官方宽基 6 只）")
    p.add_argument("--start", default=None, help="起点 YYYYMMDD（缺省 config.CFG.index_start）")
    p.add_argument("--end", default=None, help="终点 YYYYMMDD（缺省今天）")
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 只指数")
    p.add_argument("--refresh", action="store_true", help="忽略已有文件，按起点全量重抓")

    p = add("limit-up-state", _h_limit_up_state,
            "日频涨停图谱本地重建（触板明细 / 情绪序列 / 申万二级行业共振；不联网）")
    p.add_argument("--start", default=None,
                   help="起点 YYYYMMDD（缺省 20200101；早于 2020 的涨停统计口径差异大）")
    p.add_argument("--end", default=None, help="终点 YYYYMMDD（缺省数据末端）")
    p.add_argument("--limit", type=int, default=None, help="只重建前 N 个交易日（试跑，会写盘）")
    p.add_argument("--refresh", action="store_true", help="忽略已有产物强制覆盖写（默认也覆盖）")
    p.add_argument("--dry-run", action="store_true", dest="dry_run", help="只打印计划")

    p = add("limit-up-pool", _h_limit_up_pool,
            "东财涨停/炸板/强势/跌停四池当日快照（只回溯约 2 周，靠每日增量积累）")
    p.add_argument("--start", default=None, help="起点 YYYYMMDD（缺省最近 --days 个交易日）")
    p.add_argument("--end", default=None, help="终点 YYYYMMDD（缺省最新交易日）")
    p.add_argument("--days", type=int, default=None, help="未给 --start 时取最近 N 个交易日（缺省 15）")
    p.add_argument("--kind", default=None, help="只抓指定池：zt,zb,strong,dt（逗号分隔）")
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 个交易日（试跑）")
    p.add_argument("--refresh", action="store_true", help="忽略已存在文件重抓")
    p.add_argument("--dry-run", action="store_true", dest="dry_run", help="只打印计划")

    p = add("breadth-daily", _h_breadth_daily,
            "日频市场宽度 + 微观结构（涨跌家数/涨跌停家数/换手热度；默认本地宽表重建）")
    p.add_argument("--start", default=None, help="起点 YYYYMMDD（缺省全历史）")
    p.add_argument("--end", default=None, help="终点 YYYYMMDD（仅 --from-network 生效）")
    p.add_argument("--limit", type=int, default=None,
                   help="只补前 N 个交易日（仅 --from-network 生效，试跑）")
    p.add_argument("--from-cache", action="store_true", dest="from_cache",
                   help="走本地宽表全量重建（= 默认行为，保留该开关以便脚本显式声明）")
    p.add_argument("--from-network", action="store_true", dest="from_network",
                   help="回退到「逐日 pro.daily 补 close_all 面板」的旧链路（宽表缺失时应急）")

    add("macro", _h_macro, "宏观序列（M2 / CPI / PPI / GDP / 社融 / 两融 / Shibor / PMI）")

    p = add("futures-basis", _h_futures_basis,
            "股指期货当月合约基差（IF/IC/IH/IM，含年化基差率）")
    p.add_argument("--start", default=None, help="只保留该日之后的基差（缺省全历史）")
    p.add_argument("--limit", type=int, default=None, help="只拉最后 N 个合约（试跑）")

    p = add("futures-holding", _h_futures_holding,
            "股指期货会员持仓（前 20 名会员多空 → 当月合约净持仓占比）")
    p.add_argument("--start", default=None, help="只保留该日之后的净持仓（缺省全历史）")
    p.add_argument("--limit", type=int, default=None, help="只拉最后 N 个合约（试跑）")

    p = add("us-treasury", _h_us_treasury,
            "美国 10Y 国债收益率（中美利差的一半；另一半中债 10Y 由 credit 提供）")
    p.add_argument("--start", default=None, help="起始日（缺省 19901219）")
    p.add_argument("--refresh", action="store_true", help="忽略已有文件重抓")

    p = add("credit", _h_credit, "信用利差（中债中短票 AAA 5Y − 国债 5Y，akshare）")
    p.add_argument("--start", default=None, help="起始日 YYYYMMDD（缺省 20100101）")
    p.add_argument("--refresh", action="store_true", help="强制重抓年度切片（接口口径变更时用）")

    p = add("security", _h_security,
            "证券状态表（上市/退市）：三市场统一落 data/meta/security_status/")
    p.add_argument("--market", default="all", choices=("all", "cn", "us", "hk"),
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

    p = add("qvix", _h_qvix, "期权隐含波动率指数 QVIX（50ETF / 300ETF，2015 起）")
    p.add_argument("--codes", default=None, help="只抓这些载体（50ETF,300ETF；缺省两个都抓）")
    p.add_argument("--refresh", action="store_true", help="忽略已存在文件重抓")

    p = add("southbound", _h_southbound, "南向资金日频净买入（东财，2014-11 起，单位亿元）")
    p.add_argument("--refresh", action="store_true", help="忽略已存在文件重抓")

    p = add("repurchase", _h_repurchase, "A 股回购明细（东财，2006 起；研究侧只做月度聚合）")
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

    p = add("minute-kline", _h_minute_kline, "baostock 分钟 K 线（5/15/30/60）")
    p.add_argument("--freq", default="5", help="分钟频率（baostock 无 1min/10min）")
    p.add_argument("--universe", default="market", choices=("market", "microcap"))
    p.add_argument("--start", default=None, help="起点 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="终点（缺省 trade_cal 最新交易日）")
    p.add_argument("--limit", type=int, default=None, help="只抓前 N 只")
    p.add_argument("--codes", default=None, help="指定代码，逗号分隔")
    p.add_argument("--probe", action="store_true", help="仅探针：验字段与回溯深度")
    p.add_argument("--verify-only", action="store_true", help="只做量额倍差 + 覆盖报告")
    p.add_argument("--refresh", action="store_true", help="按缺失段重新规划")
    p.add_argument("--no-retry", action="store_true", help="跑完不重跑失败清单")

    # 2026-11-15：`universe` 子命令（含 --market/--out/--allow-shrink）随全市场名单整层下线；
    # 上界改由基础板块池给出（`equity_candidates.resolve.board_union_codes`）。

    p = add("cache", _h_cache, "宽表运维：统计 / 校验 / 按板块剪列")
    p.add_argument("--check", action="store_true", help="校验宽表齐全（缺表/落后直接报错）")
    p.add_argument("--fields", default=None, help="只处理这些表（逗号分隔；缺省=全部）")
    p.add_argument("--prune-boards", default=None,
                   help="一次性把各年分片列裁到该板块并集（如 cn_main,cn_gem），剪完自动重建 universe_by_year")

    p = add("screen-cache", _h_screen_cache, "筛选结果缓存：占用统计 / 按表·签名清理")
    p.add_argument("--table", default=None, help="只处理该表（ic/strat/inc/corr/stab）")
    p.add_argument("--sig", default=None, help="只处理该签名（配合 --clear）")
    p.add_argument("--clear", action="store_true", help="清理（缺省只打印占用统计）")

    p = add("prep-cache", _h_prep_cache, "预处理结果缓存：占用统计 / 按签名·因子清理")
    p.add_argument("--sig", default=None, help="只处理该签名目录（缺省=全部）")
    p.add_argument("--fid", default=None, help="只处理该因子（需配合 --sig，含旧面板版本的孤儿文件）")
    p.add_argument("--clear", action="store_true", help="清理（缺省只打印占用统计）")

    p = add("build", _h_build,
            "数据构建唯一入口：按策略配置推导区间，建池 + 抓数 + 因子面板")
    p.add_argument("--config", default=None,
                   help="策略配置：train.yaml（多因子 / 财报事件）/ "
                        "predict.yaml（线上交付物）；脚本自己解析市场、板块、区间、池口径与所需表")
    p.add_argument("--full", action="store_true",
                   help="区间内全量重算（本地派生产物：池/基准池/收益宽表/因子面板；"
                        "原始行情仍按各模块增量口径补缺口，不重抓区间内旧数据）")
    p.add_argument("--panel", default=None, choices=("ret",),
                   help="只重建该面板（ret = 全市场日收益宽表）")
    p.add_argument("--no-clean", action="store_true",
                   help="（配 --panel ret）关闭不可能收益清洗，A/B 复现旧口径")
    p.add_argument("--tolerance", type=float, default=None,
                   help="（配 --panel ret）覆盖清洗容差倍数（缺省 config.CFG['ret_clean_tol']=1.5）")
    p.add_argument("--factors", default=None,
                   help="只重建因子面板：all / set:<名> / kind:<大类> / 具体 id（逗号分隔）")
    p.add_argument("--benchmark", default=None,
                   help="只重跑自建基准池（smallFreeCapLiq / smallcap / smallcap500，含模拟 ETF）")
    p.add_argument("--market", default=None, help="覆盖市场（cn / us / hk；缺省取配置）")
    p.add_argument("--boards", default=None, help="覆盖板块（逗号分隔；缺省取配置）")
    p.add_argument("--start", default=None, help="覆盖起点 YYYYMMDD（缺省取配置）")
    p.add_argument("--end", default=None, help="覆盖终点 YYYYMMDD（缺省取配置 / 最新已收盘日）")
    p.add_argument("--limit", type=int, default=0, help="只建前 N 个交易日（小样本调试）")
    p.add_argument("--allow-shrink", action="store_true", help="允许缩轴（小样本调试）")
    p.add_argument("--dry-run", action="store_true",
                   help="只打印解析出的参数与抓数计划，不联网、不写盘")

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
