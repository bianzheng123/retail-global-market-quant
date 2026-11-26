# -*- coding: utf-8 -*-
"""data.store.market_feed：行情/事件**数据装配**（财报线的唯一市场入口，只读本地 parquet/分片，不联网）。

2026-11-15 从 `equity_selection/earnings_event/market_data.py` 迁入数据层：本模块只做
「按 market 分派 → 读已落盘的数据集 → 装配成信号层要的宽表」，不含任何选股/择时语义。
调用方：`earnings_event/{s2_market_feed,event_run,daily,daily_data,attribution,wfo}.py`。

对外主入口：

  · `load_market(market, codes, start, end)` —— **唯一市场分派点**：
      `us`      → 美股后复权日线分片 + 财报事件表（`data/kline/us_daily` + `us_earnings/events`）
      `a_share` → A 股后复权日线分片 + 定期报告公告日事件表 + 涨跌停不可成交映射
                  （`data/kline/ashare_daily` + `data/fundamental/ashare_finance`）
    信号层 `signals.py` 只吃 `open/close` 宽表，本身与市场无关。

  · **候选池不在这里**（2026-11-11 起）：池由 `equity_candidates.build_pool()` 统一构建
    （字段解析 `equity_candidates.parse.candidate_fields`），策略侧只拿「某日成员名单」。本模块只用
    `pool.codes`（全期并集）预加载行情与事件。

  · 基准 / 停泊：**美股**走官方指数 `spx` 的日线收益（`index_returns` / `bench_returns_for`），
    原语成员表已于 2026-11-12 下线；**A 股**仍用板块原语（`park_returns`，成员表由调用方传入）。
    板块原语成员表本身要读池表并复用 `equity_candidates.resolve`（数据层不得 import 股票集合包），
    2026-11-15 起拆到策略侧 `equity_selection/earnings_event/primitives.py`。

⚠️ 必须写进结论的偏差（本模块只负责不制造额外偏差，不能消除它们）：

  1. **幸存者偏差（us / hk）**：`board_pools/us_all.parquet` / `hk_*.parquet` 是「当前时点单行快照」（只有一行、
     只有当前成员与当前市值），用它跑 2010 年起的历史，当年被剔除/退市的公司不在池内 →
     回测结果天然偏乐观；`topk` 按当前总市值截断还额外引入「市值前视」。
     **a_share 没有这两层偏差**：`board_pools/cn_*.parquet` 是**逐日成员集且含退市股**，
     池按 **t-1** 市值每日重算（见 `equity_candidates.build`）。
  2. **财报日历是事后快照（us）**：`eps_actual` / `revenue_*` 在当时尚未公布，**只能取日期与
     盘前/盘后标记**，绝不取财务数字做信号（本模块只读 `earn_date` / `pub_type` / `period_text`）。
  3. **`pub_type` 有约 28% 为 `REGULAR`/空**（富途未给盘前盘后标记）→ 统一归入 `unknown`，
     观察起点按「财报日次一交易日」保守处理，并在报告里单独分组统计。
     **a_share 全部归 `unknown`**：tushare 财报表只给公告日 `ann_date`、不给披露时刻，
     而 A 股定期报告绝大多数在收盘后/非交易时段披露 → 一律从次一交易日起观察（保守且正确）。
  4. **a_share 的 hfq 分片没有 `vol`**：后复权只保留 OHLC（无成交量/额），因此
     `strategy_equity_selection.para.confirm.vol_ratio_min > 0` 在 A 股下不可用（`spec.validate` 会直接报错，
     不做「看起来生效其实没生效」的静默降级）。
"""
import os
import time

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from data.store import paths as config

# 日线字段：本策略只用 open（成交价）与 close（信号/止损判定）
PRICE_FIELDS = ("open", "high", "low", "close", "vol")
# vol 用于「换手率代理」：美股源无 turnover_rate（全 NaN、缺流通股本），
# 用「成交量 / 20 日均量」作为等价代理（流通股短期不变时与换手率同比例）

# pub_type 归一：富途原始值 BEFORE（盘前）/ AFTER（盘后）/ REGULAR 或空（未知）
PUB_TYPE_MAP = {"BEFORE": "before", "AFTER": "after", "REGULAR": "unknown"}

# 已实现的市场（新增市场 = 在 load_market 加一个分支 + 补对应数据装配）
MARKETS = ("us", "a_share")

def load_market(market: str, codes: Any, start: str, end: str,
                fields: Sequence[str] = PRICE_FIELDS,
                extra_codes: Any = None, verbose: bool = True,
                basis: str = "hfq") -> Dict[str, Any]:
    """按市场装配回测输入，返回 `{"panels", "trade_days", "events", "market"[, "blocks"]}`。

    · `us`      → 后复权日线分片（`data/kline/us_daily`）+ 财报事件表（`config.US_EVENTS`）
    · `a_share` → 后复权日线分片（`data/kline/ashare_daily`，多一层 `blocks` 涨跌停映射）
                  + 定期报告**公告日**事件表（`data/fundamental/ashare_finance`）

    `extra_codes`：**只要行情、不要事件**的额外标的（停泊资产/基准指数的成员可能在池外）。
    它们只进宽表，事件表仍只按池内 `codes` 筛（不参与选股）。

    `blocks`：`{日: {"up": set, "down": set}}`（开盘封涨停=买不进 / 跌停=卖不出），
    只对 a_share 返回（美股无涨跌停，`Backtester` 传 None）。

    `basis`：价格口径，`"hfq"`（缺省，后复权）/ `"raw"`（不复权）。只有**不复权兜底**会传
    `"raw"`（见 `daily_data.load_market_with_fallback`：缺复权因子的票整列换 raw）。
    2026-11-12 前这里是个哑参数——`wide_store` 迁移后表名写死 `hfq_<field>`，导致兜底那次
    加载与首次完全等价、永远拿不到 `raw_close`。
    """
    market_name = str(market or "")
    load_codes = list(codes)
    if extra_codes:
        seen = set(load_codes)
        load_codes += [stock_code for stock_code in extra_codes if stock_code not in seen]
    if market_name == "us":
        panels, trade_days = load_panels(load_codes, start, end, fields=fields,
                                         verbose=verbose, market="us", basis=basis)
        events = load_events(codes, start, end, last_trade_day=trade_days[-1])
        return {"market": market_name, "panels": panels, "trade_days": trade_days, "events": events}
    if market_name == "a_share":
        panels, trade_days = load_panels(load_codes, start, end, fields=fields,
                                         verbose=verbose, market="cn", basis=basis)
        if "vol" in panels and not len(panels["vol"].columns):
            panels.pop("vol")            # hfq 目录无 vol（见模块 docstring 第 4 条）
        events = load_events_a_share(codes, start, end, last_trade_day=trade_days[-1])
        blocks = ashare_blocks(trade_days, codes, verbose=verbose)
        return {"market": market_name, "panels": panels, "trade_days": trade_days,
                "events": events, "blocks": blocks}
    raise SystemExit(f"[et-data] 未支持的市场 market={market_name!r}（已实现 {list(MARKETS)}）")


# --------------------------------------------------------------------------- #
# 三、行情宽表 / 财报事件（市场无关的纯装配件）
# --------------------------------------------------------------------------- #
def load_panels(codes: Any, start: str, end: str,
                fields: Sequence[str] = PRICE_FIELDS,
                verbose: bool = True, market: str = "us",
                basis: str = "hfq") -> Dict[str, pd.DataFrame]:
    """逐票读日线分片 → `{field: DataFrame(index=trade_date, columns=codes)}`。

    交易日 = 各票 `trade_date` 的并集（个别票缺日留 NaN）；
    某股某日 NaN ⇔ 停牌/无数据 ⇒ 回测侧按「不可成交」处理（与 A 股口径一致）。
    返回 `(panels, trade_days)`。

    `basis`：`"hfq"`（缺省，后复权 `hfq_<field>`）/ `"raw"`（不复权 `raw_<field>`）。
    `vol` / `amount` 两列**恒取 raw**（后复权目录本来就没有它们，见模块 docstring 第 4 条）。
    """
    # 行情唯一形态是分片（`data/kline/<market>_daily/<field>/`）：不逐票读 parquet。
    # 交易日轴 = **分片自身索引**（美股用美股日历，不能用 A 股 `trade_cal`）。
    from data.store import wide_store

    if basis not in ("hfq", "raw"):
        raise SystemExit(f"[et-data] basis={basis!r} 非法（只支持 hfq / raw）")
    panels = {}
    with wide_store.use_market(market):
        for field_name in fields:
            if basis == "raw":
                name = f"raw_{field_name}"
            else:
                name = f"raw_{field_name}" if field_name in ("vol", "amount") else f"hfq_{field_name}"
            if name not in wide_store.TABLES:
                continue
            panel_df = wide_store.load(name, None, codes)
            if panel_df is None or not len(panel_df):
                continue
            panel_df = panel_df.loc[[trade_date for trade_date in panel_df.index if str(start) <= str(trade_date) <= str(end)]]
            if len(panel_df):
                panels[field_name] = panel_df.astype("float64")
    if not panels:
        raise SystemExit(f"[et-data] 分片里没有 {market} 的日线（{list(fields)}）")
    trade_days = sorted({str(trade_date) for panel_df in panels.values() for trade_date in panel_df.index})
    if verbose:
        print(f"[et-data] 日线 {market}：{len(trade_days)} 个交易日 × {len(codes)} 只"
              f"（{trade_days[0]}~{trade_days[-1]}，分片）", flush=True)
    return panels, trade_days


def daily_returns(close_df: pd.DataFrame) -> pd.DataFrame:
    """收盘到收盘日收益（用于「池内等权买入持有」基准）。"""
    return close_df.astype("float64").pct_change()


def index_keys(market: str) -> Set[str]:
    """该市场可用的**官方指数** key（基准 / 停泊 / 择时对象；2026-11-12 起取代美股原语代理）。"""
    mkt = "cn" if str(market) == "a_share" else str(market or "")
    try:
        from benchmark import registry
    except Exception:                                   # noqa: BLE001 注册表不可用时不硬失败
        return set()
    return {k for k, index_entry in registry.INDEXES.items()
            if getattr(index_entry, "market", "") == mkt
            and getattr(index_entry, "family", "") == "official"}


def index_returns(key: str, trade_days: Sequence[str]
                  ) -> Tuple[Any, Dict[str, Any]]:
    """**官方指数**日收益 `{date: ret}`（收盘到收盘）+ meta —— 基准 / 停泊 / 择时对象共用。"""
    from benchmark import get as get_index

    index_entry = get_index(key)
    if index_entry is None:
        raise SystemExit(f"[et-data] 未知指数 {key!r}（可用 {sorted(index_keys('us'))}）")
    days = [str(trade_date) for trade_date in trade_days]
    if not days:
        raise SystemExit(f"[et-data] index_returns({key}) 需要非空 trade_days")
    rets = index_entry.returns(days, days[0], strict=False, allow_fetch=False)
    if not rets:
        raise SystemExit(f"[et-data] 指数 {key} 无可用日线：\n{index_entry.data_hint()}")
    return rets, {"index_basis": f"{index_entry.label}（官方指数日线，收盘到收盘）",
                  "n_members": None, "coverage": None}


def bench_keys(market: str, prim_df: Any = None) -> Set[str]:
    """该市场可引用的「第二类 key」= 官方指数 ∪（A 股的板块原语）。

    美股：只有官方指数（`spx`）——原语代理已删除；
    A 股：官方指数（hs300 等）+ 板块原语（`primitives.load_primitives()` 的 `cn_*`，由调用方注入）。
    """
    keys = set(index_keys(market))
    if prim_df is not None and len(prim_df):
        keys |= set(prim_df["index"].astype(str))
    return keys


def bench_returns_for(key: str, *, market: str,
                      trade_days: Sequence[str], prim_df: Any = None,
                      close_df: Any = None) -> Any:
    """**统一**取「基准 / 停泊 / 择时对象」日收益 → `(rets, meta)`。

    · key 命中官方指数 → `index_returns()`（美股 spx / A 股 hs300…）；
    · 否则走板块原语等权（A 股 `cn_main` / `cn_gem`，`park_returns()`）。
    """
    k = str(key or "")
    if not k:
        raise SystemExit("[et-data] bench_returns_for 需要非空 key（空 = 池内等权，由调用方处理）")
    if k in index_keys(market):
        return index_returns(k, trade_days)
    if prim_df is None:
        raise SystemExit(
            f"[et-data] {k!r} 不是 {market} 的官方指数，且没有板块原语表可算等权代理；"
            f"可用 {sorted(index_keys(market))}")
    return park_returns(prim_df, k, close_df, trade_days)


def bench_note(market: str, prim_df: Any = None) -> Dict[str, Any]:
    """基准 / 停泊可选项的人话说明（日志与结果文件用）。"""
    return {"index_keys": sorted(index_keys(market)),
            "primitive_keys": (sorted(set(prim_df["index"].astype(str)))
                               if prim_df is not None and len(prim_df) else [])}


def park_returns(prim_df: Any, prim_index: Any, close_df: Any,
                 trade_days: Sequence[str]) -> Dict[str, float]:
    """**原语等权指数**日收益 `{date: ret}` —— 停泊资产与基准线共用这一个实现。

    · 成员 = 原语成员表里 `index == prim_index` 的票 ∩ `close_df` 的列（缺行情的票自动跳过）；
    · 等权：每日对成员取 `pct_change()` 的均值（每日再平衡口径，与 `equal_weight_bench` 同义）；
    · 返回 `(ret, n_members, coverage)`：`coverage` 取自原语成员表的 `coverage` 列
      （`full` / `partial`，partial 表示该原语只落了与已合并池有交集的子集 → 报告须标注偏差）。

    ⚠️ 等权 ≠ 市值加权：这不是真指数（^GSPC / ^IXIC / SPY / QQQ），只是本地可算的代理。

    仅 **A 股板块原语**在用（美股已于 2026-11-12 改为官方指数 `spx`，见 `index_returns`）。
    2026-11-12：`benchmark.returns` 的原语算子已随美股原语族删除，本函数改为**自实现**
    （成员取交集 → 每日 `pct_change` 等权均值，与 `equal_weight_bench` 同口径）。
    """
    from benchmark.returns import equal_weight_close_returns

    sub = prim_df[prim_df["index"].astype(str) == str(prim_index)]
    names = [stock_code for stock_code in sorted(set(sub["ts_code"].astype(str))) if stock_code in close_df.columns]
    if not names:
        return {}, 0, None
    cov = set(sub["coverage"].astype(str)) if "coverage" in sub.columns else set()
    coverage = "partial" if "partial" in cov else "full"
    rets = equal_weight_close_returns(close_df[names], trade_days)
    return rets, len(names), coverage


def equal_weight_bench(close_df: Any,
                       trade_days: Sequence[str]) -> Dict[str, float]:
    """池内等权买入持有日收益 `{date: ret}`（每日等权再平衡口径，与 A 股池等权同义）。

    实现真身：`src/benchmark/returns.py::equal_weight_close_returns`。
    """
    from benchmark.returns import equal_weight_close_returns
    return equal_weight_close_returns(close_df, trade_days)


def load_events(codes: Any, start: str, end: str,
                last_trade_day: Any = None,
                path: Any = None) -> pd.DataFrame:
    """读财报事件表并裁剪：只留池内、回测区间内、**不含未来日期**的事件。

    返回 DataFrame（列见 `adapter.US_EARN_COLS`，另加归一后的 `pub_g` ∈ {before, after, unknown}）。
    去重口径：同一 `(ts_code, earn_date)` 只留一行（优先保留带盘前/盘后标记的）。
    """
    events_df = pd.read_parquet(path or config.US_EVENTS)
    if events_df.empty:
        raise SystemExit("[et-data] 财报事件表为空，请先跑 src/data/sources/futu/us_earnings.py")
    events_df = events_df.copy()
    events_df["ts_code"] = events_df["ts_code"].astype(str).str.upper()
    events_df["earn_date"] = events_df["earn_date"].astype(str).str.replace("-", "", regex=False).str[:8]
    events_df["pub_type"] = events_df["pub_type"].astype(str).str.upper().replace({"NAN": "", "NONE": ""})
    events_df["pub_g"] = events_df["pub_type"].map(PUB_TYPE_MAP).fillna("unknown")

    n0 = len(events_df)
    events_df = events_df[events_df["ts_code"].isin(set(codes))]
    events_df = events_df[(events_df["earn_date"] >= str(start)) & (events_df["earn_date"] <= str(end))]
    if last_trade_day:
        # 事件表含未来财报日（如 2027Q1）：回测只能用到最后交易日为止
        events_df = events_df[events_df["earn_date"] <= str(last_trade_day)]
    events_df = events_df.sort_values(["ts_code", "earn_date", "pub_g"])
    events_df = events_df.drop_duplicates(subset=["ts_code", "earn_date"], keep="first")
    events_df = events_df.sort_values(["earn_date", "ts_code"]).reset_index(drop=True)
    print(f"[et-data] 事件：原始 {n0} 行 → 可用 {len(events_df)} 行"
          f"（{events_df['ts_code'].nunique()} 只，{events_df['earn_date'].min()}~{events_df['earn_date'].max()}）"
          f"；pub_type 分布 {events_df['pub_g'].value_counts().to_dict()}", flush=True)
    return events_df


def load_events_a_share(codes: Any, start: str, end: str,
                        last_trade_day: Any = None, fin_dir: Any = None,
                        verbose: bool = True) -> pd.DataFrame:
    """A 股「定期报告公告日」事件表 —— **事件锚点 = 实际公告日 `ann_date`，不是报告期**。

    为什么必须用 `ann_date`：A 股年报滞后披露（如 2025 年报在 2026-04 才公布），
    用 `end_date`（报告期）当锚点等于把「两个月后的信息」提前到今天 → 前视偏差。

    口径（逐票读 `data/fundamental/ashare_finance/{ts_code}.parquet`）：
      · 四张报表（income/balance/cashflow/fina）全部扫，覆盖「只补了部分报表」的票；
      · 同一 `end_date` 若有多次公告（更正/重述/补充）→ 只取**首次披露日**（min ann_date）；
      · 同日披露多个报告期（年报 + 一季报，4 月底常见）→ 合并成**一个事件**（锚点是日期）；
      · `pub_g` 一律 `unknown`：tushare 不给披露时刻，A 股定期报告绝大多数收盘后/非交易时段
        披露 → `pub_type_policy.unknown=next_day` 使其从**次一交易日**起观察（保守且正确）。

    返回列：`ts_code / name / fiscal_year / financial_type / period_text / earn_date /
    pub_type / pub_g`（与美股事件表同构，`signals.find_breakouts` 无需区分市场）。
    """
    root = fin_dir or getattr(config, "FIN_DATA_DIR", None)
    if not root or not os.path.isdir(root):
        raise SystemExit(f"[et-data] A 股财报表目录不存在: {root}（config.FIN_DATA_DIR）")

    stock_list = {}
    try:
        from common.util.io import load_json
        sl = getattr(config, "STOCK_LIST", None)
        if sl and os.path.exists(sl):
            stock_list = load_json(sl, {}) or {}
    except Exception:  # noqa: BLE001  名字只是展示用，取不到不影响回测
        stock_list = {}

    rows, missing = [], []
    for code in codes:
        fp = os.path.join(root, f"{code}.parquet")
        if not os.path.exists(fp):
            missing.append(code)
            continue
        try:
            events_frame = pd.read_parquet(fp, columns=["__stmt__", "ann_date", "end_date"])
        except Exception as e:  # noqa: BLE001
            missing.append(f"{code}({e})")
            continue
        if events_frame.empty:
            missing.append(code)
            continue
        events_frame = events_frame[events_frame["__stmt__"].astype(str).isin(A_SHARE_STMTS)].copy()
        if events_frame.empty:
            missing.append(code)
            continue
        events_frame["ann_date"] = events_frame["ann_date"].astype(str).str.replace("-", "", regex=False).str[:8]
        events_frame["end_date"] = events_frame["end_date"].astype(str).str.replace("-", "", regex=False).str[:8]
        events_frame = events_frame[(events_frame["ann_date"].str.len() == 8) & (events_frame["end_date"].str.len() == 8)]
        if events_frame.empty:
            missing.append(code)
            continue
        # 同一报告期多次公告 → 首次披露日（更正/重述不算新事件）
        first = events_frame.groupby("end_date", as_index=False)["ann_date"].min()
        # 同日披露多个报告期 → 合并成一个事件
        merged = (first.groupby("ann_date")["end_date"]
                  .apply(lambda series: "+".join(sorted(set(series)))).reset_index())
        name = (stock_list.get(code) or {}).get("name") if isinstance(stock_list, dict) else None
        for event_row in merged.itertuples(index=False):
            rows.append({"ts_code": code, "name": name,
                         "fiscal_year": str(event_row.ann_date)[:4],
                         "financial_type": "", "period_text": event_row.end_date,
                         "earn_date": str(event_row.ann_date), "pub_type": "", "pub_g": "unknown"})
    if not rows:
        raise SystemExit(f"[et-data] A 股事件表为空：{root} 下没有任何可用公告日"
                         f"（池内 {len(codes)} 只，缺财报表 {len(missing)} 只）")
    events_df = pd.DataFrame(rows)
    n0 = len(events_df)
    events_df = events_df[(events_df["earn_date"] >= str(start)) & (events_df["earn_date"] <= str(end))]
    if last_trade_day:
        events_df = events_df[events_df["earn_date"] <= str(last_trade_day)]
    events_df = events_df.sort_values(["earn_date", "ts_code"]).reset_index(drop=True)
    if verbose:
        print(f"[et-data] A 股事件（定期报告公告日）：原始 {n0} 行 → 可用 {len(events_df)} 行"
              f"（{events_df['ts_code'].nunique()} 只，{events_df['earn_date'].min()}~{events_df['earn_date'].max()}）",
              flush=True)
        if missing:
            print(f"[et-data] ⚠️ {len(missing)} 只无财报表（无事件、永不交易）: {missing[:8]}"
                  f"{' ...' if len(missing) > 8 else ''}", flush=True)
    return events_df


def ashare_blocks(trade_days: Sequence[str], codes: Any,
                  raw_dir: Any = None,
                  verbose: bool = True) -> Dict[str, Any]:
    """A 股可成交性：`{日: {"up": set, "down": set}}`（开盘封涨停买不进 / 跌停卖不出）。

    直接复用 `validation.backtest.limits.build_limit_flags`（A 股判板口径唯一真身：按板块定涨跌幅、
    ST 5%、创业板 20%、新股无限制窗口），本模块不另写判板逻辑。
    **必须用不复权价**（`raw_open` / `raw_pre_close` 分片）—— hfq 价与涨跌停价不在同一坐标系。
    """
    from validation.backtest.limits import build_limit_flags

    # 2026-11-09：涨跌停价改读不复权分片（`build_limit_flags` 默认走 `wide_store`），
    # 按票目录已退役；`raw_dir` 仅为对账保留。
    t0 = time.time()
    blocks = build_limit_flags(trade_days, sorted(set(codes)), raw_dir=raw_dir, verbose=False)
    if verbose:
        n_up = sum(len(block_item.get("up") or ()) for block_item in blocks.values())
        n_dn = sum(len(block_item.get("down") or ()) for block_item in blocks.values())
        print(f"[et-data] 涨跌停映射：{len(blocks)} 日 / 封涨停 {n_up} 次 / 封跌停 {n_dn} 次"
              f"（{time.time() - t0:.1f}s，源 {root}）", flush=True)
    return blocks


__all__ = ["PRICE_FIELDS", "MARKETS",
           "A_SHARE_STMTS",
           "park_returns", "index_keys", "index_returns", "bench_keys", "bench_returns_for",
           "bench_note",
           "load_market",
           "load_panels", "daily_returns", "equal_weight_bench",
           "load_events", "load_events_a_share", "ashare_blocks"]
