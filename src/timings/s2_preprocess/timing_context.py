# -*- coding: utf-8 -*-
"""timings.context：择时上下文（数据装配 + 点-in-time 对齐 + 实时 bar 覆盖）。

**库模块**（无可执行入口）：被 `timings/factors/*` / `timings/s5_composite/signals.py` 与调用方
import，不在文档锚点扫描范围内（`scripts/smoke.py::_ANCHOR_SKIP`）。

择时信号在 t 日只能看到「t 日及之前已发布」的数据。宏观月/季数据有发布滞后，
本模块按 `MACRO_LAGS` 把「报告期」平移到「可见日」，再前向填充到交易日，避免前视。

**八类数据源**（与 `timings/factors/factor_registry.py` 的 `FactorSpec.needs` 一一对应）：

| needs | 取法 | 用途 |
|---|---|---|
| `open` / `high` / `low` / `close` / `vol` / `amount` | `ctx.col("<列名>")` → `pd.Series` | 量价 / 技术指标 / 波动 / 位置 / 量能类因子 |
| `nav` | `ctx.nav_series()` → `pd.Series` | 净值回撤类因子（`nav_dd`） |
| `macro` | `ctx.macro_value(ind, t)` | 宏观类因子（`macro_score` + 8 个状态因子 + 社融 2 个） |
| `breadth` | `ctx.breadth_value(col, t)` | 市场宽度类因子（涨跌家数 / 站上均线 / 新高新低）；2026-11-17 起同表还产出 `above_ma15`（扩散指数）/ `flow_breadth` / `main_net_ratio`（资金流两列），唯一消费方是独立择时档 `timings/three_stage/` |
| `crowding` | `ctx.crowding_value(col, t)` | 拥挤度类因子（成交集中度 / 小盘成交占比，2026-11-05） |
| `futures` | `ctx.futures_value(col, t)` | 股指期货基差类因子（IF/IC/IH/IM 年化贴水，2026-11-05） |
| `credit` | `ctx.credit_value(col, t)` | 信用利差与利率曲线类因子（AAA 中短票 − 国债 5Y；国债 1Y/10Y 与期限利差，2026-11-05） |
| `valuation` | `ctx.valuation_value(col, t)` | 指数估值类因子（PE / PB / 换手） |

跨指数相对量的入口是 `index_close(key)`（2026-11-17 新增）：返回**另一条**指数在本段交易日上的
收盘序列，供「大小盘风格开关」这类需要两个载体的规则使用。只支持官方宽基（有落盘 parquet），
自建池指数需通过构造参数 `index_closes=` 显式注入；同一 context 内每个 key 只读盘一次。

`bench_frames` 是基准量价的**唯一入口**：DataFrame（index=`YYYYMMDD`，
列含 close/high/low/vol/amount），由消费方 `equity_selection/multifactor/s6_backtest/benchmark.py`
从 `src/benchmark/` 装配后注入。
只给 `bench_close`（旧签名）时自动降级成「只有 close 列」的单列表——线上推理链路就是这么用的，
此时依赖 high/low/vol 的因子会**明确报错**（不静默返回错误数值）。

`live_bar`（2026-11-04 新增）是**当日尚未收盘**的一根 bar（富途快照），只允许覆盖
`trade_days[-1]` 这一天：`col()` 之后照常返回，因此所有量价因子（`live_compatible=True`）
在盘中也能算出当日值；日期不匹配直接报错，杜绝把未来数据混进历史。

宏观指标来源（data/macroeconomic/，由 src/data/sources/tushare/macro.py 产出）：
  - cn_m     月度，m0/m1/m2_yoy（次月中旬发布，保守 lag 45 自然日）
  - cn_cpi / cn_ppi  月度，cpi_yoy/cpi_mom/ppi_yoy/ppi_mom + 派生 scissors + **m1_ppi_gap**
                      （M1 同比 − PPI 同比 = 剩余流动性，2026-11-17 新增；两个同比同 lag，
                      直接相减已对齐序列，不新增 `MACRO_LAGS` 条目）
  - sf_month 月度，**社融**（`stk_endval` 存量 → `sf_yoy`；12 月滚动 `inc_month` → `sf_impulse`）
  - shibor   日度，on/1w/1m/3m/1y（次日可见，lag 1）
  - margin   日度，两融 rzye/rqye/rzrqye（次日可见，lag 1）

其他数据源（均"收盘后发布"，当日可用，无额外滞后）：
  - `breadth`   data/sentiment/breadth/breadth_daily.parquet（日频宽度）
  - `crowding`  data/sentiment/breadth/crowding_daily.parquet（成交集中度 / 小盘成交占比）
  - `futures`   data/futures/basis_daily.parquet（股指期货基差，**当月合约**，含年化列）
  - `credit`    data/credit/credit_spread.parquet（信用利差 + 国债 1Y/10Y 与期限利差，百分点）
  - `valuation` data/kline/ashare_daily_index_basic/{ts_code}.parquet（指数 PE/PB/换手）
"""
from __future__ import annotations

import datetime as dt
import os
from typing import Any, Iterable, Mapping, Sequence
from bisect import bisect_right

import numpy as np
import pandas as pd

from data.store import paths as config, wide_store
from common.util.io import load_any, load_json

#: 基准量价宽表的列（`data/kline/ashare_daily_index/*.parquet` 实际列的子集）
FRAME_COLUMNS = ("open", "high", "low", "close", "vol", "amount")

#: 宽度宽表里允许出现在 `breadth_value` 的列（其余列名一律报错，避免拼错静默取空）
BREADTH_COLUMNS = ("adv_dec_ratio", "above_ma20", "above_ma60", "new_high_low", "n_valid",
                   # 2026-11-06 微观结构四列（`fetch_breadth_daily` 全历史派生）
                   "limit_down_ratio", "limit_up_ratio", "turnover_median", "amount_ratio20",
                   # 2026-11-17 扩散指数 + 资金流两列（独立择时档 `timings/three_stage/` 专用：
                   # 研报「站上自身 MA15 家数占比」/「主力净流入为正家数占比」/「主力净买额占成交额比」）
                   "above_ma15", "flow_breadth", "main_net_ratio")

#: 估值宽表里允许的列（`tushare/index_valuation.py` 落盘的列名）
VALUATION_COLUMNS = ("pe", "pe_ttm", "pb", "turnover_rate")

#: 拥挤度宽表（`tushare/breadth_daily.py::build_crowding_daily` 落盘的列名）
#: 2026-11-05 扩列：`adv_dec_amount_diff`（涨跌成交额占比差，华泰技术维度口径）
CROWDING_COLUMNS = ("amount_top5pct_share", "smallcap_amount_share", "amount_hhi",
                    "adv_dec_amount_diff")
#: 期货基差宽表（`tushare/futures_basis.py::build_basis` 落盘的列名）
BASIS_COLUMNS = ("IF", "IC", "IH", "IM", "IF_ann", "IC_ann", "IH_ann", "IM_ann")
#: 期货会员净持仓宽表（`tushare/futures_holding.py` 落盘的列名，2026-11-05 新增）
FUT_HOLDING_COLUMNS = ("IF_net", "IC_net", "IH_net", "IM_net")
#: 信用利差 + 利率曲线宽表（`akshare/credit.py::build_spread` 落盘的列名）
#: 2026-11-05 扩列：`gov_1y` / `gov_10y` / `term_spread`（同一份中债曲线派生，零新增采集）；
#: `us_10y` / `cn_us_spread` 由 `akshare/us_treasury.py` 的美债合并进来
CREDIT_COLUMNS = ("aaa_5y", "gov_5y", "credit_spread",
                  "gov_1y", "gov_10y", "term_spread", "us_10y", "cn_us_spread")

# 各宏观指标的发布滞后（自然日，保守值；报告期 + lag 之后才对 t 日可见）
MACRO_LAGS = {
    "m0_yoy": 45,       # M0 同比：次月中旬发布
    "m1_yoy": 45,       # M1 同比：同上（活钱增速，领先指标）
    "m2_yoy": 45,       # M2 同比：同上（宽货币）
    "cpi_yoy": 45,      # CPI 同比（cn_cpi.parquet 的 nt_yoy）
    "cpi_mom": 45,      # CPI 环比（nt_mom）
    "ppi_yoy": 45,      # PPI 同比（cn_ppi.parquet 的 ppi_yoy）
    "ppi_mom": 45,      # PPI 环比（ppi_mom）
    "scissors": 45,     # PPI−CPI 剪刀差（两个同比相减，滞后取较大值）
    "shibor_3m": 1,     # Shibor：次日可见
    "margin_rzye": 1,   # 两融余额：次日可见
    # 2026-11-05 新增：融资买入额 / 两市成交额（资金面强度，华泰资金维度同口径）
    "margin_buy_ratio": 1,
    # 2026-11-09 新增：融资余额 ÷ 全市场流通市值（杠杆厚度；与 margin_rzye 同口径）
    "margin_intensity": 1,
    # 2026-11-05 新增：社融（信用维度）。与 M2/CPI/PPI 同口径（次月中旬发布，保守 45 天）
    "sf_yoy": 45,       # 社融存量同比
    "sf_impulse": 45,   # 社融增量脉冲（12 月滚动新增社融的同比）
}


def _month_minus(month: str, n: int) -> str:
    """'202609' 减 `n` 个月 -> '202509'（用于同比/12 月滚动）。"""
    period = pd.Period(str(month), freq="M") - int(n)
    return f"{period.year:04d}{period.month:02d}"


def _month_end(month: str) -> str:
    """'202609' -> '20260930'（当月最后一天）。"""
    year, month = int(month[:4]), int(month[4:6])
    nxt = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    return (nxt - dt.timedelta(days=1)).strftime("%Y%m%d")


def _shift(date_str: str, days: int) -> str:
    """'20260930' + days 天 -> 'YYYYMMDD'。"""
    moment = dt.datetime.strptime(date_str, "%Y%m%d")
    return (moment + dt.timedelta(days=days)).strftime("%Y%m%d")


def _ffill(series: dict, trade_days: list) -> dict:
    """series: {date: value}（日期升序）前向填充到 trade_days，返回 {trade_date: value}。

    每个交易日取「<= 该日」的最新已发布值；无任何已发布值则为 None。
    """
    dates = sorted(series)
    out = {}
    for trade_date in trade_days:
        i = bisect_right(dates, trade_date) - 1
        out[trade_date] = series[dates[i]] if i >= 0 else None
    return out


def _monthly_map(rows: Sequence[Mapping[str, Any]], field: str,
                 lag: int) -> dict[str, float]:
    """月度记录 → `{可见日: 值}`（`可见日 = 报告月末 + lag 自然日`）。

    行序无关（`data/macroeconomic/*.parquet` 按 month 倒序存放），`_ffill` 内部会排序；
    缺月份 / 缺值的行直接跳过（不填 0，避免把「没发布」当成「指标为 0」）。
    """
    out = {}
    for record in rows or []:
        month = record.get("month")
        value = record.get(field)
        if month and value is not None:
            out[_shift(_month_end(str(month)), int(lag))] = float(value)
    return out


#: 模块级原始记录缓存：{macro_dir: {"cn_m": [...], "shibor": [...], "margin": [...]}}。
#: 同一进程内多次构造 `TimingContext` 时三份 parquet 只读一次盘（回测网格每档都新建
#: context，实测每付 43~54 ms；2026-11-01 profile）。
#: **只缓存「原始行」，不缓存「对齐后的 {trade_date: value}」**——后者依赖各 context 的
#: `trade_days`，跨 context 复用会错位/前视。不做 mtime 失效：一次进程运行内数据文件不变。
_RAW_CACHE: dict = {}


def _load_raw(macro_dir: str) -> dict:
    """读五份宏观 parquet 的原始行（惰性、进程内只读一次；文件缺失时为空列表）。

    ⚠️ 两融余额 2026-10-29 从 `data/macroeconomic/` 挪到 `data/capital/`（资金面）：
    这里必须跟着 `config.CAPITAL_DIR` 走，否则 `margin_rzye` 恒为 None，
    `macro_liquidity` 会静默退化成「M2 + Shibor」两票（阈值 1 与 2 变得完全等价）。
    """
    raw = _RAW_CACHE.get(macro_dir)
    if raw is None:
        raw = {
            "cn_m": load_json(f"{macro_dir}/cn_m.parquet", []) or [],
            "cn_cpi": load_json(f"{macro_dir}/cn_cpi.parquet", []) or [],
            "cn_ppi": load_json(f"{macro_dir}/cn_ppi.parquet", []) or [],
            "shibor": load_json(f"{macro_dir}/shibor.parquet", []) or [],
            "margin": load_json(os.path.join(config.CAPITAL_DIR, "margin.parquet"), []) or [],
            "sf_month": load_json(f"{macro_dir}/sf_month.parquet", []) or [],
        }
        _RAW_CACHE[macro_dir] = raw
    return raw


#: 全市场流通市值合计缓存：{trade_date: 亿元}（进程内只读一次宽表）
_CIRC_MV_CACHE: dict = {}


def _circ_mv_total_yi() -> dict:
    """全市场（主板∪创业板∪其余板块）流通市值合计 → `{trade_date: 亿元}`。

    源：`data/kline/ashare_daily/mv_circ_mv`（宽表分片，日 × 股票，单位**万元**）。
    整表读一次后按日 `nan`-safe 求和（float64 累加，避免 5000 只相加的 float32 漂移），
    再 ÷1e4 换成亿元；进程内缓存，8 折 WFO 只读一次盘。

    它是 `margin_intensity`（融资余额 ÷ 流通市值，%）的分母：分子 `rzye` 单位是元，
    ÷1e8 也是亿元，两者相除后 ×100 即百分点。源表缺失返回空 dict
    （`margin_intensity` 退化为全 NaN → 覆盖率告警，不静默当成 0）。
    """
    cached = _CIRC_MV_CACHE.get("total")
    if cached is not None:
        return cached
    panel = wide_store.load("mv_circ_mv")
    out: dict = {}
    if panel is not None and len(panel):
        tot = np.nansum(panel.to_numpy(dtype="float32"), axis=1, dtype="float64")
        out = {str(trade_date): float(value) / 1e4 for trade_date, value in zip(panel.index, tot)
               if np.isfinite(value) and value > 0}
    _CIRC_MV_CACHE["total"] = out
    return out


#: 宽度宽表缓存：{path: {"adv_dec_ratio": {date: value}, …}}（进程内只读一次盘）
_BREADTH_CACHE: dict = {}

def _load_breadth(path: str) -> dict:
    """读日频宽度 parquet → `{列名: {trade_date: value}}`（文件缺失时为空 dict，不报错）。

    宽度是**可选**数据源：缺文件时因子返回全 NaN（仓位落 `default_pos`），
    不阻断择时链路——但缺文件本身要在 `check_needs` 阶段被拦下（见 `s2_preprocess/asset_series.py`）。
    """
    raw = _BREADTH_CACHE.get(path)
    if raw is None:
        rows = load_json(path, []) or []
        out: dict = {}
        for record in rows:
            day = str(record.get("trade_date") or record.get("date") or "")
            if not day:
                continue
            for key, value in record.items():
                if key in ("trade_date", "date") or value is None:
                    continue
                try:
                    out.setdefault(str(key), {})[day] = float(value)
                except (TypeError, ValueError):
                    continue
        _BREADTH_CACHE[path] = out
        raw = out
    return raw


#: 通用宽表缓存（拥挤度 / 期货基差 / 信用利差共用）：{path: {列名: {date: value}}}
_WIDE_CACHE: dict = {}


def _load_wide(path: str) -> dict:
    """读「`trade_date` + 数值列」宽表 → `{列名: {trade_date: value}}`（缺文件返回空 dict）。

    拥挤度 / 基差 / 信用利差三份文件结构相同（`save_any(DataFrame)` 落盘），因此共用一套读法：
    进程内只读一次盘，列名与日期都转 `str`，非数值/NaN 跳过。
    缺文件**不报错**（由 `s2_preprocess/asset_series.py::check_needs` 在开跑前拦下并给补数命令）。
    """
    cached = _WIDE_CACHE.get(path)
    if cached is not None:
        return cached
    out: dict = {}
    if path and os.path.exists(path):
        panel_df = load_any(path, as_frame=True)
        if panel_df is not None and len(panel_df):
            panel_df = panel_df.copy()
            if "trade_date" not in panel_df.columns:
                panel_df = panel_df.reset_index()
                panel_df.columns = ["trade_date"] + [str(code) for code in panel_df.columns[1:]]
            days = panel_df["trade_date"].astype(str)
            for col in panel_df.columns:
                if str(col) == "trade_date":
                    continue
                vals = pd.to_numeric(panel_df[col], errors="coerce")
                mapped = {str(trade_date): float(value) for trade_date, value in zip(days, vals) if pd.notna(value)}
                if mapped:
                    out[str(col)] = mapped
    _WIDE_CACHE[path] = out
    return out


#: 指数估值缓存：{路径: {列名: {date: value}}}（进程内只读一次盘）
_VALUATION_CACHE: dict = {}


def valuation_path(bench_key: str) -> str:
    """择时基准 → 指数估值文件路径（只对官方指数有效；自建指数/未知 key 返回空串）。"""
    key = str(bench_key or "").strip()
    if not key:
        return ""
    try:
        from benchmark import get as get_index
    except Exception:                                   # noqa: BLE001 - 独立使用 timings 时不强依赖 index
        return ""
    bench_index = get_index(key)
    if bench_index is None or getattr(bench_index.source, "kind", "") != "official_parquet":
        return ""
    # 港股（2026-11-18）：估值不在 `ashare_daily_index_basic`，而是 `hk_index_valuation/{key}.parquet`
    # （蛋卷 PE-TTM 周频；见 `data/sources/akshare/danjuan_pe.py`）。按 **key** 而不是 code 定位。
    if str(getattr(bench_index, "market", "") or "").strip().lower() == "hk":
        path = os.path.join(config.HK_INDEX_VALUATION_DIR, f"{bench_index.key}.parquet")
        return path if os.path.exists(path) else ""
    # 官方指数有多个候选代码（如 hs300 = 399300.SZ / 000300.SH），`path()` 只给第一个，
    # 而估值文件可能只落了其中一个 → 按「估值文件实际存在」优先挑，再退回第一个候选。
    cands = [str(code) for code in (getattr(bench_index.source, "candidates", ()) or ())]
    for code in cands:
        path = os.path.join(config.INDEX_BASIC_DIR, f"{code}.parquet")
        if os.path.exists(path):
            return path
    if cands:
        return os.path.join(config.INDEX_BASIC_DIR, f"{cands[0]}.parquet")
    code = os.path.basename(str(bench_index.path() or "")).replace(".parquet", "")
    return os.path.join(config.INDEX_BASIC_DIR, f"{code}.parquet") if code else ""


def load_valuation(path: str) -> dict:
    """读指数估值 parquet → `{列名: {date: value}}`（文件缺失时返回空 dict）。

    列集合只取 `VALUATION_COLUMNS`（PE / PE_TTM / PB / 换手率），其余列不暴露给因子层。
    """
    if not path:
        return {}
    cached = _VALUATION_CACHE.get(path)
    if cached is not None:
        return cached
    # A 股 `ashare_daily_index_basic` 用 records_list 编解码（`load_json` 直接拿到 list）；
    # 港股 `hk_index_valuation/*.parquet` 由 `save_any` 写 parquet，`load_json` 会返回 DataFrame
    # → 统一走 `load_any(as_frame=True)` 再转 records，两条来源共用同一段解析。
    if not os.path.exists(path):
        rows = []
    else:
        loaded = load_any(path, as_frame=True)
        if loaded is None:
            rows = []
        elif hasattr(loaded, "to_dict"):
            rows = loaded.to_dict("records")
        else:
            rows = list(loaded or [])
    out: dict = {}
    for record in rows:
        day = str(record.get("trade_date") or record.get("date") or "")
        if not day:
            continue
        for col in VALUATION_COLUMNS:
            value = record.get(col)
            if value is None:
                continue
            try:
                out.setdefault(col, {})[day] = float(value)
            except (TypeError, ValueError):
                continue
    _VALUATION_CACHE[path] = out
    return out


def _price_factor_names(cols: Iterable[str]) -> list[str]:
    """当前量价列下**可用**的因子名（按注册表动态算，杜绝文案写死后再漂移）。"""
    from timings.factors import FACTOR_REGISTRY
    from timings.factors.factor_registry import PRICE_NEEDS
    have = set(cols)
    return [n for n, spec in FACTOR_REGISTRY.items()
            if all(item in have for item in spec.needs) and all(item in PRICE_NEEDS for item in spec.needs)]


def _normalize_valuation(valuation: Mapping[str, Any] | None
                         ) -> dict[str, dict[str, float]]:
    """`{列名: {date: value}}` 归一（date/值转 str/float；None 值跳过）。"""
    out: dict = {}
    for key, series in dict(valuation or {}).items():
        clean = {}
        for day, value in dict(series or {}).items():
            if value is None:
                continue
            try:
                clean[str(day)] = float(value)
            except (TypeError, ValueError):
                continue
        if clean:
            out[str(key)] = clean
    return out


class TimingContext:
    """择时信号可见的全部只读上下文。

    **宏观惰性加载**（2026-11-01 性能优化）：构造时只记 `macro_dir`，首次
    `macro_value()` 才读盘并按 `MACRO_LAGS` 对齐到 `trade_days`（O(1) 查询）。
    双均线 / 回撤 / 波动率目标都不碰宏观，因此这些信号不再为用不到的宏观付 43~54 ms。
    原始 parquet 行有进程内缓存（`_RAW_CACHE`），对齐结果不缓存。

    bench_frames / bench_close / nav 由调用方注入（缺省为空 → 相关因子报「缺数据」）。
    所有查询只看「t 及之前」。
    """

    def __init__(self, trade_days: Sequence[str], macro_dir: str | None = None,
                 bench_close: Mapping[str, float] | None = None,
                 nav: Mapping[str, float] | None = None,
                 bench_frames: pd.DataFrame | None = None,
                 breadth_path: str | None = None,
                 valuation: Mapping[str, Any] | None = None,
                 live_bar: Mapping[str, Any] | None = None,
                 bench_key: str | None = None, crowding_path: str | None = None,
                 futures_path: str | None = None, credit_path: str | None = None,
                 holding_path: str | None = None,
                 crowding: Mapping[str, Any] | None = None,
                 futures: Mapping[str, Any] | None = None,
                 credit: Mapping[str, Any] | None = None,
                 holding: Mapping[str, Any] | None = None,
                 index_closes: Mapping[str, Any] | None = None) -> None:
        self.trade_days = [str(trade_date) for trade_date in trade_days]
        self.nav = {str(k): value for k, value in dict(nav).items()} if nav else {}
        # 量价：宽表优先（因子要 high/low/vol），只给 dict 时降级为「只有 close 列」
        frame = bench_frames
        if frame is None:
            close = dict(bench_close) if bench_close else {}
            frame = pd.DataFrame({"close": pd.Series(close, dtype="float64")})
        frame = pd.DataFrame(frame).sort_index()
        frame.index = frame.index.astype(str)
        for column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if live_bar:
            frame = self._apply_live_bar(frame, live_bar)
        self.bench_frames = frame
        # `ctx.bench_close` = {date: close}（收盘价的按日映射）
        self.bench_close = ({} if "close" not in frame.columns
                            else {str(k): float(value) for k, value in frame["close"].dropna().items()})
        self._macro_dir = macro_dir or config.MACRO_DIR
        self._macro = None                  # 惰性：首次 macro_value() 才加载
        self._breadth_path = str(breadth_path or config.BREADTH_DAILY)
        self._breadth = None                # 惰性：首次 breadth_value() 才加载
        # 2026-11-05：拥挤度 / 期货基差 / 期货会员持仓 / 信用利差各走独立落盘文件（理由见台账）
        self._crowding_path = str(crowding_path or config.CROWDING_DAILY)
        self._futures_path = str(futures_path or config.BASIS_DAILY)
        self._holding_path = str(holding_path or config.HOLDING_DAILY)
        self._credit_path = str(credit_path or config.CREDIT_SPREAD)
        # 显式注入（测试 / 上游已算好的场景）优先于读盘；结构与 valuation 相同：{列: {date: val}}
        self._crowding = _normalize_valuation(crowding) if crowding is not None else None
        self._futures = _normalize_valuation(futures) if futures is not None else None
        self._holding = _normalize_valuation(holding) if holding is not None else None
        self._credit = _normalize_valuation(credit) if credit is not None else None
        # 估值：显式传 dict 优先；否则按 `bench_key` 找官方指数的 index_dailybasic 文件。
        # 两条都不给 = 空（估值类因子全 NaN → 落 default_pos），不报错。
        self._valuation = (_normalize_valuation(valuation) if valuation is not None
                           else load_valuation(valuation_path(bench_key)))
        # 2026-11-17：跨指数收盘入口（`index_close`）。键 = 基准注册表 key，值 = {date: close} 或 Series。
        # 显式注入优先（单测 / 上游已装配）；未注入的 key 首次调用时惰性走 `benchmark.get().frames()`。
        self._index_closes: dict[str, Any] = dict(index_closes or {})

    # ------------------------------------------------------------------ #
    # 实时 bar（当日未收盘）
    # ------------------------------------------------------------------ #
    def _apply_live_bar(self, frame: pd.DataFrame,
                        live_bar: Mapping[str, Any] | None) -> pd.DataFrame:
        """把「当日未收盘 bar」覆盖/追加到量价宽表（只允许是最后一个交易日）。

        契约：`live_bar = {date, open, high, low, close, vol, amount}`，至少含 `close`。
        **日期必须等于 `trade_days[-1]`**，否则直接 `SystemExit`——这是防止把未来数据
        混进历史序列的唯一闸门（回测链路上调用方从不传 `live_bar`，因此行为与之前完全一致）。
        """
        bar = dict(live_bar or {})
        day = str(bar.get("date") or "")
        if not day:
            raise SystemExit(
                "[timings] live_bar 必须含 date（YYYYMMDD）；"
                "实时快照作废时请显式不传 live_bar，而不是传半个 bar")
        if not self.trade_days or day != self.trade_days[-1]:
            raise SystemExit(
                f"[timings] live_bar.date={day} 不等于最后一个交易日 "
                f"{self.trade_days[-1] if self.trade_days else '（空）'}："
                "实时 bar 只允许覆盖当日，禁止向历史中间插入")
        cols = [column for column in FRAME_COLUMNS if column in bar]
        if "close" not in cols:
            raise SystemExit("[timings] live_bar 至少要有 close（其余列可缺，缺列为 NaN）")
        for column in cols:
            try:
                frame.loc[day, column] = np.nan if bar[column] is None else float(bar[column])
            except (TypeError, ValueError):
                raise SystemExit(f"[timings] live_bar.{column}={bar[column]!r} 不是数值") from None
        return frame.sort_index()

    # ------------------------------------------------------------------ #
    # 宏观加载 + 点-in-time 对齐
    # ------------------------------------------------------------------ #
    def _load_macro(self, macro_dir: str) -> dict:
        """加载宏观指标并对齐到**本 context 的** trade_days，返回 {indicator: {trade_date: value}}。

        原始记录走 `_load_raw`（进程内只读一次盘）；对齐结果每次都重算，因为 `trade_days` 不同。
        """
        raw = _load_raw(macro_dir)
        out = {}

        # 月度：cn_m -> m0_yoy / m1_yoy / m2_yoy（报告期 = month，可见日 = 月末 + lag）
        for ind in ("m0_yoy", "m1_yoy", "m2_yoy"):
            out[ind] = _ffill(_monthly_map(raw["cn_m"], ind, MACRO_LAGS[ind]), self.trade_days)

        # 月度：cn_cpi（列 nt_yoy / nt_mom）、cn_ppi（列 ppi_yoy / ppi_mom）
        cpi_yoy = _monthly_map(raw["cn_cpi"], "nt_yoy", MACRO_LAGS["cpi_yoy"])
        ppi_yoy = _monthly_map(raw["cn_ppi"], "ppi_yoy", MACRO_LAGS["ppi_yoy"])
        out["cpi_yoy"] = _ffill(cpi_yoy, self.trade_days)
        out["cpi_mom"] = _ffill(_monthly_map(raw["cn_cpi"], "nt_mom", MACRO_LAGS["cpi_mom"]),
                                self.trade_days)
        out["ppi_yoy"] = _ffill(ppi_yoy, self.trade_days)
        out["ppi_mom"] = _ffill(_monthly_map(raw["cn_ppi"], "ppi_mom", MACRO_LAGS["ppi_mom"]),
                                self.trade_days)
        # 派生：PPI−CPI 剪刀差（两个同比同月同 lag，交集日期直接相减）
        out["scissors"] = _ffill(
            {trade_date: ppi_yoy[trade_date] - cpi_yoy[trade_date] for trade_date in set(ppi_yoy) & set(cpi_yoy)},
            self.trade_days)
        # 派生：M1−PPI 剩余流动性（2026-11-17 新增；两个同比同 lag 45 天，交集日期直接相减）
        #   「宽货币已投放、但价格尚未起来」时剩余流动性最充裕 → 资金外溢到小盘。
        #   两边都是**已对齐到本 context trade_days 的可见值**，因此这里不再单独取 lag。
        m1_yoy = out["m1_yoy"]
        out["m1_ppi_gap"] = _ffill(
            {trade_date: m1_yoy[trade_date] - ppi_yoy[trade_date]
             for trade_date in set(m1_yoy) & set(ppi_yoy)
             if m1_yoy[trade_date] is not None and ppi_yoy[trade_date] is not None},
            self.trade_days)

        # 日度：shibor -> 3m
        s3 = {_shift(str(record["date"]), MACRO_LAGS["shibor_3m"]): float(record["3m"])
              for record in raw["shibor"] if record.get("date") and record.get("3m") is not None}
        out["shibor_3m"] = _ffill(s3, self.trade_days)

        # 日度：margin -> rzye（融资余额）
        mr = {_shift(str(record["date"]), MACRO_LAGS["margin_rzye"]): float(record["rzye"])
              for record in raw["margin"] if record.get("date") and record.get("rzye") is not None}
        out["margin_rzye"] = _ffill(mr, self.trade_days)

        # 日度：margin -> rzmre_ratio（融资买入额 / 两市成交额，2026-11-05 新增）
        mbr = {_shift(str(record["date"]), MACRO_LAGS["margin_buy_ratio"]): float(record["rzmre_ratio"])
               for record in raw["margin"] if record.get("date") and record.get("rzmre_ratio") is not None}
        out["margin_buy_ratio"] = _ffill(mbr, self.trade_days)

        # 日度：融资余额 ÷ 全市场流通市值（杠杆厚度，2026-11-09 新增）
        #   分子 rzye 是元 → ÷1e8 = 亿元；分母 `_circ_mv_total_yi()` 已是亿元；比值 ×100 = %
        #   两类数据断点在这里硬拦（缺一即分位反转）：
        #   ① 单位错配：比值必须落在 (0, 10)%（历史区间 1.5%~5.5%，留 2 倍余量）；
        #   ② 单日跳变 >40%：`margin.parquet` 末端有 20261023 腰斩行（2.419e12 → 1.237e12），
        #      无公告面解释，判为数据断点、跳过该日（前向填充沿用上一日），并打印告警。
        circ = _circ_mv_total_yi()
        mg = sorted(((str(record["date"]), float(record["rzye"])) for record in raw["margin"]
                     if record.get("date") and record.get("rzye") is not None), key=lambda pair_name: pair_name[0])
        mi: dict = {}
        for i, (day, value) in enumerate(mg):
            prev_v = mg[i - 1][1] if i else None
            next_v = mg[i + 1][1] if i + 1 < len(mg) else None
            # 单点断点：与前后一日都偏离 >40%（末行没有「后一日」，只看前一日）
            bad = prev_v is not None and abs(value / prev_v - 1.0) > 0.40 and (
                (next_v is not None and abs(value / next_v - 1.0) > 0.40) or next_v is None)
            if bad:
                print(f"[timings] ⚠️ 两融余额 {day} 单日跳变 {value / prev_v - 1.0:+.1%}"
                      f"（{prev_v:.4g} → {value:.4g}），判为单点数据断点，跳过该日", flush=True)
                continue
            mv_yi = circ.get(day)
            if not mv_yi:
                continue
            ratio = value / 1e8 / mv_yi * 100.0
            if not (0.0 < ratio < 10.0):
                raise SystemExit(
                    f"[timings] margin_intensity 单位错配：{day} rzye={value:.4g} 元 / "
                    f"流通市值={mv_yi:.4g} 亿元 → {ratio:.4g}%，越出 (0,10)%。\n"
                    f"  查 `data/capital/margin.parquet::rzye`（元）与 "
                    f"`mv_circ_mv`（万元）的单位口径；重跑 `python scripts/fetch.py macro`")
            mi[_shift(day, MACRO_LAGS["margin_intensity"])] = ratio
        out["margin_intensity"] = _ffill(mi, self.trade_days)

        # 月度：社融（2026-11-05 新增，信用维度）
        #   sf_yoy     = 存量（stk_endval）的 12 个月同比
        #   sf_impulse = 12 月滚动新增社融（inc_month 求和）的同比 —— 「信贷脉冲」的月度近似
        sf_rows = raw["sf_month"]
        stk = {str(record["month"]): float(record["stk_endval"])
               for record in sf_rows if record.get("month") and record.get("stk_endval") is not None}
        sf_yoy = {}
        for month, value in stk.items():
            pm = _month_minus(month, 12)
            if pm in stk and stk[pm] > 0:
                sf_yoy[month] = value / stk[pm] - 1.0
        out["sf_yoy"] = _ffill(
            {_shift(_month_end(month), MACRO_LAGS["sf_yoy"]): value for month, value in sf_yoy.items()},
            self.trade_days)
        inc = {str(record["month"]): float(record["inc_month"])
               for record in sf_rows if record.get("month") and record.get("inc_month") is not None}
        roll = {}
        for month in sorted(inc):
            ms = [_month_minus(month, k) for k in range(12)]
            if all(factor in inc for factor in ms):
                roll[month] = float(sum(inc[factor] for factor in ms))
        sf_imp = {}
        for month, value in roll.items():
            pm = _month_minus(month, 12)
            if pm in roll and abs(roll[pm]) > 0:
                sf_imp[month] = value / abs(roll[pm]) - 1.0
        out["sf_impulse"] = _ffill(
            {_shift(_month_end(month), MACRO_LAGS["sf_impulse"]): value for month, value in sf_imp.items()},
            self.trade_days)
        return out

    def _ensure_macro(self) -> dict:
        """首次需要宏观时才加载（惰性）；之后复用本 context 的对齐结果。"""
        if self._macro is None:
            self._macro = self._load_macro(self._macro_dir)
        return self._macro

    # ------------------------------------------------------------------ #
    # 查询接口（仅 t 及之前）
    # ------------------------------------------------------------------ #
    def macro_value(self, indicator: str, trade_date: str) -> float | None:
        """t 日可见的宏观指标值；指标未加载或 t 前无发布值返回 None（首次调用触发加载）。"""
        return self._ensure_macro().get(indicator, {}).get(trade_date)

    def _ensure_breadth(self) -> dict:
        """首次需要宽度时才读盘（之后复用本 context 的映射）。"""
        if self._breadth is None:
            self._breadth = _load_breadth(self._breadth_path)
        return self._breadth

    def breadth_value(self, column: str, trade_date: str) -> float | None:
        """t 日的日频市场宽度指标；列名未知或当日无数据返回 None。

        列名必须在 `BREADTH_COLUMNS` 里（拼错直接报错；否则会静默返回全 NaN，
        表现为「因子莫名全 NaN → 仓位永远 default_pos」，排查成本极高）。
        """
        key = str(column)
        if key not in BREADTH_COLUMNS:
            raise SystemExit(
                f"[timings] 未知宽度指标 {column!r}；只允许 {list(BREADTH_COLUMNS)}"
                f"（数据源 {self._breadth_path}）")
        return self._ensure_breadth().get(key, {}).get(str(trade_date))

    def crowding_value(self, column: str, trade_date: str) -> float | None:
        """t 日的拥挤度指标（成交集中度 / 小盘成交占比 / 赫芬达尔）；列名未知报错。

        数据源 `data/sentiment/breadth/crowding_daily.parquet`（本地派生，全历史）。
        """
        key = str(column)
        if key not in CROWDING_COLUMNS:
            raise SystemExit(
                f"[timings] 未知拥挤度指标 {column!r}；只允许 {list(CROWDING_COLUMNS)}"
                f"（数据源 {self._crowding_path}）")
        table = self._crowding if self._crowding is not None else _load_wide(self._crowding_path)
        return table.get(key, {}).get(str(trade_date))

    def futures_value(self, column: str, trade_date: str) -> float | None:
        """t 日的股指期货指标（基差 `IM_ann` 或会员净持仓 `IF_net`）；列名未知报错。

        两张表按列名分派（2026-11-05 起同一个 `futures` 通道承载两类数据）：

        * `BASIS_COLUMNS` → `data/futures/basis_daily.parquet`（当月合约 vs 现货，含年化列）；
        * `FUT_HOLDING_COLUMNS` → `data/futures/holding_daily.parquet`（前 20 名会员净持仓占比）。

        复用同一个通道而不是新造 `NEEDS` 词：两者都是「股指期货的当日快照」，语义同源。
        """
        key = str(column)
        if key in BASIS_COLUMNS:
            table = self._futures if self._futures is not None else _load_wide(self._futures_path)
        elif key in FUT_HOLDING_COLUMNS:
            table = self._holding if self._holding is not None else _load_wide(self._holding_path)
        else:
            raise SystemExit(
                f"[timings] 未知期货指标 {column!r}；基差只允许 {list(BASIS_COLUMNS)}，"
                f"会员持仓只允许 {list(FUT_HOLDING_COLUMNS)}"
                f"（数据源 {self._futures_path} / {self._holding_path}）")
        return table.get(key, {}).get(str(trade_date))

    def credit_value(self, column: str, trade_date: str) -> float | None:
        """t 日的信用利差指标（`credit_spread` / `aaa_5y` / `gov_5y`）；列名未知报错。

        数据源 `data/credit/credit_spread.parquet`（单位百分点）。
        """
        key = str(column)
        if key not in CREDIT_COLUMNS:
            raise SystemExit(
                f"[timings] 未知信用利差指标 {column!r}；只允许 {list(CREDIT_COLUMNS)}"
                f"（数据源 {self._credit_path}）")
        table = self._credit if self._credit is not None else _load_wide(self._credit_path)
        return table.get(key, {}).get(str(trade_date))

    def valuation_value(self, column: str, trade_date: str) -> float | None:
        """t 日的指数估值指标（PE / PB / 换手率）；未装配或无数据返回 None。"""
        key = str(column)
        if key not in VALUATION_COLUMNS:
            raise SystemExit(
                f"[timings] 未知估值指标 {column!r}；只允许 {list(VALUATION_COLUMNS)}"
                "（数据源 data/kline/ashare_daily_index_basic/{ts_code}.parquet）")
        return self._valuation.get(key, {}).get(str(trade_date))

    def valuation_series(self, column: str) -> pd.Series:
        """整列指数估值 → **原始观测序列**（index = 观测日，升序，未对齐交易日）。

        给 `signal: expr` 的 `pe_pct` 原语用：分位必须在**原始观测**上算。
        为什么不能先 reindex 到交易日：港股 PE-TTM 是**周频（每周一）**，其中约 6% 的观测落在
        港市休市日（非交易日）——按交易日 reindex 会把这些观测**整条丢掉**（实测 HSI 517 → 486 点），
        5 年窗因此永远凑不满 `min_obs=250`，分位全 NaN、仓位恒为 0。对齐由 `pe_pct` 内部用
        as-of 前向填充完成（与研究侧 `align_asof` 同一口径）。

        与 `valuation_value` 共用同一份 `_valuation`（`load_valuation` 的产物）；未装配时返回空 Series。
        """
        key = str(column)
        if key not in VALUATION_COLUMNS:
            raise SystemExit(
                f"[timings] 未知估值指标 {column!r}；只允许 {list(VALUATION_COLUMNS)}")
        mapping = self._valuation.get(key, {})
        if not mapping:
            return pd.Series(dtype="float64")
        items = sorted((str(day), float(value)) for day, value in mapping.items()
                       if value is not None)
        dates = [day for day, _ in items]
        values = [value for _, value in items]
        return pd.Series(values, index=pd.Index(dates), dtype="float64")

    def index_close(self, key: str) -> pd.Series:
        """另一条指数的收盘序列（index = 本 context 的交易日），供「跨指数相对量」使用。

        为什么需要它：大小盘风格开关（研报 p21）要比「大盘相对小盘过去 20 日收益差」，
        小端是载体自身（`ctx.col("close")`），大端是**另一条**指数，原 context 没有入口。

        取数优先级
        ----------
        ① 构造注入 `index_closes={key: {date: close}}`（或 `{key: Series}`）——单测与上游已装配；
        ② 未注入时惰性走 `benchmark.get(key).frames()`，**只支持官方宽基**
           （`hs300` / `zz500` / `zz1000` / `zz2000` / `spx`，它们有落盘 parquet）；
           自建池指数（`smallFreeCapLiq` / `smallCap` 等）要 `IndexContext` 装配，本入口显式拒绝并说明原因。

        缓存：同一 context 内每个 key 只读盘一次（多折回测共用一次）。
        输出：`pd.Series`（float64，reindex 到 `trade_days`；缺失日 NaN，不填 0）。
        """
        name = str(key or "").strip()
        if not name:
            raise SystemExit("[timings] index_close 缺指数 key（取值见 benchmark.registry.timing_bench_choices）")
        cached = self._index_closes.get(name)
        if isinstance(cached, pd.Series):
            series = cached
        elif isinstance(cached, Mapping):
            series = pd.Series(dict(cached), dtype="float64")
        elif cached is not None:
            raise SystemExit(
                f"[timings] index_closes[{name!r}] 类型不可识别：{type(cached).__name__}"
                "（只接受 {date: close} 映射或 pandas.Series）")
        else:
            series = self._load_index_close(name)
            self._index_closes[name] = series
        series = pd.to_numeric(series, errors="coerce").astype("float64")
        series.index = [str(trade_date) for trade_date in series.index]
        return series.reindex(pd.Index(self.trade_days))

    def _load_index_close(self, key: str) -> pd.Series:
        """从基准注册表读官方宽基收盘（惰性 import `benchmark`，避免包级循环依赖）。"""
        from benchmark import TIMING_BENCHES, get as get_benchmark

        index_obj = get_benchmark(key)
        if index_obj is None:
            raise SystemExit(f"[timings] 未知指数 {key!r}（可选 {sorted(TIMING_BENCHES)}）")
        kind = str(getattr(getattr(index_obj, "source", None), "kind", ""))
        if kind != "official_parquet":
            raise SystemExit(
                f"[timings] index_close({key!r}) 只支持官方宽基（有的落盘 parquet：hs300 / zz500 / "
                f"zz1000 / zz2000 / spx）；该指数 kind={kind!r}，需要 IndexContext 装配成分收益，"
                "请显式通过 `index_closes=` 注入已算好的收盘序列。")
        frames = index_obj.frames(None, strict=True)
        if frames is None or not len(frames) or "close" not in frames.columns:
            raise SystemExit(f"[timings] index_close({key!r}) 读不到收盘序列：{index_obj.data_hint()}")
        return frames["close"].astype("float64")

    def col(self, name: str) -> pd.Series:
        """基准量价的一列（`close` / `high` / `low` / `open` / `vol` / `amount`），index=交易日。

        缺列**直接报错**（不静默返回全 NaN）：依赖 high/low 的因子在「只注入了 close」的
        链路上会算出无意义的值，宁可让配置当场失败。线上推理链路（`predict`）只装配 close，
        因此那里只能用 `needs ⊆ {close}` 的因子。
        """
        if name in self.bench_frames.columns:
            return self.bench_frames[name].astype("float64")
        have = [column for column in self.bench_frames.columns if column in FRAME_COLUMNS]
        raise SystemExit(
            f"[timings] 择时因子需要基准的 {name!r} 列，但当前只装配了 {have or '（空）'}。\n"
            f"  官方宽基（hs300/zz500/zz1000/zz2000）：走 `src/benchmark/` 的指数日线（含 OHLCV），"
            f"检查 `backtest.timing_bench` 指向的指数文件是否完整；\n"
            f"  自建指数（smallFreeCapLiq/smallcap/*_etf）：默认 close-only，**要六列需在 ctx.panels 注入"
            f"全市场量价宽表**（`data.store.wide_store.ohlcv_panels()`，选股侧 s7 与 timings "
            f"在择时对象是自建指数时会自动装载；手写调用时别漏）；\n"
            f"  当前列下可用的量价因子：{_price_factor_names(have) or '（无）'}；\n"
            f"  线上推理：`predict` 只装配 close（+ 可选当日快照 bar），同样只能用上述因子")

    def nav_series(self) -> pd.Series:
        """组合（或基准 proxy）净值序列 `pd.Series`（index=交易日，升序）；无净值返回空序列。"""
        if not self.nav:
            return pd.Series(dtype="float64")
        series = pd.Series(self.nav, dtype="float64").sort_index()
        series.index = series.index.astype(str)
        return series

    def bench_close_upto(self, trade_date: str) -> dict:
        """截至 t 的基准收盘价序列 {date: close}（升序）。"""
        return {day: value for day, value in sorted(self.bench_close.items())
                if day <= trade_date}

    def nav_upto(self, trade_date: str) -> dict:
        """截至 t 的组合净值序列 {date: nav}（升序）。"""
        return {day: value for day, value in sorted(self.nav.items())
                if day <= trade_date}
