# -*- coding: utf-8 -*-
"""benchmark.returns：基准日收益的**算子**（纯计算，无 IO、不读盘）。

数据获取归 `benchmark/data_source.py`（声明）与各族 `fetch.py`（补数），本模块只做「给定数据 → 日收益」：
  · `close_to_close`               官方指数：收盘到收盘（`c/prev-1`，缺值记 0）
  · `equal_weight_pool_returns`    A 股池：每日成分等权（日频再平衡）——**唯一实现，向量化**
  · `equal_weight_pool_etf_returns` 给定持仓名单的**模拟 ETF**：周调仓 + 单边成本 × 双边换手
    （名单从哪来由建池侧决定：`smallFreeCapLiqEtf` = 指数成分内流通市值最小的 top_n，见 `benchmark/custom/members.py`）
  · `equal_weight_close_returns`   收盘价宽表等权（「池内等权 / 停泊资产」口径，美股财报线在用）

2026-11-12 用户决议：**删除美股原语等权代理**（`primitive_members` / `primitive_returns` /
`primitive_meta` / `compute_primitive`），benchmark 只剩官方指数与自建指数两类。

## 数值口径（必须与迁移前逐日一致）

`equal_weight_pool_returns` 的语义完全照抄旧 `src/validation/backtest/benchmark.py::build_pool_index_ret`（该文件已删）：
成分先按 `c in ret_panel.columns` 过滤（缺失行情自动跳过）、`dropna` 后取均值、全空记 0.0、
返回 Python `float`。旧逐日循环原样保留为 `_equal_weight_reference`，供 `test/benchmark/test_registry.py` 逐日比对。

## 性能（红线 9：本案是热路径）

旧实现是「逐交易日 + `.loc[t, codes]` 标签查找 + `dropna().mean()`」的 Python 循环，被
`s6_backtest/run_backtest.py`（每个基准一次）与 `s3_single_filter/panel_io.py::_load_pool_nav`
（四步筛选的稳定性 regime 划分）反复调用。新实现：
  1. 列位置映射只建一次，消灭逐日标签查找；
  2. 成分**完全相同**的日期归为一组（月频池约 240 组、日频池约 4000 组），每组一次向量化均值；
  3. 按 `DAY_CHUNK=256` 分块，避免 T×N 的 float64 中间副本；
  4. 累加 dtype 与面板一致（面板是 float32 就按 float32 累加），保持与 pandas `mean()` 同精度。

实测（本机，2026-11-02，`data/cache/factors/_shared/ret_panel.parquet`，4083 交易日）：
  自建微盘500（日频 500 只）：旧逐日循环 **8.26 s** → 新向量化 **0.16 s**（≈50×），max|Δ| = 0.0；
  万得微盘400（月频 400 只）：旧 **6.43 s** → 新 **0.17 s**，max|Δ| = 2.8e-17（float32 归约舍入）。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common.util import params

#: 向量化分块大小（行数）。块内 float64 中间量 = 256 × N × 8B，N=500 时约 1 MB
DAY_CHUNK = 256


# =========================================================================== #
# 一、A 股池等权（唯一实现：向量化 + 参考实现）
# =========================================================================== #
def _equal_weight_reference(pools: Mapping[str, Sequence[str]],
                            ret_panel: pd.DataFrame,
                            trade_days: Sequence[str],
                            start_c: str) -> Dict[str, float]:
    """旧逐日循环实现（`backtest.benchmark.build_pool_index_ret` 原样保留）。

    只用于 `test/benchmark/test_registry.py` 的数值等价比对与异常兜底，**不要在新代码里调用**。
    """
    daily_returns = {}
    for trade_date in trade_days:
        if trade_date < start_c:
            continue
        codes = [code for code in pools.get(trade_date, []) if code in ret_panel.columns]
        rs = ret_panel.loc[trade_date, codes].dropna()
        daily_returns[trade_date] = float(rs.mean()) if len(rs) else 0.0
    return daily_returns


def equal_weight_pool_returns(pools: Mapping[str, Sequence[str]],
                              ret_panel: pd.DataFrame,
                              trade_days: Sequence[str],
                              start_c: str) -> Dict[str, float]:
    """池等权日收益 `{date: ret}`（每日成分等权、日频再平衡）。

    `pools`：`{YYYYMMDD: [ts_code, ...]}`；`ret_panel`：日期 × 股票的日收益宽表。
    与 `_equal_weight_reference` 数值等价（`test/benchmark/test_registry.py` 逐日断言）。
    """
    days = [trade_date for trade_date in trade_days if trade_date >= start_c]
    if not days:
        return {}
    if ret_panel is None or len(ret_panel.columns) == 0:
        return {trade_date: 0.0 for trade_date in days}

    row_of = {trade_date: i for i, trade_date in enumerate(ret_panel.index)}
    if any(trade_date not in row_of for trade_date in days):
        # 面板缺行时回退参考实现（旧行为是 `.loc[t]` 抛 KeyError / 取到 NaN，这里保持原样）
        return _equal_weight_reference(pools, ret_panel, trade_days, start_c)

    col_of = {code: j for j, code in enumerate(ret_panel.columns)}
    values = ret_panel.to_numpy(copy=False)
    if values.dtype.kind != "f":                     # 非浮点（极端情况）统一转 float64
        values = values.astype("float64")
    dtype = values.dtype

    # 成分完全相同的日期归一组：同一组共用一份列位置索引
    groups: Dict[tuple, list] = {}
    for trade_date in days:
        key = tuple(col_of[code] for code in pools.get(trade_date, ()) if code in col_of)
        groups.setdefault(key, []).append(trade_date)

    out: Dict[str, float] = {}
    zero = dtype.type(0)
    for key, group_days in groups.items():
        if not key:
            for trade_date in group_days:
                out[trade_date] = 0.0
            continue
        pos = np.fromiter(key, dtype=np.int64, count=len(key))
        for i in range(0, len(group_days), DAY_CHUNK):
            chunk = group_days[i:i + DAY_CHUNK]
            ridx = np.fromiter((row_of[trade_date] for trade_date in chunk), dtype=np.int64, count=len(chunk))
            value_matrix = values[np.ix_(ridx, pos)]
            nan = np.isnan(value_matrix)
            valid_count = value_matrix.shape[1] - np.count_nonzero(nan, axis=1)
            filled = value_matrix.copy()
            filled[nan] = zero
            total = np.add.reduce(filled, axis=1, dtype=dtype)
            mean = np.zeros(len(chunk), dtype="float64")
            np.divide(total, valid_count, out=mean, where=valid_count > 0)
            mean = mean.astype(dtype)
            for trade_date, mean_value in zip(chunk, mean.tolist()):
                out[trade_date] = float(mean_value)
    return out


#: 代理量价的列顺序（与 `timings.s2_preprocess.timing_context.FRAME_COLUMNS` 对齐）
OHLCV_COLUMNS: Tuple[str, ...] = ("open", "high", "low", "close", "vol", "amount")
#: 成交量额类列（成分**求和**；其余价格列取**等权均值**）
VOLUME_COLUMNS: Tuple[str, ...] = ("vol", "amount")


def _aggregate_panel(pools: Mapping[str, Sequence[str]],
                     days: Sequence[str], panel: pd.DataFrame,
                     how: str = "mean", *,
                     chunk: int = DAY_CHUNK) -> pd.Series:
    """单张「日期 × 股票」宽表按当日成分归约 → `Series(index=days)`。

    `how="mean"` → 等权均值（nan 跳过，与 `equal_weight_pool_returns` 同口径）；
    `how="sum"`  → 求和（成交量额）；**当日成分全缺 → NaN**（不填 0，避免伪造平盘量）。
    缺行的交易日（宽表未覆盖）同样保留 NaN。
    """
    days = [str(trade_date) for trade_date in days]
    if panel is None or len(panel) == 0:
        return pd.Series(np.nan, index=pd.Index(days), dtype="float64")
    row_of = {str(trade_date): i for i, trade_date in enumerate(panel.index)}
    col_of = {str(code): j for j, code in enumerate(panel.columns)}
    values = panel.to_numpy(copy=False)
    if values.dtype.kind != "f":
        values = values.astype("float64")

    pos_of = {trade_date: i for i, trade_date in enumerate(days)}
    out = np.full(len(days), np.nan, dtype="float64")
    groups: Dict[tuple, list] = {}
    for trade_date in days:
        if trade_date not in row_of:
            continue
        key = tuple(col_of[code] for code in pools.get(trade_date, ()) if code in col_of)
        groups.setdefault(key, []).append(trade_date)

    for key, gdays in groups.items():
        if not key:                                  # 当日无成分 → 全 NaN
            continue
        pos = np.fromiter(key, dtype=np.int64, count=len(key))
        for i in range(0, len(gdays), chunk):
            ck = gdays[i:i + chunk]
            ridx = np.fromiter((row_of[trade_date] for trade_date in ck), dtype=np.int64, count=len(ck))
            value_matrix = values[np.ix_(ridx, pos)]
            nan = np.isnan(value_matrix)
            filled = np.where(nan, 0.0, value_matrix)
            total = np.add.reduce(filled, axis=1, dtype="float64")
            if how == "sum":
                vals = total.astype("float64")
                vals[np.all(nan, axis=1)] = np.nan     # 全缺数 → NaN
            else:
                valid_count = value_matrix.shape[1] - np.count_nonzero(nan, axis=1)
                vals = np.full(len(ck), np.nan, dtype="float64")
                np.divide(total, valid_count, out=vals, where=valid_count > 0)
            for trade_date, value in zip(ck, vals.tolist()):
                out[pos_of[trade_date]] = value
    return pd.Series(out, index=pd.Index(days), dtype="float64")


def aggregate_ohlcv(pools: Mapping[str, Sequence[str]],
                    days: Sequence[str],
                    panels: Mapping[str, pd.DataFrame], *,
                    chunk: int = DAY_CHUNK) -> pd.DataFrame:
    """成分等权聚合出**代理量价**（`open/high/low/close/vol/amount`）。

    用途：自建指数（`smallFreeCapLiq` 等）本身只有「日收益 → 复利净值」，没有量价表，
    依赖 high/low/vol 的择时因子全部不可用。本函数从全市场宽表按当日成分聚合出
    「组合层面的量价形状」，供 `Index._frames_from_returns` 做**保形映射**
    （价格水平仍用净值，只借这里的形状）——所以这里的聚合价**不是**指数报价，
    不能直接当 close 用。

    `panels`：`{逻辑名: DataFrame(日期 × 股票)}`，键取 `benchmark.custom.panel_columns.OHLCV_PANELS` 的
    `open/high/low/close/vol/amount`；价格类取**等权均值**（nan 跳过），成交量额取**求和**。
    `pools`：`{YYYYMMDD: [ts_code, ...]}`（当日指数成分）。

    性能（红线 9）：复用 `equal_weight_pool_returns` 的「成分相同日期分组 + `DAY_CHUNK`
    分块 + `np.ix_`」模式，全程 numpy，无逐股票循环；调用方应**逐表 load → 传入 → 释放**，
    不要把六张宽表同时挂在 `IndexContext` 上。
    """
    days = [str(trade_date) for trade_date in days]
    cols = {}
    for name in OHLCV_COLUMNS:
        how = "sum" if name in VOLUME_COLUMNS else "mean"
        cols[name] = _aggregate_panel(pools, days, (panels or {}).get(name), how, chunk=chunk)
    return pd.DataFrame(cols, index=pd.Index(days))


# =========================================================================== #
# 二、官方指数 / 收盘价宽表等权 / 美股原语
# =========================================================================== #
def close_to_close(trade_days: Sequence[str], start_c: str,
                   close: Optional[pd.Series]) -> Dict[str, float]:
    """官方指数日收益（close-to-close）；首个有效日起算，之后逐日 `c/prev-1`。

    缺数据日（`NaN`/缺失）记 0.0 且 **不更新 prev**（净值走平），与旧实现一致。
    """
    out: Dict[str, float] = {}
    prev = None
    for trade_date in trade_days:
        if trade_date < start_c:
            continue
        close_value = close.get(trade_date) if close is not None else None
        close_value = float(close_value) if close_value is not None and np.isfinite(close_value) else None
        out[trade_date] = (close_value / prev - 1.0) if (close_value is not None and prev) else 0.0
        if close_value:
            prev = close_value
    return out


def equal_weight_close_returns(close_df: pd.DataFrame,
                               trade_days: Sequence[str]) -> Dict[str, float]:
    """收盘价宽表 → 每日等权收益（「池内等权 / 停泊资产」口径，与旧 `equal_weight_bench` 同义）。"""
    rets = close_df.astype("float64").pct_change().reindex(index=list(trade_days))
    out: Dict[str, float] = {}
    for trade_date in trade_days:
        row = rets.loc[trade_date].dropna()
        out[trade_date] = float(row.mean()) if len(row) else 0.0
    return out


# =========================================================================== #
# 三、池指数的「模拟 ETF」：周调仓 + 单边成本（纯计算，路径依赖不可避免）
# =========================================================================== #
#: 模拟 ETF 的成本口径：真身 `config/validation/backtest/cost.yaml`（**唯一真身**，本层直接读 config 不 import 回测包；`study.py` 是唯一例外，只取 `validation.backtest.cost` 的取值域，
#: 故直接读同一份 YAML，**不在这里写第二份数字**）。2026-11-03 起默认 = 逐项精确
#: （佣金万 2.5 + 单笔最低 5 元 / 印花税仅卖出 / 过户费·经手费·证管费双向）——
#: **ETF 基准必须与策略同源**，否则「策略用精确成本、基准用 0.2%」不可比。
_COST = params.load("validation/backtest/cost.yaml")
_ITEM = dict(_COST["a_share_itemized"])
_REG_RATE = (float(_ITEM["transfer_fee"]) + float(_ITEM["handling_fee"])
             + float(_ITEM["supervision_fee"]))
#: 比例部分（**不含**单笔最低佣金）的对称等效单边率，仅供展示 / 旧签名兼容
ETF_SIDE_COST = float(_ITEM["commission"]) + _REG_RATE + float(_ITEM["stamp_duty_sell"]) / 2.0
def _backtest_defaults() -> Dict:
    """读回测**引擎常量**的 `defaults` 块（本层不 import `validation`，只读同一份 YAML）。

    真身 `config/validation/backtest/engine.yaml`（2026-11-12 由原「回测参数」单文件改名）。
    文件缺失直接报错（**不静默取代码缺省**，否则「最低佣金」会失真）。
    """
    try:
        return dict(params.load("validation/backtest/engine.yaml")["defaults"])
    except SystemExit:
        raise
    except Exception as e:                                        # noqa: BLE001
        raise SystemExit(
            "[benchmark.returns] 缺回测引擎常量（`defaults.capital` 用于把「单笔最低佣金」折成权重阈值）：\n"
            f"  - validation/backtest/engine.yaml: {e}") from e


#: 逐票计费计划（引擎/本模块同一套字段）：`min_commission` 按账户本金折成权重阈值
ETF_COST_PLAN = {"model": "itemized",
                 "comm_rate": float(_ITEM["commission"]),
                 "reg_rate": _REG_RATE,
                 "stamp_rate": float(_ITEM["stamp_duty_sell"]),
                 "min_commission": float(_ITEM["min_commission"]),
                 "capital": float(_backtest_defaults()["capital"])}

#: 支持的调仓单位（只有周频：用户 2026-11-02 指定「每周调仓」）
ETF_REBALANCE = ("weekly",)


def _iso_week_ids(days: Sequence[str]) -> List:
    """交易日序列 → `(ISO 年, ISO 周)` 序列（None = 日期非法）。

    与 `validation/backtest/calendar.py::IterationCalendar` 的周划分口径一致（ISO 自然周，
    周最后交易日 = 该周最后一个交易日）；本层禁止 import `validation.backtest`，故内联同一算法。
    """
    import datetime as _dt
    out = []
    for trade_date in days:
        date_text = str(trade_date)
        try:
            out.append(_dt.date(int(date_text[:4]), int(date_text[4:6]), int(date_text[6:8])).isocalendar()[:2])
        except (ValueError, TypeError):
            out.append(None)
    return out


def week_last_flags(days: Sequence[str]) -> List[bool]:
    """每个交易日是否为「所在 ISO 周的最后交易日」。

    窗口末日若落在周中，**不算**调仓日（避免给样本终点凭空加一笔换手成本）。
    """
    ids = _iso_week_ids(days)
    flags = [False] * len(days)
    for i in range(len(days) - 1):
        if ids[i] is not None and ids[i + 1] != ids[i]:
            flags[i] = True
    return flags


def _equal_weight_vector(codes: Sequence[str],
                         col_of: Dict[str, int], n: int) -> np.ndarray:
    """名单 → 等权权重向量（不在面板列里的票自动跳过；空名单返回全 0）。"""
    pos = [col_of[code] for code in codes if code in col_of]
    w = np.zeros(n, dtype="float64")
    if pos:
        w[np.fromiter(pos, dtype=np.int64, count=len(pos))] = 1.0 / len(pos)
    return w


def etf_itemized_fee(dw: float, nav: float, plan: dict) -> float:
    """逐票计费（与 `validation.backtest.simulator._itemized_cost` 同一算式，权重口径）→ 当日费用占比。

    `dw = 新目标权重 − 当前权重`（>0 买 / <0 卖），`nav` 是当前净值（用于把「单笔最低佣金」
    折成 `min_comm / (nav × 本金)` 的权重阈值）。返回的是**占组合净值的比例**，可直接当日收益扣减。
    """
    amt = np.abs(np.asarray(dw, dtype="float64"))
    cap = max(float(plan.get("capital") or 1.0), 1.0)
    min_w = float(plan["min_commission"]) / max(float(nav) * cap, 1e-9)
    fee = np.where(amt > 0, np.maximum(amt * float(plan["comm_rate"]), min_w)
                   + amt * float(plan["reg_rate"]), 0.0)
    fee = fee + np.where(np.asarray(dw) < 0, amt * float(plan["stamp_rate"]), 0.0)
    return float(fee.sum())


def equal_weight_pool_etf_returns(pools: Mapping[str, Sequence[str]],
                                  ret_panel: pd.DataFrame,
                                  trade_days: Sequence[str],
                                  start_c: str, *, cost: float = ETF_SIDE_COST,
                                  cost_plan: Optional[dict] = None
                                  ) -> Dict[str, float]:
    """池 → **模拟 ETF** 日收益 `{date: ret}`（周调仓、等权、扣交易成本）。

    与 `equal_weight_pool_returns`（纯指数：每日等权、无成本、无摩擦）的差别：
      · 只在**每周最后交易日收盘**把权重重置为当日成分等权，其余交易日**持有不动**
        （权重随涨跌漂移，等价于满仓无现金）；
      · 调仓日扣成本：**默认走逐项逐票**（`cost_plan`，买卖分离 + 单笔最低佣金，与回测引擎同源）；
        `cost_plan=None` 时退回旧口径 `cost × Σ|w_new − w_old|`（对称单边费率）；
      · 样本首日建仓**不计成本**（那是样本起点，不是换手）；
      · 个股当日收益缺失（停牌 / 无行情）按 0 计、权重保留；退市不做额外结算（简化口径，
        已在 `docs/03_策略研究/训练_配置与执行链路.md` 标注）——这是「可交易近似」，不是逐笔撮合回测；
      · 当日名单为空（池未覆盖该日）→ 不调仓、保持现有持仓。

    性能：T≈4000、N≈5000 时每天一次 `numpy` 点积 + 每周一次换手差，实测 < 0.5s。
    """
    days = [trade_date for trade_date in trade_days if trade_date >= start_c]
    if not days:
        return {}
    if ret_panel is None or len(ret_panel.columns) == 0:
        return {trade_date: 0.0 for trade_date in days}

    col_of = {code: j for j, code in enumerate(ret_panel.columns)}
    n = len(col_of)
    row_of = {trade_date: i for i, trade_date in enumerate(ret_panel.index)}
    values = ret_panel.to_numpy(copy=False)
    if values.dtype.kind != "f":
        values = values.astype("float64")
    zero = values.dtype.type(0)

    held = np.zeros(n, dtype="float64")
    flags = week_last_flags(days)
    out: Dict[str, float] = {}
    plan = dict(cost_plan or {}) or None      # 逐项口径（默认）→ 逐票计费；None → 旧对称费率
    nav = 1.0                                 # 累计净值（最低佣金阈值随规模缩小）
    for i, trade_date in enumerate(days):
        gross = 1.0
        row_values = values[row_of[trade_date]] if trade_date in row_of else None
        if row_values is not None and held.any():
            rr = np.where(np.isfinite(row_values), row_values, zero).astype("float64", copy=False)
            port = float(held @ rr)
            held = held * (1.0 + rr)              # 权重随涨跌漂移（按持仓市值折算）
            tot = float(held.sum())
            if tot > 0:
                held /= tot                       # 归一到满仓（无现金、无杠杆）
            gross = 1.0 + port
        fee = 0.0
        if i == 0 or flags[i]:                    # 首日建仓 / 周末调仓
            tgt = _equal_weight_vector(pools.get(trade_date, ()), col_of, n)
            if tgt.any():
                if i > 0:                         # 首日建仓不计成本
                    dw = tgt - held
                    fee = (etf_itemized_fee(dw, nav, plan) if plan
                           else float(cost) * float(np.abs(dw).sum()))
                held = tgt
        out[trade_date] = gross * (1.0 - fee) - 1.0
        nav *= 1.0 + out[trade_date]
    return out


def etf_compute(*, cost: float = ETF_SIDE_COST, rebalance: str = "weekly",
                top_n: Optional[int] = None, base_pool: str = "",
                weight: str = "equal", cost_plan: Optional[dict] = None,
                **_legacy: Any) -> Callable:
    """工厂：返回符合 `Index.compute(days, start, payload, ctx, key)` 的 ETF 收益函数。

    `payload` 是**已经选好的持仓名单**（`{日期: [ts_code]}`，由
    `benchmark/custom/members.py::etf_members` 等建池函数产出）：本函数只负责
    「周调仓 + `weight` 加权 + 扣换手成本」，不在这里做选股。

    挂 `.etf_params` 供 `Index.describe()` 输出口径（报告 / 结果 json 要能说清「这条线怎么来的」）：
    `top_n` = 每期持仓只数、`base_pool` = 选股所在的池（如 `smallFreeCapLiq`）、`weight` = 持仓加权方法。
    """
    plan = ETF_COST_PLAN if cost_plan is None else (dict(cost_plan) or None)
    rb = str(rebalance or "weekly").strip().lower()
    if rb not in ETF_REBALANCE:
        raise SystemExit(f"[index] 模拟 ETF 只支持周调仓（收到 {rebalance!r}，可选 {ETF_REBALANCE}）")
    w = str(weight or "equal").strip().lower()
    if w not in ETF_WEIGHTINGS:
        raise SystemExit(
            f"[index] 不支持的 ETF 加权方法 weight={weight!r}（已实现 {list(ETF_WEIGHTINGS)}）。\n"
            "  加新方法：在 `benchmark/returns.py::.*_etf_returns` 里实现算子并登记到 ETF_WEIGHTINGS。")

    def _compute(days: Sequence[str], start: str, payload: Any,
                 ctx: Any = None,
                 key: Optional[str] = None) -> Dict[str, float]:
        return equal_weight_pool_etf_returns(payload, getattr(ctx, "ret_panel", None),
                                             days, start, cost=float(cost),
                                             cost_plan=plan)

    etf_params = {"rebalance": rb, "cost": float(cost),
                  "weight": w, "execution": "close_to_close",
                  "cost_model": ("itemized" if plan else "flat"),
                  "cost_plan": (dict(plan) if plan else None)}
    if top_n:
        etf_params["top_n"] = int(top_n)
    if base_pool:
        etf_params["base_pool"] = str(base_pool)
    _compute.etf_params = etf_params
    return _compute


# =========================================================================== #
# 四、组合槽适配器（`Index.compute` 的取值，签名统一）
# =========================================================================== #
def compute_official(days: Sequence[str], start: str, payload: Any,
                     ctx: Any = None,
                     key: Optional[str] = None) -> Dict[str, float]:
    """`payload = (close Series, code)`。"""
    close = payload[0] if isinstance(payload, tuple) else payload
    return close_to_close(days, start, close)


#: 指数成分的加权方法（真身；目前只实现等权。加新方法 = 实现算子 + 在这里登记 + 文档登记依据）
POOL_WEIGHTINGS: Tuple[str, ...] = ("equal",)
#: 模拟 ETF 持仓的加权方法（同上）
ETF_WEIGHTINGS: Tuple[str, ...] = ("equal",)


def pool_compute(weighting: str = "equal") -> Callable:
    """工厂：返回符合 `Index.compute(days, start, payload, ctx, key)` 的**指数**收益函数。

    `weighting` = 成分加权方法（真身 `config/benchmark/custom/<指数名>.yaml::weighting`）。
    目前只有 `equal`（等权、日频再平衡、不计成本）；未知值加载期就报错，不静默退回等权。
    """
    w = str(weighting or "equal").strip().lower()
    if w not in POOL_WEIGHTINGS:
        raise SystemExit(
            f"[index] 不支持的指数加权方法 weighting={weighting!r}（已实现 {list(POOL_WEIGHTINGS)}）。\n"
            "  加新方法：在 `benchmark/returns.py` 实现 `*_pool_returns` 算子并登记到 POOL_WEIGHTINGS，"
            "同时在 docs/03_策略研究/参数依据要求.md 记一条取值依据。")
    if w != "equal":                      # 预留：将来 cap / inv_vol 在这里分派
        raise SystemExit(f"[index] weighting={w!r} 尚未实现")

    def _compute(days: Sequence[str], start: str, payload: Any,
                 ctx: Any = None,
                 key: Optional[str] = None) -> Dict[str, float]:
        return equal_weight_pool_returns(payload, getattr(ctx, "ret_panel", None), days, start)

    _compute.weighting = w
    return _compute


def compute_pool(days: Sequence[str], start: str, payload: Any,
                 ctx: Any = None,
                 key: Optional[str] = None) -> Dict[str, float]:
    """旧名（= `pool_compute("equal")`）：`payload = {date: [ts_code]}`；面板由 `ctx.ret_panel` 注入。"""
    return equal_weight_pool_returns(payload, getattr(ctx, "ret_panel", None), days, start)


__all__ = [
    "DAY_CHUNK", "ETF_SIDE_COST", "ETF_COST_PLAN", "ETF_REBALANCE", "ETF_WEIGHTINGS",
    "POOL_WEIGHTINGS", "etf_itemized_fee",
    "OHLCV_COLUMNS", "VOLUME_COLUMNS", "aggregate_ohlcv",
    "close_to_close", "compute_official", "compute_pool", "pool_compute",
    "equal_weight_close_returns", "equal_weight_pool_etf_returns", "equal_weight_pool_returns",
    "etf_compute", "week_last_flags",
]
