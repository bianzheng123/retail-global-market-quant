# -*- coding: utf-8 -*-
"""timings.data：**择时对象的装配**（被择时的是哪条指数 / 时间序列）。

**库模块**（无可执行入口）：入口是根 `timings.py`，本模块只做「配置 → 一条可择时的时间序列」。

## 两类对象，两种精度

| kind | 装配方式 | 可用列 | 能做哪些因子 |
|---|---|---|---|
| `official_parquet`（hs300/zz500/zz1000/zz2000） | `Index.frames()` 读官方指数日线 | open/high/low/close/vol/amount | 全部 |
| `pool_parquet`（smallFreeCapLiq/smallcap/smallcap500/*_etf） | 成分名单 + 收益宽表 → 日收益 → 复利净值 → close-only 帧 | **只有 close** | 仅 close 类（`range_pos` 被拒） |

自建指数**不伪造 OHLCV**：那些列本来就不存在，填一个「等于 close」的值会算出看似真实的
`range_pos` / `vol` 信号。缺列时 `TimingContext.col()` 当场报错，本模块的
`check_needs()` 更早一步：开跑前就按候选方案的因子 `needs` 校验一遍，并列出该对象**可用**的因子。

## 性能

自建指数要读 A 股全市场收益宽表（float32，百 MB 级）与成分名单——**只装配一次**，
之后所有方案、所有折共用同一份 `frames` / `rets` / `nav`（折内只切日期，不重新读盘）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import pandas as pd

from data.store import paths as data_config
from benchmark import IndexContext, get as get_index
from timings.factors import FACTOR_REGISTRY
from timings.factors.tables import FACTOR_TABLE, US_SERIES_FACTORS
from timings.s2_preprocess.timing_context import load_valuation, valuation_path
from common.util.io import load_json, read_panel_str

#: 序列太短就跑不出有意义结论（滚动分位 252 + 折窗口）
MIN_DAYS = 300


@dataclass(frozen=True)
class TimingTarget:
    """一条被择时的时间序列（择时对象）的全部装配结果。"""

    key: str
    label: str
    market: str
    kind: str
    #: 交易日（YYYYMMDD，升序）
    days: List[str]
    #: 量价宽表（官方 OHLCV / 自建 close-only），index=交易日
    frames: pd.DataFrame = field(repr=False)
    #: 收盘价（自建指数 = 归一净值）
    close: pd.Series = field(repr=False)
    #: 日收益（首个交易日为 NaN）
    rets: pd.Series = field(repr=False)
    #: 复利净值 {date: nav}（`nav_dd` 因子的 proxy）
    nav: Dict[str, float] = field(repr=False)
    #: 实际可用的量价列（close 必有）
    available_cols: Tuple[str, ...] = ("close",)
    #: 指数估值 {列名: {date: value}}（`valuation` 类因子用；官方指数才有，自建指数为空）
    valuation: Dict[str, Dict[str, float]] = field(default_factory=dict, repr=False)
    #: 日频市场宽度文件路径（`breadth` 类因子用；全市场统计，与择时对象无关）
    breadth_path: str = data_config.BREADTH_DAILY
    #: 该指数在 tushare 的候选代码（官方指数有多个，报错文案与补数命令用）
    codes: Tuple[str, ...] = ()
    #: 样本补足快照（`asset.py::_prepare_target` 写入）：实际起点/区间长度、预检前后结论、
    #: 补数日志、覆盖率告警。s8 报告的口径章直接回显这一份（保证「同一份 YAML 两次跑
    #: 出不同样本长度」可追溯）。
    sample_info: Dict = field(default_factory=dict, repr=False)

    @property
    def has_ohlcv(self) -> bool:
        return "high" in self.available_cols and "low" in self.available_cols

    @property
    def has_breadth(self) -> bool:
        """日频宽度文件是否已落盘（缺文件时宽度因子会在 `check_needs` 被拒）。"""
        return bool(self.breadth_path) and os.path.exists(self.breadth_path)

    @property
    def has_valuation(self) -> bool:
        """该择时对象是否有指数估值（只有官方指数有 `index_dailybasic` 落盘）。"""
        return bool(self.valuation)

    def describe(self) -> dict:
        """口径快照（写进 report.json 与报告首屏，回答「这条线是哪来的」）。"""
        return {
            "key": self.key, "label": self.label, "market": self.market,
            "kind": self.kind,
            "columns": list(self.available_cols),
            "price_basis": ("official_ohlcv" if self.kind == "official_parquet"
                            else ("proxy_ohlcv" if len(self.available_cols) > 1
                                  else "close_only_nav")),
            "n_days": len(self.days),
            "period": [self.days[0], self.days[-1]] if self.days else [],
        }


def _clip(days: List[str], start: Any, end: Any) -> List[str]:
    out = days
    if start:
        out = [day_text for day_text in out if day_text >= str(start)]
    if end:
        out = [day_text for day_text in out if day_text <= str(end)]
    return out


def load_target(spec: Any, start: Any=None) -> TimingTarget:
    """按配置装配择时对象（缺数据/缺成分/缺收益宽表一律报错并给修复命令）。

    `start` = **起点覆盖**（2026-11-05 新增，供样本补足后重新装配）：补数把数据往前补到
    `start` 之后，用同一个 `spec` 重装即可让整条链路（含折窗口的轴边界）看到更长的轴。
    `None` = 用 `spec.start`（旧行为，逐位不变）。
    """
    index_obj = get_index(spec.index)
    if index_obj is None:
        raise SystemExit(f"[timings] 未知择时对象 {spec.index!r}")
    kind = index_obj.source.kind
    lo = start or spec.start

    if kind == "official_parquet":
        frames = index_obj.frames(None, strict=True)
        if frames is None or not len(frames):
            raise SystemExit(index_obj.data_hint())
        days = _clip([str(day_text) for day_text in frames.index], lo, spec.end)
    else:
        cal = [str(day_text) for day_text in load_json(data_config.TRADE_CAL, [])]
        if not cal:
            raise SystemExit(
                f"[timings] 缺交易日历 {data_config.TRADE_CAL}"
                "（先 python scripts/fetch.py calendar）")
        days = _clip(cal, lo, spec.end)
        members = index_obj.members(strict=True)          # 缺池文件 → 报错带重建命令
        if not members:
            raise SystemExit(index_obj.data_hint())
        ret_panel = read_panel_str(data_config.RET_PANEL)
        if ret_panel is None or ret_panel.empty:
            raise SystemExit(
                f"[timings] 缺 A 股收益宽表 {data_config.RET_PANEL}"
                "（先跑一次全链路训练生成面板，或 python scripts/fetch.py ... 后建面板）")
        # 自建指数的「保形代理量价」（2026-11-06）：装六张全市场宽表交给 ctx，
        # frames() 会把成分聚合的形状映射到净值上（close 口径不变）。
        # 表缺失时返回 None → 退化 close-only，`usable_factors` 据此把 high/low 类因子判掉。
        from data.store import wide_store
        panels = wide_store.ohlcv_panels(days)
        if panels:
            print(f"[timings] {spec.index}：装载成分代理量价"
                  f"（{', '.join(sorted(panels))}；close 仍为每日再平衡净值）", flush=True)
        ctx = IndexContext(pools=members, ret_panel=ret_panel, panels=panels)
        frames = index_obj.frames(days, ctx=ctx, strict=True)
        if frames is None or not len(frames):
            raise SystemExit(index_obj.data_hint())

    frames = frames.reindex([day_text for day_text in days if day_text in frames.index]).copy()
    days = [str(day_text) for day_text in frames.index]
    if len(days) < MIN_DAYS:
        raise SystemExit(
            f"[timings] 择时对象 {spec.index} 在 {lo or '起点'}~{spec.end or '末端'} "
            f"只有 {len(days)} 个交易日（< {MIN_DAYS}）：滚动分位/折窗口都跑不出结论，"
            "请放宽 target.start/end 或换更长的指数数据")
    close = frames["close"].astype("float64")
    if int(close.notna().sum()) < MIN_DAYS:
        raise SystemExit(
            f"[timings] 择时对象 {spec.index} 的收盘序列有效值只有 "
            f"{int(close.notna().sum())} 天，不足 {MIN_DAYS} 天")
    rets = close.pct_change(fill_method=None)
    base = float(close.dropna().iloc[0])
    nav = (close / base).to_dict()
    return TimingTarget(
        key=index_obj.key, label=index_obj.label, market=index_obj.market, kind=kind, days=days,
        frames=frames, close=close, rets=rets, nav=nav,
        available_cols=tuple(str(column_name) for column_name in frames.columns),
        # 估值只有官方指数有（index_dailybasic）；自建指数为空 → 估值类因子被 check_needs 拒
        valuation=load_valuation(valuation_path(index_obj.key)),
        breadth_path=data_config.BREADTH_DAILY,
        codes=tuple(str(column_name) for column_name in (getattr(index_obj.source, "candidates", ()) or ())),
    )


def floor_start(days: Any, back_days: int, calendar: Any=None) -> str:
    """把起点**往前推** `back_days` 个交易日（用全市场交易日历；缺日历则原样返回）。

    样本补足第二级用：`sufficiency.judge()` 给出的缺口是**交易日数**，要换成「补到哪一天」
    才能拼取数命令（`scripts/fetch.py ... --start <该日>`）。
    """
    ds = [str(day_text) for day_text in (days or ())]
    if not ds or int(back_days) <= 0:
        return ds[0] if ds else ""
    cal = [str(day_text) for day_text in (calendar if calendar is not None
                            else load_json(data_config.TRADE_CAL, []) or [])]
    if not cal:
        return ds[0]
    index_obj = {day_text: i for i, day_text in enumerate(cal)}
    i = index_obj.get(ds[0])
    if i is None:                       # 起点不在日历里 → 取「<= 起点」的最后一个
        le = [j for day_text, j in index_obj.items() if day_text <= ds[0]]
        if not le:
            return ds[0]
        i = max(le)
    return cal[max(0, i - int(back_days))]


def coverage_warnings(target: TimingTarget, matrix: Any, threshold: float = 0.6,
                      min_days: int = 252) -> List[str]:
    """按**候选实例的分位矩阵**检查有效覆盖率 → 告警串列表（**不硬失败**）。

    `check_needs` 只校验「文件在不在、列有没有」；把起点往前扩之后，某类因子可能整段
    NaN（数据源早年没覆盖），此时因子返回全 NaN → 仓位落 `default_pos`（静默降级）。
    这里把「覆盖率过低」显式叫出来，写进日志与报告的口径章。
    """
    days = [str(day_text) for day_text in (getattr(target, "days", ()) or ())]
    if matrix is None or getattr(matrix, "empty", True) or len(days) < int(min_days):
        return []
    out = []
    for col in matrix.columns:
        series_value = matrix[col].reindex(days)
        ratio = float(series_value.notna().mean())
        if ratio < float(threshold):
            out.append(f"{col} 有效覆盖率 {ratio:.1%}（< {threshold:.0%}）："
                       "早年数据可能缺失，该因子的指标有落到 default_pos 的风险")
    if out:
        out.insert(0, f"共 {len(out)} 个候选实例覆盖率不足（阈值 {threshold:.0%}）；"
                      "它们不是「信号弱」，而是「那一段没数据」")
    return out


def usable_factors(target: TimingTarget) -> List[str]:
    """该择时对象**可用**的因子名（按 `needs` / `markets` 判；报错文案与文档共用这一处）。

    `nav` / `macro` / `breadth` / `valuation` 不依赖量价列：
    前两者总可用（缺数据时因子返回全 NaN，落 `default_pos`），后两者要看文件/估值是否到位。
    """
    out = []
    cols = set(target.available_cols)
    for name, spec in FACTOR_REGISTRY.items():
        if target.market not in spec.markets:
            continue
        ok = True
        for need in spec.needs:
            if need in ("nav", "macro"):
                continue
            if need == "breadth":
                ok = target.has_breadth
            elif need == "crowding":
                ok = os.path.exists(data_config.CROWDING_DAILY)
            elif need == "futures":
                ok = os.path.exists(data_config.BASIS_DAILY)
            elif need == "credit":
                ok = os.path.exists(data_config.CREDIT_SPREAD)
            elif need == "valuation":
                ok = target.has_valuation
            else:
                ok = need in cols
            if not ok:
                break
        if ok:
            out.append(name)
    return out


def check_needs(target: TimingTarget, instances: Any) -> None:
    """开跑前按**候选因子实例**的 `needs` 校验可用列（避免跑到一半才因为 high/low 报错）。

    `instances` 是 `timings.s1_candidates.candidate_pool.expand_pool` 的产物（因子池展开结果）——2026-11-04 起
    预研配置里不再写死因子清单，所以这里校验的是**整个候选池**：池里只要有因子依赖
    high/low，而择时对象只有 close，就必须在开跑前失败并给出「该对象可用的因子」。
    """
    # 市场一致性（2026-11-05）：A 股专属因子（宏观 / 宽度 / 估值 / 拥挤度 / 期货 / 信用）
    # 读的都是 A 股落盘数据，用在美股目标上算出来的数字毫无意义 → 开跑前拦下。
    # 建池阶段（`expand_pool(market=...)`）已过滤一次，这里是双保险（直接构造 spec 的调用方）。
    tgt_market = str(getattr(target, "market", "") or "")
    bad_market = [inst.factor for inst in instances or []
                  if tgt_market and tgt_market not in FACTOR_REGISTRY[inst.factor].markets]
    if bad_market:
        avail = [n for n, series_value in FACTOR_REGISTRY.items() if tgt_market in series_value.markets]
        raise SystemExit(
            f"[timings] 择时对象 {target.key} 的市场是 {tgt_market!r}，"
            f"但因子池里有 {sorted(set(bad_market))} 只在其它市场可用。\n"
            f"  该市场可用因子：{avail}\n"
            "  修复：把这些因子从 `factors.candidates` 删掉（`expand_pool(market=…)` 会自动过滤）")

    missing, need_macro, need_breadth, need_valuation = set(), False, False, False
    need_crowding = need_futures = need_credit = need_holding = False
    need_us_rates = False
    for inst in instances or []:
        fspec = FACTOR_REGISTRY[inst.factor]
        if "macro" in fspec.needs:
            need_macro = True
        if "breadth" in fspec.needs:
            need_breadth = True
        if "valuation" in fspec.needs:
            need_valuation = True
        if "crowding" in fspec.needs:
            need_crowding = True
        if "futures" in fspec.needs:
            need_futures = True
            # `futures` 通道承载两张表（基差 / 会员持仓），按因子登记的表分派（真身 FACTOR_TABLE）
            if FACTOR_TABLE.get(inst.factor) == "holding":
                need_holding = True
        if "credit" in fspec.needs:
            need_credit = True
        if inst.factor in US_SERIES_FACTORS:
            need_us_rates = True
        missing |= {n for n in fspec.needs
                    if n not in ("nav", "macro", "breadth", "valuation",
                                 "crowding", "futures", "credit")}
    missing -= set(target.available_cols)
    if missing:
        usable = usable_factors(target)
        raise SystemExit(
            f"[timings] 择时对象 {target.key}（{target.label}）只有 "
            f"{list(target.available_cols)}，但 `factors.candidates` 里的因子需要 {sorted(missing)}。\n"
            f"  该对象可用的因子：{usable}\n"
            "  有 OHLCV 的择时对象：A 股官方宽基（hs300/zz500/zz1000/zz2000）与美股指数 `spx`；"
            "自建小市值指数 / 其 ETF / 美股原语代理（SP500、NASDAQ）只有 close。\n"
            "  修复：从 factors.candidates 里去掉依赖 high/low/vol 的因子，"
            "或把 target.index 换成有 OHLCV 的指数")
    if need_breadth and not target.has_breadth:
        raise SystemExit(
            f"[timings] 因子池用了市场宽度类因子，但缺日频宽度文件 {target.breadth_path}。\n"
            "  补数：python scripts/fetch.py breadth-daily"
            "（默认走本地宽表全量重建，约 40~90 秒；宽表缺失时才加 --from-network 联网补）")
    if need_valuation and not target.has_valuation:
        codes = "/".join(target.codes) or "（该对象无 tushare 代码，自建指数没有指数估值）"
        if str(target.market or "") == "hk":
            raise SystemExit(
                f"[timings] 因子池用了指数估值类因子，但择时对象 {target.key} 缺港股估值文件"
                f"（{data_config.HK_INDEX_VALUATION_DIR}/{target.key}.parquet 不存在）。\n"
                "  补数：python scripts/fetch.py hk-index-pe（蛋卷 PE-TTM 周频，约 2 秒）\n"
                "  说明：港股只有 PE-TTM（周频），**没有** PB / 换手率 / 月度静态 PE 的统一入口；"
                "超长样本的月度静态 PE 见 hk_index_valuation/hsi_monthly_static.parquet（只有 HSI）")
        raise SystemExit(
            f"[timings] 因子池用了指数估值类因子，但择时对象 {target.key} 没有估值数据"
            f"（{data_config.INDEX_BASIC_DIR}/ 下无对应文件；候选代码 {codes}）。\n"
            f"  补数：python scripts/fetch.py index-basic --codes {codes}\n"
            "  说明：估值只有官方指数有（tushare index_dailybasic，中证2000/932000.CSI 实测无覆盖）；"
            "自建指数与无估值指数请删掉估值类因子")
    if need_crowding and not os.path.exists(data_config.CROWDING_DAILY):
        raise SystemExit(
            f"[timings] 因子池用了拥挤度类因子，但缺 {data_config.CROWDING_DAILY}。\n"
            "  补数：python scripts/fetch.py breadth-daily"
            "（纯本地派生，读 wide_store/raw_amount + mv_circ_mv，实测 2.7 秒）")
    if need_futures and not os.path.exists(data_config.BASIS_DAILY):
        raise SystemExit(
            f"[timings] 因子池用了股指期货基差类因子，但缺 {data_config.BASIS_DAILY}。\n"
            "  补数：python scripts/fetch.py futures-basis"
            "（tushare fut_basic + fut_daily，全量 541 合约约 4~6 分钟；试跑 --limit 5）")
    if need_holding and not os.path.exists(data_config.HOLDING_DAILY):
        raise SystemExit(
            f"[timings] 因子池用了期货会员持仓类因子（fut_net_pos），但缺 {data_config.HOLDING_DAILY}。\n"
            "  补数：python scripts/fetch.py futures-holding"
            "（tushare fut_holding，按合约取，全量约 540 个合约 4~6 分钟；试跑 --limit 5）")
    if need_us_rates and not os.path.exists(data_config.US_TREASURY):
        raise SystemExit(
            f"[timings] 因子池用了中美利差类因子（cn_us_spread_mom），但缺 {data_config.US_TREASURY}。\n"
            "  补数：python scripts/fetch.py us-treasury && python scripts/fetch.py credit"
            "（美债 10Y 落盘后，credit 表才会合并出 cn_us_spread 两列）")
    if need_credit and not os.path.exists(data_config.CREDIT_SPREAD):
        raise SystemExit(
            f"[timings] 因子池用了信用利差类因子，但缺 {data_config.CREDIT_SPREAD}。\n"
            "  补数：python scripts/fetch.py credit（akshare 中债收益率曲线，2010 至今约 40 秒）")
    if need_macro and target.market != "cn":
        raise SystemExit(
            f"[timings] 因子池用了宏观因子（macro_score），但择时对象 {target.key} "
            f"属于市场 {target.market!r}；宏观数据只有 A 股口径")
    # 2026-11-18：`valuation` 从这条「只有 A 股」的闸门里**单独放行**——
    # 港股现在有 `hk_index_valuation/{key}.parquet`（蛋卷 PE-TTM 周频），
    # 但只有 PE 一列（无 PB / 换手率），所以 `index_pe_ttm` 的 `markets` 扩到 `("cn","hk")`，
    # 而 `index_pb` / `index_turnover` 仍只认 cn（用错会在上面的 `bad_market` 处报错）。
    if (need_breadth or need_crowding or need_futures or need_credit) \
            and target.market != "cn":
        raise SystemExit(
            f"[timings] 因子池用了宽度/拥挤度/基差/信用类因子，但择时对象 {target.key} "
            f"属于市场 {target.market!r}；这些落盘数据只有 A 股口径"
            "（日频宽度来自全市场 daily，拥挤度/基差/信用来自 tushare/akshare 的 A 股接口）")


__all__ = ["MIN_DAYS", "TimingTarget", "check_needs", "coverage_warnings", "floor_start",
           "load_target", "usable_factors"]
