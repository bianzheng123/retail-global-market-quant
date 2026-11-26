# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/pool_core.py

core：**点-in-time 股票池的纯计算核心**（股票集合层，零 IO、零实验口径）。

> 2026-11-11 从 `src/equity_candidates/pool_core.py` 迁入：`src/data/` 收窄为「下载 / 存储位置 / 新鲜度与一致性」，
> 股票集合（建池口径、板池、universe、抓数名单）统一归 `equity_candidates/`。

定位：把「某一天该选哪些股票进池」这件事收敛成一处实现。此前有多份拷贝：
  - `equity_candidates/universe.py`（主板+创业板全量池，剔 ST/次新，不截断）
  - 已下线的万得微盘 400 只口径（月频切换，现仅作 benchmark 指数）
  - `equity_candidates/boards.py` 的 preset 口径（原 build_microcap_pools.py，已并入）
三者的差异全部是**参数**，不是算法；本模块即「同一套算法 + 参数化口径」。

核心概念 `PoolRule`（一次建池口径的完整声明）：
  boards           初始池（板块）：**全局板块名**（`cn_main`/`cn_gem`/`cn_star`/`cn_bj` /
                   `us_all` / `hk_main`/`hk_gem`）的任意非空组合，**一个池只能属于一个市场**。
                   （YAML 侧写的是「market + 市场内短名」，由 `normalize_boards_in()` 拼成
                   全局名，见 `board.py` 两套写法说明。）
                   板块判定复用 `data.contract.board.board_of()`（三市场都是纯代码规则：
                   A 股/港股按前缀与代码段，美股无后缀 = `us_all`）
  candidate        候选空间：`board`=当日估值文件里全部合格股票（自带板块/上市/ST/次新过滤）；
                   `universe`=在外部给定的点-in-time 全市场名单（如 universe_cn）内截取（过滤已在上游做）
  exclude_st       是否剔除 ST/*ST/退市警示（区间判定，来自 fetch_data meta 任务的 st_flags）
  min_list_days    上市不足 N 个自然日剔除（None=不剔）
  exclude_new_days 上市不足 N 个交易日剔除（None=不剔；与 min_list_days 口径不同，勿混用）
  sort_factor      排序字段（total_mv=总市值 / pb=市净率，均读 daily/valuation）
  ascending        True=升序（市值最小优先）
  size             截断只数（None=不截断；与 backtest.top_ns「持仓数」区分）
  rebalance        `daily`=每日重选；`monthly`=monthly_switch 起每月首个交易日重选、其余沿用
  monthly_switch   切换为月频的起始交易日（YYYYMMDD，含）；`monthly` 时必填
  point_in_time    `t-1`=t 日名单用 t-1 日估值排序（无前视，首日兜底用当日）；`t0`=当日排序

对外接口：
  `is_st(code, d, st_flags)`               —— ST 区间判定（三处建池共用）
  `st_matrix(codes, day_ints, st_flags)`   —— ST 区间掩码矩阵（rows=交易日, cols=code）
  `sort_value(rec, sort_factor)`           —— 从估值记录取排序值（float / None）
  `select_day(cur_day, prev_day, ...)`     —— 单日名单（含截断），返回 [(ts_code, sort_value), ...]
  `is_reselect(d, ...)`                    —— 当日是否重选名单（日频 / 月频切换判定）
  `build_series(trade_days, load_day, ...)` —— 整段时间轴名单（处理日频/月频调仓与 point-in-time）

调用方：`equity_candidates/universe.py`、`equity_candidates/boards.py`（基础板块池）、`equity_candidates/resolve.py`（实验池解析）。
口径由「每个实验的 train.yaml 的 pool 块」声明（唯一来源），本模块不写任何具体数值。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from data.contract.board import ALL_BOARDS, board_of, market_of_code, normalize_boards, same_market

# 可选的初始池（板块）：**全局唯一命名空间**（cn_main / cn_gem / ... / us_all / hk_gem）。
# 组合 = 取多块，读取时按并集处理（不单独落盘）；一个池只能属于一个市场。
# 枚举真身是 `data.contract.board.ALL_BOARDS`；裸短名（main/gem/all）不在此层接受
# （YAML 侧走 normalize_boards_in）。
POOL_BOARDS: Tuple[str, ...] = ALL_BOARDS


def board_of_code(code: str) -> Optional[str]:
    """ts_code -> 全局板块名（`cn_main` / `us_all` / ... / None）。

    三市场都是**纯代码规则**（美股无后缀 = `us_all`），不需要交易所字段。
    """
    return board_of(code)


# ============================================================================= #
# 一、口径声明
# ============================================================================= #
@dataclass(frozen=True)
class PoolRule:
    """一次建池口径的完整声明（纯数据，可被 presets 直接构造）。"""

    boards: Tuple[str, ...] = POOL_BOARDS    # 全局板块名的任意非空子集（同市场；两项=组合）
    candidate: str = "board"                 # board | universe
    exclude_st: bool = True                  # 仅 cn 板块生效（非 A 股无 ST 口径）
    min_list_days: Optional[int] = None      # 自然日口径（仅 cn 板块生效）
    exclude_new_days: Optional[int] = None   # 交易日口径（仅 cn 板块生效）
    sort_factor: str = "total_mv"            # total_mv（us/hk 快照池按 market_cap 归一）| pb
    ascending: bool = True
    size: Optional[int] = None               # None=不截断
    rebalance: str = "daily"                 # daily | monthly
    monthly_switch: Optional[str] = None     # YYYYMMDD，monthly 时必填
    point_in_time: str = "t-1"               # t-1 | t0

    def validate(self) -> "PoolRule":
        """口径自检（建池前调用，错误信息直接指向非法字段）。"""
        boards = normalize_boards(self.boards)
        if not boards:
            raise SystemExit(
                f"[pooling] boards 不能为空：应写 {list(ALL_BOARDS)} 之一或其组合")
        mkt = same_market(boards)
        if mkt is None:
            raise SystemExit(
                f"[pooling] boards 跨市场混选 {list(boards)}：一个池只能属于一个市场"
                f"（cn / us / hk），请拆成多个实验池")
        if self.candidate not in ("board", "universe"):
            raise SystemExit(f"[pooling] candidate 非法: {self.candidate!r}（应为 board / universe）")
        if self.rebalance not in ("daily", "monthly"):
            raise SystemExit(f"[pooling] rebalance 非法: {self.rebalance!r}（应为 daily / monthly）")
        if self.rebalance == "monthly" and not self.monthly_switch:
            raise SystemExit("[pooling] rebalance=monthly 时必须给 monthly_switch（YYYYMMDD）")
        if self.point_in_time not in ("t-1", "t0"):
            raise SystemExit(f"[pooling] point_in_time 非法: {self.point_in_time!r}（应为 t-1 / t0）")
        if self.sort_factor not in ("total_mv", "pb"):
            raise SystemExit(f"[pooling] sort_factor 非法: {self.sort_factor!r}（应为 total_mv / pb）")
        if self.size is not None and int(self.size) <= 0:
            raise SystemExit(f"[pooling] size 必须是正整数或 None，收到 {self.size!r}")
        return self

    def to_dict(self) -> Dict:
        from dataclasses import asdict
        return asdict(self)


# ============================================================================= #
# 二、单点判定
# ============================================================================= #
def is_st(code: str, trade_date: str, st_flags: Dict) -> bool:
    """code 在 d 日是否处于 ST/*ST/退市警示区间（st_flags: {code: [[start, end], ...]}）。"""
    intervals = st_flags.get(code)
    if not intervals:
        return False
    for span_start, e in intervals:
        if span_start <= trade_date <= e:
            return True
    return False


def st_matrix_from_status(codes: Sequence[str], day_ints: np.ndarray,
                          st_flags: Optional[Dict] = None,
                          market: str = "cn") -> Optional[np.ndarray]:
    """从 `status` 位掩码表取 ST 位（`data/kline/<market>_daily/status`）。

    返回 `None` 表示「状态表不可用」——调用方回退到 `st_flags` 区间展开。
    为什么要有这条捷径：区间展开是 O(票数 × 区间数) 的 Python 循环（5000 只 × 若干区间），
    每次建池都要重算一遍；状态表把结果算好落盘，切一列位即可（毫秒级）。

    **未知格（`-1`）必须用区间法补**：`-1 & ST_BIT` 在补码下等于 `ST_BIT`（`-1` 全 1），
    直接做位与会把「状态未知」误判成「ST」——实测 000003.SZ（2001 年就摘牌、不在
    `stock_list` 里）会因此在 2026 年被当成 ST。所以这里只对 `known` 格取位，
    未知格交给区间展开（通常只有几十只退市票命中，循环代价可忽略）。
    """
    try:
        from data.store import wide_store
        from data.store import dataset_status as status_mod
    except Exception:                                   # noqa: BLE001  数据层不可用 → 回退
        return None
    day_list = [str(int(trade_date)) for trade_date in np.asarray(day_ints).tolist()]
    code_list = [str(stock_code) for stock_code in codes]
    try:
        status_df = wide_store.load(status_mod.TABLE, day_list, code_list)
    except Exception:                                   # noqa: BLE001
        return None
    if status_df is None or not len(status_df):
        return None
    status_array = status_df.reindex(index=day_list, columns=code_list).to_numpy()
    known = status_array != status_mod.UNKNOWN
    mask = np.zeros(status_array.shape, dtype=bool)
    mask[known] = (status_array[known] & status_mod.ST) > 0
    unknown_cols = np.where((~known).any(axis=0))[0]
    if unknown_cols.size and st_flags is not None:
        for j in unknown_cols:
            col = st_flags.get(code_list[j]) or []
            for span in col:
                try:
                    span_start, e = int(span[0]), int(span[1])
                except (TypeError, ValueError, IndexError):
                    continue
                lo = int(np.searchsorted(day_ints, span_start, side="left"))
                hi = int(np.searchsorted(day_ints, e, side="right"))
                if hi > lo:
                    sel = slice(lo, hi)
                    mask[sel, j] = np.where(known[sel, j], mask[sel, j], True)
    return mask


def st_matrix(codes: Sequence[str], day_ints: np.ndarray, st_flags: Dict) -> np.ndarray:
    """ST 区间掩码矩阵（rows=交易日, cols=code, True=当日处于 ST/退市警示区间）。

    2026-11-03 从 `equity_candidates/resolve.py` 下移到这里：它是**纯计算**（零 IO），
    且被两处共用 —— 实验池解析（`resolve_pool`）与基准指数成分构建
    （`benchmark/custom/pool_rules.py::smallfreecapliq_members`）。放在纯计算核心可让 `benchmark` 只依赖
    `equity_candidates.pool_core`，不必碰 `equity_candidates.resolve` 的重模块。

    **2026-11-09 起先试 `status` 位掩码表**（同口径、已落盘、毫秒级）；表缺失/读取失败
    才回退下面的区间展开。`from_status=True` 时会多一次宽表读（5 天窗口约 10MB，
    实测 <50ms），比 5000 只 × N 段的纯 Python 循环快一个量级。
    """
    fast = st_matrix_from_status(codes, day_ints, st_flags)
    if fast is not None:
        return fast
    mask = np.zeros((len(day_ints), len(codes)), dtype=bool)
    for j, stock_code in enumerate(codes):
        for span in st_flags.get(stock_code) or []:
            try:
                span_start, e = int(span[0]), int(span[1])
            except (TypeError, ValueError, IndexError):
                continue
            lo = int(np.searchsorted(day_ints, span_start, side="left"))
            hi = int(np.searchsorted(day_ints, e, side="right"))
            if hi > lo:
                mask[lo:hi, j] = True
    return mask


def sort_value(rec: Any,
               sort_factor: str = "total_mv") -> Optional[float]:
    """从估值记录取排序字段值（统一 float；缺失/非法/NaN 返回 None）。"""
    metric_value = rec.get(sort_factor) if isinstance(rec, dict) else rec
    if metric_value is None:
        return None
    try:
        float_value = float(metric_value)
    except (TypeError, ValueError):
        return None
    return float_value if math.isfinite(float_value) else None


def _mv_of(rec: Any) -> Optional[float]:
    """取 total_mv（候选有效性判据：市值必须为正且**非 NaN**）。

    2026-10-28 起剔除 NaN：历史 `mv_by_date` 里有极少数「停牌/无估值」记录写成 NaN，
    旧实现用 `mv <= 0` 判断放过了它们（NaN 比较恒为 False），结果把无市值的股票塞进池；
    现在与 `equity_candidates.resolve.resolve_pool` 的向量化实现口径一致（同样仅接受有限正值）。
    """
    if not isinstance(rec, dict):
        return None
    mv = rec.get("total_mv")
    if mv is None:
        return None
    try:
        float_value = float(mv)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(float_value) or float_value <= 0:
        return None
    return float_value


def _passes_board_filters(code: str, trade_date: str, rule: PoolRule,
                          stock_list: Any, st_flags: Any,
                          day_index: Any) -> bool:
    """board 候选空间的地基过滤：板块边界 + 上市/退市 + ST + 次新。

    只用于**本仓库两个市场**（`candidate="board"`）：先用 `market_of_code` 排掉 A 股与无法识别的代码；
    us/hk 板块池走 `pools.build_base` 的「清单快照」分支，不经本函数。
    """
    if market_of_code(code) is None:               # 非本仓库标的（A 股后缀 / 无法识别）
        return False
    comps = normalize_boards(rule.boards)
    if board_of_code(code) not in comps:          # 板块边界（A 股四块）
        return False
    if not stock_list:
        return True
    info = stock_list.get(code)
    if info is None:
        return False
    ld = str(info.get("list_date") or "")
    if ld and ld > trade_date:                             # 尚未上市
        return False
    dd = str(info.get("delist_date") or "")
    if dd and dd < trade_date:                             # 已退市
        return False
    if rule.exclude_st and is_st(code, trade_date, st_flags):   # ST / *ST / 退市警示
        return False
    if ld and rule.exclude_new_days:                   # 次新（交易日口径）
        j = day_index.get(ld) if day_index else None
        if j is not None and (day_index.get(trade_date, j) - j) < int(rule.exclude_new_days):
            return False
    if ld and rule.min_list_days:                      # 次新（自然日口径）
        if _natural_days(ld, trade_date) < int(rule.min_list_days):
            return False
    return True


def _natural_days(start_ymd: str, end_ymd: str) -> int:
    """两个 YYYYMMDD 之间的自然日数（解析失败返回一个极大值，视为「不是次新」）。"""
    try:
        import datetime as _dt
        a = _dt.datetime.strptime(start_ymd, "%Y%m%d")
        b = _dt.datetime.strptime(end_ymd, "%Y%m%d")
        return (b - a).days
    except (ValueError, TypeError):
        return 10 ** 9


# ============================================================================= #
# 三、单日名单
# ============================================================================= #
def select_day(trade_date: str, cur_day: Dict, prev_day: Dict, rule: PoolRule,
               stock_list: Optional[Dict] = None, st_flags: Optional[Dict] = None,
               universe_codes: Optional[Iterable[str]] = None,
               day_index: Optional[Dict[str, int]] = None) -> List[Tuple[str, float]]:
    """产出 d 日名单（已排序、已截断）。

    参数：
      cur_day        d 日估值记录 {ts_code: {"total_mv":…, "pb":…} 或 float}
      prev_day       d-1 日估值记录（point_in_time="t-1" 时作为排序源；首日可传 {}）
      universe_codes candidate="universe" 时的当日全市场名单（如 universe_cn[d]）
      idx            交易日 -> 下标（次新剔除需要；None 时跳过次新判定）

    返回 [(ts_code, sort_value), ...]，按 rule.ascending 排序后截取 rule.size
    （排序键 = (值, ts_code)，并列时按代码次序确定，保证多次运行结果一致）。
    """
    sort_day = prev_day if (rule.point_in_time == "t-1" and prev_day) else (cur_day or {})
    if rule.candidate == "universe":
        codes = universe_codes or ()
        pairs = []
        for stock_code in codes:
            rec = sort_day.get(stock_code)
            if _mv_of(rec) is None:                     # 与旧口径一致：市值必须为正
                continue
            metric_value = sort_value(rec, rule.sort_factor)
            if metric_value is None:
                continue
            if rule.exclude_st and st_flags and is_st(stock_code, trade_date, st_flags):
                continue
            pairs.append((stock_code, float(metric_value)))
    else:
        pairs = []
        for stock_code, rec in sort_day.items():
            if _mv_of(rec) is None:
                continue
            if not _passes_board_filters(stock_code, trade_date, rule, stock_list, st_flags or {}, day_index):
                continue
            metric_value = sort_value(rec, rule.sort_factor)
            if metric_value is None:
                continue
            pairs.append((stock_code, float(metric_value)))

    # 并列值的次序由 ts_code 决定（确定性）：旧实现按 Python set 迭代兜底，逐次运行可能不同
    pairs.sort(key=lambda x: (x[1], x[0]), reverse=not rule.ascending)
    if rule.size:
        pairs = pairs[: int(rule.size)]
    return pairs


# ============================================================================= #
# 四、整段时间轴
# ============================================================================= #
def is_reselect(trade_date: str, trade_days: Sequence[str], day_index: Dict[str, int], rule: PoolRule) -> bool:
    """d 日是否重选名单（daily 恒 True；monthly 仅在 monthly_switch 后每月首个交易日）。"""
    if rule.rebalance == "daily":
        return True
    switch = str(rule.monthly_switch or "")
    if trade_date < switch:
        return True                        # 切换前仍为日频
    i = day_index.get(trade_date)
    if not i:                              # 首日
        return True
    prev = trade_days[i - 1]
    return prev[:6] != trade_date[:6]               # 每月首个交易日


def build_series(trade_days: Sequence[str], load_day: Callable[[str], Dict], rule: PoolRule,
                 stock_list: Optional[Dict] = None, st_flags: Optional[Dict] = None,
                 universe_pool: Optional[Dict[str, List[str]]] = None,
                 limit: Optional[int] = None, days: Optional[Sequence[str]] = None,
                 progress: Optional[Callable[[int, int, str, int], None]] = None
                 ) -> Tuple[Dict[str, List[str]], Dict[str, List[Tuple[str, float]]]]:
    """按 rule 生成整段时间轴的名单。

    trade_days   交易日序列（升序 YYYYMMDD，用于次新下标与月频「前一交易日」判定）
    load_day     d -> 估值记录 dict（由调用方注入读盘函数，本模块不碰 IO）
    universe_pool candidate="universe" 时的 {d: [ts_code]} 点-in-time 宇宙名单
    limit        只处理前 N 个交易日（小样本试跑）
    days         实际迭代的日期子集（缺省= trade_days；如只迭代有估值文件的日子）
    progress     进度回调 (已完成天数, 总天数, 当日, 当日入选只数)

    返回 (pools, details)：
      pools   {d: [ts_code, ...]}
      details {d: [(ts_code, sort_value), ...]}
    """
    rule.validate()
    if rule.candidate == "universe" and not universe_pool:
        raise SystemExit("[pooling] candidate=universe 时必须给 universe_pool（点-in-time 宇宙名单）")
    days = list(days if days is not None else trade_days)
    if limit:
        days = days[: int(limit)]
    if rule.candidate == "universe" and universe_pool:
        days = [trade_date for trade_date in days if trade_date in universe_pool]   # 与宇宙名单对齐（避免末日空池）

    day_index = {trade_date: i for i, trade_date in enumerate(trade_days)}
    pools: Dict[str, List[str]] = {}
    details: Dict[str, List[Tuple[str, float]]] = {}
    last_pairs: List[Tuple[str, float]] = []
    prev_day: Dict = {}
    cache: Dict[str, Dict] = {}

    def _day(trade_date: Any) -> str:
        if trade_date not in cache:
            cache[trade_date] = load_day(trade_date) or {}
        return cache[trade_date]

    for i, trade_date in enumerate(days):
        cur = _day(trade_date)
        if is_reselect(trade_date, trade_days, day_index, rule):
            j = day_index.get(trade_date, 0)
            prev = trade_days[j - 1] if j > 0 else None
            prev_day = _day(prev) if prev else {}
            last_pairs = select_day(trade_date, cur, prev_day, rule, stock_list=stock_list,
                                    st_flags=st_flags,
                                    universe_codes=(universe_pool or {}).get(trade_date), day_index=day_index)
        pools[trade_date] = [stock_code for stock_code, _ in last_pairs]
        details[trade_date] = list(last_pairs)
        if progress:
            progress(i + 1, len(days), trade_date, len(pools[trade_date]))
    return pools, details


def derive_members(pools: Dict[str, List[str]]) -> Tuple[List[str], Dict[str, Dict]]:
    """池并集 + 每只股票的入池区间（first/last/n_days）。"""
    union = set()
    ranges: Dict[str, Dict] = {}
    for trade_date in sorted(pools):
        for stock_code in pools[trade_date]:
            union.add(stock_code)
            range_entry = ranges.setdefault(stock_code, {"first": trade_date, "last": trade_date, "n_days": 0})
            if trade_date < range_entry["first"]:
                range_entry["first"] = trade_date
            if trade_date > range_entry["last"]:
                range_entry["last"] = trade_date
            range_entry["n_days"] += 1
    return sorted(union), ranges
