# -*- coding: utf-8 -*-
"""data.store.ret_panel：A 股全市场日收益宽表的构建 + 落盘（**每日链路的一步**）。

📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/ret_panel.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:cache/factors/_shared/ret_panel

## 为什么有它（2026-11-08）

`ret_panel`（`data/cache/factors/_shared/ret_panel.parquet`，交易日 × 股票）是
**自建指数的收益分母**：`smallFreeCapLiq` / `smallCap` / `*_etf` 的等权净值、以及选股侧择时闸门
（`vol(60)` 252 日分位 <0.05 → 70% 仓）都读它。

此前它只在手工维护入口里重建。实测断更 6 个交易日，
线上日志出现「自建指数 smallFreeCapLiq 的收益宽表只到 20261029，信号日 20261106 缺 6 个交易日 →
该日按 warmup（default_pos）处理」——**闸门在那几天静默失效、恒按满仓算**，而且不报错。

所以它进了 `data/refresh.py` 的 cn 步骤表（`ret` 步，排在 `kline` / `bench_pools` 之后），
与日线同一天推进。手工重建入口只有一处：`python scripts/fetch.py build --panel ret`
（2026-11-11 起，原独立重建脚本已并入 `build` 子命令；口径仍只此一份）。

## 口径

- 收益定义 `build_ret_panel`（本文件）：
  `ret_t = hfq_close_t / hfq_close_{t-1} - 1`（停牌日 NaN、复牌首日跨停牌累计）；
- 清洗 `clean_returns`（本文件）：`|ret| > band × tol` → NaN（band = 该股该日涨跌幅上限，
  tol = `data.store.paths.CFG["ret_clean_tol"]` = 1.5），新股无涨跌幅窗口同样置 NaN。
  **只置空、不截断**，保持「缺失」语义。
- 2026-11-15 起这两个函数就住在本文件：此前它们在
  `equity_selection.multifactor.factors.runtime.behavior_engine`，build 时反向 import
  数据层 → 选股层（全仓唯一一处反向依赖）。口径只有一份，搬过来后策略侧改为向下 import。

## 时间轴与代码轴（日更为什么能补齐）

- **天数轴** = 交易日历 ∩ `wide_store::hfq_close` 的末日。`kline` 步已把宽表写穿到最新，
  所以本步一定追得上当天（不用 universe 的日轴——它建在 `kline` 之前，天然慢一天）。
- **代码轴** = 传了 `boards`（线上链路）= `universe_cn` 并集 **∩ 板块成员**，存量列一并裁掉
  （写入范围 = 策略声明范围）；不传（手工全量）= universe 并集 ∪ 现有面板列，只增不删。
- **缩轴守卫**：新面板日期数 < 旧面板 → 拒绝写（`allow_shrink=True` 才放行），防小样本覆盖正式面板。
"""
import os
from typing import Any
import shutil

import numpy as np
import pandas as pd

from data.store import paths as config
from common.util.io import load_json, read_panel_str, save_json, save_panel

#: 清洗报告（`data/` 下的 .json 会被 util.io 重定向为 parquet）
RET_CLEAN_REPORT = os.path.join(config.META, "ret_clean_report")

#: 旧口径备份（清洗前的一次性快照；存在即不覆盖）
RET_RAW_BACKUP = os.path.join(os.path.dirname(config.RET_PANEL), "ret_panel_raw.parquet")


# --------------------------------------------------------------------------- #
# 一、轴
# --------------------------------------------------------------------------- #
def _trade_days() -> Any:
    """交易日历（YYYYMMDD 字符串列表）。"""
    days = [str(day_text) for day_text in (load_json(config.TRADE_CAL, []) or [])]
    if not days:
        raise SystemExit(
            f"[ret_panel] 交易日历为空：{config.TRADE_CAL}，先跑 `python scripts/fetch.py meta`")
    return days


def _panel_last_day() -> Any:
    """`wide_store::hfq_close` 的末日（宽表不可用时返回空串）。"""
    # 2026-11-09：旧单文件缓存的 `_meta.json` 已退役，末交易日唯一来源是字段索引。
    from data.store import wide_meta

    return str(wide_meta.read_field_index("cn", "hfq_close").get("last_day") or "")


def _existing_days() -> Any:
    """现有 ret_panel 的交易日（不存在返回空列表）。"""
    if not os.path.exists(config.RET_PANEL):
        return []
    return [str(day_text) for day_text in read_panel_str(config.RET_PANEL).index]


def _board_pool_codes(boards: Any) -> set:
    """基础板块池的列并集（读 `meta/board_pools/<board>.parquet` 的 columns）。

    为什么不读全市场名单（2026-11-15，用户决议）：universe 这一层已下线，
    「代码轴 = 板块成员」由板块池自己给出；`data/` 不 import `equity_candidates`，
    所以这里直接读数据层自己产出的 parquet（只读 schema/列，不读值）。
    """
    out: set = set()
    for b in boards or ():
        path = os.path.join(config.BOARD_POOL_DIR, f"{b}.parquet")
        if not os.path.exists(path):
            raise SystemExit(
                f"[ret_panel] 基础板块池缺失：{path}\n"
                f"  请先跑：python scripts/fetch.py build --boards {b} --config <策略配置>")
        out |= {str(code_text) for code_text in read_panel_str(path).columns}
    return out


def _codes_of(days: Any, boards: Any=None) -> Any:
    """代码轴。两种口径（2026-11-15 定稿）：

    · `boards` 给定（线上链路）：= **基础板块池列并集 ∩ 板块成员**，
      **存量列同样裁掉**——写入范围必须与策略声明的范围一致；多策略并存时 `boards`
      本来就是并集（`registry.boards_union`），不存在「按某条策略删掉别人的列」。
    · `boards` 为空（手工全量 / 小样本调试）：= 全部板块池列并集 ∪ 现有面板列
      （只增不删，避免「换区间」悄悄改列集）。
    """
    if boards:
        from data.contract.board import board_filter

        pooled = _board_pool_codes(boards)
        pred = board_filter(tuple(boards))
        kept = {code_text for code_text in pooled if pred(code_text)}
        if not kept:
            raise SystemExit(
                f"[ret_panel] 板块 {'∪'.join(boards)} 的成员为空：先跑 "
                f"`python scripts/fetch.py build --boards {','.join(boards)}`")
        print(f"[ret_panel] 代码轴 = 基础板块池 {'∪'.join(boards)} 成员：{len(kept)} 只"
              f"（存量列一并裁掉）", flush=True)
        return sorted(kept)
    codes: set = set()
    pool_dir = config.BOARD_POOL_DIR
    if os.path.isdir(pool_dir):
        for fn in sorted(os.listdir(pool_dir)):
            if fn.endswith(".parquet") and not fn.endswith("_report.parquet"):
                codes |= {str(code_text) for code_text in read_panel_str(os.path.join(pool_dir, fn)).columns}
    if os.path.exists(config.RET_PANEL):
        codes.update(str(code_text) for code_text in read_panel_str(config.RET_PANEL).columns)
    if not codes:
        raise SystemExit(
            f"[ret_panel] 没有任何板块池（{pool_dir} 为空）：先跑 "
            f"`python scripts/fetch.py build --boards cn_main,cn_gem --config <策略配置>`")
    return sorted(codes)


# --------------------------------------------------------------------------- #
# 二、构建 + 落盘
# --------------------------------------------------------------------------- #
def build(*, start: Any=None, end: Any=None, clean: Any=True, tolerance: Any=None,
          allow_shrink: Any=False, dry_run: Any=False, limit: Any=0, verbose: Any=True, boards: Any=None) -> Any:
    """重建 ret_panel 并落盘（原子写）。返回清洗报告 dict。

    · `start` / `end`：区间端点（YYYYMMDD）；`end` 缺省 = `wide_store::hfq_close` 末日，
      再缺省 = 交易日历末日。`start` 缺省 = 现有面板首日（保证「重建」不是「换区间」）。
    · **区间内合并（2026-11-11）**：只重算 `[start, end]` 的行，区间外的旧行**原样保留**
      （严格区间建数不允许「改区间 = 删历史」）；缩轴守卫比对的是合并后的整表。
    · `boards`（2026-11-15）：策略声明的板块 → 代码轴裁**全部列**（含存量列），
      与宽表列轴同口径；不传 = 全市场并集且只增不删（手工全量路径）。
    · `dry_run=True` 只统计不落盘；`limit` 只建前 N 个交易日（调试，默认拒绝缩轴）。
    """
    def _p(msg: Any) -> Any:
        if verbose:
            print(f"[ret_panel] {msg}", flush=True)

    old_days = _existing_days()
    trade = _trade_days()
    end = str(end or _panel_last_day() or trade[-1])
    start = str(start or (old_days[0] if old_days else trade[0]))
    days = [day_text for day_text in trade if start <= day_text <= end]
    if limit:
        days = days[:int(limit)]
    if not days:
        raise SystemExit(f"[ret_panel] 区间 {start}~{end} 内没有交易日（检查参数）")
    codes = _codes_of(days, boards=boards)
    _p(f"区间 {days[0]}~{days[-1]}（{len(days)} 交易日）· {len(codes)} 只")

    stats = {}
    returns = build_ret_panel(
        days, codes,
        clean=clean, tol=tolerance, stats=stats,
    )
    _p(f"面板 {returns.shape[0]}×{returns.shape[1]} · 非空占比 {float(returns.notna().to_numpy().mean()):.1%}")
    if stats.get("enabled"):
        _p(f"清洗：置空 {stats.get('n_nulled')} 格"
           f"（不可能收益 {stats.get('n_nulled_impossible')} + 新股窗口 {stats.get('n_nulled_ipo')}）"
           f"· tol={stats.get('tol')}")
    else:
        _p(f"清洗已关闭（{stats.get('reason', 'no-clean')}）")

    if dry_run:
        _p("dry-run：不落盘")
        return stats

    # 区间外旧行原样保留（严格区间：改区间不得删历史）——只覆盖 [start, end] 的行。
    merged = returns
    if old_days:
        old_panel = read_panel_str(config.RET_PANEL)
        keep = old_panel.drop(index=list(returns.index), errors="ignore")
        if len(keep):
            merged = pd.concat([keep, returns]).sort_index()
            _p(f"区间外保留 {len(keep)} 行（旧面板 {len(old_panel)} 行 → 合并后 "
               f"{len(merged)} 行）")

    if boards:
        # 列轴同样要收敛：区间外旧行带来的是全市场列，不裁就永远缩不掉
        merged = merged.reindex(columns=list(codes))
        _p(f"列轴按板块 {'∪'.join(boards)} 裁：面板列 → {merged.shape[1]} 只")

    if old_days and len(merged) < len(old_days) and not allow_shrink:
        raise SystemExit(
            f"[ret_panel] 拒绝缩轴：合并后 {len(merged)} 行 < 旧面板 {len(old_days)} 行。\n"
            "  这是「小样本覆盖正式面板」的典型误操作；确需缩轴请显式传 allow_shrink")

    # 旧口径备份（只做一次，避免把已清洗版本反复覆盖成 raw）
    if not os.path.exists(RET_RAW_BACKUP) and os.path.exists(config.RET_PANEL):
        os.makedirs(os.path.dirname(RET_RAW_BACKUP), exist_ok=True)
        shutil.copy2(config.RET_PANEL, RET_RAW_BACKUP)
        _p(f"旧面板已备份 → {RET_RAW_BACKUP}")

    save_panel(merged, config.RET_PANEL)
    _p(f"已写 {config.RET_PANEL}（{merged.shape[0]}×{merged.shape[1]}）")

    report = dict(stats)
    report.update({"panel": config.RET_PANEL, "rows": int(merged.shape[0]),
                   "cols": int(merged.shape[1]), "start": days[0], "end": days[-1],
                   "rows_rebuilt": int(returns.shape[0])})
    save_json(report, RET_CLEAN_REPORT)
    _p(f"清洗报告 → {RET_CLEAN_REPORT}.parquet")
    return report


def refresh_daily(start: Any=None, end: Any=None, boards: Any=None) -> Any:
    """`data/refresh.py` 的 `ret` 步入口：把面板推进到最新交易日，成功返回 0。

    `start` / `end`（2026-11-11）：严格区间（`scripts/fetch.py build --config …` 传策略区间）；
    缺省 = 现有面板首日 ~ 宽表末日（每日增量口径不变）。区间外的旧行始终保留。
    `boards`（2026-11-15）：策略声明的板块 → 代码轴裁全部列（含存量列）；
    不传 = 全市场并集且只增不删（手工全量路径，线上默认传策略板块）。

    返回值的语义见 `refresh._run_step`：**int 被当退出码**，所以成功必须返回 0。
    """
    build(start=start, end=end, boards=boards)
    return 0


def last_day() -> str:
    """现有面板末日（诊断/报告用；面板不存在返回空串）。"""
    days = _existing_days()
    return days[-1] if days else ""


# --------------------------------------------------------------------------- #
# 一、收益面板构建与清洗（2026-11-15 从 `factors/runtime/behavior_engine.py` 迁入）
#
# 为什么搬到这里：收益面板是本文件产出的数据集，原来 build 时要反向 import 选股层的因子
# 引擎（`data → equity_selection`，全仓唯一一处数据层反向依赖）。口径只有一份、不能复制，
# 于是把实现搬到数据层，策略侧（`factors/runtime/behavior_engine.py` 等）改为向下 import。
#
# 唯一一处「数据层借用市场规则」：`clean_returns` 用 `validation.backtest.limits.LimitRule`
# 取该股该日的涨跌幅上限（主板 10% / 创业板 2020-08-24 起 20% / ST 5% / 科创板 20% /
# 北交所 30%）。那是监管市场规则的唯一真身，复制一份立刻出现两套口径；`LimitRule` 是纯函数
# （无 IO、无状态），**函数内延迟 import**，模块加载期不成环。
# --------------------------------------------------------------------------- #
def cached_panel(name: Any, trade_days: Any, union: Any) -> Any:
    """取宽表切片（`data/wide_store`）；不可用返回 None（调用方自行回退逐股读盘）。"""
    try:
        from data.store import wide_store
        got = wide_store.ensure([name], trade_days, union, verbose=False)
        if any(value == "error" for value in got.values()):
            return None
        return wide_store.load(name, trade_days, union)
    except Exception:  # noqa: BLE001 —— 宽表只是加速件，坏了一律回退
        return None


def prev_trade_days(days: Any, n: Any=20) -> Any:
    """在 days 前补 n 个交易日（首日收益口径用）。

    收益面板原实现是「按股票自身有效序列」做 pct_change，切片首日也有收益；从宽表
    （交易日网格）算时必须带上若干前置交易日，才能在与原实现相同的口径下得到首日/复牌首日的收益。
    """
    cal = [str(day_text) for day_text in (load_json(config.TRADE_CAL, []) or [])]
    days = [str(day_text) for day_text in days]
    if not cal or not days:
        return days
    try:
        start = cal.index(days[0])
    except ValueError:
        return days
    return cal[max(0, start - int(n)):start] + days


#: 清洗容差倍数兜底值（真身 `data.store.paths.CFG["ret_clean_tol"]`，此处只兜底）
DEFAULT_RET_CLEAN_TOL = 1.5

#: ST 区间表 / 上市日期表的进程内缓存（`clean_returns` 在面板构建热路径上被反复调用）
_META_CACHE: dict = {}


def _clean_tol() -> Any:
    """当前应使用的清洗容差倍数（配置真身 → 兜底常量）。"""
    try:
        return float((config.CFG or {}).get("ret_clean_tol", DEFAULT_RET_CLEAN_TOL))
    except (TypeError, ValueError):
        return DEFAULT_RET_CLEAN_TOL


def _meta(kind: Any) -> Any:
    """读并缓存 `st_flags`（kind='st'）/ `stock_list`（kind='sl'）→ dict。"""
    if kind not in _META_CACHE:
        path = config.ST_FLAGS if kind == "st" else config.STOCK_LIST
        try:
            _META_CACHE[kind] = dict(load_json(path, {}) or {})
        except Exception:  # noqa: BLE001 —— 元数据缺失时退化为「不做 ST/新股判定」
            _META_CACHE[kind] = {}
    return _META_CACHE[kind]


def _spans_mask(dates_int: Any, spans: Any) -> Any:
    """ST 区间掩码：`spans = [[start, end], ...]`（YYYYMMDD 闭区间）。"""
    mask = np.zeros(len(dates_int), dtype=bool)
    for span in spans or []:
        try:
            series_value, e = int(span[0]), int(span[1])
        except (TypeError, ValueError, IndexError):
            continue
        mask |= (dates_int >= series_value) & (dates_int <= e)
    return mask


def clean_returns(returns: Any, trade_days: Any=None, codes: Any=None, *, tol: Any=DEFAULT_RET_CLEAN_TOL,
                  st_flags: Any=None, stock_list: Any=None, extremes: Any=20, verbose: Any=False) -> Any:
    """把「物理上不可能」的日收益置 `NaN`，返回 `(清洗后面板, report)`。

    判据（两类，都只置 NaN、**不截断**，避免制造「恰好涨停」的假信号）：

    1. `|ret| > band × tol`：band = 该股该日的涨跌幅上限（`validation.backtest.limits.LimitRule`
       口径：主板 10% / 创业板 2020-08-24 起 20% / ST 5% / 科创板 20% / 北交所 30%）。
       这类格子来自停牌复牌跨期累计与复权断点，实测 002506.SZ 2015-08-12 = +986%。
    2. 新股无涨跌幅窗口（`LimitRule.ipo_free_mask`）：首日 +400% 是合法的，但不可成交，
       且所有候选池都已剔次新，置空只清噪声、不影响选股。

    `tol=None` → **关闭清洗**（A/B 复现旧口径）。非 A 股（无涨跌幅限制）不判。

    report：`{enabled, tol, n_nulled, n_nulled_ipo, n_codes, by_year, extremes}`
    （`extremes` = |ret| 最大的前 `extremes` 个被清格子，供审计）。
    """
    if returns is None or len(returns) == 0 or len(getattr(returns, "columns", [])) == 0:
        return returns, {"enabled": False, "reason": "empty", "n_nulled": 0}
    if tol is None:
        return returns, {"enabled": False, "reason": "tol=None", "n_nulled": 0}
    tol = float(tol)
    if tol <= 0:
        return returns, {"enabled": False, "reason": f"tol={tol}", "n_nulled": 0}

    from validation.backtest.limits import LimitRule

    days = [str(day_text) for day_text in (trade_days if trade_days is not None else returns.index)]
    cols = [str(code_text) for code_text in (codes if codes is not None else returns.columns)]
    if len(days) != len(returns) or len(cols) != len(returns.columns):
        returns = returns.reindex(index=days, columns=cols)

    dates_int = np.array([int(day_text) for day_text in days], dtype="int64")
    year_of = np.array([day_text[:4] for day_text in days], dtype=object)
    st_all = st_flags if st_flags is not None else _meta("st")
    sl_all = stock_list if stock_list is not None else _meta("sl")
    first_day = days[0]

    values = returns.to_numpy(dtype="float64", copy=True)
    n_nulled = 0
    n_ipo = 0
    n_codes = 0
    by_year: dict = {}
    peaks = []                                 # (|ret|, date, code, ret)

    for j, code in enumerate(cols):
        rule = LimitRule.for_code(code)
        if not rule.judges:                    # 美股 / 港股 / 未知板块：无涨跌幅限制，不判
            continue
        col = values[:, j]
        finite = np.isfinite(col)
        if not finite.any():
            continue
        band = rule.pct_vector(dates_int, _spans_mask(dates_int, st_all.get(code)))
        bad = finite & (np.abs(col) > band * tol)

        free = np.zeros(len(days), dtype=bool)
        info = sl_all.get(code) or {}
        list_date = str(info.get("list_date") or "")
        # 只对「面板内上市」的股票套用无限制窗口：上市早于面板起点时 searchsorted 会落到
        # 首行，把 5 个正常交易日误清空（`LimitRule.build_map` 也有同样的位置语义陷阱）。
        if list_date and list_date >= first_day:
            free = rule.ipo_free_mask(dates_int, list_date) & finite

        hit = bad | free
        if not hit.any():
            continue
        n_codes += 1
        n_ipo += int(np.count_nonzero(free & ~bad))
        n_nulled += int(np.count_nonzero(hit))

        ys = year_of[hit]
        for year_text in np.unique(ys):
            by_year[str(year_text)] = by_year.get(str(year_text), 0) + int(np.count_nonzero(ys == year_text))
        if extremes:
            for index_pos in np.nonzero(bad)[0]:
                peaks.append((abs(float(col[index_pos])), days[index_pos], code, float(col[index_pos])))

        col[hit] = np.nan
        values[:, j] = col

    cleaned = pd.DataFrame(values, index=returns.index, columns=returns.columns)
    peaks.sort(key=lambda peak_item: -peak_item[0])
    report = {
        "enabled": True,
        "tol": tol,
        "n_days": len(days),
        "n_codes": int(n_codes),
        "n_nulled": int(n_nulled),
        "n_nulled_ipo": int(n_ipo),
        "n_nulled_impossible": int(n_nulled - n_ipo),
        "by_year": dict(sorted(by_year.items())),
        "extremes": [{"date": day_text, "ts_code": code_text, "ret": value, "abs": a}
                     for a, day_text, code_text, value in peaks[:int(extremes)]],
    }
    if verbose:
        print(f"[ret-clean] 置空 {n_nulled} 格（不可能收益 {report['n_nulled_impossible']}"
              f" + 新股窗口 {n_ipo}），涉及 {n_codes} 只 / {len(days)} 个交易日，tol={tol}",
              flush=True)
    return cleaned, report


def build_ret_panel(trade_days: Any, union: Any, *,
                    clean: Any=True, tol: Any=None, stats: Any=None) -> Any:
    """构造后复权日收益面板 ret_panel（ret_t = hfq_close_t / hfq_close_{t-1} - 1，停牌日 NaN）。

    数据只来自 `hfq_close` 宽表（含前 10 日预热行）；宽表缺失直接报错。

    `clean=True`（缺省）→ 出口统一过 `clean_returns`：把停牌复牌跨期累计出来的
    不可能收益（单日 ±数百个百分点）与新股无限制窗口置 NaN。该清洗**幂等**，
    读一份已清洗的面板再清洗一次不会改变数值。

    `tol=None` → 取配置真身 `CFG["ret_clean_tol"]`（1.5）；`clean=False` 或
    `tol=0` → 关闭（A/B 复现旧口径）。`stats` 传 dict 时回填清洗报告。
    """
    rows = prev_trade_days(trade_days)
    panel_df = cached_panel("hfq_close", rows, sorted(union))
    if panel_df is None:
        raise RuntimeError(
            "[ret_panel] hfq_close 宽表不可用（分片缺失或落后）：先补数 "
            "`python scripts/fetch.py fetch-data --task kline`")
    close = panel_df.astype(float)
    # 等价于「按股票自身有效序列 pct_change」：停牌日 NaN、复牌首日跨停牌累计
    returns = close / close.ffill().shift(1) - 1.0
    returns = returns.reindex(index=[str(day_text) for day_text in trade_days], columns=sorted(union))

    if clean:
        returns, report = clean_returns(returns, tol=_clean_tol() if tol is None else tol, verbose=False)
        if stats is not None:
            stats.update(report)
    return returns


__all__ = ["RET_CLEAN_REPORT", "RET_RAW_BACKUP", "build", "last_day", "refresh_daily",
           "cached_panel", "prev_trade_days", "DEFAULT_RET_CLEAN_TOL",
           "clean_returns", "build_ret_panel"]
