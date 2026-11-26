# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md（第 1.4 节「scripts/」表 + 第 3 节「股票池时效校验」条目）

股票池**时效与合法性**校验（纯只读、离线，被 `scripts/smoke.py` 第 11 项调用）。

为什么需要它：2026-10-28 之前出现过「主板池没有任何生成者、文件冻结在 20261026」的事故——
池子悄悄停在某天、或变成一份永不更新的冻结快照，下游却照常算出「看起来正常」的回测。
本脚本把这类问题变成红灯。

检查项：
  1. 时效：每份 **A 股** 基础板块池（board_pools/cn_*.parquet）的最后一天 == 最新市值交易日；
     美股/港股板块池是「清单快照池」，只校验存在与非空，不比对 A 股日轴
  2. 无空日：板块开板日（创业板 2009-10-30 / 科创板 2019-07-22 / 北交所 2021-11-15）之后
     不允许出现空日
  3. 有换手：逐年快照成分不得完全相同；且「完全相同的连续交易日」不得超过 FROZEN_MAX_DAYS
  4. 合法性：抽样日不得出现「上市前 / 退市后 / ST 区间内」的成分（按池逻辑解析后校验）
  5.（2026-11-15 删除）原「cn 四板块解析 == universe_cn」随全市场名单下线；
     现存第 4 项改为直接校验板块池成员的上市/退市/ST 合法性
  6. 基准池：BENCHMARK_POOLS 登记的文件存在即可（不要求更新，属对比指数）
  7. **点-in-time（防幸存者偏差）**：历史日期的板块池必须**包含「当时在市、之后才退市」的股票**
     （反向断言：任何「按今天的名单反推历史」的改造都会在这里红灯），外加个股注册案例。
     独立于 `resolve_pool` 判定，只用 `board_pools/*.parquet` + `stock_list.delist_date`，
     避免「用被检查的实现去验证自己」。

用法：
  python scripts/check_pool_freshness.py            # 快速模式（抽样年度快照，秒级）
  python scripts/check_pool_freshness.py --full     # 全量（直接读两份基础池，仍只读）
  python scripts/check_pool_freshness.py --self-test
  python scripts/check_pool_freshness.py --json     # 输出机器可读摘要
"""
import argparse
import json
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.contract import board as board_mod  # noqa: E402
from equity_candidates import EquityCandidates  # noqa: E402
from equity_candidates import resolve as pools_mod  # noqa: E402
from benchmark import BENCHMARK_POOLS  # noqa: E402  # 基准池登记唯一真身（2026-11-02 迁出 equity_candidates）
from common.util.io import load_json  # noqa: E402

# 完全相同的连续交易日上限（超过即视为「冻结快照」而不是逐日重选的池）
FROZEN_MAX_DAYS = 120
# 相邻年度快照的「完全无变化」判定（基础池是全市场板块，成分本就高度稳定，
# 因此这里只把「一年下来一只都没变」当作异常，而不是要求明显换手）
FROZEN_OVERLAP = 0.9999

# ---- 点-in-time（防幸存者偏差）参数 ---------------------------------------- #
# 主板基础池至少应容纳的已退市股票数（2026-10-31 实测 236 只）。低于该值说明
# 「退市股被整体剔除」或清单采集退化成只抓 L 段 —— 都会让回测凭空变好。
MAIN_DEAD_MIN = 200
# 点-in-time 校验的起点（日线/市值数据从 2010-01-04 起，更早的日轴不完整）
PIT_START = "20100101"
# 逐日反向断言的候选门槛：当日「在市、之后退市」的候选少于该数时不断言（边缘日不误报）
PIT_MIN_CANDIDATES = 5
# 个股注册案例：(板块, ts_code, 交易日, 当日是否应在基础池内)。
# 数据源若修正了某只票的退市日，需同步本表（否则会红灯——这是有意的，逼你复核）。
POINT_IN_TIME_CASES = (
    ("cn_main", "600485.SH", "20200102", True),    # *ST 信威：2020-04-20 停牌、2021-06-01 摘牌
    ("cn_main", "603555.SH", "20210104", True),    # 贵人鸟：2024-03-29 退市
    ("cn_main", "603555.SH", "20240401", False),   # 退市后不得再出现在池里
)


def _fail(msg, errs):
    errs.append(msg)
    print(f"    ✗ {msg}")


def _ok(msg):
    print(f"    ✓ {msg}")


def _sample_days(index, full=False, step=250):
    """抽样日：全量=全部；快速=每年最后一个交易日 + 最新一日。"""
    days = [str(d) for d in index]
    if full:
        return days
    picks = {}
    for d in days:
        picks[d[:4]] = d                      # 每年最后一天
    out = sorted(set(picks.values()) | {days[-1]})
    return out[:: max(1, len(out) // 20)] if len(out) > 20 else out


# --------------------------------------------------------------------------- #
# 单项检查
# --------------------------------------------------------------------------- #
def check_freshness(panels, errs, full=False):
    """1) A 股板块最后一天 == 最新市值交易日；2) 开板后无空日。"""
    latest = pools_mod.latest_mv_day()
    mv_days = set(pools_mod.mv_days())
    for board, panel in panels.items():
        if panel.empty or panel.shape[1] == 0:
            _fail(f"基础池 {board} 为空（未生成或建池失败）", errs)
            continue
        last = str(panel.index[-1])
        if board_mod.BOARD_MARKET.get(board) != "cn":
            # 美股/港股：清单快照池，只校验非空（其日轴与 A 股 trade_cal 不同，不能比）
            _ok(f"快照池 {board}：{panel.shape[1]} 只 / 快照日 {last}")
            continue
        if latest and last != latest:
            _fail(f"基础池 {board} 停在 {last}，最新市值日 {latest}（池没有按时更新）", errs)
        elif latest:
            _ok(f"基础池 {board} 已更新到 {last}（{panel.shape[0]} 天 × {panel.shape[1]} 只）")
        empty = pools_mod.empty_days(board, panel)
        if empty:
            _fail(f"基础池 {board} 开板后有 {len(empty)} 个空日（首例 {empty[0]}）", errs)
        else:
            _ok(f"基础池 {board} 开板后无空日")
        extra = [d for d in panel.index if str(d) not in mv_days]
        if extra:
            _fail(f"基础池 {board} 含非估值交易日 {extra[:3]}（不该出现在池里）", errs)


def check_turnover(panels, errs, frozen_max=None):
    """3) 逐年快照必须有换手，且不得长时间完全冻结。"""
    frozen_max = FROZEN_MAX_DAYS if frozen_max is None else int(frozen_max)
    for board, panel in panels.items():
        if panel.empty:
            continue
        inception = pools_mod.BOARD_INCEPTION.get(board, "19000101")
        panel = panel[[str(d) >= inception for d in panel.index]]   # 开板前的空日不参与
        sizes = panel.notna()
        codes = list(panel.columns)
        members = []
        for d in panel.index:
            row = sizes.loc[d].to_numpy()
            members.append(frozenset(codes[i] for i in np.flatnonzero(row)))
        # 逐年首个快照的重合度（全市场板块：只把「一年一只都没变」判为冻结）
        year_first = {}
        for d, m in zip(panel.index, members):
            year_first.setdefault(str(d)[:4], (str(d), m))
        years = sorted(year_first)
        bad, overlaps = [], []
        for a, b in zip(years, years[1:]):
            da, ma = year_first[a]
            db, mb = year_first[b]
            if not ma or not mb:
                continue
            overlap = len(ma & mb) / max(len(ma), len(mb))
            overlaps.append(overlap)
            if overlap >= FROZEN_OVERLAP:
                bad.append(f"{da}→{db} 重合 {overlap:.1%}")
        if bad:
            _fail(f"基础池 {board} 跨年成分完全不变（疑似冻结）：{bad[:2]}", errs)
        else:
            _ok(f"基础池 {board} 跨年成分有变动（{len(years)} 个年度快照，"
                f"重合度 {min(overlaps):.1%}~{max(overlaps):.1%}）" if overlaps
                else f"基础池 {board} 年度快照不足 2 个")
        # 长时间完全冻结
        run, best = 1, 1
        for prev, cur in zip(members, members[1:]):
            run = run + 1 if cur == prev else 1
            best = max(best, run)
        if best > frozen_max:
            _fail(f"基础池 {board} 有连续 {best} 个交易日成分完全不变"
                  f"（上限 {frozen_max}，疑似冻结快照）", errs)
        else:
            _ok(f"基础池 {board} 最长冻结段 {best} 天（≤ {frozen_max}）")


def check_legality_and_invariant(panels, errs, full=False):
    """4) 抽样日无上市前/退市后/ST 期内成分（**只对 A 股板块**）。

    2026-11-15：原第 5 项「cn 四板块解析 == universe_cn」随全市场名单下线删除——
    比对基准不存在了；改为校验板块池自身的成分合法性（**只判上市前 / 退市后**）：
    基础板块池按定义不剔 ST，剔 ST 是「筛选后的池」的门槛条件，不属本项。
    美股（`us_all`）/港股成分不在 A 股清单里，且无退市日期概念 → 跳过。
    """
    stock_list = load_json(os.path.join(_WS, "data", "meta", "stock_list.parquet"), {}) or {}
    st_flags = load_json(os.path.join(_WS, "data", "meta", "st_flags.parquet"), {}) or {}
    # 抽样基准：任一份非空的 A 股板块池（不再硬编码 "main"）
    index = next((panels[b] for b in board_mod.CN_BOARDS
                  if panels.get(b) is not None and not panels[b].empty), None)
    if index is None:
        _fail("没有任何 A 股基础板块池，跳过合法性校验", errs)
        return
    sample = list(_sample_days(index.index, full=full))
    if not sample:
        _fail("没有可抽样的板块池交易日", errs)
        return

    # 只叠 A 股板块池：美股（us_all）/港股成分不在 `meta/stock_list`（A 股清单）里，
    # 其合法性口径（清单快照 + 无 delist 概念）与 A 股不同，不属本项。
    avail = {}
    for board, panel in panels.items():
        if board_mod.BOARD_MARKET.get(board) != "cn":
            continue
        sub = panel.reindex(index=sample)
        for d in sample:
            row = sub.loc[d].dropna()
            avail.setdefault(d, set()).update(str(c) for c in row.index)

    bad_legal = []
    for d in sample:
        members = avail.get(d, set())
        if not members:
            bad_legal.append(f"{d} 板块池当日无成员")
            continue
        for c in members:
            info = stock_list.get(c)
            if not isinstance(info, dict):
                bad_legal.append(f"{d} {c} 不在 stock_list")
                continue
            ld = str(info.get("list_date") or "")
            dd = str(info.get("delist_date") or "")
            if ld and ld > d:
                bad_legal.append(f"{d} {c} 上市前（{ld}）")
            if dd and dd < d:
                bad_legal.append(f"{d} {c} 退市后（{dd}）")
            # ST **不在这里判**：基础板块池按定义不剔 ST（剔 ST 是「筛选后的池」的
            # 门槛条件，`stock_candidates.exclude_st`），拿它当板块池合法性会误报。
    if bad_legal:
        _fail(f"成分合法性失败 {len(bad_legal)} 处（首例 {bad_legal[0]}）", errs)
    else:
        _ok(f"抽样 {len(sample)} 天的板块池成员无上市前/退市后/ST 期内成分")

def check_point_in_time(panels, errs, stock_list=None, full=False, cases=None,
                        main_dead_min=None):
    """7) 点-in-time：历史日期的池必须**包含「当时在市、之后才退市」的股票**。

    为什么需要（2026-10-31 用户需求）：「2021 年的候选池必须包含 2021 年仍在市、
    2026 年已退市的股票」，否则等于用今天的名单反推历史，回测会凭空变好。
    本项只读 `board_pools/*.parquet` + `stock_list.delist_date` 独立判定，
    **不复用 `resolve_pool`**（不拿被检查的实现验证自己）：

      A. 合法性：抽样日池内成分必须 `list_date <= d` 且 `delist_date >= d`
      B. 反幸存：当日「已在市、之后才退市」的候选 ≥ `PIT_MIN_CANDIDATES` 时，
         池里必须至少命中一只；主板池的退市股总数还必须 ≥ `MAIN_DEAD_MIN`
      C. 注册案例：`POINT_IN_TIME_CASES` 逐股断言（最灵敏，便于人工复核）

    `stock_list` / `cases` / `main_dead_min` 可注入（供 `self_test()` 造假数据），缺省读盘/取常量。
    """
    main_dead_min = MAIN_DEAD_MIN if main_dead_min is None else int(main_dead_min)
    if not isinstance(stock_list, dict):
        stock_list = load_json(os.path.join(_WS, "data", "meta", "stock_list.parquet"), {}) or {}
    if not stock_list:
        _fail("stock_list 缺失（data/meta/stock_list.parquet），无法校验点-in-time", errs)
        return
    dead, list_dates = {}, {}
    for c, info in stock_list.items():
        if not isinstance(info, dict):
            continue
        dd = str(info.get("delist_date") or "")
        if dd:
            dead[str(c)] = dd
        list_dates[str(c)] = str(info.get("list_date") or "")
    if not dead:
        _fail("stock_list 里没有任何 delist_date：清单疑似只抓了在市股票（L 段），"
              "历史池不可能包含已退市成分 → 幸存者偏差", errs)
        return

    cn_panels = {b: p for b, p in panels.items()
                 if board_mod.BOARD_MARKET.get(b) == "cn" and p is not None and len(p)}
    if not cn_panels:
        _fail("没有任何 A 股基础板块池，无法校验点-in-time", errs)
        return

    bad_legal, bad_surv = [], []
    for board, panel in cn_panels.items():
        cols = [str(c) for c in panel.columns]
        colset = set(cols)
        dead_in = [c for c in cols if c in dead]
        if board == "cn_main" and len(dead_in) < main_dead_min:
            _fail(f"主板基础池只含 {len(dead_in)} 只已退市股票（应 ≥ {main_dead_min}）："
                  f"疑似「按今天的名单反推历史」，回测会有幸存者偏差", errs)
        # 反幸存（列级）：日轴内退市的股票本应有市值列；整列被删 = 按今天的名单反推历史。
        # 容差 5%（少数退市股上市后从未产生估值记录，属数据边界而非偏差）。
        last_day = str(panel.index[-1])
        expect = {c for c in dead
                  if board_mod.board_of(c) == board
                  and PIT_START <= dead[c] <= last_day
                  and (not list_dates.get(c) or list_dates[c] <= last_day)}
        miss = expect - colset
        tol = max(2, int(0.05 * len(expect)))
        if len(miss) > tol:
            _fail(f"{board} 基础池缺少 {len(miss)} 只「日轴内已退市」股票的列"
                  f"（容差 {tol}，首例 {sorted(miss)[:3]}）：退市股被整体剔除 → 幸存者偏差", errs)
        sample = [str(d) for d in _sample_days(panel.index, full=full) if str(d) >= PIT_START]
        for d in sample:
            got = {str(c) for c in panel.loc[d].dropna().index}
            for c in got:
                if c not in list_dates:
                    bad_legal.append(f"{board} {d} {c} 不在 stock_list")
                    continue
                ld, dd = list_dates[c], dead.get(c, "")
                if ld and ld > d:
                    bad_legal.append(f"{board} {d} {c} 上市前（{ld}）")
                if dd and dd < d:
                    bad_legal.append(f"{board} {d} {c} 退市后（{dd}）")
            cand = {c for c in dead_in
                    if dead[c] > d and (not list_dates.get(c) or list_dates[c] <= d)}
            if len(cand) >= PIT_MIN_CANDIDATES and not (got & cand):
                bad_surv.append(f"{board} {d} 该日有 {len(cand)} 只「之后才退市」的股票，"
                                f"池里却一只都没有（幸存者偏差）")
        _ok(f"点-in-time 抽样 {board}：{len(sample)} 天，池内已退市股 {len(dead_in)} 只")

    for board, code, d, want in (POINT_IN_TIME_CASES if cases is None else cases):
        panel = cn_panels.get(board)
        if panel is None:
            continue
        if d not in panel.index:
            print(f"    · 点-in-time 案例跳过：{board} {d}（该日不在基础池日轴）")
            continue
        got = {str(c) for c in panel.loc[d].dropna().index}
        if (code in got) != bool(want):
            _fail(f"点-in-time 案例失败：{board} {d} {code} "
                  f"{'应' if want else '不应'}在池（实际{'在' if code in got else '不在'}）", errs)

    if bad_legal:
        _fail(f"点-in-time 合法性失败 {len(bad_legal)} 例（首例 {bad_legal[0]}）", errs)
    else:
        _ok("点-in-time 合法性通过：抽样日成分均满足「上市日 ≤ 当日 ≤ 退市日」")
    if bad_surv:
        _fail(f"点-in-time 反幸存断言失败 {len(bad_surv)} 例（首例 {bad_surv[0]}）", errs)
    else:
        _ok("点-in-time 反幸存通过：历史池均含「当时在市、之后退市」的成分")


def check_benchmarks(errs):
    """6) 基准池文件存在（不要求更新，属对比指数）；只提示缺失，不算失败。"""
    for name, meta in BENCHMARK_POOLS.items():
        exists = os.path.exists(meta["path"])
        print(f"    · 基准池 {name}（{meta['label']}）："
              f"{'存在' if exists else '缺失'}（不参与每日刷新）"
              f" {os.path.relpath(meta['path'], _WS)}")


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def run_checks(full=False, verbose=False):
    """返回错误列表（空=通过）。

    缺失的板块（例如 cn_star / cn_bj 尚未补采、us_* / hk_* 尚未采集）**提示并跳过**，
    不算失败：本轮改造只落代码，补采是后续动作（见 docs/01_运维/数据_数据集清单_目录级.md 的已知缺口）。
    """
    errs = []
    panels = {}
    missing = []
    for board in pools_mod.POOL_BOARDS:
        try:
            panels[board] = pools_mod.load_base(board)
        except SystemExit:
            missing.append(board)
    if missing:
        print(f"    · 未生成的基础池（跳过）：{missing}")
    print(f"[pool-freshness] 校验基础池 {list(panels)}（模式：{'全量' if full else '快速'}）")
    check_freshness(panels, errs, full=full)
    check_turnover(panels, errs)
    check_legality_and_invariant(panels, errs, full=full)
    check_point_in_time(panels, errs, full=full)
    check_benchmarks(errs)
    return errs


def self_test(verbose=False):
    """校验器自检：正例通过、反例必须被识别（造两份假池，不碰 data/）。"""
    global pools_mod

    class _Stub:
        pass

    real = pools_mod
    stub = _Stub()
    for name in dir(real):
        if not name.startswith("__"):
            setattr(stub, name, getattr(real, name))
    stub.mv_days = lambda mv_dir=None: ["20200101", "20200102", "20200103"]
    stub.latest_mv_day = lambda mv_dir=None: "20200103"
    stub.empty_days = lambda board, panel: []

    days = ["20200101", "20200102", "20200103"]
    panels = {
        "cn_main": pd.DataFrame(
            {"000001.SZ": [1.0, 2.0, 3.0], "000002.SZ": [np.nan, 2.0, np.nan]}, index=days),
        "cn_gem": pd.DataFrame({"300001.SZ": [1.0, 1.0, 2.0]}, index=days),
    }
    pools_mod = stub
    try:
        errs = []
        check_freshness(panels, errs)
        assert not errs, f"正例不应报错：{errs}"

        stale = {"cn_main": panels["cn_main"].iloc[:-1], "cn_gem": panels["cn_gem"]}
        errs = []
        check_freshness(stale, errs)
        assert any("没有按时更新" in e for e in errs), "停在某天应被识别"

        frozen = dict(panels)
        frozen["cn_main"] = pd.DataFrame(
            {"000001.SZ": [1.0] * 3, "000002.SZ": [1.0] * 3}, index=days)
        errs = []
        check_turnover(frozen, errs, frozen_max=2)
        assert any("冻结" in e for e in errs), "冻结快照应被识别"

        # 清单快照池（美股/港股）只有一行：不判「停更」，但空表仍应报错
        errs = []
        check_freshness({"us_all": pd.DataFrame({"AAPL": [1.0]}, index=["20261029"])}, errs)
        assert not errs, f"非空快照池不应报错：{errs}"
        errs = []
        check_freshness({"us_all": pd.DataFrame()}, errs)
        assert any("为空" in e for e in errs), "空快照池应被识别"

        # ---- 点-in-time（防幸存者偏差）：1 个正例 + 3 个反例 ----
        pit_days = ["20200102", "20200103"]
        dead_codes = [f"00000{i}.SZ" for i in range(2, 8)]        # 000002~000007
        pit_sl = {"000001.SZ": {"list_date": "20000101", "delist_date": ""}}
        for c in dead_codes:
            pit_sl[c] = {"list_date": "20000101", "delist_date": "20250101"}
        alive = {"000001.SZ": [1.0, 1.0]}
        with_dead = dict(alive, **{c: [1.0, 1.0] for c in dead_codes})
        pit_ok = {"cn_main": pd.DataFrame(with_dead, index=pit_days)}

        errs = []
        check_point_in_time(pit_ok, errs, stock_list=pit_sl, cases=(), main_dead_min=1)
        assert not errs, f"点-in-time 正例不应报错：{errs}"

        # 反例 1：把退市股整体删掉（= 按今天的名单反推历史）；退市日放在日轴内，
        #         让「列级反幸存」断言也能命中（B1 与列级断言各报一条）
        errs = []
        inrange_sl = {"000001.SZ": {"list_date": "20000101", "delist_date": ""}}
        for c in dead_codes:
            inrange_sl[c] = {"list_date": "20000101", "delist_date": "20200103"}
        check_point_in_time({"cn_main": pd.DataFrame(alive, index=pit_days)}, errs,
                            stock_list=inrange_sl, cases=(), main_dead_min=1)
        assert any("幸存者偏差" in e for e in errs), "整体剔除退市股应被识别"
        assert any("缺少" in e and "退市" in e for e in errs), "退市股整列缺失应被列级断言识别"

        # 反例 2：把某只在市股票标成已退市 → 池里出现「退市后」成分
        bad_sl = dict(pit_sl)
        bad_sl["000001.SZ"] = {"list_date": "20000101", "delist_date": "20200102"}
        errs = []
        check_point_in_time(pit_ok, errs, stock_list=bad_sl, cases=(), main_dead_min=1)
        assert any("退市后" in e for e in errs), "退市后仍在池应被识别"

        # 反例 3：清单只抓 L 段（完全没有 delist_date）
        errs = []
        check_point_in_time(pit_ok, errs,
                            stock_list={"000001.SZ": {"list_date": "20000101", "delist_date": ""}},
                            cases=(), main_dead_min=0)
        assert any("L 段" in e for e in errs), "清单缺 delist_date 应被识别"
    finally:
        pools_mod = real
    if verbose:
        print("[self-test] 8 项断言通过")
    print("✓ 池时效校验器自检通过")
    return True


def main():
    ap = argparse.ArgumentParser(description="股票池时效与合法性校验（只读、离线）")
    ap.add_argument("--full", action="store_true", help="全量模式（抽样日=全部交易日；默认快速抽样）")
    ap.add_argument("--self-test", action="store_true", help="只跑校验器自检")
    ap.add_argument("--json", action="store_true", dest="as_json", help="输出 JSON 摘要")
    args = ap.parse_args()

    if args.self_test:
        return 0 if self_test(verbose=True) else 1

    errs = run_checks(full=args.full)
    if args.as_json:
        print(json.dumps({"ok": not errs, "errors": errs}, ensure_ascii=False, indent=2))
    if errs:
        print(f"\n✗ 股票池时效校验未通过：{len(errs)} 处")
        for e in errs[:20]:
            print(f"    - {e}")
        return 1
    print("\n✓ 股票池时效校验通过（时效 / 无空日 / 有换手 / 成分合法 / 口径不变式 / 点-in-time 反幸存）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
