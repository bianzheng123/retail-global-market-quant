# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/freshness/verify.py
📌 数据登记: docs/01_运维/数据_数据集清单_文件级.md @ DATA-ANCHOR:log/data/reports/verify_report
verify：数据体检（新鲜度与一致性）。汇总名单覆盖与日线质量，输出 verify_report.json 与摘要。

> 本模块只做「读落盘文件 + 对比」：板块清单用 `data.contract.board.ALL_BOARDS`（口径真身），
> 名单 / 板池文件用 `data.store` 的路径常量与 `util.io` 直读；线上策略并集由调用方
> （`data/refresh.py`）以 `live_codes=` 传入。**不 import `equity_candidates`**。

检查项（2026-11-15：`名单覆盖` 随 universe 下线删除，四项）：
  1. 板块池时效：基础板块池（声明的板块，缺省 cn_main/cn_gem/cn_star/cn_bj）最后日期 vs 最新交易日
  2. 日线覆盖：raw_kline 列集合 / **板块并集 ∪ 线上策略并集**，
     并分列两块（板块并集只作观察值 vs 线上实际用到的票；后者缺失才是线上事故）
  3. OHLC 合法性：high>=low、close>0、high>=max(open,close)、low<=min(open,close)
  4. 停牌缺失：相对交易日历的缺失 bar 比例
  5. 复权因子连续性：相邻日 factor 跳变（>5% 计为一次除权/除息事件）

用法（本模块是库，无命令行入口）：`data/refresh.py` 在 cn 抓数最后一步进程内调用
`run(live_codes=...)`；**只有 A 股有体检**（港美缺口见 `data/refresh.py` 的模块说明）。
"""
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _SRC)
import glob
import json
import os
from typing import Any
import time

import numpy as np
import pandas as pd

from data.contract.board import ALL_BOARDS
from data.store import paths as config, wide_store, wide_meta
from common.util.io import load_any, load_json, read_panel_str, save_json


def load_code(path: Any) -> Any:
    return load_any(path, {})


def _board_codes(board: str) -> set:
    """基础板块池的成员（列集合）。缺失/坏片返回空集，不阻断体检。

    `universe` 下线后，「名义上界」= 板块并集：它才是写入范围与面板列轴的上界。
    """
    path = os.path.join(config.BOARD_POOL_DIR, f"{board}.parquet")
    if not os.path.exists(path):
        return set()
    try:
        return {str(code_text) for code_text in read_panel_str(path).columns}
    except Exception:                       # noqa: BLE001  坏片不阻断体检
        return set()


def _base_days(board: str) -> list:
    """基础板块池的 index（逐日宽表；缺失/坏片返回空列表，不阻断体检）。"""
    path = os.path.join(config.BOARD_POOL_DIR, f"{board}.parquet")
    if not os.path.exists(path):
        return []
    try:
        panel_df = read_panel_str(path)
    except Exception:                       # noqa: BLE001  坏片不阻断体检
        return []
    return [str(day_text) for day_text in panel_df.index]


def verify_data(*, sample: Any=200, live_codes: Any=(), boards: Any=()) -> "CheckReport":
    """跑体检并落 `verify_report.json`。`live_codes` = 线上策略并集（由调用方传入）。

    返回 `CheckReport`（2026-11-12 起统一自检结构），四项检查（2026-11-15 删「名单覆盖」）：
    `板块池时效 / 日线覆盖·线上并集 / 日线覆盖·板块并集 / 行情质量`。

    `boards`（2026-11-13）：**策略声明的板块**（全局名）。只检查这些板块的池时效——
    「策略写 `[main, gem]`，却因为 `cn_star`/`cn_bj` 没建而报 FAIL」是无意义噪声；
    未声明（空）时保持旧行为（检查全部 A 股板块，只作观察值）。

    **落盘 json 结构**（2026-11-15）：`base_pools` / `kline` / `quality` 三块由
    `CheckReport.extra` 平铺保留（原 `universe` 块随全市场名单一起删除）。

    覆盖口径（2026-11-15 定稿，用户决议「只要 base_pools / pool / 候选股」）：
      · `board` = 基础板块池列并集（写入范围 / 面板列轴的名义上界）；
      · `live`  = 线上策略并集（predict/ 登记的策略实际会选到的票）——**线上真正要求**。
    日线覆盖对「线上并集」必须 100%，对「板块并集」只作观察值（`WARN`，不阻断）。

    **`live_codes` 为空不再判通过**（2026-11-13）：空集意味着「不知道线上要哪些票」，
    可能是策略解析失败后回退全市场抓数——此时静默 PASS 会把真正的故障藏起来。
    """
    t0 = time.time()
    live_codes = set(live_codes or ())
    scoped_boards = [str(b) for b in (boards or ()) if str(b) in ALL_BOARDS]
    check_boards = scoped_boards or list(ALL_BOARDS)
    base_days = {b: _base_days(b) for b in check_boards}
    board_codes: set = set()
    for b in check_boards:
        board_codes |= _board_codes(b)
    union = sorted(board_codes)
    trade_days = load_json(config.TRADE_CAL, [])
    fails = load_json(config.KLINE_FAIL, {})
    start_c = config.d2c(config.CFG["start"])

    report = {}
    # 1. 基础板块池覆盖（universe 那一项随全市场名单下线删除）
    report["base_pools"] = {
        b: {"n_dates": len(days), "last": (days[-1] if days else None),
            "expected_last": (trade_days[-1] if trade_days else None)}
        for b, days in base_days.items()
    }

    # 2. 日线覆盖（**分片口径**：列集合 = 各年分片 schema 的并集，不再列举按票目录）
    def _codes_of(field: str) -> set:
        years = sorted(set(wide_meta.frozen_years("cn", field))
                       | ({wide_meta.incremental_year("cn", field)} - {""}))
        out = set()
        for year_text in years:
            out |= set(wide_store.codes_of_year(field, year_text))
        return out

    raw_files = _codes_of("raw_close")
    hfq_files = _codes_of("hfq_close")
    union_set = set(union)
    report["kline"] = {
        "board_n": len(union_set),
        "raw_n": len(raw_files & union_set),
        "hfq_n": len(hfq_files & union_set),
        "coverage_raw_pct": round(len(raw_files & union_set) / max(len(union_set), 1) * 100, 1),
        "coverage_hfq_pct": round(len(hfq_files & union_set) / max(len(union_set), 1) * 100, 1),
        # 线上并集覆盖（必须 100%）：板块并集缺几只是数据缺口，线上并集缺就是事故
        "live_n": len(live_codes),
        "live_raw_n": len(raw_files & live_codes),
        "live_coverage_raw_pct": round(len(raw_files & live_codes) / max(len(live_codes), 1) * 100, 1),
        "live_missing": sorted(live_codes - raw_files)[:10],
        "fail_n": len(fails),
        # 失败清单已升级为 {code: {reason, fail_count, last_try_day}}（2026-11-09）
        "fail_samples": {k: (value.get("reason") if isinstance(value, dict) else str(value))
                         for k, value in list(fails.items())[:10]},
    }

    # 3/4/5. 抽样体检（**矩阵化**：一次读回 samples × 全区间，向量化判定）
    samples = sorted(raw_files & union_set)[:sample]
    days = [day_text for day_text in trade_days if day_text >= start_c]
    ohlc_bad = missing_bars = factor_jumps = 0
    missing_total = len(samples)
    if days and samples:
        # 宽表只有 `raw_open/close/vol/amount`（无 raw_high/low），而有 `hfq_high/low`。
        # OHLC 自洽必须在**同一坐标系**里判：用 hfq 四列（open/high/low/close 都是后复权）。
        o, h, l, code_text = (wide_store.load(item, days, samples)
                      for item in ("hfq_open", "hfq_high", "hfq_low", "hfq_close"))
        if all(item is not None for item in (o, h, l, code_text)):
            # 全转 numpy 再算，避免 DataFrame 之间按列名对齐产生的错位
            oa, ha, la, ca = (item.to_numpy(dtype="float64") for item in (o, h, l, code_text))
            valid = ~np.isnan(ha) & ~np.isnan(la) & ~np.isnan(ca)
            # ⚠️ 不能用 np.fmax/np.fmin：它们**忽略 NaN**（fmax(nan, c) = c），会让
            # 「open 缺失但 high/low/close 有值」的行被误判成 high<close。显式降级为只比 close。
            hi_ref = np.where(np.isnan(oa), ca, np.maximum(oa, ca))
            lo_ref = np.where(np.isnan(oa), ca, np.minimum(oa, ca))
            # 容差 1e-6 相对：`hfq = raw × adj` 逐列独立计算，high 与 close 同为最高价时
            # 会有 ~1e-4 的浮点尾差（实测 000001.SZ 20071120：high=1076.1899 vs close=1076.1900），
            # 不加容差会把正常 bar 全判成「high < close」。
            tol = 1e-6
            with np.errstate(invalid="ignore"):
                bad = ((ha < la * (1 - tol)) | (ca <= 0)
                       | (ha < hi_ref * (1 - tol)) | (la > lo_ref * (1 + tol)))
            ohlc_bad = int(np.sum(bad & valid))
            missing_bars = int(np.isnan(ca).sum())
        adj = wide_store.load("adj_factor", days, samples)
        if adj is not None:
            ratio = adj.pct_change(fill_method=None).abs()
            factor_jumps = int((ratio > 0.05).to_numpy().sum())

    report["quality"] = {
        "sample_n": len(samples),
        "ohlc_bad_bars": ohlc_bad,
        "missing_bars_avg": round(missing_bars / max(missing_total, 1), 1),
        "factor_jumps_ge5pct": factor_jumps,
    }

    # ---- 统一自检结构（2026-11-12）：读数全部取自上面四块，不重算 ----
    from data.contract.integrity_check import CheckReport

    rep = CheckReport(
        dataset="verify",
        scope="cn · 样本 %d 只 · %s~%s" % (len(samples), start_c,
                                          days[-1] if days else "—"),
        elapsed=round(time.time() - t0, 2),
        extra=report,                    # 旧四块（universe/base_pools/kline/quality）平铺保留
    )

    bp = report["base_pools"]
    late = ["%s=%s" % (b, (value.get("last") or "—"))
            for b, value in bp.items()
            if value.get("expected_last") and str(value.get("last") or "") < str(value["expected_last"])]
    # 未声明板块 = 旧行为（全 4 板块）→ 只作观察值，不因「策略根本不用的板块」报 FAIL；
    # 声明了板块 = 这些板块必须追平（策略真的依赖它的成员）。
    rep.add("板块池时效", not late,
            ("检查板块 %s · " % "、".join(check_boards))
            + ("全部追平 %s" % next(iter(bp.values()))["expected_last"]
               if (not late and bp) else ("落后：%s" % "、".join(late) if late else "无板块池")),
            warn=not scoped_boards)

    kl = report["kline"]
    rep.add("日线覆盖·线上并集", kl["live_n"] > 0 and kl["live_coverage_raw_pct"] >= 100.0,
            ("线上并集为空（未提供 live_codes）→ 不能判通过，请检查策略名单解析"
             if kl["live_n"] == 0 else
             "线上 %d 只覆盖 %.1f%%%s"
             % (kl["live_n"], kl["live_coverage_raw_pct"],
                "" if not kl["live_missing"] else "，缺 %s" % kl["live_missing"])))
    # 板块并集只作观察值：缺的里面有一部分是数据源本身没有（北交所新票/未上市）
    rep.add("日线覆盖·板块并集", kl["coverage_raw_pct"] >= 95.0,
            "raw %.1f%% / hfq %.1f%%（%d 只板块并集，只作观察值）"
            % (kl["coverage_raw_pct"], kl["coverage_hfq_pct"], kl["board_n"]),
            warn=True)

    q = report["quality"]
    # 行情质量只作观察：原链路从不因 OHLC 抽检结果停步（违规 bar 可能是老数据的历史脏点）
    rep.add("行情质量", q["ohlc_bad_bars"] == 0,
            "OHLC 违规 %d bar · 缺失 %.1f 行/票 · 复权跳变 %d 次"
            % (q["ohlc_bad_bars"], q["missing_bars_avg"], q["factor_jumps_ge5pct"]),
            warn=True)

    if not rep.ok:
        rep.fix = ("python scripts/check_wide_store.py --fast（查宽表轴/质量） ｜ "
                   "python scripts/repair_data.py --scan（查缺口） ｜ "
                   "python scripts/fetch.py refresh --boards cn_main,cn_gem（补数）")

    payload = rep.to_dict()
    save_json(payload, config.VERIFY_REPORT)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    print("[verify] 报告 -> verify_report.json", flush=True)
    return rep
