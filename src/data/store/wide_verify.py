# -*- coding: utf-8 -*-
"""data.store.wide_verify：宽表分片的**每日增量校验**（写进每日链路的 `wide_store` 步）。

📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/wide_verify.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/ashare_daily

## 职责（顺序固定，写在 `refresh_daily` 里）

1. **年度翻篇守卫**：`wide_meta.rollover()`——把已过年份的增量片冻结（跨年才动，幂等）；
2. **七类增量校验**：轴 / 列 / 当日质量 / 后复权恒等 / 状态不变量 / 元数据自洽 / 写流水；
3. **三层索引刷新**：字段级 `_index.json` + 市场级 `_meta.json`；
4. **失败即停**：返回 1，`refresh` 的编排层停止后续步骤（不静默降级）；
5. **落报告**：`data/meta/wide_verify_report`（机读，供体检与排障引用）。

## 为什么必须进链路而不是手工脚本

宽表升格为唯一存储形态后，「写进去了」和「写对了」是两件事：`append_wide` 只会保证
**追加语义**（幂等/零写/扩列），它不保证「今天的估值真的到了市值表」「状态表与行情表同轴」
「后复权与复权因子对得上」。这些只能靠一条**每天都跑**的校验收口——否则出问题的表现是
「池子是空的、信号是错的」，而不是「任务失败」。

## 与 `scripts/check_wide_store.py` 的分工

| 脚本 | 频率 | 深度 |
|---|---|---|
| 本模块（`wide_store` 步） | 每天、跟链路一起 | 最近 N 天、抽样列，秒级 |
| `check_wide_store.py` | 手工/周频 | 全历史日轴、全片哈希、磁盘占用，分钟级 |
"""
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from data.contract.integrity_check import Check, CheckReport
from data.store import paths as config, wide_store, dataset_status as status_mod, wide_meta
from common.util.io import load_json

#: 校验覆盖的交易日数（收盘后跑，通常只有 1 天是新的；留几天容错）
LOOKBACK_DAYS = 5
#: 当日 `close` 非空率低于该值 → WARN（不是 FAIL：长假后首日、极端停牌潮都合法）
MIN_CLOSE_COVER = 0.30
#: 后复权恒等抽样的列数
IDENTITY_SAMPLE_CODES = 200
#: 报告落点（`util.io` 会把 data/ 下的 .json 落成 parquet）
REPORT_PATH = None      # 延迟到调用时取 config.META，避免循环 import


def _report_path() -> str:
    global REPORT_PATH
    if REPORT_PATH is None:
        import os
        REPORT_PATH = os.path.join(config.META, "wide_verify_report")
    return REPORT_PATH


def _check(name: str, ok: bool, detail: str, *, warn: bool = False) -> Check:
    """一项检查：`ok=False, warn=True → WARN`（偏离常态但业务上成立，不阻断链路）。

    2026-11-12 起返回 `data.contract.integrity_check.Check`（统一自检结构），不再返回裸 dict；
    落盘时由 `CheckReport.to_dict()` 转回 `{name, status, detail}`，旧结构不变。
    """
    return Check(name=name, status="PASS" if ok else ("WARN" if warn else "FAIL"),
                 detail=detail)


def _days(market: str, days: Optional[Sequence[str]]) -> List[str]:
    cal = [str(trade_date) for trade_date in (load_json(config.TRADE_CAL, []) or [])]
    frontier = str(wide_meta.read_field_index(market, "raw_vol").get("last_day") or "")
    pool = [trade_date for trade_date in cal if not frontier or trade_date <= frontier]
    if days is None:
        return pool[-LOOKBACK_DAYS:]
    return [str(trade_date) for trade_date in days if not frontier or str(trade_date) <= frontier]


def verify_incremental(market: str = "cn", days: Optional[Sequence[str]] = None,
                       verbose: bool = True,
                       boards: Optional[Sequence[str]] = None) -> CheckReport:
    """七类校验（只读）。返回 `CheckReport`（2026-11-12 起统一自检结构）。

    **旧结构不变**：`to_dict()` 里 `ok / checks[] / days / market / elapsed` 逐键保留
    （`market` / `days` 走 `extra` 平铺），落盘文件 `data/meta/wide_verify_report` 的读取方
    无需同步改。`ok=False` 时链路必须停（由 `refresh_daily` 转成退出码 1）。

    `boards`（2026-11-15）：列一致检查的基准 = `universe_panel.column_axis`（候选 ∩ 板块），
    与写盘同源；板块外多出来的列因此会被判成 `extra`（写盘范围与策略范围不一致的机械证据）。
    """
    t0 = time.time()
    days = _days(market, days)
    checks: List[Dict] = []
    if not days:
        return {"ok": False, "market": market, "days": [],
                "checks": [_check("交易日", False, "交易日历为空（先跑 meta 步）")],
                "elapsed": 0.0}

    want = days[-1]
    # ① 轴一致：行情/估值/状态三族的末交易日都要追平「行情已到货末日」
    bad_axis = []
    for table_name in list(wide_store.TABLES):
        if table_name == status_mod.TABLE:
            continue
        last = str(wide_meta.read_field_index(market, table_name).get("last_day") or "")
        if not last:
            continue                     # 该表还没建（迁移前/未使用）→ 不阻塞
        if last < want:
            bad_axis.append(f"{table_name}={last}")
    checks.append(_check("轴一致", not bad_axis,
                         f"晚于等于 {want}" if not bad_axis else f"落后：{bad_axis[:5]}"))

    # ② 列一致（2026-11-09 收紧）：**当年所有字段 = 候选股票集合**（双向），只读 schema。
    from data.store import universe_panel as _universe

    close = wide_store.load("raw_close", days, None)     # ③ 质量检查用
    st = wide_store.load(status_mod.TABLE, days, None)   # ⑤ 状态不变量用

    for year in sorted({str(trade_date)[:4] for trade_date in days}):
        cand = set(_universe.column_axis(year, market, boards))
        if not cand:
            continue
        bad = []
        for fname in wide_store.TABLES:
            cols = set(_universe.from_shard(year, market)) if fname == "raw_vol" else \
                set(wide_meta.codes_of_shard(market, fname, year))
            if not cols:
                continue                      # 该年无此字段片（如美股缺估值）
            extra, missing = sorted(cols - cand), sorted(cand - cols)
            if extra or missing:
                bad.append(f"{fname}(多{len(extra)}/缺{len(missing)})")
        checks.append(_check(f"列一致·{year}", not bad,
                             f"候选 {len(cand)} 列；不一致字段：{'、'.join(bad[:4])}"
                             if bad else f"{len(cand)} 列，全部字段与候选集合一致"))

    # ③ 当日质量：收盘非空率 / 成交量>0 比例
    if close is not None:
        row = close.loc[days[-1]] if days[-1] in close.index else None
        cover = float(row.notna().mean()) if row is not None else 0.0
        vol = wide_store.load("raw_vol", [days[-1]], None)
        vrow = vol.loc[days[-1]] if (vol is not None and days[-1] in vol.index) else None
        tradable = float((vrow.fillna(0) > 0).mean()) if vrow is not None else 0.0
        checks.append(_check("当日质量", cover >= MIN_CLOSE_COVER,
                             f"{days[-1]}：收盘非空 {cover:.1%} · 有成交 {tradable:.1%}",
                             warn=True))
    else:
        checks.append(_check("当日质量", False, "raw_close 不可读", warn=True))

    # ④ 后复权恒等：hfq == raw × adj（抽样；1e-3 相对容差，见 check_wide_store 注释）
    codes = []
    if close is not None:
        cols = list(close.columns)
        if cols:
            rng = np.random.default_rng(20261109)
            codes = sorted(rng.choice(cols, size=min(IDENTITY_SAMPLE_CODES, len(cols)),
                                      replace=False))
    if codes:
        raw = wide_store.load("raw_close", days, codes)
        hfq = wide_store.load("hfq_close", days, codes)
        adj = wide_store.load("adj_factor", days, codes)
        if raw is not None and hfq is not None and adj is not None:
            want_v = (raw * adj).to_numpy()
            got_v = hfq.to_numpy()
            both = ~np.isnan(want_v) & ~np.isnan(got_v)
            rel = np.abs((want_v[both] - got_v[both]) / np.where(want_v[both] == 0, np.nan,
                                                                 want_v[both]))
            worst = float(np.nanmax(rel)) if both.any() else 0.0
            nan_diff = int((np.isnan(want_v) != np.isnan(got_v)).sum())
            checks.append(_check("后复权恒等", worst <= 1e-3 and nan_diff == 0,
                                 f"{len(codes)} 列 × {len(days)} 天：最大相对差 {worst:.2e}"
                                 f" · 缺失不符 {nan_diff}", warn=(worst > 1e-3 and nan_diff == 0)))
        else:
            checks.append(_check("后复权恒等", False, "hfq_close / adj_factor 不可读", warn=True))
    else:
        checks.append(_check("后复权恒等", True, "无可抽样列（跳过）", warn=True))

    # ⑤ 状态表不变量
    if st is not None:
        stats = status_mod.mask_stats(st)
        inv = status_mod.invariants(st)
        viol = 0
        for k in ("traded_implies_close_vol", "suspend_hides_close"):
            if k in inv:
                viol += int(inv[k]["violations"])
        checks.append(_check("状态不变量", viol == 0 and
                             stats["UNKNOWN_ratio"] <= status_mod.UNKNOWN_RATIO_WARN,
                             f"违规 {viol} · 未知 {stats['UNKNOWN_ratio']:.2%}"))
    else:
        checks.append(_check("状态不变量", False, "status 不可读"))

    # ⑥ 元数据自洽
    problems = wide_meta.check_consistency(market)
    checks.append(_check("元数据自洽", not problems,
                         "索引与磁盘一致" if not problems else "；".join(problems[:3])))

    # ⑦ 写流水：当日若有写入，流水末行应是最近这几天
    logs = []
    for table_name in ("raw_close", "mv_total_mv", status_mod.TABLE):
        iy = wide_meta.incremental_year(market, table_name)
        if iy:
            logs += wide_meta.read_write_log(market, table_name, iy, tail=1)
    if logs:
        last_at = max(str(log_item.get("at") or "") for log_item in logs)
        ref = max((str(log_item["days"][-1]) if log_item.get("days") else "") for log_item in logs)
        checks.append(_check("写流水", bool(last_at) and ref >= days[0],
                             f"最近写入 {last_at[:19]}（{ref or '-'}）"))
    else:
        checks.append(_check("写流水", True, "无写入记录（当日未写宽表，属正常）", warn=True))

    rep = CheckReport(
        dataset="wide_store",
        scope="%s · %s~%s" % (market, days[0], days[-1]),
        checks=tuple(checks),
        elapsed=round(time.time() - t0, 2),
        # 旧键保留：`market` / `days` 被落盘报告与排障脚本直接读
        extra={"market": market, "days": [days[0], days[-1]]},
    )
    if not rep.ok:
        rep.fix = ("python scripts/check_wide_store.py --fast（逐项定位磁盘与索引） ｜ "
                   "python scripts/fetch.py refresh --boards cn_main,cn_gem（补当日增量）")
    if verbose:
        for check_item in rep.checks:
            print(f"  [wide_store] {check_item.line()}", flush=True)
    return rep


#: 全量体检（`--full`：冻结片 sha256 重算 + 全历史日轴）的最小间隔天数。
#: 约每周一次：它是"迁移有没有搬错"的长期哨兵，不需要每天跑（每天跑是分钟级）。
FULL_CHECK_INTERVAL_DAYS = 7


def _full_due(today: str) -> bool:
    """全量体检是否到期（距上次 ≥ `FULL_CHECK_INTERVAL_DAYS`；无水位 → 到期）。"""
    from datetime import date

    try:
        rec = load_json(os.path.join(config.META, "watermark_full_check.json"), {}) or {}
    except Exception:                       # noqa: BLE001
        rec = {}
    last = str(rec.get("last_full_day") or "")
    if not last:
        return True
    try:
        d1 = date(int(last[:4]), int(last[4:6]), int(last[6:8]))
        d2 = date(int(today[:4]), int(today[4:6]), int(today[6:8]))
    except ValueError:
        return True
    return (d2 - d1).days >= FULL_CHECK_INTERVAL_DAYS


def _mark_full_done(today: str) -> None:
    from common.util.io import save_json

    save_json({"last_full_day": str(today)},
              os.path.join(config.META, "watermark_full_check.json"))


def refresh_daily(days: Optional[Sequence[str]] = None, *, market: str = "cn",
                  verbose: bool = True, full: Optional[bool] = None,
                  boards: Optional[Sequence[str]] = None) -> int:
    """`refresh` 的 `wide_store` 步入口：翻篇守卫 → 校验 →（到期时）全量体检 → 刷新索引 → 落报告。

    `full=None` 按水位自动判定（约每周一次）；`full=True/False` 显式强制/禁用。
    全量体检以 **in-process** 方式调 `scripts/check_wide_store.py --full`，失败返回 1
    → 该步失败即停链路。这样既保住了"迁移等价性"的长期哨兵，又不必为它多开一个 timer。

    **返回 0 = 通过，1 = 有 FAIL**（`refresh._run_step` 把 int 当退出码，失败即停链路）。
    """
    t0 = time.time()
    # 先把「当年候选股票集合」刷到最新（读 raw_vol 片 schema，毫秒级）：
    # 后续所有「同年同列集」断言都以它为基准，新年份首日也不会缺真源。
    from data.store import universe_panel as _universe

    inc = wide_meta.incremental_year(market, "raw_vol")
    if inc:
        try:
            _universe.rebuild(market, [inc])
        except Exception as e:                  # noqa: BLE001  候选刷新失败不阻断校验
            print(f"[wide_store] ⚠️ 候选集合刷新失败（{e}），沿用旧缓存", flush=True)
    rolled = wide_meta.rollover(market, verbose=verbose)
    report = verify_incremental(market, days, verbose=verbose, boards=boards)
    wide_meta.refresh_market_meta(market)
    payload = report.to_dict()               # `CheckReport` → 旧落盘结构（market/days/checks 全保留）
    payload["rolled"] = rolled.get("frozen") or {}
    payload["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        from common.util.io import save_json
        save_json(payload, _report_path())
    except Exception:                    # noqa: BLE001  报告失败不影响判定
        pass
    # 全量体检：按水位到期才跑（约每周一次），失败即判该步失败
    today = (days[-1] if days else "") or time.strftime("%Y%m%d")
    do_full = _full_due(today) if full is None else bool(full)
    if do_full:
        try:
            import importlib.util

            here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))))
            spec = importlib.util.spec_from_file_location(
                "check_wide_store", os.path.join(here, "scripts", "check_wide_store.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)          # type: ignore[union-attr]
            rc_full = int(mod.main(["--full", "--market", market]) or 0)
        except Exception as e:              # noqa: BLE001  体检器自身坏掉 → 记为失败
            print(f"[wide_store] ✗ 全量体检无法执行：{type(e).__name__}: {e}", flush=True)
            rc_full = 1
        if rc_full == 0:
            _mark_full_done(today)
            payload["full_check"] = "ok"
        else:
            payload["full_check"] = "fail"
            report.add("全量体检", False,
                    "冻结片哈希 / 全历史日轴未通过（scripts/check_wide_store.py --full）")
            payload["checks"] = [check_item.to_dict() for check_item in report.checks]
            payload["ok"] = report.ok
    elif verbose:
        print("[wide_store] 全量体检未到期（距上次 < "
              f"{FULL_CHECK_INTERVAL_DAYS} 天），本次只跑秒级自洽检查", flush=True)

    if verbose:
        print(f"[wide_store] {'通过' if report.ok else '失败'} · "
              f"{len(report.checks)} 项检查 · {time.time()-t0:.1f}s"
              f"{' · 翻篇 ' + str(list(payload['rolled'])) if payload['rolled'] else ''}",
              flush=True)
    return 0 if report.ok else 1


__all__ = ["LOOKBACK_DAYS", "MIN_CLOSE_COVER", "refresh_daily", "verify_incremental"]
