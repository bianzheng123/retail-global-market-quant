#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（第 1.1 节「入口总账」）、docs/01_运维/运维与运行手册.md（§1.2「scripts/」表与每日定时任务）

线上推理**复现 / 只读查看唯一入口**（2026-11-11 由 `predict_preview.py` + `predict_dry.py` +
`holdings.py` 三合一；那三个脚本已删除）。

## 一段话

给它一个交易日，它用**当前 `src/` 口径 + 当前已落盘数据**把那天线上策略会出的**候选股票与
占总资产仓位**重算一遍，并默认与**当天真实归档**（`predict/<策略>/result/signal_<asof>.json`）
逐只比对——一致就说明「口径没有漂移」，不一致就把差异逐条列出来。

## 三种用法

| 想做什么 | 命令 |
|---|---|
| 复现某个历史交易日 | `python scripts/predict_replay.py --date 20261109` |
| 看「今天」会选什么（不写盘不发信） | `python scripts/predict_replay.py` |
| 只看策略清单 / 板块 / 池口径 / 抓数计划 | `python scripts/predict_replay.py --list` |

## 三条口径声明（读结论前必看）

1. **复现值 ≠ 「当时就是这个信号」**。面板/基础池/宽表都可能被后续回补或修正（ST、退市、
   除权因子），`src/` 口径也可能改过；与归档不一致时**必须人工判断是哪一种**，脚本只负责
   把差异摆出来，不替你下结论。
2. **只读**：走**同一条四步流程**、只把 `fetch` 关掉（不抓数、不补因子面板、不跑在线 IC），
   缺省**不写任何文件、不发信**。`--send` 是唯一写盘入口，且只允许当日。
3. **非交易日直接拒绝**：不会自动折到前一个交易日——静默改语义会让人以为复现成功。

## 退出码

`0` = 全部策略出信号成功，且比对一致或该日无归档；`1` = 有策略失败 **或** 存在比对差异。

## 不支持的线

能不能按历史日复现由**策略自己声明**（`STRATEGY.replay`）。美股财报线声明 `replay: false`
（`advice.json` 只有单份快照），传历史日会明确报错，不会拿今天的快照冒充历史信号。
"""
import argparse
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from inference import output as output_mod  # noqa: E402
from inference import registry as registry_mod  # noqa: E402
from inference import report as report_mod  # noqa: E402
from inference.contract import STATUS_FAILED, STATUS_OK  # noqa: E402
from inference.discover import discover  # noqa: E402
from inference.discover import load_params, resolve_default, resolve_targets  # noqa: E402
from inference.orchestrator import RunReport, run_daily_signals  # noqa: E402

_STATUS_LABEL = {STATUS_OK: "成功", STATUS_FAILED: "失败"}
#: 仓位比对容差（产物里 position 已 round 到 6 位，容差取同一量级即可）
_POS_TOL = 1e-6


# --------------------------------------------------------------------------- #
# 日期
# --------------------------------------------------------------------------- #
def _norm_date(raw):
    """`YYYY-MM-DD` / `YYYYMMDD` → `YYYYMMDD`；空串原样返回。"""
    s = str(raw or "").strip().replace("-", "").replace("/", "")
    if not s:
        return ""
    if len(s) != 8 or not s.isdigit():
        raise SystemExit(f"[replay] --date 需为 YYYYMMDD 或 YYYY-MM-DD，收到 {raw!r}")
    return s


def _trade_days():
    """A 股交易日历（`data/meta/trade_cal`；缺失返回 []）。"""
    from data.store import paths as data_config
    from common.util.io import load_json

    cal = load_json(data_config.TRADE_CAL, []) or []
    return sorted(str(d) for d in cal)


def _resolve_day(raw, days):
    """把用户给的日期落到日历上；**不自动替换**非交易日。"""
    d = _norm_date(raw)
    if not d:
        return ""
    if not days:
        return d                      # 日历缺失：不判，交给 run_live 的 universe 守卫
    if d in set(days):
        return d
    prev = [x for x in days if x < d]
    prev_s = prev[-1] if prev else "（无）"
    raise SystemExit(
        f"[replay] {d} 不是交易日（周末 / 节假日 / 超出数据范围）\n"
        f"  日历范围 {days[0]}~{days[-1]}｜最近的前一个交易日：{prev_s}\n"
        f"  本脚本不会自动替换日期（静默改语义会让人误以为复现成功）；"
        f"要复现请显式传 --date {prev_s}")


# --------------------------------------------------------------------------- #
# 只读预览（原 scripts/predict_preview.py）
# --------------------------------------------------------------------------- #
def _preview(refs):
    """打印策略清单 / 板块 / 池口径 / 并集 / 分市场抓数计划（只打印，不执行）。"""
    from equity_candidates.fetch import ingest as ec_ingest
    from equity_candidates import resolve as pools_mod
    from equity_selection.multifactor.predict import registry as live_registry

    # 有 `predict.yaml` 交付物的线才能算板块/池/并集；其余线只打印登记信息。
    # ⚠️ 「池口径」（collection / pool_label / 因子清单）只属于多因子线：
    #    指数线的 stock_candidates 只是时间轴，打板线只是市场+板块范围——对它们调
    #    `pool_spec_of` 会按「必须有自建指数 collection」报错（2026-11-20 实测踩到）。
    paths = [r.config for r in refs
             if r.config and os.path.basename(r.config) == "predict.yaml"]
    print("[replay] 只读预览：%d 条策略（不抓数 / 不推理 / 不发信）" % len(refs), flush=True)
    mf_paths = []
    for r in refs:
        if r.config not in paths:
            print("   · %-28s impl=%s market=%s（无 predict.yaml 交付物）"
                  % (r.name, r.impl, r.market), flush=True)
            continue
        if "multifactor" not in str(r.impl):
            print("   · %-28s impl=%s market=%s（非多因子：无池口径，候选域由该线自报）"
                  % (r.name, r.impl, r.market), flush=True)
            continue
        mf_paths.append(r.config)
        try:
            spec = live_registry.pool_spec_of(r.config)
            print("   · %-28s boards=%s  pool=%s"
                  % (r.name, list(live_registry.boards_of(r.config)),
                     pools_mod.pool_label(spec)), flush=True)
        except SystemExit as e:
            print("   · %-28s ⚠️ %s" % (r.name, e), flush=True)

    if not mf_paths:
        print("[replay] 并集：无多因子交付物 → 跳过池并集（抓数计划仍按各线自报合并）", flush=True)
    else:
        try:
            s = live_registry.summary(mf_paths)
        except SystemExit as e:
            print("[replay] ⚠️ 并集无法计算：%s" % e, flush=True)
            return 1
        print("[replay] 并集（仅多因子池）：markets=%s boards=%s codes=%d factors=%d"
              % (s["markets"], s["boards"], s["n_codes"], s["n_factors"]), flush=True)

    # 抓数计划：**与线上同源（2026-11-14）** —— 直接问每条策略「你要什么数据」
    # （`s3_strategy.fetch_request_of` → `s1_fetch.merge_requests`），而不是在这里
    # 只看 A 股多因子的 `data_scope`：后者不含美股财报线自报的
    # `stock_list / kline_adj / us_shard_sync`，预览会把美股步骤误显示成「全裁」。
    try:
        from inference import s1_fetch, s3_strategy

        reqs = [s3_strategy.fetch_request_of(r) for r in refs]
        merged = s1_fetch.merge_requests(reqs)
        plan = ec_ingest.build_plan(
            markets=None if merged.boards else (merged.markets or None),
            boards=merged.boards or None, codes=merged.codes or None,
            needs=(merged.steps or None), attrs=merged.attrs,
            benches=merged.benches, allow_universe=True)
    except SystemExit as e:
        print("[replay] ⚠️ 抓数计划无法生成：%s" % e, flush=True)
        return 1
    ec_ingest.print_fetch_plan(plan)
    return 0


# --------------------------------------------------------------------------- #
# 归档比对
# --------------------------------------------------------------------------- #
def _out_dir(ref):
    """该策略的产物目录（与 `orchestrator.run_daily_signals` 同口径）。"""
    return ref.result_dir or os.path.dirname(ref.config)


def _archive_path(ref, asof):
    return output_mod.signal_path(_out_dir(ref), asof, asof)


def _compare(sig, ref):
    """与归档逐只比对；返回 `(状态, 路径, 差异列表)`，状态 ∈ ok / diff / skip / error。"""
    path = _archive_path(ref, sig.asof)
    if not sig.asof:
        return "skip", path, ["复现值没有 asof，无法定位归档"]
    if not os.path.exists(path):
        return "skip", path, []

    from common.util.io import load_json

    try:
        old = load_json(path, {}) or {}
    except Exception as e:                              # noqa: BLE001  归档坏了要说清
        return "error", path, ["归档读取失败：%s: %s" % (type(e).__name__, e)]

    diffs = []
    if str(old.get("asof") or "") != str(sig.asof or ""):
        diffs.append("asof：归档 %s ≠ 复现 %s" % (old.get("asof"), sig.asof))

    for key, label, new in (("stock_weight", "股票总仓位", sig.stock_weight),
                            ("cash_weight", "现金仓位", sig.cash_weight)):
        ov = old.get(key)
        if ov is None and new is None:
            continue
        if ov is None or new is None or abs(float(ov) - float(new)) > _POS_TOL:
            diffs.append("%s：归档 %s ≠ 复现 %s" % (label, ov, new))

    ob, nb = old.get("is_rebalance"), sig.is_rebalance
    if ob is not None and nb is not None and bool(ob) != bool(nb):
        diffs.append("是否换仓执行日：归档 %s ≠ 复现 %s" % (ob, nb))

    old_h = [h for h in (old.get("holdings") or []) if str(h.get("code") or "")]
    old_map = {str(h["code"]): float(h.get("position") or 0.0) for h in old_h}
    new_map = {str(h.code): float(h.position or 0.0) for h in sig.holdings}

    miss = [c for c in old_map if c not in new_map]
    extra = [c for c in new_map if c not in old_map]
    if miss:
        diffs.append("归档有、复现没有（%d 只）：%s" % (len(miss), "、".join(miss)))
    if extra:
        diffs.append("复现有、归档没有（%d 只）：%s" % (len(extra), "、".join(extra)))
    for c in sorted(set(old_map) & set(new_map)):
        if abs(old_map[c] - new_map[c]) > _POS_TOL:
            diffs.append("%s 仓位：归档 %.6f ≠ 复现 %.6f" % (c, old_map[c], new_map[c]))

    old_order = [str(h["code"]) for h in old_h]
    new_order = [str(h.code) for h in sig.holdings]
    if not diffs and old_order != new_order:
        diffs.append("仓位相同但排名顺序不同（打分漂移）：归档 %s ≠ 复现 %s"
                     % ("/".join(old_order), "/".join(new_order)))
    return ("ok" if not diffs else "diff"), path, diffs


# --------------------------------------------------------------------------- #
# 打印一条信号
# --------------------------------------------------------------------------- #
def _print_signal(sig):
    label = _STATUS_LABEL.get(sig.status, sig.status)
    if sig.status == STATUS_FAILED:
        lines = str(sig.error or "（无错误信息）").splitlines() or ["（无错误信息）"]
        print("  ✗ %-24s %s：%s" % (sig.strategy, label, lines[0]), flush=True)
        for ln in lines[1:]:
            print("      %s" % ln, flush=True)       # 保住适配器给的修复命令，不截断
        return
    cash = "—" if sig.cash_weight is None else "%.1f%%" % (100 * sig.cash_weight)
    if sig.financing() > 0:
        cash += "（融资 %.0f%%，杠杆 %.2fx）" % (100 * sig.financing(), sig.leverage())
    print("■ %s（%s · %s）｜ 信号日 %s ｜ 换仓日 %s ｜ 股票 %s / 现金 %s ｜ %d 只"
          % (sig.strategy, sig.market or "?", label, sig.asof,
             "是" if sig.is_rebalance else "否",
             "—" if sig.stock_weight is None else "%.1f%%" % (100 * sig.stock_weight),
             cash, sig.n_holdings()), flush=True)
    print("  %-4s %-10s %-12s %10s" % ("排名", "代码", "名称", "占总资产"), flush=True)
    for h in sig.holdings:
        print("  %-4d %-10s %-12s %9.1f%%"
              % (h.rank, h.code, (h.name or "")[:12], 100.0 * h.position), flush=True)
    print("  合计：%d 只 ｜ 仓位合计 %.1f%%"
          % (sig.n_holdings(), 100.0 * sig.positions_sum()), flush=True)
    for note in sig.notes:
        print("  · %s" % note, flush=True)


# --------------------------------------------------------------------------- #
# --send（唯一写盘入口，仅当日）
# --------------------------------------------------------------------------- #
def _guard_send(refs, day):
    """`--send` 只允许「当日」：历史日写产物＝覆盖/伪造历史归档，必须挡住。"""
    from data.freshness import session as session_guard

    if not day:
        return
    for r in refs:
        market = r.market or "cn"
        try:
            expect = session_guard.latest_closed_day(market)
        except Exception:                               # noqa: BLE001  算不出就不拦，保持可用
            expect = ""
        if expect and day != expect:
            raise SystemExit(
                f"[replay] --send 只允许当日：本次复现日 {day}，{market} 最近已收盘交易日 {expect}\n"
                f"  历史日写产物会覆盖/伪造线上归档，已拒绝。"
                f"要复现历史日请去掉 --send（只读）。")


def _send(refs, sigs, params_source):
    """写三份产物 + 发汇总邮件（与 `predict.py` 同一套 `inference.output` / `report` / `mail`）。"""
    from common.util import mail

    rep = RunReport(run_date=max((s.asof or "" for s in sigs), default="") or "unknown",
                    generated_at="", params_source=params_source, signals=sigs)
    rep.markets = sorted({str(s.market) for s in sigs if s.market})
    rep.fetch = {"skipped": "predict_replay.py：只读已落盘数据，未抓数"}
    for r in refs:
        rep.output_dirs[r.name] = _out_dir(r)

    paths = output_mod.write_all(rep, html_writer=report_mod.write_signal_html)
    # 与 `predict.py` 同口径：正文先落 `result/mail_<run_date>.txt` 再发信。
    mails = report_mod.render_mail_items(rep)
    for p in output_mod.write_mails(rep, mails):
        print("[replay] 邮件正文 %s" % p, flush=True)
    for m in mails:
        try:
            mail.send_mail(m["subject"], m["body"])
            print("[replay] 邮件已发送：%s" % m["subject"], flush=True)
        except Exception as e:                          # noqa: BLE001  发信失败不改信号可用性
            print("[replay] ⚠️ 邮件发送失败：%s（%s）" % (m["subject"], e), flush=True)
    print("[replay] 产物：%s ｜ %s"
          % (paths["summary"], "、".join(paths.get("html") or []) or "（无页面）"), flush=True)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(argv=None):
    ap = argparse.ArgumentParser(
        description="复现往日线上推理：指定交易日 → 候选股票 + 占总资产仓位（只读）",
        epilog="正式跑（抓数→推理→落盘→发信）用 python predict.py；"
               "本脚本不抓数、不补面板，缺省不写盘不发信")
    ap.add_argument("--date", default=None,
                    help="复现的信号日 YYYYMMDD（或 YYYY-MM-DD）；缺省 = 数据里最新交易日")
    ap.add_argument("--strategy", default=None,
                    help="只跑这一条（策略名 = predict/ 下的目录名，或交付物路径；"
                         "缺省 = DEFAULT_STRATEGY 那条 A 股策略）")
    ap.add_argument("--list", action="store_true",
                    help="只读预览：策略 / 板块 / 池口径 / 并集 / 分市场抓数计划（不推理）")
    ap.add_argument("--no-compare", action="store_true",
                    help="不与当日归档 signal_<asof>.json 比对（缺省比对）")
    ap.add_argument("--send", action="store_true",
                    help="写三份产物并重发汇总邮件（不抓数）；仅允许当日")
    args = ap.parse_args(argv)

    # 与正式入口一致：一次性进程开启 `load_json` 只读缓存（纯提速，不落盘）
    from common.util import io as util_io

    util_io.cache_enable()

    params = load_params()
    reg = discover()
    if args.list:
        return _preview(reg.refs)                       # --list 恒列全部（不受 --strategy 影响）
    refs = resolve_targets(args.strategy, reg=reg) if args.strategy else resolve_default(reg=reg)

    day = _resolve_day(args.date, _trade_days())

    print("[replay] 策略 %s ｜ 参数真身 %s"
          % ("、".join(r.name for r in refs), reg.params_source), flush=True)
    print("[replay] 复现日 %s ｜ 只读：不抓数、不补面板、不跑在线 IC ｜ %s"
          % (day or "（缺省 = 各策略数据最新交易日）",
             "会写产物并发信" if args.send else "不写盘、不发信"), flush=True)
    print("[replay] 口径：用**当前** src/ 口径 + **当前已落盘**的因子面板/基础池/宽表回看该日；"
          "与归档不一致可能来自「口径改过」或「历史数据被回补」，需人工判断是哪一种",
          flush=True)
    print("", flush=True)

    if day:
        # 复现能力由策略自己声明（`STRATEGY.replay`），脚本不再按 kind 猜。
        for ref in refs:
            try:
                meta = registry_mod.meta(ref.impl)
            except SystemExit:
                continue
            if not meta.replay:
                print("[replay] ⚠ %s 声明 replay=false（不支持按历史日重算），"
                      "--date 会被该策略拒绝" % ref.name, flush=True)

    if args.send:
        _guard_send(refs, day)

    # 复用**同一条链路**（只把 fetch 关掉）：单条失败隔离、三态判定、契约自检全部同源，
    # 不在本脚本里重写一遍「怎么调策略」。
    rep = run_daily_signals(fetch=False, params=params, registry=reg,
                            refs=refs, asof=day or None)
    sigs = list(rep.signals)
    n_fail = 0
    n_diff = 0
    for ref, sig in zip(refs, sigs):
        _print_signal(sig)
        if sig.status == STATUS_FAILED:
            n_fail += 1
            print("", flush=True)
            continue

        if day and str(sig.asof) != str(day):
            print("  ⚠ 请求信号日 %s，该策略实际 asof=%s（数据未覆盖到该日）"
                  % (day, sig.asof), flush=True)

        if not args.no_compare:
            state, path, diffs = _compare(sig, ref)
            rel = os.path.relpath(path, _WS)
            if state == "skip":
                print("  [比对] 跳过：%s 不存在（该日没有归档，或未写产物）"
                      % rel, flush=True)
            elif state == "ok":
                print("  [比对] ✓ 与归档 %s 逐只一致（%d 只，仓位合计 %.1f%%）"
                      % (rel, sig.n_holdings(), 100.0 * sig.positions_sum()), flush=True)
            else:
                n_diff += 1
                print("  [比对] ✗ 与归档 %s 有 %d 处差异：" % (rel, len(diffs)), flush=True)
                for d in diffs:
                    print("         - %s" % d, flush=True)
        print("", flush=True)

    if args.send and sigs:
        _send(refs, sigs, reg.params_source)

    print("[replay] 结束：%d 条策略，失败 %d、比对不一致 %d（%s）"
          % (len(refs), n_fail, n_diff,
             "已写产物并发信" if args.send else "未写任何文件、未发信"), flush=True)
    return 0 if (n_fail == 0 and n_diff == 0) else 1


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
