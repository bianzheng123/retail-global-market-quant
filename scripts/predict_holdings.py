#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（第 1.1 节「入口总账」）、docs/01_运维/运维与运行手册.md（§1.2「scripts/」表与每日定时任务）

线上策略**「今天该持什么 / 线上此刻应持什么 / 下次换仓会换掉谁 / 因子还健康吗」**的本地查看入口
（2026-11-13 新增，同日扩为四块输出）。

## 一段话

用**当前已落盘 / 刚抓到的数据**把线上策略跑一遍，在终端打印四块：

1. **今日运行得到的持仓**——模型今天算出的目标组合（个股占总资产仓位）；
2. **当前目标持仓（线上应持）**——归档里「最近换仓执行日**之前**最近一份」，即线上实盘此刻真正
   应持的那套（周频：上周五收盘算出、本周一开盘执行）；由 `history.rebalance_change().target` 定位；
3. **两者逐只对比**（新增 / 剔除 / 保留股仓位变动 + 只数与股票仓位变化）= 下一次换仓的**预告**；
4. **在线 IC / ICIR 监控**——`result/live_ic/summary_latest.json`：最近一期 IC、60/120 期 IC
   滚动均值、**ICIR**、历史分位、连续负期数、最近三期 IC、是否告警。

## 三种用法

| 想做什么 | 命令 |
|---|---|
| 拉最新数据 → 出信号 → 看四块输出（**不发邮件**） | `python scripts/predict_holdings.py` |
| 不抓数，只用现有落盘数据看（最快，离线可用） | `python scripts/predict_holdings.py --no-fetch` |
| 看别的策略 / 指定对比基准日 | `python scripts/predict_holdings.py --strategy <名> --prev 20261112` |

## 五条口径声明（读结论前必看）

1. **不发邮件、不写策略产物**：本脚本只调 `inference.orchestrator.run_daily_signals()`
   （无副作用内核），**不落** `signal_<asof>.json` / `daily_signal_*.html` / `mail_*.txt` /
   `candidates_*.json`，也不碰最近一期归档；两块持仓与差异都是**只读归档**算出来的，不新建文件。
   唯一的写动作来自 `prepare()` 的派生数据（因子面板补齐 + `result/live_ic/summary_latest.json`），
   与 `predict.py` 同源、属共享缓存；要一点磁盘都不写就加 `--no-fetch`。
2. **抓数与 `predict.py` 同源、同守卫**：缺省会抓数（按该策略引用裁剪步骤）并先过
   **收盘守卫**（`data/freshness/session.py::guard`）；盘中会被拒——那是对的，盘中半根 bar
   一旦写进日线会永久污染回测与信号。确实只补历史缺口时才 `QUANT_ALLOW_INTRADAY_FETCH=1`。
   `--no-fetch` 则完全不抓数，也不补因子面板 / 不跑在线 IC。
3. **「当前目标持仓」= 最近换仓执行日之前最近一份归档**（`history.rebalance_change`，它内部把
   `asof < 执行日` 的最近一份取出来；执行日前无归档时退化为执行日当天归档并给 note）。
   `--prev D` 则改为「不晚于 D 的最近一份」；两者都不含 `failed` 归档，没有可比期时明确说
   「无可比期」，**不编造 0 变化**。
4. **IC 快照时点**：`--no-fetch` 下 `prepare()` 不跑，`summary_latest.json` 停留在上次运行
   （`through` 可能早于信号日），输出会显式标注截止日；`through > 信号日` 时整块跳过（历史复现保护）。
   ICIR = 窗口内 IC 的 `mean/std(ddof=1)`，与训练侧 `summarize_values` 同一实现。
5. **结果落盘（2026-11-13 加）**：每策略写
   `predict/<策略>/result/holdings_<run_date>.html`（人读，四块排版）与同名 `.json`
   （机读，`schema_version = holdings.report/1`：`today / target / diff / diff_basis / live_ic` + 口径字段）；
   同一天多次运行覆盖同名。**失败策略也写**（`error` + 降级文案，不编造持仓）。
   该目录已被 `.gitignore` 忽略（只放行 `signal_*.json`），这些文件**不入库**；
   终端仍完整打印四块，落盘只是多留一份可回看的记录。

## 与 `predict_replay.py` 的分工

| | 干什么 | 抓数 | 写盘 | 发信 |
|---|---|---|---|---|
| `predict.py` | 正式跑（产物 + 邮件） | 是 | 是 | 是 |
| `predict_replay.py` | 复现某个历史日 / 与当日归档逐只比对 | 否 | 缺省否 | 缺省否 |
| **本脚本** | **今日持仓 + 当前应持 + 换仓预告 + IC/ICIR 监控** | 缺省是 | 否 | 否 |

## 退出码

`0` = 全部策略出信号成功；`1` = 有策略失败（原因打印在信号下方，含补数命令）。
"""
import argparse
import datetime as _dt
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from inference import history as history_mod  # noqa: E402
from inference.progress import StageLogger  # noqa: E402
from inference import report as report_mod  # noqa: E402
from inference.contract import STATUS_FAILED  # noqa: E402
from inference.discover import discover  # noqa: E402
from inference.discover import load_params, resolve_default, resolve_targets  # noqa: E402
from inference.orchestrator import run_daily_signals  # noqa: E402
from common.util.io import save_json  # noqa: E402

#: 仓位变动展示门槛（占总资产的比例，0.001 = 0.1pp）：低于它的保留股不列，避免刷屏
_POS_SHOW = 0.001


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _norm_day(raw):
    """`YYYY-MM-DD` / `YYYYMMDD` → `YYYYMMDD`；空串原样返回，非法直接报错。"""
    s = str(raw or "").strip().replace("-", "").replace("/", "")
    if not s:
        return ""
    if len(s) != 8 or not s.isdigit():
        raise SystemExit(f"[holdings] --prev 需为 YYYYMMDD 或 YYYY-MM-DD，收到 {raw!r}")
    return s


def _trade_days():
    """A 股交易日历（`data/meta/trade_cal`；缺失返回 []）。"""
    from common.util.io import load_json
    from data.store import paths as data_config

    return sorted(str(d) for d in (load_json(data_config.TRADE_CAL, []) or []))


def _gap_days(days, old, new):
    """`old → new` 相隔的交易日数；任一日不在日历里返回 None（不猜）。"""
    try:
        return days.index(str(new)) - days.index(str(old))
    except ValueError:
        return None


def _result_dir(ref):
    """该策略的产物目录（与 `orchestrator.run_daily_signals` 同口径）。"""
    return ref.result_dir or os.path.dirname(ref.config)


def _now():
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _snap(sig):
    """`StrategySignal` → `history.diff_holdings()` 需要的持仓快照结构。"""
    return {
        "asof": str(sig.asof or ""), "exec_day": "", "n": sig.n_holdings(),
        "stock_weight": sig.stock_weight, "status": sig.status,
        "holdings": [{"rank": int(h.rank), "code": str(h.code), "name": str(h.name or ""),
                      "position": float(h.position), "score": h.score}
                     for h in sig.holdings],
    }


def _pick_base(result_dir, asof, prev=""):
    """在归档里挑对比基准：`--prev` 给定时取「不晚于该日」的最近一份，否则取 `asof` 之前最近一份。"""
    archive = history_mod.load_archive(result_dir)
    if prev:
        cand = [s for s in archive if str(s.asof) <= prev]
    else:
        cand = [s for s in archive if str(s.asof) < str(asof)]
    return (cand[-1] if cand else None), len(archive)


# --------------------------------------------------------------------------- #
# 打印
# --------------------------------------------------------------------------- #
def _pct(x, nd=1):
    return "—" if x is None else ("%." + str(nd) + "f%%") % (100.0 * float(x))


def _num(x, nd=4):
    return "—" if x is None else ("%." + str(nd) + "f") % float(x)


def _pp(x):
    return "%+.1fpp" % (100.0 * float(x))


def _emit_fetch(f, say):
    """抓数摘要（与 `predict.py` 同一套字段，只挑人最关心的几项）。

    **口径一行**（2026-11-15）：`boards` / `n_codes` 直接来自 `FetchReport`——
    「写入范围 = 板块」与「按票名单 = 池并集」是两件事，日志必须分开写清，
    否则会像改造前那样只剩一个「5573」让人误以为是写盘范围（那是接口行数）。
    """
    if "skipped" in f:
        say("  抓数：%s" % f["skipped"])
        return
    boards = f.get("boards") or []
    if boards:
        say("  写入范围 = 板块 %s（按日整表接口返回全市场，写盘只保留这些板块）"
            % "∪".join(str(b) for b in boards))
    n_codes = f.get("n_codes")
    if n_codes:
        say("  按票名单 = 候选池历史并集 %d 只（首次建历史 / 除权重抓 / 财务 / 资金流走这条）"
            % int(n_codes))
    say("  抓数：%d 步，完成 %d 步%s"
        % (f.get("steps", 0), f.get("done", 0),
           "（锁占用跳过市场 %s）" % f["skipped_markets"] if f.get("skipped_markets") else ""))
    dropped = f.get("dropped") or []
    if dropped:
        from data import refresh as refresh_mod

        say("  · 按策略引用裁掉 %d 步：%s"
            % (len(dropped), "、".join(refresh_mod.label_of(x) for x in dropped)))
    total = sum(float(t.get("seconds") or 0) for t in (f.get("timings") or []))
    if total:
        say("  · 抓数合计 %.1fs" % total)
    for w in (f.get("failures") or []):
        from data import refresh as refresh_mod

        say("  ✗ 抓数失败 %s·%s（exit=%s）"
            % (w.get("market"), refresh_mod.label_of(w.get("step")), w.get("exit_code")))


def _print_table(rows, say):
    """持仓明细表（`rows` = `{rank/code/name/position}` 的列表）。"""
    say("  %-4s %-12s %-14s %10s" % ("排名", "代码", "名称", "占总资产"))
    total = 0.0
    for h in rows:
        pos = float(h.get("position") or 0.0)
        total += pos
        say("  %-4d %-12s %-14s %9.1f%%"
            % (int(h.get("rank") or 0), str(h.get("code") or ""),
               str(h.get("name") or "")[:14], 100.0 * pos))
    say("  合计：%d 只 ｜ 仓位合计 %.1f%%" % (len(rows), 100.0 * total))


def _print_today(sig, say):
    """块 1：**今日运行得到的持仓**（模型今天算出的目标组合）。"""
    rb = dict(sig.rebalance or {})
    extra = []
    if rb.get("mode"):
        extra.append("周期 %s" % rb["mode"])
    if rb.get("prev_rebalance"):
        extra.append("上次换仓 %s" % rb["prev_rebalance"])
    if rb.get("next_rebalance"):
        extra.append("下次换仓 %s%s"
                     % (rb["next_rebalance"],
                        "（按日历估算）" if rb.get("next_rebalance_estimated") else ""))
    say("■ 今日运行得到的持仓（模型目标）｜ 信号日 %s ｜ 换仓执行日 %s ｜ %d 只 ｜ 股票 %s / 现金 %s"
        % (sig.asof or "—", "是" if sig.is_rebalance else "否", sig.n_holdings(),
           _pct(sig.stock_weight), _pct(sig.cash_weight)))
    if extra:
        say("  %s" % " ｜ ".join(extra))
    _print_table([{"rank": h.rank, "code": h.code, "name": h.name, "position": h.position}
                  for h in sig.holdings], say)


def _print_snapshot(title, snap, say, note=""):
    """块 2：某期归档持仓（当前目标持仓 = 线上应持那套）。"""
    say("■ %s ｜ 信号日 %s ｜ %d 只 ｜ 股票 %s"
        % (title, snap.get("asof") or "—", int(snap.get("n") or 0),
           _pct(snap.get("stock_weight"))))
    if note:
        say("  %s" % note)
    _print_table(list(snap.get("holdings") or []), say)


def _print_ic(sig, ref, say, fresh=False):
    """块 4：在线 IC / ICIR 监控（只读 `result/live_ic/summary_latest.json`，不重算）。

    `fresh=True` = 本次 `prepare()` 刚跑过 IC（`--no-fetch` 时为 False，快照可能停留在上次运行）。
    """
    live = history_mod.load_live_ic(_result_dir(ref), asof=sig.asof)
    say("■ 在线 IC / ICIR 监控")
    for n in live.get("notes") or []:
        say("  · %s" % n)
    if not live.get("ok"):
        say("  （没有可展示的 IC 快照——先跑一次正式推理 `python predict.py` 生成）")
        return live

    stale = ""
    through = live.get("through") or ""
    if through and sig.asof and through < str(sig.asof):
        why = ("IC 需 forward 收益，最新只能算到 T-1" if fresh
               else "--no-fetch 未重算，来自上次运行")
        stale = "（早于信号日 %s：%s）" % (sig.asof, why)
    wins = [int(w) for w in (live.get("windows") or [])]
    say("  快照截止 %s%s ｜ 预测期 %s 日 ｜ 窗口 %s ｜ 判据：分位<%s 或 连负>=%s ｜ 因子 %d / 告警 %d"
        % (through or "—", stale, live.get("forward_days") or "—",
           "/".join(str(w) for w in wins) or "—",
           _pct(live.get("pct_threshold"), 0), live.get("neg_streak"),
           int(live.get("n_factors") or 0), int(live.get("n_alert") or 0)))
    head = "  %-12s %9s" % ("factor_id", "ic_last")
    for w in wins:
        head += " %8s %7s %10s" % ("icir%d" % w, "pct%d" % w, "roll%d" % w)
    head += " %6s  %-22s %s" % ("streak", "last3", "告警")
    say(head)
    for r in live.get("rows") or []:
        line = "  %-12s %9s" % (r.get("factor_id"), _num(r.get("ic_last"), 4))
        for w in wins:
            line += " %8s %7s %10s" % (_num(r.get("icir%d" % w), 3),
                                       _pct(r.get("pct%d" % w)),
                                       _num(r.get("ic_roll%d" % w), 4))
        line += " %6s  %-22s %s" % (r.get("neg_streak"),
                                    r.get("last3") or "",
                                    "⚠️" if r.get("alert") else "")
        say(line)
    say("  脚注：IC = 池内截面 Rank IC（因子值 vs 未来 %s 日收益的秩相关）；"
        "ICIR = 窗口内 IC 的 mean/std(ddof=1)（与训练侧同一实现）"
        % (live.get("forward_days") or "—"))
    return live


def _print_change(base, other, title, days, say):
    """块 3：两个持仓快照的逐只对比（`base` = 前一期 / `other` = 后期）。

    返回 `history.diff_holdings` 的结果（落盘要复用同一份数字；无基准时返回 `None`）。
    """
    if not base:
        say("■ %s：没有可比期（归档缺失），不编造 0 变化" % title)
        return None

    diff = history_mod.diff_holdings(base, other, kind="vs_target")
    if not diff.get("ok"):
        say("■ %s：对比算不出来（%s）" % (title, "；".join(diff.get("notes") or ["原因未知"])))
        return diff

    gap = _gap_days(days, base.get("asof"), other.get("asof"))
    gap_s = "相隔 %d 个交易日" % gap if gap is not None else "非交易日历内日期"
    sw = diff["stock_weight"]
    say("■ %s（%s → %s，%s）：新增 %d / 剔除 %d / 保留 %d ｜ 只数 %d → %d"
        % (title, base.get("asof") or "—", other.get("asof") or "—", gap_s,
           diff["n_added"], diff["n_removed"], len(diff["kept"]),
           int(diff["base"].get("n") or 0), int(diff["other"].get("n") or 0)))
    if sw.get("delta") is not None and abs(sw["delta"]) > 1e-9:
        say("  股票仓位 %s → %s（%s）｜ 现金 %s → %s"
            % (_pct(sw.get("base")), _pct(sw.get("other")), _pp(sw["delta"]),
               _pct(None if sw.get("base") is None else 1.0 - sw["base"]),
               _pct(None if sw.get("other") is None else 1.0 - sw["other"])))
    else:
        say("  股票仓位不变（%s）" % _pct(sw.get("other")))

    if not (diff["added"] or diff["removed"] or any(
            abs(k["position_delta"]) > _POS_SHOW for k in diff["kept"])):
        say("  持仓名单与仓位与基准完全一致（本次不动）")
        for n in diff.get("notes") or []:
            say("  · %s" % n)
        return

    if diff["added"]:
        say("  ＋ 新增 %d 只" % len(diff["added"]))
        for h in diff["added"]:
            say("      %-12s %-14s 买入 %9.1f%%（排名 %d）"
                % (h["code"], (h.get("name") or "")[:14],
                   100.0 * float(h.get("position") or 0.0), int(h.get("rank") or 0)))
    if diff["removed"]:
        say("  － 剔除 %d 只" % len(diff["removed"]))
        for h in diff["removed"]:
            say("      %-12s %-14s 原持仓 %7.1f%%（原排名 %d）"
                % (h["code"], (h.get("name") or "")[:14],
                   100.0 * float(h.get("position") or 0.0), int(h.get("rank") or 0)))
    moved = [k for k in diff["kept"] if abs(k["position_delta"]) > _POS_SHOW]
    if moved:
        say("  ± 保留但仓位变了 %d 只" % len(moved))
        for k in moved:
            rank_s = ("排名 %d→%d" % (k["prev_rank"], k["rank"])
                      if k["rank_delta"] else "排名 %d 不变" % k["rank"])
            say("      %-12s %-14s %6.1f%% → %6.1f%%（%s，%s）"
                % (k["code"], (k.get("name") or "")[:14],
                   100.0 * k["prev_position"], 100.0 * k["position"],
                   _pp(k["position_delta"]), rank_s))
    for n in diff.get("notes") or []:
        say("  · %s" % n)
    return diff


def _print_one(sig, ref, prev, days, say, *, run_date="", fresh=False):
    """打印四块并返回 `(ok, payload)`（payload 供落盘，数字与打印同源）。"""
    if sig.status == STATUS_FAILED:
        lines = str(sig.error or "（无错误信息）").splitlines() or ["（无错误信息）"]
        say("✗ %s 失败：%s" % (sig.strategy, lines[0]))
        for ln in lines[1:]:
            say("    %s" % ln)                       # 保留策略给的修复命令，不截断
        payload = report_mod.holdings_payload(
            sig=sig, run_date=run_date, generated_at=_now(), data_source=(
                "fetch" if fresh else "no-fetch"), basis="none")
        return False, payload

    # 块 1：今日运行得到的持仓
    say("")
    _print_today(sig, say)
    for note in sig.notes:
        say("  · %s" % note)

    today = _snap(sig)
    target = None
    diff = None
    basis = "current_target"
    say("")

    if prev:
        # `--prev D`：自定义基准（不晚于 D 的最近一份归档）
        base, n_archive = _pick_base(_result_dir(ref), sig.asof, prev)
        title = "今日运行 vs 指定基准 %s" % prev
        basis = "custom:%s" % prev
        if base is None:
            say("■ %s：归档里没有不晚于该日的信号（共 %d 份），无可比期" % (title, n_archive))
        else:
            diff = _print_change(_snap(base), today, title, days, say)
    else:
        # 块 2 + 3：当前目标持仓（线上应持）+ 下次换仓预告
        rc = history_mod.rebalance_change(_result_dir(ref), sig)
        target = rc.get("target")
        if target:
            note = ("口径：最近换仓执行日 %s 开盘执行的那套（信号日 %s）；今天%s换仓执行日"
                    % (target.get("exec_day") or "—", target.get("asof") or "—",
                       "是" if sig.is_rebalance else "不是"))
            _print_snapshot("当前目标持仓（线上应持）", target, say, note)
        else:
            say("■ 当前目标持仓（线上应持）：无法定位——归档里没有最近换仓执行日之前的信号")
            for n in rc.get("notes") or []:
                say("  · %s" % n)
        say("")
        diff = _print_change(target, today, "今日运行 vs 当前目标持仓（下次换仓预告）", days, say)

    # 块 4：在线 IC / ICIR 监控
    say("")
    live = _print_ic(sig, ref, say, fresh=fresh)

    payload = report_mod.holdings_payload(
        sig=sig, target=target, diff=diff, live_ic=live, run_date=run_date,
        generated_at=_now(), data_source=("fetch" if fresh else "no-fetch"),
        basis=basis, today_snapshot=today)
    return True, payload


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(argv=None):
    ap = argparse.ArgumentParser(
        description="跑线上策略并打印四块：今日持仓 / 当前应持 / 换仓预告 / IC-ICIR 监控"
                    "（不发邮件、不写信号产物）",
        epilog="正式跑（抓数→推理→落盘→发信）用 python predict.py；"
               "复现历史日用 python scripts/predict_replay.py --date YYYYMMDD")
    ap.add_argument("--strategy", default=None,
                    help="只跑这一条（策略名 = predict/ 下的目录名，或交付物路径；"
                         "缺省 = DEFAULT_STRATEGY 那条 A 股策略）")
    ap.add_argument("--no-fetch", action="store_true",
                    help="不抓数，只用已落盘数据（也不补因子面板、不跑在线 IC）")
    ap.add_argument("--prev", default=None,
                    help="自定义对比基准日 YYYYMMDD（缺省 = 当前目标持仓：最近换仓执行日之前最近一份归档）")
    args = ap.parse_args(argv)

    from common.util import io as util_io

    util_io.cache_enable()                            # 一次性进程：纯提速，不落盘

    params = load_params()
    reg = discover()
    refs = resolve_targets(args.strategy, reg=reg) if args.strategy else resolve_default(reg=reg)
    prev = _norm_day(args.prev)
    fetch = not bool(args.no_fetch)

    say = lambda msg="": print(msg, flush=True)       # noqa: E731

    say("[holdings] 策略：%s ｜ 参数真身 %s"
        % ("、".join(r.name for r in refs), reg.params_source))
    say("[holdings] %s ｜ 结果落 predict/<策略>/result/holdings_<运行日>.html/.json"
        "（不发邮件、不写 signal_*.json）"
        % ("抓数 → 推理（收盘守卫同上）" if fetch else "--no-fetch：只用已落盘数据"))

    if fetch:
        from data.freshness import session as session_guard

        markets = tuple(sorted({(r.market or "cn") for r in refs}))
        session_guard.guard(markets, reason="scripts/predict_holdings.py")

    # 推理四阶段进度：`[推理 k/4]` 主行 + `[抓数 i/n]` 子行（与 predict.py 同一套）
    rep = run_daily_signals(fetch=fetch, params=params, registry=reg, refs=refs,
                            progress=StageLogger(emit=say))

    if fetch:
        _emit_fetch(rep.fetch or {}, say)
    for n in rep.notes:
        say("  · %s" % n)

    days = _trade_days()
    run_date = str(rep.run_date or _dt.datetime.now().strftime("%Y%m%d"))
    n_fail = 0
    for ref, sig in zip(refs, rep.signals):
        ok, payload = _print_one(sig, ref, prev, days, say, run_date=run_date, fresh=fetch)
        if not ok:
            n_fail += 1
        out_dir = os.path.join(_result_dir(ref), "result")
        os.makedirs(out_dir, exist_ok=True)
        html_path = os.path.join(out_dir, "holdings_%s.html" % run_date)
        json_path = os.path.join(out_dir, "holdings_%s.json" % run_date)
        report_mod.write_holdings_html(payload, html_path)
        save_json(payload, json_path)
        say("[holdings] 落盘：%s ｜ %s"
            % (os.path.relpath(html_path, _WS), os.path.relpath(json_path, _WS)))
        say("")

    say("[holdings] 结束：%d 条策略，失败 %d（已落盘 holdings_%s.html/.json；不发邮件、不写 signal_*.json）"
        % (len(refs), n_fail, run_date))
    return 0 if n_fail == 0 else 1


def main(argv=None):
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
