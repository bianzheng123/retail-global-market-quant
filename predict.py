#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md（「运行侧模块」+ §1.2「每日定时任务」）

工作区根目录**推理侧唯一入口**：每日收盘后出线上策略信号。

## 一段话

`python predict.py`（无参数）= 跑**写死的 A 股线上策略**（`inference.discover.DEFAULT_STRATEGY`
= `A股_低流动池_M3_三因子_周频10只`）；`--strategy` 只用于换一条跑（调试 / 补跑 / 非多因子策略）。
**策略清单不占配置位**（2026-11-13 起）：`predict/*/predict.yaml` 目录即登记，删目录即下线。
**市场不在这里传**——它写在 `predict.yaml` 的 `stock_candidates` 里，由 `src/inference/` 读取，
入口只按选中策略涉及的市场去做收盘守卫。

## 固定链路（没有开关）

1. 解析策略（无参 = `inference.discover.resolve_default`；`--strategy` = `resolve_targets`）→
2. 收盘守卫（只守卫选中策略涉及的市场）→
3. 抓数（`data/refresh.py`，**恒跑、但按策略引用裁剪步骤**）→ 4. 逐策略 prepare/infer（因子面板 + 选股 + 择时）→
5. 三态判定（`ok` / `stale` / `failed` + 宽表分片守卫）→ 6. 三份产物 → 7. 一封汇总邮件 → 8. 退出码。

**抓数步骤从「固定 15 步」改为「按被选中策略的交付物裁剪」（2026-11-10）**：
`inference/s1_fetch.py`（需求来自策略的 `fetch_request`）+ `data/requirements.py` 从因子 `inputs` / 择时 `needs` / `data_dependencies`
推导「本次必需步骤」，当前线上策略实测 10/15 步（裁掉 `rf`/`benchmark`/`fundamental`/`capital_flow`/`futures`）。
被裁步骤逐条打印在「抓数」摘要里；判据说不清时**保守全跑**。详见 `docs/01_运维/数据_采集手册_编排与存储.md`。

**没有 `--no-fetch` / `--no-mail` / `--list` / `--market`**：

| 想做什么 | 用哪个 |
|---|---|
| 看会跑哪些策略、抓什么数据（只读） | `python scripts/predict_replay.py --list` |
| 看今天信号但**不抓数、不写盘、不发信** | `python scripts/predict_replay.py [--strategy <名>]` |
| 复现过去某个交易日（默认与当日归档逐只比对） | `python scripts/predict_replay.py --date YYYYMMDD` |
| 正式跑（抓数 → 推理 → 落盘 → 发信） | `python predict.py [--strategy <名>]` |

## 产物（各写各的，互不混口径）

| 产物 | 路径 | 口径 |
|---|---|---|
| 逐策略信号 | `predict/<策略>/result/signal_<asof>.json` | 个股**占总资产**（`inference.signal/3`，成功/失败两态） |
| 人读日报（每策略一份） | `predict/<策略>/result/daily_signal_<run_date>.html` | 人读唯一口径，按日归档 |
| **邮件正文（每策略一份）** | `predict/<策略>/result/mail_<run_date>.txt` | 与真正发出的那封逐字一致（含主题行），发信前先落盘 |
| 候选股（每期一份） | `predict/<策略>/result/candidates_<asof>.json` | 该期**池内全部可打分成员**（`rank/code/name/score`，`rank` = 池内名次），按信号日归档 |
| 汇总（机读）与日志 | `log/inference/<market>/<run_date>/`（`signals.json` + `run.log`；`<market>` = `cn` / `us` / `cn+us`，两轮定时任务同一天互不覆盖） | 机读 / 排障 |
| 策略产物 | `predict/<策略>/result/<key>.json` | 该策略声明的 `artifacts`（如多因子 `live_holdings.json`，`weight` = 持仓内相对权重） |

**邮件**：一封一个策略（`report.render_mail_items`），正文依次是 结论 → 调仓日持仓变化 →
今日模型 top N vs 最近调仓日 → 当前应持持仓 → **调仓日候选股** → **今日模型候选股** → 口径 →
**因子在线 IC**（最后一节）。正文先落 `result/mail_<run_date>.txt` 再发信。
两块对比、两节候选股与 IC 都来自 `predict/<策略>/result/` 的既有产物（`inference/history.py` 只读，不重算）。

**「数据未到」自动重试一次**（2026-11-24）：策略抛 `PoolInputsNotReady`
（`provenance.failure_kind = "data_not_ready"`，池为空且门槛指标未覆盖信号日）时，按
`config/inference/data_ready.yaml::retry` 等 N 秒**重新抓数 + 重算**一次；仍失败才按 `failed` 处理。
重试在落盘/发信之前完成，所以**每次运行只发一封邮件**；其它失败（口径筛空 / 策略异常）不重试。

**失败也必发一封**（2026-11-13 用户口径）：策略内异常由编排层转 `failed` 进邮件（原有）；
**入口级失败**（参数解析 / 策略发现 / 指定策略不存在 / 收盘守卫拒绝 / 落盘或渲染异常 / 未预期异常）
由 `main()` 的全局兜底 `_emit_fatal` 发一封「（失败）」邮件（策略名 = `（入口）`），
正文含失败原文 + 修复命令 + 「本次没有任何策略信号，不要据此下单」，随后返回 1。
`KeyboardInterrupt` 不发（人工中断不是故障）；`--help` 这类 `SystemExit(0)` 也不发。

## 定时

- A 股：`quant-inference-cn.timer` 每天 **18:30**，`ExecStart=… predict.py`（无参 = 写死的 A 股策略）。
- 美股：`quant-inference-us.timer` Tue~Sat **07:00**，`ExecStart=… predict.py --strategy 美股_财报后趋势确认_赢家加仓`
  （非默认策略必须显式点名）。
  触发声明真身 `predict/trigger.yaml`，校验 `python scripts/smoke.py` 第 22 项。

用法：
  python predict.py                                       # 无参：跑写死的 A 股策略
  python predict.py --strategy A股_低流动池_M3_三因子_周频10只   # 指定一条（策略名或交付物路径）
  python predict.py --strategy 美股_财报后趋势确认_赢家加仓                # 非多因子策略（美股财报线）
"""
import argparse
import os
import sys
import time

_WS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from inference import output  # noqa: E402
from inference.progress import StageLogger  # noqa: E402
from inference import report as report_mod  # noqa: E402
from inference import run_daily_signals  # noqa: E402
from inference.contract import STATUS_FAILED, STATUS_OK, failed_signal  # noqa: E402
from inference.discover import discover  # noqa: E402
from inference.discover import load_params, resolve_default, resolve_targets  # noqa: E402
from inference.orchestrator import RunReport  # noqa: E402
from common.util import mail  # noqa: E402

_STATUS_LABEL = {STATUS_OK: "成功", STATUS_FAILED: "失败"}

#: 入口失败邮件的「策略名」（不是任何线上策略，只用于说明这次是入口没跑起来）
_FATAL_STRATEGY = "（入口）"
#: 入口失败邮件抬头用的参数来源（入口可能在 `load_params()` 之前就失败，故不动态取）
_ENTRY_PARAMS = "predict/<策略名>/predict.yaml + config/inference/data_ready.yaml"


def _emit_fetch(f: dict, emit) -> None:
    """打印抓数摘要：**被裁步骤 + 最慢几步 + 合计耗时**（2026-11-10）。

    为什么要把「裁掉了什么」也打出来：抓数从「固定 15 步」改成「按策略引用裁剪」后，
    不出声的省略会被误读成「漏跑了」；这里逐条列出 + 给出引用来源（`notes` 里有 detail）。
    """
    if "skipped" in f:
        emit("[predict] 抓数：%s" % f["skipped"])
        return
    emit("[predict] 抓数：%s 步，完成 %s 步%s"
         % (f.get("steps", 0), f.get("done", 0),
            "（锁占用跳过市场 %s）" % f["skipped_markets"] if f.get("skipped_markets") else ""))
    dropped = f.get("dropped") or []
    if dropped:
        from data import refresh as refresh_mod

        emit("  · 按策略引用裁掉 %d 步：%s"
             % (len(dropped), "、".join(refresh_mod.label_of(x) for x in dropped)))
    timings = f.get("timings") or []
    if timings:
        total = sum(float(t.get("seconds") or 0) for t in timings)
        ok = sorted((t for t in timings if t.get("status") == "ok"),
                    key=lambda t: -float(t.get("seconds") or 0))[:5]
        if ok:
            from data import refresh as refresh_mod

            emit("  · 最慢 5 步：%s ｜ 抓数合计 %.1fs"
                 % ("、".join("%s=%.1fs" % (refresh_mod.label_of(t["step"]),
                                            float(t["seconds"])) for t in ok), total))
    for w in (f.get("failures") or []):
        from data import refresh as refresh_mod

        emit("  · ✗ 抓数失败 %s·%s（exit=%s）"
             % (w.get("market"), refresh_mod.label_of(w.get("step")), w.get("exit_code")))


def _retry_plan(params) -> tuple:
    """`config/inference/data_ready.yaml::retry` → `(attempts, wait_seconds)`。"""
    retry = (params or {}).get("retry") or {}
    try:
        attempts = max(0, int(retry.get("attempts") or 0))
        wait = max(0.0, float(retry.get("wait_seconds") or 0))
    except (TypeError, ValueError):
        return 0, 0.0
    return attempts, wait


def _retry_data_not_ready(rep, *, params, registry, refs, emit):
    """只对「数据未到」这一种失败，等 N 秒**重新抓数 + 重算**一次（2026-11-24 用户口径）。

    为什么重试必须重新抓数：这类失败的形态是「门槛宽表没覆盖到信号日」，靠再算一遍
    解决不了，得当场去补数（用户原话：「没有缓存的话就当场抓数」）。
    为什么在落盘/发信之前：重试替换 `rep.signals` 后统一落盘发信，所以**永远只发一封**。
    """
    attempts, wait = _retry_plan(params)
    if attempts <= 0:
        return rep
    bad = {sig.strategy for sig in rep.signals
           if sig.status == STATUS_FAILED
           and str((sig.provenance or {}).get("failure_kind") or "") == "data_not_ready"}
    if not bad:
        return rep
    targets = [ref for ref in refs if ref.name in bad]
    if not targets:
        return rep
    emit("[predict] ⚠️ 数据未到：%s ｜ %d 秒后自动重抓重算 1 次"
         % ("、".join(sorted(bad)), int(wait)))
    try:
        from equity_candidates import resolve as pools_mod

        pools_mod.clear_metric_cache()
    except Exception as e:                      # noqa: BLE001  清缓存失败不阻断重试
        emit("[predict] ⚠️ 清门槛面板缓存失败（继续重试）：%s: %s" % (type(e).__name__, e))
    if wait:
        time.sleep(wait)
    retry_rep = run_daily_signals(fetch=True, params=params, registry=registry, refs=targets)
    retry_by_name = {sig.strategy: sig for sig in retry_rep.signals}
    rep.signals = [retry_by_name.get(sig.strategy, sig) if sig.strategy in bad else sig
                   for sig in rep.signals]
    if retry_rep.fetch:
        rep.fetch = retry_rep.fetch
    rep.notes.append("数据未到：%s；已等 %d 秒重抓重算 1 次"
                     % ("、".join(sorted(bad)), int(wait)))
    still = [sig.strategy for sig in rep.signals
             if sig.strategy in bad and sig.status == STATUS_FAILED]
    if still:
        emit("[predict] ✗ 重试后仍失败：%s" % "、".join(sorted(still)))
    else:
        emit("[predict] ✓ 重试成功：%s" % "、".join(sorted(bad)))
    return rep


def _run(args) -> int:
    lines = []

    def emit(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    # 本进程是**一次性**入口（跑完即退出），因此开启 `load_json` 的进程内只读缓存：
    # `universe_cn` / `trade_cal` / `stock_list` 会被面板补齐、IC 监控、选股三处各读一次，
    # 缓存后只解码一次（实测每次 4.5s → 合计省约 9s）。写盘（抓数）会自动失效对应条目。
    from common.util import io as util_io

    util_io.cache_enable()

    params = load_params()
    reg = discover()
    refs = resolve_targets(args.strategy, reg=reg) if args.strategy else resolve_default(reg=reg)

    # 收盘守卫：**只守卫本次选中策略涉及的市场**（A 股 18:30 只查 cn，美股 05:00 只查 us）。
    # 口径真身 `config/data/session.yaml` + `data/freshness/session.py::guard`。
    from data.freshness import session as session_guard

    markets = tuple(sorted({(r.market or "cn") for r in refs}))
    session_guard.guard(
        markets, reason=f"predict.py --strategy {args.strategy or '<默认策略>'}")

    # 推理四阶段进度（2026-11-15 用户口径：「建池 → 抓取数据 → 计算因子 → 计算候选股」
    # 各跑到第几步、耗时多少）。打印只在入口这一层开，内核 `run_daily_signals` 仍无打印。
    rep = run_daily_signals(fetch=True, params=params, registry=reg, refs=refs,
                            progress=StageLogger(emit=emit))
    # 「数据未到」类失败：等 N 秒重抓重算一次（配置 `config/inference/data_ready.yaml::retry`）。
    # 必须在落盘/发信之前完成替换，保证每次运行只发一封邮件。
    rep = _retry_data_not_ready(rep, params=params, registry=reg, refs=refs, emit=emit)

    # 一次性运行说明（`--note`，可重复）：写进 RunReport.notes → 邮件/HTML「运行说明」。
    # 典型用法：数据修正后重跑，标注「本次为修正后重发」，避免与当天首封邮件混淆。
    for text in (args.note or []):
        if str(text).strip():
            rep.notes.append(str(text))

    emit("[predict] 运行日 %s" % rep.run_date)
    emit("[predict] 参数真身 %s" % rep.params_source)
    if rep.fetch:
        _emit_fetch(rep.fetch, emit)
    emit("")

    for sig in rep.signals:
        label = _STATUS_LABEL.get(sig.status, sig.status)
        if sig.status == STATUS_FAILED:
            emit("  ✗ %-24s %s：%s" % (sig.strategy, label,
                                      str(sig.error or "").splitlines()[0] if sig.error else ""))
            continue
        cash = "—" if sig.cash_weight is None else "%.0f%%" % (100 * sig.cash_weight)
        if sig.financing() > 0:
            cash += "（融资 %.0f%%，杠杆 %.2fx）" % (100 * sig.financing(), sig.leverage())
        emit("  ✓ %-24s %s ｜ 信号日 %s ｜ 换仓 %s ｜ 股票仓位 %s ｜ 现金 %s ｜ 持仓 %d 只"
             % (sig.strategy, label, sig.asof, sig.is_rebalance,
                "—" if sig.stock_weight is None else "%.0f%%" % (100 * sig.stock_weight),
                cash, sig.n_holdings()))
        for h in sig.holdings:
            emit("      %2d. %-10s %-10s %6.1f%%"
                 % (h.rank, h.code, (h.name or "")[:10], 100.0 * h.position))

    paths = output.write_all(rep, html_writer=report_mod.write_signal_html)
    emit("")
    emit("[predict] 产物：")
    emit("  · 汇总 JSON %s" % paths["summary"])
    for p in paths.get("html") or []:
        emit("  · 人读页面 %s" % p)
    for p in paths["signals"]:
        emit("  · 策略信号 %s" % p)
    for p in paths.get("artifacts") or []:
        emit("  · 策略产物 %s" % p)

    # 一封一个策略（2026-11-13 用户口径）：多策略时按策略各发一封。
    # 正文先落到该策略 `result/mail_<run_date>.txt` 再发信：发信是最容易失败的一步，
    # 先落盘保证「发没发出去，本地都有当天原文可回看」（2026-11-13 用户要求）。
    mails = report_mod.render_mail_items(rep)
    try:
        for p in output.write_mails(rep, mails):
            emit("[predict] 邮件正文 %s" % p)
    except Exception as e:  # noqa: BLE001  落盘失败不能拦住发信
        emit("[predict] ⚠️ 邮件正文落盘失败：%s: %s" % (type(e).__name__, e))
    for m in mails:
        try:
            mail.send_mail(m["subject"], m["body"])
            emit("[predict] 邮件已发送：%s" % m["subject"])
        except Exception as e:  # noqa: BLE001  发信失败不改变信号本身的可用性
            emit("[predict] ⚠️ 邮件发送失败：%s（%s）" % (m["subject"], e))

    log_path = output.write_run_log(rep, lines)
    print("[predict] 运行日志 %s" % log_path, flush=True)

    if rep.all_failed():
        print("[predict] ✗ 全部策略失败，见上方明细", flush=True)
        return 1
    return 0


def _fatal_error_text(exc, args=None) -> str:
    """入口失败的邮件正文：**失败原文 + 修复命令 + 不要据此下单**（2026-11-13 用户口径）。"""
    name = str(getattr(args, "strategy", "") or "").strip()
    target = name or "（默认策略）"
    body = str(exc).strip()
    if body.isdigit():                       # argparse 的 SystemExit(2)：usage 已在终端，别把 "2" 当原因
        body = f"命令行参数非法（argparse exit={body}）；用 python predict.py --help 查看参数"
    if not body:
        body = f"{type(exc).__name__}（无错误文本）"
    tail = f" --strategy {name}" if name else ""
    lines = [
        f"入口失败：本次预测没有跑完（目标：{target}）。",
        "",
        "错误原文：",
        *["  " + ln for ln in body.splitlines()],
        "",
        "修复建议：",
        "  1) 只读确认策略与抓数计划：python scripts/predict_replay.py --list",
        f"  2) 确认参数真身 {_ENTRY_PARAMS}（策略目录 / 交付物路径）",
        f"  3) 修好后重跑：python predict.py{tail}",
        "",
        "说明：参数解析 / 策略发现 / 收盘守卫 / 落盘或渲染异常都走这封邮件；",
        "      本次**没有任何策略信号**，不要据此下单。",
    ]
    return "\n".join(lines)


def _fatal_report(exc, *, args=None) -> RunReport:
    """入口失败 → 一条 `failed` 信号 + 最小 `RunReport`（复用统一失败邮件模板，不新写模板）。"""
    from datetime import datetime

    now = datetime.now()
    target = str(getattr(args, "strategy", "") or "").strip() or "（默认策略）"
    sig = failed_signal(_FATAL_STRATEGY, "entry", error=_fatal_error_text(exc, args),
                        provenance={"target": target, "stage": "entry",
                                    "failure_kind": "entry"})
    return RunReport(run_date=now.strftime("%Y%m%d"),
                     generated_at=now.isoformat(timespec="seconds"),
                     markets=[], signals=[sig], notes=[], params_source=_ENTRY_PARAMS,
                     fetch={"skipped": "入口未完成，未进入抓数"})


def _emit_fatal(exc, *, args=None) -> int:
    """发一封入口失败邮件并返回 1；**兜底自身失败只打印**，不改变退出码语义。"""
    head = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
    print("[predict] ✗ 入口失败：%s" % (head or type(exc).__name__), flush=True)
    lines = ["[predict] ✗ 入口失败：%s" % (head or type(exc).__name__)]

    try:
        rep = _fatal_report(exc, args=args)
        mails = report_mod.render_mail_items(rep)
    except Exception as e:                       # noqa: BLE001  邮件生成失败只能打印
        print("[predict] ⚠️ 失败邮件生成失败：%s: %s" % (type(e).__name__, e), flush=True)
        return 1

    try:
        for p in output.write_mails(rep, mails):
            print("[predict] 失败邮件正文 %s" % p, flush=True)
            lines.append("失败邮件正文 %s" % p)
    except Exception as e:                       # noqa: BLE001  落盘失败不能拦住发信
        print("[predict] ⚠️ 失败邮件正文落盘失败：%s: %s" % (type(e).__name__, e), flush=True)

    for m in mails:
        try:
            mail.send_mail(m["subject"], m["body"])
            print("[predict] 已发送失败邮件：%s" % m["subject"], flush=True)
            lines.append("已发送失败邮件：%s" % m["subject"])
        except Exception as e:                   # noqa: BLE001  发信失败不改变退出码
            print("[predict] ⚠️ 失败邮件发送失败：%s（%s）" % (m["subject"], e), flush=True)
            lines.append("失败邮件发送失败：%s（%s）" % (m["subject"], e))

    for label, fn in (("汇总 JSON", lambda: output.write_summary_json(rep)),
                      ("运行日志", lambda: output.write_run_log(rep, lines))):
        try:
            print("[predict] %s %s" % (label, fn()), flush=True)
        except Exception as e:                   # noqa: BLE001  排障物写不出来也不改退出码
            print("[predict] ⚠️ %s 落盘失败：%s: %s" % (label, type(e).__name__, e), flush=True)
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="线上每日推理（唯一入口）：无参跑写死的 A 股线上策略（DEFAULT_STRATEGY）",
        epilog="只读预览：python scripts/predict_replay.py --list ｜ 干跑 / 复现（不抓数/不写盘/不发信）："
               "python scripts/predict_replay.py [--date YYYYMMDD]")
    ap.add_argument("--strategy", default=None,
                    help="只跑这一条（策略名 = predict/ 下的目录名，或交付物路径；"
                         "缺省 = DEFAULT_STRATEGY 那条 A 股策略）")
    ap.add_argument("--note", action="append", default=None, metavar="TEXT",
                    help="一次性运行说明（可重复），写进邮件/HTML 的「运行说明」；"
                         "典型用法：数据修正后重跑标注「本次为修正后重发」")
    args = None
    try:
        args = ap.parse_args(argv)
        return _run(args)
    except KeyboardInterrupt:
        # 人工中断（Ctrl-C）不算「运行失败」，不发信；否则半夜误触会收到一封假故障邮件。
        print("[predict] 已人工中断（不发失败邮件）", flush=True)
        raise
    except SystemExit as e:
        if e.code == 0:                          # --help / 正常退出
            raise
        return _emit_fatal(e, args=args)
    except Exception as e:                       # noqa: BLE001  入口任何未预期异常都要让人在邮件里看见
        return _emit_fatal(e, args=args)


if __name__ == "__main__":
    sys.exit(main())
