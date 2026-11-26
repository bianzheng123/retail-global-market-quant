# -*- coding: utf-8 -*-
"""入口级失败邮件自检（`predict.py::_fatal_report` / `_emit_fatal` / `main`，2026-11-13）。

跑法：`python test/inference/test_fatal_report.py`（不联网、不发真信、不落真盘）

## 锁什么

用户口径：「只要没有正常运行都要发失败邮件，并且说明原因」。本自检锁四条：

1. 入口失败 → 复用统一失败模板（标题含「（失败）」，正文含错误原文 + 修复命令 + 「不要据此下单」）；
2. `_emit_fatal` **先落盘再发信**、退出码为 1，且**只发一封**；
3. `main()` 捕获 `SystemExit` / 普通异常都转失败邮件（参数解析、策略发现、收盘守卫都走这条）；
4. `--help`（`SystemExit(0)`）与人工中断（`KeyboardInterrupt`）**不发**（不是故障）。
"""
import contextlib
import io
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(_HERE))
_SRC = os.path.join(_WS, "src")
for _p in (_WS, _SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import predict as pe  # noqa: E402

_MAIL = pe.mail
_OUT = pe.output


class _Patch:
    """最小 monkeypatch（不引 pytest，本文件要能直跑）。"""

    def __init__(self):
        self._old = []

    def set(self, obj, name, value):
        self._old.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)
        return value

    def undo(self):
        for obj, name, old in reversed(self._old):
            setattr(obj, name, old)
        self._old.clear()


def _silence_io(p, sent):
    """把发信与落盘换成记录器（不写真实目录、不发真信）。"""
    p.set(_MAIL, "send_mail", lambda subject, body: sent.append((subject, body)))
    p.set(_OUT, "write_mails", lambda report, mails, **kw: ["/tmp/%s" % report.run_date])
    p.set(_OUT, "write_summary_json", lambda report, **kw: "/tmp/summary.json")
    p.set(_OUT, "write_run_log", lambda report, lines, **kw: "/tmp/run.log")


# --------------------------------------------------------------------------- #
# 1. 邮件内容（复用统一失败模板）
# --------------------------------------------------------------------------- #
def test_fatal_report_mail_fields():
    exc = SystemExit("候选池 20261104 当日成员为空（全期并集 30 只）\n"
                     "  守卫语义：当日成员为空即失败，**不回退**全期并集/全市场。")
    rep = pe._fatal_report(exc, args=types.SimpleNamespace(strategy="美股_财报后趋势确认_赢家加仓"))
    mails = pe.report_mod.render_mail_items(rep)
    assert len(mails) == 1, mails
    m = mails[0]
    assert "（失败）" in m["subject"], m["subject"]
    body = m["body"]
    for needle in ("候选池 20261104", "不回退", "修复建议", "不要据此下单",
                   "python predict.py --strategy 美股_财报后趋势确认_赢家加仓"):
        assert needle in body, "失败邮件缺 %r\n%s" % (needle, body)
    print("  ✓ 入口失败邮件：标题含（失败）、正文含原因/修复命令/不要下单")


def test_failed_mail_wording_splits_two_semantics():
    """失败邮件必须分清「今天本就不该有信号」与「异常」（2026-11-13 用户口径）。"""
    from rendering.email.signal_daily import render_text

    base = {"run_date": "20261113", "params_source": "config/inference/data_ready.yaml"}
    no_sig = dict(base, signal={
        "strategy": "美股_财报后趋势确认_赢家加仓", "market": "us", "status": "failed",
        "asof": "20261112", "failure_kind": "no_signal",
        "prev_advice": {"asof": "20261110", "sent_at": "2026-11-11 05:10"},
        "error": "行情没有推进到上期建议（20261110）的执行日之后"})
    subject, body = render_text(no_sig)
    assert "（失败）" in subject, subject
    for needle in ("今天本来就不该有新信号", "不要重复下单", "20261110", "2026-11-11 05:10"):
        assert needle in body, "no_signal 邮件缺 %r\n%s" % (needle, body)

    fatal = dict(base, signal={
        "strategy": "（入口）", "market": "", "status": "failed",
        "asof": "", "failure_kind": "entry", "error": "参数解析失败"})
    _, body2 = render_text(fatal)
    assert "这是异常" in body2 and "不要据此下单" in body2, body2
    print("  ✓ 失败邮件分流：no_signal（上期仍有效）/ 异常（不要下单）")


def test_failed_carries_signal_blocked_meta():
    """`SignalBlocked` 的 kind / prev_advice 要一路传到邮件 payload（否则模板分不了流）。"""
    from equity_candidates import SignalBlocked
    from inference import orchestrator as orch

    ref = types.SimpleNamespace(name="美股_财报后趋势确认_赢家加仓", market="us", market_inferred=False)
    meta = types.SimpleNamespace(kind="us_earnings", label="美股财报")
    exc = SignalBlocked("行情没推进", kind="no_signal", prev_advice={"asof": "20261110"})

    sig = orch._failed(ref, meta, str(exc), exc=exc)
    assert sig.provenance.get("failure_kind") == "no_signal", sig.provenance
    assert sig.provenance.get("prev_advice", {}).get("asof") == "20261110", sig.provenance

    rep = pe.RunReport(run_date="20261113", generated_at="2026-11-13T05:00:00", signals=[sig])
    payload = pe.report_mod._signal_payload(rep, sig)
    assert payload["failure_kind"] == "no_signal"
    assert payload["prev_advice"]["asof"] == "20261110"
    print("  ✓ SignalBlocked → provenance → 邮件 payload（kind / prev_advice 不断链）")


def test_argparse_exit_text_is_readable():
    """`SystemExit(2)` 的 str 只是 "2"：不能把 "2" 当失败原因塞进邮件。"""
    text = pe._fatal_error_text(SystemExit(2), args=types.SimpleNamespace(strategy=None))
    assert "命令行参数非法" in text and "predict.py --help" in text, text
    print("  ✓ argparse 退出码 2 → 可读文案（不是裸数字）")


# --------------------------------------------------------------------------- #
# 2. _emit_fatal：落盘 → 发信 → 退出码 1
# --------------------------------------------------------------------------- #
def test_emit_fatal_sends_exactly_one_mail():
    sent, order = [], []
    p = _Patch()
    _silence_io(p, sent)
    p.set(_OUT, "write_mails", lambda report, mails, **kw: order.append("write") or ["/tmp/m.txt"])
    p.set(_MAIL, "send_mail", lambda subject, body: order.append("send") or sent.append(subject))
    try:
        rc = pe._emit_fatal(SystemExit("boom"))
    finally:
        p.undo()
    assert rc == 1, rc
    assert len(sent) == 1, sent
    assert order[:2] == ["write", "send"], order          # 先落盘再发信
    print("  ✓ _emit_fatal：先落盘 → 再发信 → 返回 1（只一封）")


def test_emit_fatal_survives_mail_failure():
    """发信失败不能把入口再炸一次（只打印，退出码仍是 1）。"""
    p = _Patch()
    _silence_io(p, [])
    p.set(_MAIL, "send_mail", lambda s, b: (_ for _ in ()).throw(OSError("smtp down")))
    try:
        rc = pe._emit_fatal(SystemExit("boom"))
    finally:
        p.undo()
    assert rc == 1, rc
    print("  ✓ 发信失败仍返回 1（不会二次崩溃）")


# --------------------------------------------------------------------------- #
# 3. main()：入口任何阶段失败都发信
# --------------------------------------------------------------------------- #
def test_main_mails_on_runtime_error():
    sent = []
    p = _Patch()
    _silence_io(p, sent)
    p.set(pe, "_run", lambda args: (_ for _ in ()).throw(RuntimeError("配置炸了")))
    try:
        rc = pe.main([])
    finally:
        p.undo()
    assert rc == 1, rc
    assert len(sent) == 1 and "配置炸了" in sent[0][1], sent
    print("  ✓ main()：未预期异常 → 一封失败邮件（含原文）")


def test_main_mails_on_system_exit():
    sent = []
    p = _Patch()
    _silence_io(p, sent)
    p.set(pe, "_run", lambda args: (_ for _ in ()).throw(
        SystemExit("收盘守卫拒绝：盘中不允许抓数")))
    try:
        rc = pe.main([])
    finally:
        p.undo()
    assert rc == 1 and len(sent) == 1, (rc, sent)
    assert "盘中不允许抓数" in sent[0][1], sent
    print("  ✓ main()：SystemExit（收盘守卫/契约）→ 一封失败邮件")


# --------------------------------------------------------------------------- #
# 4. 不发的两种情形
# --------------------------------------------------------------------------- #
def test_main_does_not_mail_on_help():
    sent = []
    p = _Patch()
    _silence_io(p, sent)
    try:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                pe.main(["--help"])
        except SystemExit as e:
            assert e.code == 0, e.code
    finally:
        p.undo()
    assert sent == [], sent
    print("  ✓ --help（SystemExit(0)）不发失败邮件")


def test_main_does_not_mail_on_keyboard_interrupt():
    sent = []
    p = _Patch()
    _silence_io(p, sent)
    p.set(pe, "_run", lambda args: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        try:
            pe.main([])
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("KeyboardInterrupt 应继续向上抛")
    finally:
        p.undo()
    assert sent == [], sent
    print("  ✓ 人工中断（Ctrl-C）不发失败邮件")


def main() -> int:
    cases = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in cases:
        try:
            fn()
        except AssertionError as e:
            failed.append(name)
            print("  ✗ %s: %s" % (name, e))
    print("[inference.fatal_report] %d/%d 通过" % (len(cases) - len(failed), len(cases)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
