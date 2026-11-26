# -*- coding: utf-8 -*-
"""根 `predict.py`（唯一推理入口）的 CLI 契约。

覆盖四件事：
1. **参数极简**：只有 `--strategy`，没有 `--market` / `--no-fetch` / `--no-mail` / `--list`；
2. **无参 = 写死的默认策略**（`discover.DEFAULT_STRATEGY`）：其余策略在 `predict/` 里也不参与；
   默认策略不在 `predict/` 下时报错并列清单（不猜「第一条」、不回退全量）；
3. **失败隔离与退出码**：全部失败才返回 1；
4. **三份产物**：`write_all` 被调用一次、单策略只发一封邮件（多策略才各发一封）、
   每人读页面按策略各一行、策略额外产物路径被打印。

全部打桩：不抓数、不推理、不发邮件、不写 `predict/` 或 `log/`。
"""
import pytest

_KIND = "multi_factor"


# --------------------------------------------------------------------------- #
# 夹具：假策略 / 假报告
# --------------------------------------------------------------------------- #
def _ref(name=None, market="cn"):
    """默认用**线上默认策略名**（无参运行 = `discover.DEFAULT_STRATEGY`）。"""
    from inference.discover import DEFAULT_STRATEGY, StrategyRef

    name = name or DEFAULT_STRATEGY
    return StrategyRef(name=name, impl="equity_selection.multifactor.strategy",
                       market=market,
                       config="/tmp/%s/predict.yaml" % name,
                       result_dir="/tmp/%s" % name,
                       source="predict/%s/predict.yaml" % name)


def _registry(*refs):
    from inference.discover import Registry

    return Registry(root="/tmp/predict", refs=list(refs),
                    params_source="config/inference/data_ready.yaml")


def _report(status="ok"):
    from inference.contract import Holding, StrategySignal, failed_signal
    from inference.orchestrator import RunReport

    rep = RunReport(run_date="20261109", generated_at="2026-11-09 18:30:00",
                    params_source="config/inference/data_ready.yaml")
    if status == "failed":
        rep.signals = [failed_signal("样例策略", _KIND,
                                     market="cn", error="契约过期")]
    else:
        rep.signals = [StrategySignal(
            strategy="样例策略", kind=_KIND, market="cn", status=status,
            asof="20261109", latest_trade_day="20261109",
            stock_weight=1.0, cash_weight=0.0, is_rebalance=True,
            holdings=[Holding(rank=1, code="600000.SH", name="浦发银行", position=1.0)],
        )]
    rep.output_dirs["样例策略"] = "/tmp/predict/样例策略"
    return rep


def _stub_io(monkeypatch, mod, rep, sent, run_fn=None):
    """把推理 / 落盘 / 发信 / 日志全部打桩，只留「调了没有、调了几次」。

    **入口失败路径（`_emit_fatal`）也走这几个函数**，所以桩必须覆盖它调用的全部落盘点：
    `write_mails` / `write_summary_json` / `write_run_log`。漏掉任一个，用例就会往
    真实 `log/inference/all/<run_date>/` 写文件（2026-11-13 事故：漏 `write_summary_json`
    → pytest 每次都往生产日志目录写一份 `signals.json`）。
    """
    monkeypatch.setattr(mod, "run_daily_signals",
                        run_fn if run_fn is not None else (lambda **kw: rep))
    monkeypatch.setattr(mod.output, "write_all", lambda *a, **k: {
        "signals": ["/tmp/signal_20261109.json"], "summary": "/tmp/signals.json",
        "html": ["/tmp/predict/样例策略/result/daily_signal_20261109.html"],
        "artifacts": ["/tmp/live_holdings.json"], "dir": "/tmp", "n_failed": 0})
    monkeypatch.setattr(mod.output, "write_run_log", lambda *a, **k: "/tmp/run.log")
    monkeypatch.setattr(mod.output, "write_summary_json", lambda *a, **k: "/tmp/signals.json")
    monkeypatch.setattr(mod.report_mod, "render_mail_items",
                        lambda r: [{"strategy": "样例策略", "subject": "主题", "body": "正文"}])
    monkeypatch.setattr(mod.output, "write_mails",
                        lambda *a, **k: ["/tmp/predict/样例策略/result/mail_20261109.txt"])
    monkeypatch.setattr(mod.mail, "send_mail", lambda *a, **k: sent.append(a))


# --------------------------------------------------------------------------- #
# 1. 参数极简
# --------------------------------------------------------------------------- #
def test_help_has_only_strategy(load_entry, run_entry):
    """`predict.py` 自己只有一个参数。

    只看 **usage 首行**：epilog 会推荐 `scripts/predict_replay.py --list` 这类**其它**入口，
    那里出现 `--list` 不代表本入口接受它（2026-11-11 三合一后 epilog 有该字符串）。
    """
    mod = load_entry("predict")
    rc, out, _err = run_entry(mod, ["--help"])
    assert rc == 0
    assert "--strategy" in out
    usage = out.splitlines()[0]
    assert "--strategy" in usage
    for gone in ("--market", "--no-fetch", "--no-mail", "--list", "--date"):
        assert gone not in usage, f"{gone} 已从 predict.py 移除"


# --------------------------------------------------------------------------- #
# 2. 默认只跑一个策略
# --------------------------------------------------------------------------- #
def test_default_runs_only_the_named_default(load_entry, run_entry, monkeypatch):
    """无参 = 写死的默认策略（`discover.DEFAULT_STRATEGY`）；`predict/` 里其余策略不参与。"""
    from inference.discover import DEFAULT_STRATEGY

    mod = load_entry("predict")
    reg = _registry(_ref(DEFAULT_STRATEGY), _ref("美股_财报后趋势确认_赢家加仓", market="us"))
    seen = {}

    monkeypatch.setattr(mod, "discover", lambda **kw: reg)
    _stub_io(monkeypatch, mod, _report(), [],
             run_fn=lambda **kw: (seen.update(kw), _report())[1])

    rc, out, _err = run_entry(mod, [])
    assert rc == 0
    assert [r.name for r in seen["refs"]] == [DEFAULT_STRATEGY]
    assert seen["fetch"] is True, "predict.py 抓数恒跑（没有 --no-fetch）"


def test_default_missing_reports_choices(load_entry, run_entry, monkeypatch):
    """默认策略不在 `predict/` 下 → 报错并列出清单（不静默跑「第一条」，也不回退全量）。"""
    mod = load_entry("predict")
    monkeypatch.setattr(mod, "discover", lambda **kw: _registry(_ref("别的策略")))
    sent = []
    _stub_io(monkeypatch, mod, _report(), sent)      # 入口失败也会发失败邮件：桩掉 IO
    rc, out, err = run_entry(mod, [])
    assert rc == 1
    # 2026-11-13 起入口失败走 `_emit_fatal`：打印到 stdout（并落一份失败邮件），不再抛 SystemExit
    assert "默认策略" in (out + err), (out, err)
    assert len(sent) == 1, "入口失败要发一封失败邮件，且必须走桩（真发会被 conftest 拦住→此处为 0）"


def test_unknown_strategy_reports_choices(load_entry, run_entry, monkeypatch):
    mod = load_entry("predict")
    monkeypatch.setattr(mod, "discover", lambda **kw: _registry(_ref()))
    sent = []
    _stub_io(monkeypatch, mod, _report(), sent)
    rc, out, err = run_entry(mod, ["--strategy", "不存在的策略"])
    assert rc == 1
    assert "未知策略" in (out + err), (out, err)
    # 回归锁：2026-11-13 这封「未知策略 '不存在的策略'」失败邮件曾被**真发**到用户邮箱，
    # 根因是本用例只桩了策略发现、没桩 `_emit_fatal` 的发信/落盘。
    # 现在：发信必须走 `_stub_io` 的桩（恰好 1 次）；若桩被删/漏，conftest 的兜底会让
    # 真发信抛 AssertionError → 记录不到 → 这里为 0 → 用例红，而不是静默发一封信。
    assert len(sent) == 1, "入口失败要发一封失败邮件，且必须走桩（真发会被 conftest 拦住→此处为 0）"


# --------------------------------------------------------------------------- #
# 3. 失败隔离与退出码
# --------------------------------------------------------------------------- #
def test_all_failed_returns_one(load_entry, run_entry, monkeypatch):
    mod = load_entry("predict")
    monkeypatch.setattr(mod, "discover", lambda **kw: _registry(_ref()))
    _stub_io(monkeypatch, mod, _report("failed"), [])

    rc, out, _err = run_entry(mod, [])
    assert rc == 1
    assert "✗" in out


# --------------------------------------------------------------------------- #
# 4. 三份产物 + 一封汇总邮件
# --------------------------------------------------------------------------- #
def test_writes_three_outputs_and_one_mail(load_entry, run_entry, monkeypatch):
    mod = load_entry("predict")
    sent = []
    monkeypatch.setattr(mod, "discover", lambda **kw: _registry(_ref()))
    _stub_io(monkeypatch, mod, _report(), sent)

    rc, out, _err = run_entry(mod, [])
    assert rc == 0
    for name in ("汇总 JSON", "人读页面", "策略信号", "策略产物", "邮件正文"):
        assert name in out, f"产物清单缺 {name}"
    assert len(sent) == 1, "单策略 → 一封邮件（一次跑多条才各发一封）"


def test_data_lag_is_failed_not_silent(load_entry, run_entry, monkeypatch):
    """数据落后一律判 failed（2026-11-13 起没有「过期」态）：打印落后天数，唯一策略失败 → 退出码 1。"""
    mod = load_entry("predict")
    rep = _report()
    rep.signals[0].status = "failed"
    rep.signals[0].error = ("数据落后 1 个交易日（信号日 20261106）：本次无可用信号\n"
                           "  补数：python scripts/fetch.py refresh --boards cn_main")
    monkeypatch.setattr(mod, "discover", lambda **kw: _registry(_ref()))
    _stub_io(monkeypatch, mod, rep, [])

    rc, out, _err = run_entry(mod, [])
    assert rc == 1
    assert "数据落后 1 个交易日" in out
