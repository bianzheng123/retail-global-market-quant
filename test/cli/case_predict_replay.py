# -*- coding: utf-8 -*-
"""`scripts/predict_replay.py`（复现往日线上推理 / 只读查看）的 CLI 契约。

五条断言，对齐这个入口的存在理由：

1. `--date` **真的透传给流水线**（`run_daily_signals(asof=...)`）——这是「按历史日复现」的
   全部技术要点，传丢就变成假复现；
2. 缺省路径**不写盘、不发信**（`--send` 是唯一写盘入口）；
3. 全失败返回 1（与 `predict.py` 同一退出语义）；
4. 非交易日**明确拒绝**，不静默折到前一个交易日；
5. `--help` 里参数没被悄悄改名/删掉。

打桩方式（2026-11-11 起）：复现脚本与 `predict.py` 走**同一条四步流水线**，因此这里只替换
`run_daily_signals`（不再替换适配器模块），并断言它收到的 `fetch=False` / `asof`。
"""
import os

_KIND = "multi_factor"


def _ref(name="样例策略", *, config=None):
    from inference.discover import StrategyRef

    cfg = config or "/tmp/predict_replay_case/%s/predict.yaml" % name
    return StrategyRef(name=name, impl="equity_selection.multifactor.strategy",
                       market="cn", config=cfg,
                       result_dir=os.path.dirname(cfg),
                       source="predict/%s/predict.yaml" % name)


def _registry(ref=None):
    from inference.discover import Registry

    return Registry(root="/tmp/predict", refs=[ref or _ref()],
                    params_source="config/inference/data_ready.yaml")


def _signal(status="ok", asof="20261109"):
    from inference.contract import Holding, StrategySignal

    return StrategySignal(
        strategy="样例策略", kind=_KIND, market="cn", status=status,
        asof=asof, latest_trade_day=asof,
        stock_weight=1.0, cash_weight=0.0, is_rebalance=True,
        holdings=[Holding(rank=1, code="600000.SH", name="浦发银行", position=1.0)],
    )


def _snapshot(ws_root):
    """`predict/` 与 `log/` 下的文件集合（只看有没有新增/改动，不看内容）。"""
    out = set()
    for sub in ("predict", os.path.join("log", "inference")):
        root = os.path.join(ws_root, sub)
        for dirpath, _d, files in os.walk(root):
            for fn in files:
                p = os.path.join(dirpath, fn)
                try:
                    out.add((p, os.path.getmtime(p)))
                except OSError:
                    pass
    return out


def _wire(monkeypatch, mod, make, days=("20261106", "20261109"), ref=None):
    """把发现 / 参数 / 流水线全部换掉，只留被测入口自己的逻辑。

    `make(asof, ref) -> StrategySignal`：每个用例自己决定「那条策略会出什么」。
    """
    from inference.orchestrator import RunReport

    the_ref = ref or _ref()
    seen = {}

    def fake_run(**kw):
        seen.update(kw)
        refs = list(kw.get("refs") or [the_ref])
        rep = RunReport(run_date="20261109", generated_at="2026-11-09 18:30:00",
                        params_source="config/inference/data_ready.yaml",
                        signals=[make(kw.get("asof"), refs[0])])
        rep.markets = sorted({r.market for r in refs})
        for r in refs:
            rep.output_dirs[r.name] = r.result_dir or os.path.dirname(r.config)
        return rep

    monkeypatch.setattr(mod, "discover", lambda **kw: _registry(the_ref))
    monkeypatch.setattr(mod, "load_params", lambda: {})
    monkeypatch.setattr(mod, "resolve_default", lambda *a, **k: [the_ref])
    monkeypatch.setattr(mod, "resolve_targets", lambda *a, **k: [the_ref])
    monkeypatch.setattr(mod, "_trade_days", lambda: list(days))
    monkeypatch.setattr(mod, "run_daily_signals", fake_run)
    return seen


def test_help_lists_replay_flags(load_entry, run_entry):
    mod = load_entry("predict_replay")
    rc, out, _err = run_entry(mod, ["--help"])
    assert rc == 0
    for flag in ("--date", "--strategy", "--list", "--no-compare", "--send"):
        assert flag in out, "help 缺 %s" % flag


def test_date_is_forwarded_to_stages(load_entry, run_entry, monkeypatch):
    """复现的关键：`--date` 必须原样传到 `run_daily_signals(asof=...)`，且 fetch 必须关掉。"""
    mod = load_entry("predict_replay")
    seen = _wire(monkeypatch, mod, lambda asof, ref: _signal(asof=asof or "20261109"))
    rc, _out, _err = run_entry(mod, ["--date", "2026-11-09"])
    assert rc == 0
    assert seen["asof"] == "20261109", "破折号写法也要归一到 YYYYMMDD 并透传"
    assert seen["fetch"] is False, "复现是只读的（不抓数、不补面板）"


def test_default_run_writes_nothing_and_sends_nothing(load_entry, run_entry,
                                                      monkeypatch, ws_root):
    mod = load_entry("predict_replay")
    before = _snapshot(ws_root)
    _wire(monkeypatch, mod, lambda asof, ref: _signal())
    monkeypatch.setattr(mod, "_send", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("缺省路径不得写产物/发信（--send 是唯一写盘入口）")))

    rc, out, _err = run_entry(mod, [])
    assert rc == 0
    assert "未写任何文件" in out
    assert _snapshot(ws_root) == before, "复现脚本不得写任何文件"


def test_compare_reports_match(load_entry, run_entry, monkeypatch, tmp_path):
    """归档存在且一致 → 打印 ✓ 且退出码 0；差异 → 退出码 1。"""
    import json

    mod = load_entry("predict_replay")
    out_dir = os.path.join(str(tmp_path), "样例策略")
    arch = os.path.join(out_dir, "result")
    os.makedirs(arch)
    sig = _signal()
    with open(os.path.join(arch, "signal_20261109.json"), "w", encoding="utf-8") as f:
        json.dump(sig.to_dict(), f, ensure_ascii=False)

    ref = _ref(config=os.path.join(out_dir, "predict.yaml"))
    _wire(monkeypatch, mod, lambda asof, r: _signal(), days=("20261109",), ref=ref)

    rc, out, _err = run_entry(mod, ["--date", "20261109"])
    assert rc == 0
    assert "逐只一致" in out

    # 仓位改一点 → 必须判差异并非零退出
    bad = _signal()
    bad.holdings[0] = type(bad.holdings[0])(rank=1, code="600000.SH",
                                           name="浦发银行", position=0.5)
    _wire(monkeypatch, mod, lambda asof, r: bad, days=("20261109",), ref=ref)
    rc2, out2, _err2 = run_entry(mod, ["--date", "20261109"])
    assert rc2 == 1
    assert "差异" in out2 and "600000.SH" in out2


def test_all_failed_returns_one(load_entry, run_entry, monkeypatch):
    mod = load_entry("predict_replay")

    def _failed(asof, ref):
        from inference.contract import failed_signal

        return failed_signal(ref.name, _KIND, market=ref.market, error="面板缺失")

    _wire(monkeypatch, mod, _failed)
    rc, out, _err = run_entry(mod, ["--date", "20261109"])
    assert rc == 1
    assert "失败 1" in out


def test_non_trading_day_is_refused(load_entry, run_entry, monkeypatch):
    """非交易日不自动替换（静默改语义会让人误以为复现成功）。"""
    mod = load_entry("predict_replay")
    _wire(monkeypatch, mod, lambda asof, ref: _signal(), days=("20261106", "20261109"))

    rc, _out, err = run_entry(mod, ["--date", "20260101"])
    assert rc == 1
    assert "不是交易日" in err
    assert "20261109" in err, "应提示最近的前一个交易日，便于复制重跑"
