# -*- coding: utf-8 -*-
"""统一推理产物路径自检（`src/inference/output.py`）：汇总目录的**市场段**。

跑法：`python test/inference/test_output.py`（`python test/run_all.py` 自动收集）。

覆盖：
  1. `market_key` 归一：单市场 = `cn`/`us`，多市场排序后 `+` 连接，无市场 = `all`，
     大小写与空白被吃掉；
  2. `summary_dir` = `log/inference/<market>/<run_date>`——**A 股与美股同日不撞目录**；
  3. 同一市场同一 `run_date` 仍幂等（两条路径完全相同）；
  4. `write_run_log` 真的落在市场段目录里；
  5. **人读页面每策略一份**、按 `daily_signal_<run_date>.html` 落在该策略 `result/` 下，
     `log/` 目录不再产出 HTML（2026-11-13 用户口径）；
  6. **邮件正文每策略一份**、按 `mail_<run_date>.txt` 落在该策略 `result/` 下，
     无策略归属时落汇总目录、同日重复跑原子覆盖（2026-11-13 用户口径）。

为什么有这条（2026-11-10）：CN（18:30）与 US（05:00）是两次独立 invocation、`run_date` 相同，
汇总目录不带市场段时后跑的那轮会把先跑那轮的 `signals.json` / `run.log`
整目录覆盖（实测 05:00 美股那轮冲掉 01:20 A 股那轮）。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from inference import output  # noqa: E402
from inference.orchestrator import RunReport  # noqa: E402


def _report(markets, run_date="20261110"):
    return RunReport(run_date=run_date, generated_at="2026-11-10 18:40:00",
                     markets=list(markets), params_source="config/inference/data_ready.yaml")


def test_market_key_single():
    assert output.market_key(_report(["cn"])) == "cn"
    assert output.market_key(_report(["us"])) == "us"


def test_market_key_multi_sorted():
    """多市场排序后连接：顺序不同必须得到同一个目录名（否则同一天会产生两份）。"""
    assert output.market_key(_report(["us", "cn"])) == "cn+us"
    assert output.market_key(_report(["cn", "us"])) == "cn+us"


def test_market_key_empty_and_normalised():
    assert output.market_key(_report([])) == "all"
    assert output.market_key(_report([" CN ", "Us"])) == "cn+us"


def test_summary_dir_has_market_segment():
    cn = output.summary_dir(_report(["cn"]), log_root="/tmp/root")
    us = output.summary_dir(_report(["us"]), log_root="/tmp/root")
    assert cn == os.path.join("/tmp/root", "cn", "20261110")
    assert us == os.path.join("/tmp/root", "us", "20261110")
    assert cn != us, "A 股与美股同日必须落在不同目录（否则整目录互相覆盖）"


def test_summary_dir_idempotent_same_market():
    a = output.summary_dir(_report(["cn"]), log_root="/tmp/root")
    b = output.summary_dir(_report(["cn"]), log_root="/tmp/root")
    assert a == b


def test_write_run_log_lands_in_market_dir():
    tmp = tempfile.mkdtemp(prefix="inference_output_")
    rep = _report(["cn"])
    path = output.write_run_log(rep, ["[predict] 样例"], log_root=tmp)
    assert path == os.path.join(tmp, "cn", "20261110", output.RUN_LOG)
    assert os.path.isfile(path)
    with open(path, encoding="utf-8") as f:
        assert "[predict] 样例" in f.read()
    # 同日美股那轮写自己的目录，不覆盖上面这份
    us_path = output.write_run_log(_report(["us"]), ["[predict] us"], log_root=tmp)
    assert us_path != path and os.path.isfile(path)


def test_signal_path_asof_fallback():
    p = output.signal_path("/tmp/predict/x", "", "20261110")
    assert p == os.path.join("/tmp/predict/x", "result", "signal_20261110.json")


def test_write_artifacts_generic():
    """策略额外产物按 `{key}.json` 通用落盘；`failed` 不写（否则覆盖成空文件）。"""
    from inference.contract import Holding, StrategySignal

    tmp = tempfile.mkdtemp(prefix="inference_artifacts_")
    rep = _report(["cn"])
    rep.output_dirs = {"正常": tmp, "失败": tmp}
    rep.signals = [
        StrategySignal(strategy="正常", kind="multi_factor", market="cn", asof="20261110",
                       stock_weight=1.0, cash_weight=0.0,
                       holdings=[Holding(1, "600000.SH", "", 1.0)],
                       artifacts={"live_holdings": {"holdings": [{"weight": 1.0}]}}),
        StrategySignal(strategy="失败", kind="multi_factor", market="cn", asof="20261110",
                       status="failed", error="x", artifacts={"live_holdings": {}}),
    ]
    written = output.write_artifacts(rep)
    assert written == [os.path.join(tmp, "result", "live_holdings.json")]
    with open(written[0], encoding="utf-8") as f:
        assert '"weight": 1.0' in f.read()


def test_write_artifacts_skips_missing():
    """没有额外产物的策略线（`artifacts` 为空）自然跳过，本模块不认识策略类型。"""
    from inference.contract import StrategySignal

    rep = _report(["cn"])
    rep.output_dirs = {"空": "/tmp/should-not-write"}
    rep.signals = [StrategySignal(strategy="空", kind="x", market="cn", asof="20261110")]
    assert output.write_artifacts(rep) == []


def test_html_path_is_dated_and_in_result_dir():
    """人读页面落在策略 `result/` 下，文件名带运行日（2026-11-13 用户口径）。"""
    p = output.html_path("/tmp/predict/x", "20261110")
    assert p == os.path.join("/tmp/predict/x", "result", "daily_signal_20261110.html"), p


def test_write_all_writes_one_html_per_strategy():
    """每策略各一份 HTML；`log/` 目录不再产出页面（避免两处口径）。"""
    from inference.contract import Holding, StrategySignal

    tmp = tempfile.mkdtemp(prefix="inference_html_")
    rep = _report(["cn"])
    rep.output_dirs = {"A": os.path.join(tmp, "A"), "B": os.path.join(tmp, "B")}
    rep.signals = [
        StrategySignal(strategy="A", kind="multi_factor", market="cn", asof="20261110",
                       stock_weight=1.0, cash_weight=0.0,
                       holdings=[Holding(1, "600000.SH", "", 1.0)]),
        StrategySignal(strategy="B", kind="multi_factor", market="cn", asof="20261110",
                       stock_weight=1.0, cash_weight=0.0,
                       holdings=[Holding(1, "000001.SZ", "", 1.0)]),
    ]
    seen = []

    def _writer(r, sig, path):
        seen.append((sig.strategy, path))
        return path

    out = output.write_all(rep, log_root=tmp, html_writer=_writer)
    assert out["html"] == [
        os.path.join(tmp, "A", "result", "daily_signal_20261110.html"),
        os.path.join(tmp, "B", "result", "daily_signal_20261110.html"),
    ], out["html"]
    assert [s for s, _p in seen] == ["A", "B"]
    # 旧位置不再写 HTML（只有 signals.json / run.log）
    assert not os.path.exists(os.path.join(tmp, "cn", "20261110", "daily_signal.html"))


def test_mail_path_is_dated_and_in_result_dir():
    """邮件正文落在策略 `result/` 下，文件名带运行日。"""
    p = output.mail_path("/tmp/predict/x", "20261113")
    assert p == os.path.join("/tmp/predict/x", "result", "mail_20261113.txt"), p


def test_write_mails_per_strategy_and_fallback():
    """正文按策略各一份落 `result/mail_<run_date>.txt`；无策略归属的落汇总目录。"""
    tmp = tempfile.mkdtemp(prefix="inference_mail_")
    rep = _report(["cn"], run_date="20261113")
    rep.generated_at = "2026-11-13 18:30:00"
    rep.output_dirs = {"A": os.path.join(tmp, "A")}
    mails = [
        {"strategy": "A", "subject": "[量化上线] A 每日收盘信号 20261113（成功）",
         "body": "正文第一行\n正文第二行"},
        {"strategy": "", "subject": "（无策略）", "body": "没有可跑的策略"},
    ]
    written = output.write_mails(rep, mails, log_root=tmp)
    assert written[0] == os.path.join(tmp, "A", "result", "mail_20261113.txt"), written
    assert written[1] == os.path.join(tmp, "cn", "20261113", "mail_20261113.txt"), written
    with open(written[0], encoding="utf-8") as f:
        text = f.read()
    assert "主题：[量化上线] A 每日收盘信号 20261113（成功）" in text
    assert "正文第二行" in text
    # 同日重复跑 = 原子覆盖，不累积多份
    output.write_mails(rep, mails, log_root=tmp)
    assert os.listdir(os.path.join(tmp, "A", "result")) == ["mail_20261113.txt"]


def main() -> int:
    cases = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in cases:
        try:
            fn()
            print(f"  ✓ {name}")
        except AssertionError as e:
            failed.append(name)
            print(f"  ✗ {name}: {e}")
    print(f"[inference.output] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
