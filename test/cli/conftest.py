# -*- coding: utf-8 -*-
"""CLI 用例的公共夹具：按**文件路径**加载 7 个入口，并提供两种调用方式。

为什么按路径加载（而不是 `import train` / `import test.report`）：

  · 根级 `test/` 与标准库 `test` 包同名，`import test.report` 会走错包；
  · `predict.py` 与 `equity_selection.multifactor.predict` 同名，模块名解析有歧义；
  · 用 `spec_from_file_location` 给每个入口一个独立模块名（`cli_train` / `cli_fetch`…），
    与运行时 `python xxx.py` 的语义一致（`__name__ != "__main__"` 时 `main()` 不会被自动调用）。

两种调用方式：

  · `run_entry(mod, argv)` —— **进程内**调 `mod.main(argv)`，用 capsys 抓 stdout/stderr，
    把 `SystemExit` 折算成退出码。除 `--help` 外的解析/路由断言都走它（快、可 mock）；
  · `run_script(*args)` —— **子进程**跑真实命令行（`sys.executable <入口> ...`），
    只用于 `--help` 与只读子命令，验证「真的能被命令行跑起来」。

约定：用例文件叫 `test/cli/case_*.py`（**故意不用 `test_` 前缀**），这样
`python test/run_all.py` 的 `test_*.py` 直跑收集器不会碰它们；pytest 侧由
`[tool.pytest.ini_options] python_files = ["case_*.py"]` 收集。
"""
import importlib.util
import os
import subprocess
import sys

import pytest

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")

#: 入口名 → 文件路径（新增入口时只改这里）
#: 2026-11-11 收敛：`earnings.py` 并入 `train.py`（归因随之自动产出）、
#: `rebuild_pools.py` 并入 `scripts/fetch.py build`，两个入口不再存在。
ENTRIES = {
    "train": os.path.join(_WS, "train.py"),
    "predict": os.path.join(_WS, "predict.py"),
    "fetch": os.path.join(_WS, "scripts", "fetch.py"),
    "report": os.path.join(_WS, "test", "report.py"),
    "predict_ic": os.path.join(_WS, "test", "predict_ic.py"),
    "predict_replay": os.path.join(_WS, "scripts", "predict_replay.py"),
}


def pytest_configure(config):
    """把工作区根与 `src/` 放进 `sys.path`（幂等；入口内部的 `sys.path.insert` 同一份）。"""
    for p in (_WS, _SRC):
        if p not in sys.path:
            sys.path.insert(0, p)


@pytest.fixture(scope="session")
def ws_root():
    return _WS


@pytest.fixture(scope="session")
def samples():
    """`test/cli/samples/` 的绝对路径（最小可用输入都放这里）。"""
    return os.path.join(_WS, "test", "cli", "samples")


@pytest.fixture(scope="session")
def load_entry():
    """按路径加载入口模块，**session 级缓存**（每个入口只 import 一次，含 pandas 约 1~2s）。"""
    cache = {}

    def _load(name):
        if name in cache:
            return cache[name]
        path = ENTRIES[name]
        assert os.path.exists(path), f"入口不存在：{path}"
        spec = importlib.util.spec_from_file_location(f"cli_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)          # type: ignore[union-attr]
        cache[name] = mod
        return mod

    return _load


@pytest.fixture
def run_entry(capsys):
    """进程内调用 `mod.main(argv)`，返回 `(rc, out, err)`。

    · `argparse` 的 `--help` 会抛 `SystemExit(0)`、`error()` 抛 `SystemExit(2)`；
    · 入口自身的 `raise SystemExit(...)` 同样折算成退出码（非 int 的 code 记 1）。
    """

    def _run(mod, argv=()):
        extra = ""
        try:
            rc = mod.main(list(argv))
        except SystemExit as e:
            if isinstance(e.code, int):
                rc = e.code
            else:                       # `raise SystemExit("消息")`：消息按 stderr 处理
                rc, extra = 1, str(e.code or "")
        captured = capsys.readouterr()
        return int(rc or 0), captured.out, captured.err + extra

    return _run


@pytest.fixture(scope="session")
def run_script():
    """子进程跑真实命令行，返回 `subprocess.CompletedProcess`（text=True）。"""

    def _run(*args, timeout=180):
        return subprocess.run([sys.executable, *args], cwd=_WS, capture_output=True,
                              text=True, timeout=timeout)

    return _run


@pytest.fixture(autouse=True)
def _skip_close_guard(monkeypatch):
    """CLI 用例验的是**路由与分派**，不是时点：把「收盘守卫」换成空操作。

    守卫本身（盘中硬失败 / 收盘后放行 / 环境变量例外）由
    `test/data/test_session_guard.py` 专门覆盖；不在这里重复，否则这些用例
    在 A 股交易时段跑会全红（`SystemExit` 先于分派发生）。
    换成空操作而不是 `QUANT_ALLOW_INTRADAY_FETCH=1`——后者会往 stdout 打一行告警，
    污染对输出内容的断言。
    """
    from data.freshness import session as session_guard

    monkeypatch.setattr(session_guard, "guard", lambda *a, **k: [])


@pytest.fixture(autouse=True)
def _forbid_real_mail_and_log(monkeypatch):
    """CLI 用例默认**不许真发信、不许真写生产 `log/inference/`**。

    为什么需要这道兜底（2026-11-13 事故）：`predict.py::main()` 加了全局兜底 `_emit_fatal`
    之后，任何一条用例只要「策略发现/参数解析/守卫」抛 `SystemExit`，就会走真实发信 +
    真实落盘路径。当时 `case_predict.py::test_unknown_strategy_reports_choices` 只桩了
    `discover`，于是跑一次 pytest 就往用户邮箱发了一封
    「未知策略 '不存在的策略'（失败）」邮件，并在 `log/inference/all/<run_date>/` 落盘。

    职责边界：**本 fixture 只负责「泄漏会立刻被看见」**，不替代用例自己的断言——
    需要验发信/落盘的用例照旧 `monkeypatch.setattr` 覆盖（后设的赢，`monkeypatch`
    同一个实例，teardown 逆序还原）。被拦下的调用一律抛 `AssertionError`，
    用例想漏也漏不掉。
    """
    from common.util import mail
    from inference import output

    def _blocked(what):
        def _raise(*_a, **_k):
            raise AssertionError(
                "%s 不该在 CLI 用例里真的执行（会污染邮箱/生产日志目录）："
                "请用 monkeypatch 把它换成桩" % what)
        return _raise

    monkeypatch.setattr(mail, "send_mail", _blocked("mail.send_mail"))
    for name in ("write_all", "write_mails", "write_summary_json", "write_run_log"):
        monkeypatch.setattr(output, name, _blocked("inference.output.%s" % name))
