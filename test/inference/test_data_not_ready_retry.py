# -*- coding: utf-8 -*-
"""入口「数据未到 → 等 N 秒重抓重算一次」自检（2026-11-24 用户口径）。

跑法：`python test/inference/test_data_not_ready_retry.py`（不联网、不落盘、不发信）

## 锁什么

1. **只对一种失败重试**：`provenance.failure_kind == "data_not_ready"`（门槛指标未覆盖信号日）；
   口径筛空 / 策略异常 / 数据源报错**不重试**（重试也好不了，只会把失败邮件推迟 N 秒）；
2. **重试必须重新抓数**（`fetch=True`）且**只跑失败的那几条策略**；
3. **替换而不是追加**信号，且 `notes` 记一行「已重抓重算 1 次」——落盘/发信在替换之后，
   所以每次运行**永远只发一封**邮件；
4. `retry.attempts = 0`（或缺段）= 完全不重试，行为与改造前一致。
"""
from __future__ import annotations

import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(_HERE))
for _p in (_WS, os.path.join(_WS, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import predict as pe  # noqa: E402
from equity_candidates import resolve as pools_mod  # noqa: E402
from inference.contract import STATUS_FAILED, STATUS_OK  # noqa: E402


class _Swap:
    """最小 monkeypatch（本文件要能直跑，不引 pytest）。"""

    def __init__(self):
        self._old = []

    def set(self, owner, name, value):
        self._old.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)
        return value

    def undo(self):
        for owner, name, value in reversed(self._old):
            setattr(owner, name, value)
        self._old = []


def _report(signals):
    return pe.RunReport(run_date="20261124", generated_at="2026-11-24 18:30:00",
                        signals=list(signals), notes=[])


def _failed_data_not_ready(name="策略A"):
    sig = pe.failed_signal(name, "multi_factor", market="cn",
                           error="[live] 门槛指标尚未覆盖该日（数据未到）")
    sig.status = STATUS_FAILED
    sig.provenance["failure_kind"] = "data_not_ready"
    return sig


def _failed_other(name="策略A"):
    sig = pe.failed_signal(name, "multi_factor", market="cn", error="按冻结口径当日无合格成员")
    sig.status = STATUS_FAILED
    sig.provenance["failure_kind"] = "no_signal"
    return sig


def _ok(name="策略A"):
    return types.SimpleNamespace(strategy=name, status=STATUS_OK, provenance={})


def test_retry_replaces_signal_and_counts_once() -> None:
    swap = _Swap()
    calls, sleeps, cleared = [], [], []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return _report([_ok("策略A")])

    try:
        swap.set(pe, "run_daily_signals", fake_run)
        swap.set(pe.time, "sleep", lambda seconds: sleeps.append(seconds))
        swap.set(pools_mod, "clear_metric_cache", lambda: cleared.append(True))

        rep = _report([_failed_data_not_ready("策略A")])
        refs = [types.SimpleNamespace(name="策略A"), types.SimpleNamespace(name="策略B")]
        out = pe._retry_data_not_ready(rep, params={"retry": {"attempts": 1, "wait_seconds": 60}},
                                       registry=None, refs=refs, emit=lambda *_: None)

        assert len(calls) == 1, f"应只重试一次，实际 {len(calls)} 次"
        assert calls[0].get("fetch") is True, "重试必须重新抓数（用户口径：没有就当场抓）"
        assert [ref.name for ref in calls[0]["refs"]] == ["策略A"], "只重跑失败的那条策略"
        assert sleeps == [60], f"等待秒数应取配置的 60，实际 {sleeps}"
        assert cleared, "重试前应清门槛面板缓存"
        assert len(out.signals) == 1 and out.signals[0].status == STATUS_OK, "应替换为新信号而不是追加"
        assert any("重抓重算" in note for note in out.notes), out.notes
    finally:
        swap.undo()


def test_no_retry_for_other_failures() -> None:
    swap = _Swap()
    calls = []
    try:
        swap.set(pe, "run_daily_signals", lambda **kw: calls.append(kw) or _report([]))
        out = pe._retry_data_not_ready(_report([_failed_other("策略A")]),
                                       params={"retry": {"attempts": 1, "wait_seconds": 60}},
                                       registry=None, refs=[types.SimpleNamespace(name="策略A")],
                                       emit=lambda *_: None)
        assert not calls, "非 data_not_ready 的失败不许重试"
        assert out.signals[0].status == STATUS_FAILED
    finally:
        swap.undo()


def test_no_retry_when_attempts_zero() -> None:
    swap = _Swap()
    calls = []
    try:
        swap.set(pe, "run_daily_signals", lambda **kw: calls.append(kw) or _report([]))
        pe._retry_data_not_ready(_report([_failed_data_not_ready("策略A")]),
                                 params={"retry": {"attempts": 0, "wait_seconds": 60}},
                                 registry=None, refs=[types.SimpleNamespace(name="策略A")],
                                 emit=lambda *_: None)
        pe._retry_data_not_ready(_report([_failed_data_not_ready("策略A")]),
                                 params={}, registry=None,
                                 refs=[types.SimpleNamespace(name="策略A")],
                                 emit=lambda *_: None)
        assert not calls, "attempts=0 / 缺 retry 段时必须完全不重试"
    finally:
        swap.undo()


def main() -> int:
    cases = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in cases:
        try:
            fn()
        except AssertionError as exc:
            failed.append(name)
            print(f"  ✗ {name}: {exc}")
    print("[inference.data_not_ready_retry] %d/%d 通过" % (len(cases) - len(failed), len(cases)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
