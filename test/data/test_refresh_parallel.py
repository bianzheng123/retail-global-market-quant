# -*- coding: utf-8 -*-
"""懒步并行路径的**异常兜底**自检（`data/refresh.py::_run_lazy_step`）— 不联网、不写盘。

为什么必须测（2026-11-10 修的真 bug）：`_run_step` 里 `_impl()`（解析「包.模块:函数」）
失败时抛的是 `SystemExit`，它继承 `BaseException`，`except Exception` **捕不到**。并行路径
若不显式捕它，异常会从 `fut.result()` 重抛到主线程，**直接杀掉整轮 refresh**，
而不是按设计「懒步失败只记 warnings、次日重试」。

覆盖：
  1. `_run_step` 抛 `SystemExit`（步骤实现缺失）→ `_run_lazy_step` 返回 `warn`，不抛；
  2. `_run_step` 抛普通 `Exception` → 返回 `warn`；
  3. `_run_step` 抛 `DataLockBusy` → 返回 `lock_busy`（与串行路径一致，触发「跳过该市场」）；
  4. 返回码 0 / 2 / 其它 → `ok` / `lock_busy` / `warn`；
  5. `KeyboardInterrupt` **不**被吞（用户 Ctrl-C 应立刻停）。

跑法：`python test/data/test_refresh_parallel.py`（`python test/run_all.py` 也会收）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data import refresh  # noqa: E402
from data.store._data_lock import DataLockBusy  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def _step(name="fundamental", market="cn"):
    return refresh.Step(market, name, "data.requirements:required_steps", {}, "自检用")


def case_results():
    print("[1] 各类返回值/异常 → 状态归一")
    orig = refresh._run_step
    try:
        refresh._run_step = lambda s, **kw: 0
        r = refresh._run_lazy_step(_step())
        _check("rc=0 → ok", r["status"] == "ok", str(r))

        refresh._run_step = lambda s, **kw: 2
        r = refresh._run_lazy_step(_step())
        _check("rc=2 → lock_busy", r["status"] == "lock_busy", str(r))

        refresh._run_step = lambda s, **kw: 7
        r = refresh._run_lazy_step(_step())
        _check("rc=7 → warn", r["status"] == "warn" and "7" in r["error"], str(r))

        def _raise_lock(s, **kw):
            raise DataLockBusy("holder-x")

        refresh._run_step = _raise_lock
        r = refresh._run_lazy_step(_step())
        _check("DataLockBusy → lock_busy", r["status"] == "lock_busy", str(r))

        def _raise_exc(s, **kw):
            raise RuntimeError("boom")

        refresh._run_step = _raise_exc
        r = refresh._run_lazy_step(_step())
        _check("Exception → warn", r["status"] == "warn" and "boom" in r["error"], str(r))

        print("[2] SystemExit（步骤实现缺失）必须被兜住 —— 这是本轮修的 bug")
        def _raise_sysexit(s, **kw):
            raise SystemExit("[refresh] 步骤实现不存在：data.sources.nope")

        refresh._run_step = _raise_sysexit
        try:
            r = refresh._run_lazy_step(_step())
        except SystemExit as e:                              # pragma: no cover 说明没兜住
            raise AssertionError(f"SystemExit 穿透了并行路径：{e}") from e
        _check("SystemExit → warn（不再杀整轮）", r["status"] == "warn", str(r))
        _check("error 里带 SystemExit 字样", "SystemExit" in r["error"], str(r))

        print("[3] KeyboardInterrupt 不吞（Ctrl-C 应立刻停）")
        def _raise_kb(s, **kw):
            raise KeyboardInterrupt()

        refresh._run_step = _raise_kb
        try:
            refresh._run_lazy_step(_step())
        except KeyboardInterrupt:
            _check("KeyboardInterrupt 正常穿透", True)
        else:
            raise AssertionError("KeyboardInterrupt 被吞掉了（应按 Ctrl-C 语义直接停）")
    finally:
        refresh._run_step = orig


def main():
    case_results()
    print("\n全部通过（test/data/test_refresh_parallel.py）")


if __name__ == "__main__":
    main()
