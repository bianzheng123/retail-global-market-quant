# -*- coding: utf-8 -*-
"""财报事件报告的信息比率列自检（`equity_selection/earnings_event/report.py` / `run.py`）。

跑法：`python test/equity_selection/earnings_event/test_report_ir.py`。

2026-11-07 起财报线在**保留超额列**的前提下新增 IR：

  ① `_compare_table_rows` 增「IR(vs池内等权)」（读 `metrics.excess.information_ratio`）；
  ② `metric_table` 增一行「信息比率（vs 池内等权）」（策略列有值、基准列「—」）；
  ③ `yearly_table` 增 `ir` 列，`excess` 列保留；
  ④ 缺 `excess` 的旧 metrics 显示「—」，不抛异常。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.earnings_event import report as et_report  # noqa: E402
from equity_selection.earnings_event import event_run as et_run  # noqa: E402


def _metrics(ir=0.75, with_excess=True):
    m = {
        "annual_return": 0.20, "total_return": 1.2, "annual_vol": 0.18,
        "sharpe": 1.1, "sortino": 1.5, "max_drawdown": -0.22, "calmar": 0.9,
        "win_day_ratio": 0.55,
        "benchmarks": {"池内等权": {"annual_return": 0.10, "sharpe": 0.6,
                                    "max_drawdown": -0.25, "calmar": 0.4}},
        "exposure": {"avg_gross": 0.9, "days_invested_ratio": 0.8},
    }
    if with_excess:
        m["excess"] = {"information_ratio": ir}
    return m


def _test_compare_table_has_ir():
    """① 对照表含「IR(vs池内等权)」，且超额列仍在。"""
    df = et_report._compare_table_rows(_metrics(), [])
    assert "超额(vs池内等权)" in df.columns
    assert "IR(vs池内等权)" in df.columns
    assert df.iloc[0]["IR(vs池内等权)"] == "0.75", df.iloc[0]["IR(vs池内等权)"]


def _test_metric_table_has_ir_row():
    """② 核心指标表含「信息比率（vs 池内等权）」，策略列有值、基准列「—」。"""
    df = et_report.metric_table(_metrics())
    row = df[df["指标"] == "信息比率（vs 池内等权）"]
    assert len(row) == 1, list(df["指标"])
    assert row.iloc[0]["策略"] == "0.75", row.iloc[0]["策略"]
    assert row.iloc[0]["池内等权"] == "—", row.iloc[0]["池内等权"]


def _test_yearly_table_has_ir():
    """③ 逐年表含 `ir` 且 `excess` 保留；IR 与 metrics 同口径。"""
    days = [f"2021{i:04d}" for i in range(1, 21)]
    rng = np.random.default_rng(3)
    pr = {d: float(x) for d, x in zip(days, rng.normal(0.001, 0.01, len(days)))}
    br = {d: float(x) for d, x in zip(days, rng.normal(0.0005, 0.008, len(days)))}
    ydf = et_run.yearly_table(pr, br)
    assert "excess" in ydf.columns and "ir" in ydf.columns
    assert ydf.iloc[0]["ir"] is not None and np.isfinite(float(ydf.iloc[0]["ir"]))

    from validation.metrics import PerformanceMetrics
    want = PerformanceMetrics(pr).full(bench_ret=br)["excess"]["information_ratio"]
    assert abs(float(ydf.iloc[0]["ir"]) - float(want)) <= 1e-4, (ydf.iloc[0]["ir"], want)


def _test_missing_excess_degrades():
    """④ 旧 metrics 没有 `excess` → 显示「—」，不抛异常。"""
    df = et_report._compare_table_rows(_metrics(with_excess=False), [])
    assert df.iloc[0]["IR(vs池内等权)"] == "—"
    tdf = et_report.metric_table(_metrics(with_excess=False))
    row = tdf[tdf["指标"] == "信息比率（vs 池内等权）"]
    assert row.iloc[0]["策略"] == "—"


def _self_test() -> None:
    _test_compare_table_has_ir()
    _test_metric_table_has_ir_row()
    _test_yearly_table_has_ir()
    _test_missing_excess_degrades()
    print("[earnings.report] ✓ self-test 通过（对照表 IR / 指标表 IR 行 / 逐年 ir / "
          "缺 excess 降级）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
