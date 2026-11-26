# -*- coding: utf-8 -*-
"""覆盖率两段式自检：缺口归因（`coverage_gap`）+ 补抓编排（`coverage_fix`）。

守六条口径（全部离线，不联网、不写 data/）：
  · 结构性缺口（预热期 / 上市前）**不发起抓数**；
  · 可补缺口才调 `fetch_hook`，同 (datasets, 起止) 的多因子请求**只抓一次**（codes 并集）；
  · 抓数成功后调 `recompute_fn`，并用新行替换（调用方按行替换）；
  · 抓数异常 / 非 ok → 不重算，状态 `failed:*`（上层据此判死）；
  · 「抓+重算」最多 1 次（`max_attempts` 是工程护栏，不可调参放大）；
  · 审计表 `coverage_gap.csv` 一行一段（含结构性原因行），空表也写表头。

跑法：`python test/equity_selection/multifactor/test_coverage_fix.py`
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd

from common.factor_operator.s3_single_filter.coverage import CoverageLoss, GapSpan
from equity_selection.multifactor.config import result_tables as rt
from equity_selection.multifactor.s3_single_filter.coverage_fix import GAP_COLUMNS, fix_gaps
from equity_selection.multifactor.s3_single_filter.coverage_gap import FetchNeed, GapPlan, plan_gaps


def _loss(total=0.4):
    return CoverageLoss(total=total, factor_loss=total, fwdret_loss=0.0,
                        bin_loss=0.0, pct=1.0 - total)


def _plan(fid, *, fixable=(), structural=(), residual=0.4):
    return GapPlan(factor_id=fid, fixable=tuple(fixable), structural=tuple(structural),
                   residual_loss=residual)


def test_structural_skips_fetch():
    """结构性缺口：不调 fetch_hook、不进重算。"""
    calls = []
    plan = _plan("f1", structural=("factor:warmup 20200102~20200103（2 只，共 4 格）",))
    with tempfile.TemporaryDirectory() as tmp:
        out = fix_gaps([plan], fetch_hook=lambda **kw: calls.append(kw) or {"status": "ok"},
                  recompute_fn=lambda fid: {"factor_id": fid}, out_dir=tmp)
    assert calls == []
    assert out["n_fetch"] == 0 and out["n_updated"] == 0
    assert out["detail"]["f1"]["status"] == "structural-only"


def test_fixable_fetch_and_recompute():
    """可补缺口：抓一次 → 重算一次；审计表落盘。"""
    calls = []
    plan = _plan("f1", fixable=(FetchNeed(("kline",), ("000001.SZ",), "20200102", "20200103"),))
    with tempfile.TemporaryDirectory() as tmp:
        out = fix_gaps([plan],
                  fetch_hook=lambda **kw: calls.append(kw) or {"status": "ok", "detail": "2/2 步"},
                  recompute_fn=lambda fid: {"factor_id": fid, "coverage_total_loss": 0.01},
                  out_dir=tmp)
        assert len(calls) == 1 and calls[0]["codes"] == ("000001.SZ",)
        assert out["n_fetch"] == 1 and out["n_updated"] == 1
        assert out["updated"]["f1"]["coverage_total_loss"] == 0.01
        # 落盘表头已中文化，读回用 `rt.read_csv_file`（自动翻回英文字段）
        audit = rt.read_csv_file(os.path.join(tmp, "s3_single_filter", "3_1_coverage_gap.csv"))
        assert list(audit.columns) == list(GAP_COLUMNS)
        assert audit.loc[0, "fetch_status"] == "ok"


def test_fetch_failure_blocks_recompute():
    """抓数失败：不重算，状态 failed（上层据此判死）。"""
    recomputed = []
    plan = _plan("f1", fixable=(FetchNeed(("kline",), ("000001.SZ",), "20200102", "20200103"),))
    with tempfile.TemporaryDirectory() as tmp:
        out = fix_gaps([plan], fetch_hook=lambda **kw: {"status": "failed", "detail": "无权限"},
                  recompute_fn=lambda fid: recomputed.append(fid) or {"factor_id": fid},
                  out_dir=tmp)
    assert recomputed == []
    assert out["n_updated"] == 0
    assert out["detail"]["f1"]["status"] == "failed:failed"


def test_fetch_exception_degrades():
    """抓数抛异常：降级为 failed:<类型>，不中断。"""
    def _boom(**kwargs):
        raise RuntimeError("network down")

    plan = _plan("f1", fixable=(FetchNeed(("kline",), ("000001.SZ",), "20200102", "20200103"),))
    with tempfile.TemporaryDirectory() as tmp:
        out = fix_gaps([plan], fetch_hook=_boom, recompute_fn=lambda fid: {"factor_id": fid},
                  out_dir=tmp)
    assert out["detail"]["f1"]["status"] == "failed:RuntimeError"
    assert out["n_updated"] == 0


def test_shared_request_merged():
    """两个因子共享同一 (datasets, 起止) → 只抓一次（codes 并集）。"""
    calls = []
    plans = [
        _plan("f1", fixable=(FetchNeed(("kline",), ("000001.SZ",), "20200102", "20200103"),)),
        _plan("f2", fixable=(FetchNeed(("kline",), ("600000.SH",), "20200102", "20200103"),)),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        out = fix_gaps(plans,
                  fetch_hook=lambda **kw: calls.append(kw) or {"status": "ok"},
                  recompute_fn=lambda fid: {"factor_id": fid, "coverage_total_loss": 0.0},
                  out_dir=tmp)
    assert len(calls) == 1, calls
    assert set(calls[0]["codes"]) == {"000001.SZ", "600000.SH"}
    assert out["n_updated"] == 2


def test_no_hook_skips_fetch():
    """无 fetch_hook（离线/单测）：不抓、不重算，状态可读。"""
    plan = _plan("f1", fixable=(FetchNeed(("kline",), ("000001.SZ",), "20200102", "20200103"),))
    with tempfile.TemporaryDirectory() as tmp:
        out = fix_gaps([plan], fetch_hook=None, recompute_fn=None, out_dir=tmp)
    assert out["n_fetch"] == 0 and out["n_updated"] == 0
    assert out["detail"]["f1"]["status"] == "failed:skipped:no-fetch-hook"


def test_plan_gaps_warmup_is_structural():
    """归因：`lookback` 覆盖到的行段 → 结构性（不抓）；其余 → 可补。"""
    periods = ["20200102", "20200103", "20200106", "20200107"]
    codes = ["000001.SZ", "600000.SH"]
    gaps = (GapSpan("factor", 0, 1, (0, 1), 4),)
    # lookback 很大：总行数（4）全部落进预热期 → 全部结构性、无抓数请求
    plan = plan_gaps("f1", gaps=gaps, periods=periods, codes=codes,
                     inputs=("kline",), lookback=2000, loss=_loss(0.5))
    assert plan.needs_fetch is False and plan.structural
    # lookback = 0：全部可补
    plan2 = plan_gaps("f1", gaps=gaps, periods=periods, codes=codes,
                      inputs=("kline", "daily_basic"), lookback=0, loss=_loss(0.5))
    assert plan2.needs_fetch is True
    assert plan2.fixable[0].datasets == ("kline", "daily_basic")
    assert plan2.fixable[0].start == "20200102" and plan2.fixable[0].end == "20200103"


def test_recompute_rebuilds_single_factor():
    """重算入口：只重建该因子（`force=True`）并补齐属性列，不重算全库。"""
    from equity_selection.multifactor.factors.panels import panel_builder
    from equity_selection.multifactor.s3_single_filter import screening as screen_mod
    from equity_selection.multifactor.s3_single_filter.state import _G

    calls = []

    class _Pool:
        start = "20200101"
        end = "20201231"
        boards = ("cn_main",)

    _G.update(periods=["20200102", "20200103"], pool_cols=["000001.SZ"])
    orig_build, orig_worker = panel_builder.build_panels, screen_mod._worker_ic
    panel_builder.build_panels = lambda ids, **kw: calls.append((ids, kw)) or {}
    screen_mod._worker_ic = lambda fid: (fid, None,
                                         {"factor_id": fid, "coverage_total_loss": 0.0}, [], None)
    try:
        row = screen_mod._coverage_recompute("small_cap_total_mv", pool_spec=_Pool(), paths={})
    finally:
        panel_builder.build_panels = orig_build
        screen_mod._worker_ic = orig_worker
        _G.clear()
    assert row is not None and row["freq"] == "daily" and row["kind"]
    assert calls[0][0] == ["small_cap_total_mv"]
    assert calls[0][1]["force"] is True
    assert calls[0][1]["boards"] == ("cn_main",)


if __name__ == "__main__":
    test_structural_skips_fetch()
    test_fixable_fetch_and_recompute()
    test_fetch_failure_blocks_recompute()
    test_fetch_exception_degrades()
    test_shared_request_merged()
    test_no_hook_skips_fetch()
    test_plan_gaps_warmup_is_structural()
    test_recompute_rebuilds_single_factor()
    print("test_coverage_fix.py 全部通过")
