# -*- coding: utf-8 -*-
"""择时分段绩效自检（`src/timings/s6_backtest/metrics.py`）。

跑法：`python test/timings/test_metrics.py`。

2026-11-04 起指标数学改为薄包装 `validation.metrics.PerformanceMetrics`，
本自检保证**换实现不改口径**：

  ① 同一段日收益下，年化 / 最大回撤 / 夏普三项与旧 `timings.evaluate.nav_stats`
     数值一致（`abs ≤ 1e-4`，summary 保留 4 位小数）；
  ② 短段（< `MIN_STAT_DAYS` 天）三项为 `None`（旧实现的样本门槛不能松）；
  ③ 超额收益 = 策略年化 − 同段买入持有年化；
  ④ 平均单边换手 = `Σ|Δ仓位| ÷ (交易日/252)`；
  ⑤ 信息比率（2026-11-07）= 日超额均值 ÷ 标准差(ddof=1) × √252，与
     `validation.metrics.PerformanceMetrics.full(bench_ret=...)["excess"]["information_ratio"]`
     同数；同序列自比（sd=0）与短段返回 `None`。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.s3_single_filter import evaluate as ev  # noqa: E402
from timings.s6_backtest import metrics as M  # noqa: E402
from timings.config.params import ANNUALIZE  # noqa: E402


def _series(n=500, seed=11, mu=0.0004, sigma=0.012):
    idx = pd.Index([f"d{i:05d}" for i in range(n)]).astype(str)
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sigma, n), index=idx, dtype="float64")


def _test_equivalence_with_nav_stats():
    """① 三项指标与旧 `nav_stats` 一致（换实现不改口径）。"""
    r = _series()
    old = ev.nav_stats(r)
    new = M._perf(r)
    from validation.metrics import RISK_FREE_RATE_ANNUAL

    for key in ("annual_return", "max_drawdown"):
        a, b = old.get(key), new.get(key)
        assert a is not None and b is not None, (key, a, b)
        assert abs(float(a) - float(b)) <= 1e-4, f"{key}: nav_stats={a} 薄包装={b}"
    # 2026-11-20 起 sharpe 分母原始日波动、分子减日频无风险利率：
    # `sharpe(rf) = sharpe(0) - rf_annual / annual_vol`（只影响夏普，不影响年化与回撤）
    a, b = old.get("sharpe"), new.get("sharpe")
    assert a is not None and b is not None, ("sharpe", a, b)
    rf_gap = RISK_FREE_RATE_ANNUAL / float(old["annual_vol"])
    assert abs(float(b) - (float(a) - rf_gap)) <= 1e-4, \
        f"sharpe: nav_stats={a} 薄包装={b}（应差 rf/annual_vol={rf_gap}）"


def _test_short_segment_gives_none():
    """② 短段不给年化（十几个交易日的年化是噪声）。"""
    r = _series(n=M.MIN_STAT_DAYS - 1)
    out = M._perf(r)
    assert out == {"annual_return": None, "max_drawdown": None, "sharpe": None}, out


def _test_excess_and_turnover():
    """③ 超额 = 策略 − 基准；④ 换手 = Σ|Δpos| ÷ 年数。"""
    r = _series(seed=3)
    b = _series(seed=4, mu=0.0001, sigma=0.010)
    pos = pd.Series(np.tile([1.0, 0.0, 0.5, 1.0], 125), index=r.index, dtype="float64")
    st = M.segment_stats(r, pos, b)
    ann = M._perf(r)["annual_return"]
    b_ann = M._perf(b)["annual_return"]
    assert abs(float(st["超额收益"]) - (ann - b_ann)) <= 1e-9, st
    years = len(pos) / float(ANNUALIZE)
    want = float(pos.diff().abs().iloc[1:].sum() / years)
    assert abs(float(st["平均单边换手"]) - want) <= 1e-12, (st["平均单边换手"], want)


def _test_ir_matches_metrics():
    """⑤ 信息比率与 `PerformanceMetrics.full` 同口径；sd=0 / 短段 → None。"""
    from validation.metrics import PerformanceMetrics

    r = _series(seed=7)
    b = _series(seed=8, mu=0.0001, sigma=0.010)
    got = M.segment_ir(r, b)
    want = PerformanceMetrics(r.to_dict()).full(bench_ret=b.to_dict())["excess"]["information_ratio"]
    assert got is not None and abs(float(got) - float(want)) <= 1e-12, (got, want)
    assert M.segment_ir(r, r) is None, "同序列自比 sd=0，应返回 None"
    assert M.segment_ir(_series(n=M.MIN_STAT_DAYS - 1), b) is None, "短段应返回 None"


def _test_columns_and_row():
    """列名真身：训练段不带换手列，测试段带；两段都齐 11 列（含信息比率）。"""
    r = _series()
    b = _series(seed=5)
    pos = pd.Series(0.8, index=r.index, dtype="float64")
    tr = M.segment_row("训练段", r, pos, b)
    te = M.segment_row("测试段", r, pos, b)
    assert set(tr) == {"训练段年化", "训练段最大回撤", "训练段夏普", "训练段信息比率",
                       "训练段超额收益"}, tr
    assert set(te) == {"测试段年化", "测试段最大回撤", "测试段夏普", "测试段信息比率",
                       "测试段超额收益", "平均单边换手"}, te
    assert len(M.METRIC_COLUMNS) == 11 and M.METRIC_COLUMNS[0] == "训练段年化"


def _self_test() -> None:
    _test_equivalence_with_nav_stats()
    _test_short_segment_gives_none()
    _test_excess_and_turnover()
    _test_ir_matches_metrics()
    _test_columns_and_row()
    print("[timings.metrics] ✓ self-test 通过（与 nav_stats 口径一致 / 短段 None / "
          "超额与换手 / 信息比率 / 列名）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
