# -*- coding: utf-8 -*-
"""`validation.metrics` 的研究侧口径函数自检（`cum_return` / `geometric_excess_pp` / `yearly_excess_table`）。

跑法：`python test/validation/test_metrics_excess.py`（纯 pandas/numpy，不需要 GPU）

## 为什么需要这个测试

这三个函数是 2026-11-22「`research/keep/小市值低流动性因子研究/` 可复现性修复」的产物：此前 14 个研究目录
各自复制了一段「读 nav → 逐年算超额」的 pandas 代码，口径已漂移出事故：

· 研究 66 发现**年度超额必须用累计之比**、不能用年之差；
· 我在同一天又写错一次：把**整段**几何超额写成「整段累计之比」，7 年给出 **802pp**
  （正确值 39.45pp）——因为项目主判口径是**年化收益率之比**（`需求与约束.md` L149）。

所以本测试锁死三条：

1. `geometric_excess_pp` = 年化之比口径（**不是**累计之比），并用真实 M3 读数做回归锚点；
2. `yearly_excess_table` = 逐年**累计**之比（不是年化、不是年之差），且必须暴露 `n_days`
   （不完整年不能与完整年并列排名——研究 35 的教训）；
3. 空/全 NaN 输入返回 NaN，**不静默返回 0**（「没数据」绝不能显示成「零收益」）。
"""
import os
import sys

import numpy as np
import pandas as pd

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.metrics import (  # noqa: E402
    TRADING_DAYS_PER_YEAR, cum_return, geometric_excess_pp, nav_to_ret,
    yearly_excess_table)


def _annual(returns):
    """测试内的独立年化实现（与生产实现分开写，避免「用同一份代码验自己」）。"""
    values = np.asarray(returns, dtype=float)
    base = float(np.prod(1.0 + values))
    return base ** (TRADING_DAYS_PER_YEAR / values.size) - 1.0


def test_cum_return_is_compound():
    """累计收益 = ∏(1+r) − 1，与净值末值 − 1 等价。"""
    ret = pd.Series([0.10, -0.05, 0.20])
    expect = 1.10 * 0.95 * 1.20 - 1.0
    got = cum_return(ret)
    assert abs(got - expect) < 1e-12, (got, expect)

    # 映射输入与 Series 输入必须给出同一个数
    assert abs(cum_return({0: 0.10, 1: -0.05, 2: 0.20}) - expect) < 1e-12


def test_cum_return_empty_is_nan_not_zero():
    """空输入 → NaN。「没数据」不许显示成「零收益」。"""
    assert np.isnan(cum_return([]))
    assert np.isnan(cum_return(pd.Series([], dtype=float)))
    assert np.isnan(cum_return(pd.Series([np.nan, np.nan])))


def test_geometric_excess_uses_annualized_not_cumulative():
    """整段几何超额 = 年化之比，**不是**累计之比（这是我 2026-11-22 踩过的坑）。"""
    rng = np.random.default_rng(20261122)
    n = 600                                     # ~2.4 年，足以让两种口径明显分叉
    s = rng.normal(0.0012, 0.011, n)
    b = rng.normal(0.0004, 0.010, n)

    annual_based = ((1.0 + _annual(s)) / (1.0 + _annual(b)) - 1.0) * 100.0
    cumulative_based = (((1.0 + cum_return(s)) / (1.0 + cum_return(b))) - 1.0) * 100.0

    got = geometric_excess_pp(s, b)
    assert abs(got - annual_based) < 1e-9, (got, annual_based)
    # 两种口径**必须**不同，否则这个测试锁不住任何东西
    assert abs(annual_based - cumulative_based) > 1.0, (annual_based, cumulative_based)


def test_geometric_excess_matches_m3_official_reading():
    """回归锚点：真实 M3 折外读数必须复现官方 `bench_compare.csv::excess_annual`。

    四件套：M3 三因子臂 / OOS 20200102~20261119（1667 日）/ itemized 成本、无杠杆 /
    出处 `experiment/keep/选股-A股-多因子策略-基准smallFreeCapLiqEtf/A股_低流动池_M3_三因子_周频10只_7折/result/s6_backtest/`。

    读数缺失时**跳过而非失败**（`result/` 不入库，干净 clone 上本来就没有）。
    """
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))),
        "experiment/keep/选股-A股-多因子策略-基准smallFreeCapLiqEtf/A股_低流动池_M3_三因子_周频10只_7折/result/s6_backtest")
    nav_path = os.path.join(root, "wfo/oos_nav_fixed_weekly_top10.csv")
    bench_path = os.path.join(root, "6_1_nav_bench_smallFreeCapLiqEtf.csv")
    if not (os.path.exists(nav_path) and os.path.exists(bench_path)):
        return

    strategy = pd.read_csv(nav_path, encoding="utf-8-sig", index_col=0)["ret"]
    strategy.index = strategy.index.astype(str)
    bench = pd.read_csv(bench_path, encoding="utf-8-sig")
    bench.columns = ["dd", "n"]
    bench_ret = nav_to_ret(bench.set_index("dd")["n"].astype(float))

    got = geometric_excess_pp(strategy, bench_ret)
    assert abs(got - 39.4473) < 0.01, got          # 官方 excess_annual = 0.394472...


def test_yearly_excess_is_cumulative_within_year():
    """逐年几何超额 = 该年累计之比（该年已是区间，不再年化），并暴露 n_days。"""
    ret = pd.Series([0.10, -0.05, 0.20, 0.03],
                    index=["20200102", "20201231", "20210104", "20211231"])
    bench = pd.Series([0.05, 0.02, -0.01, 0.01],
                      index=["20200102", "20201231", "20210104", "20211231"])

    table = yearly_excess_table(ret, bench)
    assert list(table.columns) == ["year", "n_days", "strategy", "bench", "excess_pp"]
    assert list(table["year"]) == ["2020", "2021"]

    row_2020 = table.iloc[0]
    assert row_2020["n_days"] == 2
    expect_2020 = ((1.10 * 0.95) / (1.05 * 1.02) - 1.0) * 100.0
    assert abs(row_2020["excess_pp"] - expect_2020) < 1e-9

    # 逐年的「累计之比」不等于「年化之比」，两者在一年长度上就该分叉
    annual_2020 = (((1.0 + _annual([0.10, -0.05])) / (1.0 + _annual([0.05, 0.02])) - 1.0)
                   * 100.0)
    assert abs(expect_2020 - annual_2020) > 1e-6


def test_yearly_excess_aligns_bench_by_reindex():
    """基准日期轴是策略的子集时，缺失日补 0，不丢行、不报错。"""
    ret = pd.Series([0.01, 0.02, 0.03],
                    index=["20200102", "20200103", "20200106"])
    bench = pd.Series([0.01], index=["20200102"])

    table = yearly_excess_table(ret, bench)
    assert int(table["n_days"].sum()) == 3          # 三行都保留


def test_yearly_excess_empty_is_empty_frame():
    """空输入 → 空表但**列齐全**（下游 `table["excess_pp"]` 不该 KeyError）。"""
    table = yearly_excess_table([], [])
    assert len(table) == 0
    assert list(table.columns) == ["year", "n_days", "strategy", "bench", "excess_pp"]


def test_geometric_excess_empty_is_nan():
    assert np.isnan(geometric_excess_pp([], []))
    assert np.isnan(geometric_excess_pp([0.01], []))


def _main():
    cases = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in cases:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print("✗ %s：%s" % (name, exc))
        else:
            print("✓ %s" % name)
    print("\n%d/%d 通过" % (len(cases) - failed, len(cases)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
