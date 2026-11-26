# -*- coding: utf-8 -*-
"""夏普 / 索提诺的**无风险利率口径**自检（真身 `config/validation/metrics.yaml::risk_free_rate_annual`）。

跑法：`python test/validation/test_metrics_rf.py`（纯 numpy，不需要 GPU，秒级）

## 锁什么（2026-11-20 口径切换）

1. **配置即真身**：`RISK_FREE_RATE_ANNUAL` 等于 yaml 里的值，`RISK_FREE_RATE_DAILY = 年化 / 252`；
   且年化值为非负有限数（配置写错时模块加载期 `SystemExit`，不会静默回落 0）。
2. **公式**：`sharpe == (mean(r) − rf_d) / std(r, ddof=1) × √252`（容差按 4 位小数）。
3. **与旧口径的差**：`sharpe(rf) − sharpe(0) == −rf_annual / annual_vol`（容差 1e-2：
   `annual_vol` 只保留 4 位小数，反算会有 1e-3 量级误差，这是**已知且可接受**的换算精度）。
4. **索提诺同步**：分子同样减 `rf_d`，因此同一条序列的索提诺必然变小（下行波动为正时）。
5. **退化输入**：空序列、单点序列 → `sharpe == 0` 且不抛错。

## 为什么单独一个文件

`test_metrics_api.py` 锁的是指标扩展点契约，`test_trade_metrics.py` 锁交易级统计，
本文件只锁「rf 从配置进公式」这一条链路——它决定全项目所有报告的夏普数字，
改错会让历史与新读数静默错位，必须有独立断言。
"""
import os
import sys

import numpy as np

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from common.util import params as _params  # noqa: E402
from validation.metrics import (  # noqa: E402
    PerformanceMetrics,
    RISK_FREE_RATE_ANNUAL,
    RISK_FREE_RATE_DAILY,
    TRADING_DAYS_PER_YEAR,
)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("  ✓ " if ok else "  ✗ ") + name + (f"（{detail}）" if detail else ""))
    if not ok:
        FAILURES.append(name)


def series() -> dict:
    """28 个交易日的构造序列：均值正、波动明显，便于对比 rf 的影响。"""
    return {f"2020-01-{index + 1:02d}": 0.001 * (1 if index % 2 == 0 else -1) + 0.0008
            for index in range(28)}


def test_config_source() -> None:
    print("[1] 配置真身与日频换算")
    raw = float(_params.load("validation/metrics.yaml")["risk_free_rate_annual"])
    check("常量取自 config/validation/metrics.yaml", abs(RISK_FREE_RATE_ANNUAL - raw) < 1e-12,
          f"{RISK_FREE_RATE_ANNUAL}")
    check("日频 = 年化 / 252",
          abs(RISK_FREE_RATE_DAILY - RISK_FREE_RATE_ANNUAL / TRADING_DAYS_PER_YEAR) < 1e-15,
          f"{RISK_FREE_RATE_DAILY:.10f}")
    check("年化值为非负有限数",
          bool(np.isfinite(RISK_FREE_RATE_ANNUAL) and RISK_FREE_RATE_ANNUAL >= 0),
          f"{RISK_FREE_RATE_ANNUAL}")


def test_sharpe_formula() -> None:
    print("[2] 夏普公式与旧口径差值")
    returns = series()
    values = np.array(list(returns.values()), dtype=float)
    metrics = PerformanceMetrics(returns).summary()
    expected = (values.mean() - RISK_FREE_RATE_DAILY) / values.std(ddof=1) * np.sqrt(
        TRADING_DAYS_PER_YEAR)
    check("sharpe = (mean − rf_d)/std(ddof=1)×√252", abs(metrics["sharpe"] - round(expected, 4)) < 1e-9,
          f"{metrics['sharpe']} vs {expected:.6f}")

    legacy = values.mean() / values.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    delta = metrics["sharpe"] - legacy
    expected_delta = -RISK_FREE_RATE_ANNUAL / metrics["annual_vol"]
    check("与 rf=0 旧值的差 = −rf_annual/annual_vol（容差 1e-2，annual_vol 只保留 4 位）",
          abs(delta - expected_delta) < 1e-2, f"实差 {delta:.4f} vs 预期 {expected_delta:.4f}")


def test_sortino_and_ir() -> None:
    print("[3] 索提诺同步 / 信息比率不受影响")
    returns = series()
    full = PerformanceMetrics(returns).full()
    values = np.array(list(returns.values()), dtype=float)
    downside = values[values < 0]
    dvol = float(np.sqrt(np.mean(np.square(downside))))
    expected = (values.mean() - RISK_FREE_RATE_DAILY) / dvol * np.sqrt(TRADING_DAYS_PER_YEAR)
    check("sortino 分子同样扣 rf", abs(full["sortino"] - round(expected, 4)) < 1e-9,
          f"{full['sortino']} vs {expected:.6f}")
    legacy_sortino = values.mean() / dvol * np.sqrt(TRADING_DAYS_PER_YEAR)
    check("sortino 比旧口径小", full["sortino"] < legacy_sortino,
          f"{full['sortino']} < {legacy_sortino:.4f}")

    bench = {key: 0.0 for key in returns}
    excess = PerformanceMetrics(returns).full(bench_ret=bench)["excess"]
    excess_ir = excess.get("information_ratio")
    check("信息比率仍按超额序列算（不做 rf 二次扣减）",
          excess_ir is None or abs(float(excess_ir) - float(
              np.mean(values) / np.std(values, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))) < 1e-3,
          f"IR={excess_ir}")


def test_degenerate() -> None:
    print("[4] 退化输入")
    empty = PerformanceMetrics({}).summary()
    check("空序列 sharpe=0", empty["sharpe"] == 0.0 and empty["n_days"] == 0)
    single = PerformanceMetrics({"2020-01-02": 0.01}).summary()
    check("单点序列 sharpe=0（std 为 0）", single["sharpe"] == 0.0 and single["n_days"] == 1)


def main() -> int:
    print(f"夏普口径：rf={RISK_FREE_RATE_ANNUAL:.2%}/年（日频 {RISK_FREE_RATE_DAILY:.10f}）")
    test_config_source()
    test_sharpe_formula()
    test_sortino_and_ir()
    test_degenerate()
    print()
    if FAILURES:
        print(f"✗ {len(FAILURES)} 项失败：{FAILURES}")
        return 1
    print("✓ 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
