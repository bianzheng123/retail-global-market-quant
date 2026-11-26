# -*- coding: utf-8 -*-
"""换手级指标自检：`validation.metrics.turnover_stats`（纯 CPU，无 GPU 依赖）。

跑法：`python test/validation/backtest/test_turnover_stats.py`

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md` 的 `src/validation/metrics.py` 小节与
「换手与成本」章）：
  1. **口径**：输入是「每次真实换手的单边换手率」（`RebalancePlan.turn`，
     即 max(卖出权重, 买入权重)），不是双边、也不是名字换手；
  2. **年化**：`annual_turnover = Σ单边换手 ÷ (n_days / 252)`，1.0x = 一年换一遍全仓；
  3. **过滤**：0 值与 NaN/inf 不计入（引擎已过滤空转调仓，这里防御旧产物/手写序列）；
  4. **边界**：空序列 → `avg_turnover` / `annual_turnover` 为 None（渲染「—」），
     `n_rebalance = 0`；`n_days <= 0` 时只给均值、不给年化（不伪造年数）；
  5. **成本对账**：`annual_turnover × 2 × 单边费率` 与「毛收益 − 净收益」同量级
     （这里只验算式，真实回测的偏差由报告 quote 说明）。
"""
import os
import sys

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.metrics import turnover_stats  # noqa: E402


def check_avg_and_annual():
    """均值 + 年化：5 年（1260 交易日）换手 0.5/0.5/0.25 → 年均 0.25x。"""
    s = turnover_stats([0.5, 0.5, 0.25], n_days=1260)
    assert s["n_rebalance"] == 3, s
    assert s["avg_turnover"] == 0.4167, s            # (0.5+0.5+0.25)/3 = 0.41666…
    assert s["annual_turnover"] == 0.25, s           # 1.25 / (1260/252) = 1.25 / 5


def check_weekly_equivalence():
    """周频 20% 换手跑一年 = 52 次 × 0.2 = 10.4x/年（与「一年换 10 遍仓位」直观一致）。"""
    s = turnover_stats([0.2] * 52, n_days=252)
    assert s["n_rebalance"] == 52, s
    assert abs(s["annual_turnover"] - 10.4) < 1e-9, s


def check_zero_and_nan_filtered():
    """0 换手（空转调仓）与 NaN/inf 都不进统计，不影响均值分母。"""
    s = turnover_stats([0.0, 0.5, float("nan"), float("inf"), 0.5], n_days=252)
    assert s["n_rebalance"] == 2, s
    assert s["avg_turnover"] == 0.5, s
    assert abs(s["annual_turnover"] - 1.0) < 1e-9, s  # (0.5+0.5) / 1 年


def check_empty():
    """空序列：均值/年化 None（不是 0，避免被误读成「一次都没换」）。"""
    for empty in ([], None, (), [0.0, 0.0]):
        s = turnover_stats(empty, n_days=252)
        assert s == {"avg_turnover": None, "annual_turnover": None, "n_rebalance": 0}, (empty, s)


def check_no_days():
    """n_days 缺失/为 0：只给均值，年化 None（不拿 0 当分母）。"""
    for nd in (0, None, -5):
        s = turnover_stats([0.3, 0.3], n_days=nd)
        assert s["avg_turnover"] == 0.3, (nd, s)
        assert s["annual_turnover"] is None, (nd, s)
        assert s["n_rebalance"] == 2, (nd, s)


def check_cost_link():
    """成本对账：年化换手 × 2 × 单边费率 ≈ 一年付出的换手成本（算术口径，不复利）。"""
    s = turnover_stats([0.9] * 52, n_days=252)       # 每周换 90%，跑一年
    drag = s["annual_turnover"] * 2 * 0.002          # 单边 0.2%
    assert abs(drag - 0.1872) < 1e-9, (s, drag)      # 46.8x × 0.004 = 18.72%/年


def main():
    checks = [
        ("均值与年化", check_avg_and_annual),
        ("周频折算一致", check_weekly_equivalence),
        ("0/NaN 过滤", check_zero_and_nan_filtered),
        ("空序列", check_empty),
        ("无交易日数", check_no_days),
        ("成本对账算式", check_cost_link),
    ]
    for name, fn in checks:
        fn()
        print(f"  ✓ {name}")
    print(f"\n[turnover-stats] ✓ {len(checks)} 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
