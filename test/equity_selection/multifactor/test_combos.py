# -*- coding: utf-8 -*-
"""回测组合数护栏自检（`src/equity_selection/multifactor/s6_backtest/combos.py::count_combos`）。

跑法：`python test/equity_selection/multifactor/test_combos.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

## 为什么需要这个自检（2026-11-07）

`count_combos` 的注释承诺「与折内候选网格同一公式」，但曾漏了
`strategy.hold_buffer`（在折内并进内层循环），超限配置能静默跑过
`MAX_TOTAL_BACKTESTS`。本自检把「写几个维度就得算几个」钉住。

2026-11-15：折数一律计入（每折都要把网格跑一遍），倍数 = `FoldSpec` 缺省轴
（2016-01~2026-12）按 `test_stride_months` 派生的折数；下面的基线用 `stride_months=1200`
把折数折成 1，只验「写几个维度算几个」，另有一条单独验折数倍数。

**2026-11-13 变更**：`backtest.no_trade_band` 收敛为 config 固定常量（0.0），不再是网格维，
因此本自检只覆盖 `hold_buffer` + 持仓数/权重/止损；`margin_rate` 同理（按市场分档，实验不可写）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.config.config_contract import (  # noqa: E402
    BacktestSpec, CompositeSpec, StrategyEquitySelectionSpec, ValidationSpec,
)
from equity_selection.multifactor.s6_backtest.combos import count_combos  # noqa: E402

_TIMING_OFF = [{"enabled": False}]


#: 折数折成 1（步长远大于跨度）+ 一份折几何 → 倍数不含折数（本自检只验「写几个维度算几个」）
_VAL = {"fold_stride_months": 1200, "eval_role": "valid",
        "split": {"train_months": 60, "eval_months": 12}}


def _count(strategy: dict, backtest: dict, composite: dict = None, _val: dict = None) -> int:
    stg = StrategyEquitySelectionSpec.from_mapping({"rebalance_frequency": "monthly",
                                          "n_holdings": [10], **strategy})
    bt = BacktestSpec.from_mapping({"cost": "itemized", **backtest})
    val = ValidationSpec.from_mapping(dict(_VAL if _val is None else {**_VAL, **_val}))
    comp = CompositeSpec.from_mapping({"weight_schema": "equal", **(composite or {})})
    return count_combos(bt, stg, comp, val)


def self_test() -> bool:
    ok = True

    def _chk(name: str, got, want) -> None:
        nonlocal ok
        cond = got == want
        print(f"  {'✅' if cond else '❌'} {name}: got={got} want={want}")
        ok = ok and cond

    _chk("基线 1 组（单持仓/单成本/单切分）", _count({}, {}), 1)
    _chk("持仓数 × 持仓权重", _count({"n_holdings": [10, 20], "holding_weight": ["equal", "vol_inverse"]}, {}), 4)
    _chk("排名缓冲带计入网格", _count({"hold_buffer": [1.0, 1.2, 1.5]}, {}), 3)
    _chk("止损展开（关 + 2 档 = 3）", _count({"stop_loss": {"enabled": [False, True], "pct": [0.08, 0.12]}}, {}), 3)
    _chk("二维组合 2×2 = 4", _count({"hold_buffer": [1.0, 1.2], "holding_weight": ["equal", "vol_inverse"]}, {}), 4)
    _chk("重复取值去重（1.0 写两次仍算 1 档）",
         _count({"hold_buffer": [1.0, 1.0]}, {}), 1)
    _chk("E1 实配 108 组（4 × 3 权重 × 3 缓冲带 × 3 止损；免交易带已固定，不计网格）",
         _count({"n_holdings": [10, 15, 20, 30],
                 "holding_weight": ["equal", "vol_inverse", "inverse_market_cap"],
                 "hold_buffer": [1.0, 1.2, 1.5],
                 "stop_loss": {"enabled": [False, True], "pct": [0.08, 0.12]}},
                {}), 108)
    # 护栏只用 `FoldSpec` 的缺省占位轴（2016-01~2026-12，start_month 未按 train+test 对齐）
    # 估算折数；真跑轴的 start_month = 轴起点 + train + val + test − 1，可能与这里差 1 折。
    _chk("折数计入：stride=12（占位轴 2016-01~2026-12、eval 12m → 12 折）",
         _count({}, {}, _val={"fold_stride_months": 12, "eval_role": "valid",
                              "split": {"train_months": 60, "eval_months": 12}}), 12)
    print("  → 全部通过" if ok else "  → 存在失败项")
    return ok


if __name__ == "__main__":
    sys.exit(0 if self_test() else 1)
