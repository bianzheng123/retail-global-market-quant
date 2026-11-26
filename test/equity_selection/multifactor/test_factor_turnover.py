# -*- coding: utf-8 -*-
"""因子可交易性自检：`common.factor_operator.s3_single_filter.turnover` + 选股批量入口 `s3_single_filter.turnover`（纯 CPU）。

跑法：`python test/equity_selection/multifactor/test_factor_turnover.py`

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md`「换手与成本」章）：
  1. **AR1 口径**：相邻观测日**原始值** Pearson 相关；完全持续 → 1、完全反转 → −1；
  2. **组合换手口径**：Top-N（**固定只数**）等权多头，`(进入+退出)/持仓数` 双边；不动 → 0、全换 → 2；
     池内有效样本不足 `top_n` 时自动降为全部有效样本（`n_hold` 随之小于 `top_n`）；
  3. **日均折算**：`turnover_daily = turnover_pct / days_per_period`；
  4. **NaN 不做 ffill**：按对做共同掩码，样本 < `min_n` 的相邻对跳过；不足 2 个观测日 → None；
  5. **逐频率聚合**：AR1 取最小值并逐档比门槛（`ar1_fail_freq`），日均换手取最大值；
  6. **门槛**：命中写 `pass=False` + `fail_on`（`signal_ar1` / `turnover_pct`），None 不判，
     `pct_max=None / >=1.0` 时关闭。
"""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.factor_operator.s3_single_filter.turnover import (  # noqa: E402
    aggregate_tradability, apply_tradability_gate, panel_ar1, topq_portfolio_turnover,
)
from equity_selection.multifactor.s3_single_filter.turnover import factor_tradability  # noqa: E402


# --------------------------------------------------------------------------- #
# 1) AR1
# --------------------------------------------------------------------------- #
def check_ar1_persistent_is_one():
    """相邻两期完全相同 → AR1 = 1。"""
    arr = np.tile(np.arange(10, dtype="float32"), (6, 1))
    s = panel_ar1(arr, min_n=5)
    assert s["signal_ar1"] == 1.0, s
    assert s["n_pairs"] == 5, s                  # 6 个观测日 → 5 对


def check_ar1_reversal_is_negative_one():
    """每期取相反数 → Pearson = −1（不是「换手」那种截到 0~1 的补）。"""
    base = np.arange(10, dtype="float32")
    arr = np.stack([base if i % 2 == 0 else -base for i in range(6)])
    s = panel_ar1(arr, min_n=5)
    assert s["signal_ar1"] == -1.0, s


def check_ar1_uses_raw_values_not_ranks():
    """**原始值**口径：单调变换（平方）会改变 Pearson，但不改变秩 → 值必须 ≠ 1。"""
    base = np.arange(1, 11, dtype="float32")
    arr = np.stack([base, base ** 2])
    s = panel_ar1(arr, min_n=5)
    assert s["signal_ar1"] is not None and s["signal_ar1"] < 0.999, s


def check_ar1_nan_pairs_skipped():
    """共同有效样本不足 min_n 的相邻对跳过；全 NaN → None。"""
    arr = np.full((4, 10), np.nan, dtype="float32")
    arr[0] = np.arange(10)
    arr[1] = np.arange(10)
    arr[2, :3] = [1, 2, 3]                       # 与 1 行只有 3 个共同样本
    arr[3] = np.arange(10)
    s = panel_ar1(arr, min_n=5)
    assert s["n_pairs"] == 1, s                  # 只有 (0,1) 有 10 个共同样本
    s2 = panel_ar1(np.full((3, 5), np.nan), min_n=2)
    assert s2["signal_ar1"] is None and s2["n_pairs"] == 0, s2


def check_short_panel():
    """观测日 < 2 → None（不抛错）。"""
    for arr in (np.zeros((1, 5)), np.zeros((0, 5))):
        s = panel_ar1(arr, min_n=1)
        assert s["signal_ar1"] is None and s["n_pairs"] == 0, s


# --------------------------------------------------------------------------- #
# 2) 模拟组合换手
# --------------------------------------------------------------------------- #
def check_topq_no_change_is_zero():
    """Top-N 名单完全不动 → 双边换手 = 0。"""
    arr = np.tile(np.arange(10, dtype="float32"), (5, 1))
    s = topq_portfolio_turnover(arr, 2, min_n=5)
    assert s["turnover_pct"] == 0.0 and s["turnover_daily"] == 0.0, s
    assert s["n_hold"] == 2, s                   # top_n=2（10 只里取前 2）


def check_topq_full_swap_is_two():
    """Top-N 完全换掉（反序）→ (进入 2 + 退出 2) / 持仓 2 = 2.0（双边满换）。"""
    base = np.arange(10, dtype="float32")
    arr = np.stack([base, base[::-1], base, base[::-1], base])
    s = topq_portfolio_turnover(arr, 2, min_n=5)
    assert s["turnover_pct"] == 2.0, s


def check_topq_daily_conversion():
    """日均折算 = turnover_pct / days_per_period（周频 5 个交易日）。"""
    base = np.arange(10, dtype="float32")
    arr = np.stack([base, base[::-1], base])
    s = topq_portfolio_turnover(arr, 2, min_n=5, days_per_period=5)
    assert s["turnover_pct"] == 2.0, s
    assert s["turnover_daily"] == 0.4, s


def check_topq_nan_pairs_skipped():
    """相邻对两侧有效样本不足 min_n 时跳过；全 NaN → None。"""
    arr = np.full((3, 10), np.nan, dtype="float32")
    arr[0] = np.arange(10)
    arr[1, :3] = [1, 2, 3]
    s = topq_portfolio_turnover(arr, 2, min_n=5)
    assert s["turnover_pct"] is None and s["n_pairs"] == 0, s
    s2 = topq_portfolio_turnover(np.zeros((1, 5)), 2, min_n=1)
    assert s2["turnover_pct"] is None, s2


def check_mask_restricts_universe():
    """池掩码生效：选股与持仓只数只在当日池成员内算（面板列可能是全区间并集）。"""
    arr = np.tile(np.arange(10, dtype="float32"), (4, 1))
    m = np.zeros((4, 10), dtype=bool)
    m[:, :4] = True                              # 当日池只有前 4 只
    s = topq_portfolio_turnover(arr, 2, min_n=1, mask=m)
    assert s["n_hold"] == 2, s                   # top_n=2，池内有效 4 只 → 取 2
    assert s["turnover_pct"] == 0.0, s
    a = panel_ar1(arr, min_n=1, mask=m)
    assert a["signal_ar1"] == 1.0 and a["n_pairs"] == 3, a


def check_topq_top_n_capped_by_pool():
    """固定只数被池内有效样本截断：池只有 3 只、top_n=30 → n_hold=3（不是报错）。"""
    arr = np.tile(np.arange(10, dtype="float32"), (3, 1))
    m = np.zeros((3, 10), dtype=bool)
    m[:, :3] = True                              # 当日池只有前 3 只
    s = topq_portfolio_turnover(arr, 30, min_n=1, mask=m)
    assert s["n_hold"] == 3, s
    assert s["turnover_pct"] == 0.0, s


# --------------------------------------------------------------------------- #
# 3) 多因子 + 逐频率聚合
# --------------------------------------------------------------------------- #
def check_factor_tradability_injected_loader():
    """`factor_tradability` 用小 loader 注入（不碰真实面板）；缺因子记 None。"""
    base = np.arange(10, dtype="float32")
    stable = np.tile(base, (4, 1))
    swap = np.stack([base, base[::-1], base, base[::-1]])   # 每对相邻日都反向
    data = {"stable": stable, "swap": swap}
    out = factor_tradability(["stable", "swap", "missing"], ["d1", "d2", "d3", "d4"], None,
                             min_n=5, top_n=2, load=lambda f: data[f])
    assert out["stable"]["signal_ar1"] == 1.0 and out["stable"]["turnover_daily"] == 0.0, out
    assert out["swap"]["signal_ar1"] == -1.0, out
    assert out["swap"]["turnover_daily"] == 2.0, out       # 双边满换 = 2.0（日频不折算）
    assert out["missing"]["signal_ar1"] is None, out


def check_aggregate_worst_of_freqs():
    """AR1 取各频率**最小**、日均换手取**最大**；逐档比门槛写 ar1_fail_freq。"""
    per_freq = {
        "daily": {"f": {"signal_ar1": 0.95, "turnover_pct": 0.10, "turnover_daily": 0.10,
                        "n_hold": 10}},
        "weekly": {"f": {"signal_ar1": 0.60, "turnover_pct": 0.80, "turnover_daily": 0.16,
                         "n_hold": 12}},
    }
    out = aggregate_tradability(per_freq, {"daily": 0.80, "weekly": 0.70})
    assert out["f"]["signal_ar1"] == 0.60, out
    assert out["f"]["ar1_min_freq"] == "weekly", out         # 最小值来自周频档
    assert out["f"]["turnover_daily"] == 0.16, out
    assert out["f"]["ar1_fail_freq"] == "weekly", out        # daily 0.95 ≥ 0.80 合格
    assert out["f"]["n_hold"] == 11, out                     # median(10, 12)


# --------------------------------------------------------------------------- #
# 4) 门槛
# --------------------------------------------------------------------------- #
def check_gate_marks_rows():
    """命中打回 + 追加 fail_on；None 不判；两条门槛可叠加。"""
    df = pd.DataFrame({
        "factor_id": ["a", "b", "c", "d"],
        "pass": [True, True, True, True],
        "fail_on": ["", "ic_abs", "", ""],
        "ar1_fail_freq": ["", "weekly", "", ""],
        "turnover_daily": [0.10, 0.30, None, 0.50],
    })
    out = apply_tradability_gate(df, pct_max=0.20)
    assert list(out["pass"]) == [True, False, True, False], out
    assert list(out["fail_on"]) == ["", "ic_abs|signal_ar1|turnover_pct", "",
                                    "turnover_pct"], out


def check_gate_off_is_noop():
    """`pct_max=None / 1.0` 且无 AR1 失败 → 结果表逐行不变。"""
    df = pd.DataFrame({"factor_id": ["a", "b"], "pass": [True, False],
                       "fail_on": ["", "ic_abs"], "ar1_fail_freq": ["", ""],
                       "turnover_daily": [0.9, 0.95]})
    for off in (None, 1.0):
        pd.testing.assert_frame_equal(apply_tradability_gate(df, pct_max=off), df)


def check_gate_idempotent():
    """重复施加不会把 `signal_ar1` 写两遍。"""
    df = pd.DataFrame({"factor_id": ["a"], "pass": [True], "fail_on": [""],
                       "ar1_fail_freq": ["weekly"], "turnover_daily": [0.5]})
    once = apply_tradability_gate(df, pct_max=0.2)
    twice = apply_tradability_gate(once, pct_max=0.2)
    assert twice.loc[0, "fail_on"] == "signal_ar1|turnover_pct", twice


def main():
    checks = [
        ("AR1 完全持续 = 1", check_ar1_persistent_is_one),
        ("AR1 完全反转 = −1", check_ar1_reversal_is_negative_one),
        ("AR1 用原始值非秩", check_ar1_uses_raw_values_not_ranks),
        ("AR1 NaN 按对掩码", check_ar1_nan_pairs_skipped),
        ("AR1 观测日不足", check_short_panel),
        ("Top-N 不动 = 0", check_topq_no_change_is_zero),
        ("Top-N 全换 = 2", check_topq_full_swap_is_two),
        ("日均折算", check_topq_daily_conversion),
        ("Top-N NaN 掩码", check_topq_nan_pairs_skipped),
        ("池掩码限定范围", check_mask_restricts_universe),
        ("top_n 被池截断", check_topq_top_n_capped_by_pool),
        ("loader 注入", check_factor_tradability_injected_loader),
        ("逐频率取最差", check_aggregate_worst_of_freqs),
        ("门槛命中", check_gate_marks_rows),
        ("门槛关闭 = 无操作", check_gate_off_is_noop),
        ("门槛幂等", check_gate_idempotent),
    ]
    for name, fn in checks:
        fn()
        print(f"  ✓ {name}")
    print(f"\n[factor-turnover] ✓ {len(checks)} 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
