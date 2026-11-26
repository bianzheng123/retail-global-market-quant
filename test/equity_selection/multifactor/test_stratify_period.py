# -*- coding: utf-8 -*-
"""分层「期」口径自检（2026-11-07 改造）：判断期 = 该因子观测频率的期，不是交易日。

守四条：
  1. `fwd_panels.period_forward_returns` 的行对齐与数值（`h=1` 与旧 `freq_forward_returns`
     同一段收益、`h=n` 可加性、尾部 n 行自然 NaN → 不偷用窗口外数据）；
  2. `stratify_factor` **只判主档那一期**：主档过、旁档不过 → 通过；主档不过、旁档过 → 淘汰；
  3. 逐年聚合：年份 × 组数的行数与年份覆盖正确（「哪一年失效」的唯一可见证据）；
  4. `stratify_groups` 的增量输出：`day_mean` 行数 = 评估日数、组换手 ∈ [0,1]、
     `n_days_ok + n_days_skipped = 评估日数`（跳过日不再静默消失）。

跑法：`python test/equity_selection/multifactor/test_stratify_period.py`
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd

from equity_selection.multifactor.s3_single_filter.fwd_panels import (
    assert_period_panels, freq_forward_returns, period_forward_returns,
)
from equity_selection.multifactor.s3_single_filter.stratify import (
    MIN_PER_GROUP, stratify_factor, stratify_groups,
)


def _ret_panel(seed=0, n_days=300, n_codes=40):
    rng = np.random.default_rng(seed)
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2019-01-01", periods=n_days)]
    codes = [f"{i:06d}" for i in range(n_codes)]
    ret = pd.DataFrame(rng.normal(0, 0.02, (n_days, n_codes)), index=days, columns=codes)
    return ret, days, codes


def _test_period_forward_returns():
    ret, days, codes = _ret_panel()
    ok = True
    for freq in ("weekly", "monthly", "quarterly"):
        chk = assert_period_panels(ret, freq, (1, 2, 3))
        if not all(chk.values()):
            print(f"[strat-period] ✗ {freq} 期前视收益自检失败：{chk}")
            ok = False
    # 尾部 h 行必须是 NaN（前视窗口越界 → 不偷用数据）
    pf = period_forward_returns(ret, "weekly", 2)
    if not bool(pf.tail(2).isna().all().all()):
        print("[strat-period] ✗ period_forward_returns 尾部未留空")
        ok = False
    # h=1 与「结束日标注」的旧面板是同一段收益（下一行搬到本行）
    base = freq_forward_returns(ret, "weekly")
    one = period_forward_returns(ret, "weekly", 1)
    diff = (one - base.shift(-1)).abs().max().max()
    if not (diff <= 1e-6):
        print(f"[strat-period] ✗ h=1 与 freq_forward_returns 不一致（max diff {diff:.2e}）")
        ok = False
    return ok


def _synth_factor(seed=3, n_days=260, n_codes=100):
    """因子值与 h=1 收益强正相关、与 h=3 收益几乎无关（用于验证「只判主档」）。"""
    rng = np.random.default_rng(seed)
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-01", periods=n_days)]
    codes = [f"{i:06d}" for i in range(n_codes)]
    F = rng.normal(size=(n_days, n_codes)).astype("float32")
    R1 = (0.02 * F + rng.normal(0, 0.01, (n_days, n_codes))).astype("float32")
    R3 = rng.normal(0, 0.02, (n_days, n_codes)).astype("float32")   # 与因子无关
    panel = pd.DataFrame(F, index=days, columns=codes)
    fwd = {1: pd.DataFrame(R1, index=days, columns=codes),
           3: pd.DataFrame(R3, index=days, columns=codes)}
    pools = {d: codes for d in days}
    return panel, fwd, pools, days


def _test_judge_main_period_only():
    panel, fwd, pools, days = _synth_factor()
    eval_days = days[::5]
    ok = True
    d1, s1, y1, my1, p1 = stratify_factor(
        "syn", panel, fwd, pools, eval_days, 5, (1, 3), 1, 1.0, 0.8)
    d3, s3, y3, my3, p3 = stratify_factor(
        "syn", panel, fwd, pools, eval_days, 5, (1, 3), 3, 1.0, 0.8)
    if not p1:
        print(f"[strat-period] ✗ 主档 h=1 应通过（summary={[r['monotonicity'] for r in s1]}）")
        ok = False
    if p3:
        print(f"[strat-period] ✗ 主档 h=3 应淘汰（summary={[r['monotonicity'] for r in s3]}）")
        ok = False
    # 两行的 pass 列必须跟「主档结论」一致（不是 any）
    if any(bool(r["pass"]) != p1 for r in s1) or any(bool(r["pass"]) != p3 for r in s3):
        print("[strat-period] ✗ summary 的 pass 列未跟随主档")
        ok = False
    # 逐年聚合：年份 × 5 组
    years = sorted({d[:4] for d in eval_days})
    if len(y1) != len(years) * 5 or len(my1) != len(years):
        print(f"[strat-period] ✗ 逐年行数不符（by_year {len(y1)} / 应为 {len(years) * 5}；"
              f"mono_by_year {len(my1)} / 应为 {len(years)}）")
        ok = False
    if not all(r["factor_id"] == "syn" for r in y1 + my1):
        print("[strat-period] ✗ 逐年行缺 factor_id")
        ok = False
    return ok


def _test_groups_extra_outputs():
    rng = np.random.default_rng(11)
    B, N = 24, 200
    F = rng.integers(0, 5, (B, N)).astype("float32")     # 大量并列
    F[rng.random((B, N)) < 0.05] = np.nan
    R = (rng.standard_normal((B, N)) * 0.02).astype("float32")
    M = rng.random((B, N)) < 0.9
    M[0] = False                                          # 一整日样本不足 → 触发跳过
    res = stratify_groups(F, {1: R}, M, 5, MIN_PER_GROUP, detail_h=1)[1]
    ok = True
    if res["n_days_ok"] + res["n_days_skipped"] != B:
        print(f"[strat-period] ✗ 跳过日计数不符：{res['n_days_ok']} + "
              f"{res['n_days_skipped']} != {B}")
        ok = False
    if res["n_days_skipped"] < 1:
        print("[strat-period] ✗ 全空日未被计入跳过")
        ok = False
    dm = res["day_mean"]
    if dm is None or dm.shape != (B, 5):
        print(f"[strat-period] ✗ day_mean 形状不符：{None if dm is None else dm.shape}")
        ok = False
    tr = res["turnover"]
    if tr is None or len(tr) != 5:
        print(f"[strat-period] ✗ turnover 维度不符：{tr}")
        ok = False
    elif not np.all((np.nanmin(tr) >= -1e-9) and (np.nanmax(tr) <= 1 + 1e-9)):
        print(f"[strat-period] ✗ turnover 越界：{tr}")
        ok = False
    return ok


def main() -> int:
    ok = True
    for fn in (_test_period_forward_returns, _test_judge_main_period_only,
               _test_groups_extra_outputs):
        try:
            ok = fn() and ok
        except Exception as e:                                    # noqa: BLE001
            print(f"[strat-period] ✗ {fn.__name__} 抛异常：{type(e).__name__}: {e}")
            ok = False
    print("[strat-period] ✓ 自检通过" if ok else "[strat-period] ✗ 自检失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
