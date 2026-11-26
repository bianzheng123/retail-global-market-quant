# -*- coding: utf-8 -*-
"""`ic_net` 定权自检：`s5_composite.weights.ic_net_weights`（纯 CPU，不读盘）。

跑法：`python test/equity_selection/multifactor/test_ic_net.py`

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md`「换手与成本」章）：
  1. **λ = 0 时 = 纯 `sign(IC)·|ICIR|` 比例加权**（独立按公式对拍，作为一致性自检）；
  2. **λ > 0 单调降权**：换手越高的因子权重绝对值越小，方向（IC 符号）不变；
  3. **Σ|w| = 1** 恒成立（与其它静态方案同一归一化）；
  4. **缺换手记录 → SystemExit**（不静默当 0，否则等于偷偷退回 λ=0 的口径）；
  5. **负 IC 因子保留负权重**（方向由训练段 IC 符号决定，与 equal 同约定）。
"""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from equity_selection.multifactor.config import strategy_config as sc  # noqa: E402
from equity_selection.multifactor.s5_composite.weights import (  # noqa: E402
    ic_net_weights,
)

_DAYS = [f"2020{m:02d}{d:02d}" for m in range(1, 13) for d in (1, 8, 15, 22)]
_TRAIN = set(_DAYS)


def _ic_frame(spec):
    """`{fid: (ic_mean, icir)}` → ic_series 风格 DataFrame（每个观测日同一取值）。"""
    rows = []
    for fid, (m, ir) in spec.items():
        k = len(_DAYS) - 1
        rows.append(pd.Series([m] * k, index=_DAYS[1:], name=fid))
        _ = ir
    return pd.concat(rows, axis=1)


def _varying_frame(seed=0, n=60):
    """带波动的 IC 面板（ICIR 可算，用于 λ=0 的解析对拍）。"""
    rng = np.random.default_rng(seed)
    idx = []
    year, month, day = 2021, 1, 1
    while len(idx) < n:
        idx.append(f"{year}{month:02d}{day:02d}")
        day += 1
        if day > 28:
            day = 1
            month += 1
        if month > 12:
            month = 1
            year += 1
    data = {
        "a": rng.normal(0.05, 0.02, size=n),
        "b": rng.normal(-0.04, 0.03, size=n),
        "c": rng.normal(0.03, 0.02, size=n),
    }
    return pd.DataFrame(data, index=idx)


def _expected_icir_weights(ic, ids, train, lam=0.0, turnover=None):
    """独立按公式算 `w ∝ sign(IC)·|ICIR|/(1+λ·T)` → Σ|w|=1。"""
    turn = dict(turnover or {})
    raw = {}
    for fid in ids:
        values = ic.loc[ic.index.isin(train), fid].dropna()
        if len(values) < 30:
            raw[fid] = 0.0
            continue
        mean_ic = float(values.mean())
        std_ic = float(values.std(ddof=1))
        icir = mean_ic / std_ic if std_ic > 0 else float("nan")
        if not np.isfinite(icir):
            raw[fid] = 0.0
            continue
        sign = 1.0 if mean_ic > 0 else -1.0
        raw[fid] = sign * abs(icir) / (1.0 + float(lam) * float(turn.get(fid) or 0.0))
    total = sum(abs(v) for v in raw.values())
    return {k: (v / total if total > 0 else 0.0) for k, v in raw.items()}


def check_lambda_zero_is_pure_icir_proportional():
    """λ=0：与「sign(IC)·|ICIR| 归一」逐位一致（独立公式对拍）。"""
    ids = ["a", "b", "c"]
    ic = _varying_frame()
    train = set(ic.index)
    w0 = ic_net_weights(ids, ic, train, {"a": 0.9, "b": 0.2, "c": 0.5}, lam=0.0)
    w_ref = _expected_icir_weights(ic, ids, train, lam=0.0)
    for fid in ids:
        assert abs(w0[fid] - w_ref[fid]) < 1e-12, (fid, w0, w_ref)
    assert abs(sum(abs(v) for v in w0.values()) - 1.0) < 1e-12, w0


def check_high_turnover_downweighted():
    """λ>0：换手越高，|w| 越小；方向不变；Σ|w|=1。"""
    ids = ["low", "high"]
    ic = _ic_frame({"low": (0.05, 0.5), "high": (0.05, 0.5)})
    lam = float(sc.WEIGHT_SCHEMA_PARAMS["ic_net_lambda"])
    w = ic_net_weights(ids, ic, _TRAIN, {"low": 0.1, "high": 0.9})
    assert abs(w["high"]) < abs(w["low"]), w
    assert w["low"] > 0 and w["high"] > 0, w
    assert abs(abs(w["low"]) + abs(w["high"]) - 1.0) < 1e-9, w
    # 换手 0.9 → 权重被 1/(1+λ·0.9) 折扣，归一后仍满足上述关系
    assert lam > 0 and w["high"] < 0.5 < w["low"], (lam, w)


def check_negative_ic_keeps_sign():
    """负 IC 因子仍拿负权重（方向与 equal 同约定）。"""
    ids = ["pos", "neg"]
    ic = _ic_frame({"pos": (0.05, 0.5), "neg": (-0.05, -0.5)})
    w = ic_net_weights(ids, ic, _TRAIN, {"pos": 0.5, "neg": 0.5})
    assert w["pos"] > 0 > w["neg"], w
    assert abs(abs(w["pos"]) + abs(w["neg"]) - 1.0) < 1e-9, w


def check_missing_turnover_fails():
    """λ>0 但缺换手记录 → 直接报错（不静默退化）。"""
    ids = ["a"]
    ic = _ic_frame({"a": (0.05, 0.5)})
    for turn in ({}, {"a": None}):
        try:
            ic_net_weights(ids, ic, _TRAIN, turn)
        except SystemExit:
            continue
        raise AssertionError(f"turnover={turn} 未报错")


def check_negative_lambda_rejected():
    """λ<0 无意义（负惩罚会奖励高换手）→ 报错。"""
    try:
        ic_net_weights(["a"], _ic_frame({"a": (0.05, 0.5)}), _TRAIN, {"a": 0.3}, lam=-1.0)
    except SystemExit:
        return
    raise AssertionError("λ=-1 未报错")


def check_zero_icir_gets_zero():
    """IC 不可算（全 NaN 列）→ 权重 0，不污染归一化。"""
    ic = pd.DataFrame({"a": [np.nan] * (len(_DAYS) - 1), "b": [0.05] * (len(_DAYS) - 1)},
                      index=_DAYS[1:])
    w = ic_net_weights(["a", "b"], ic, _TRAIN, {"a": 0.5, "b": 0.5})
    assert w["a"] == 0.0 and abs(abs(w["b"]) - 1.0) < 1e-9, w


def main():
    checks = [
        ("λ=0 = 纯 sign·|ICIR| 比例加权", check_lambda_zero_is_pure_icir_proportional),
        ("高换手被降权", check_high_turnover_downweighted),
        ("负 IC 保留负权重", check_negative_ic_keeps_sign),
        ("缺换手记录报错", check_missing_turnover_fails),
        ("λ<0 拒绝", check_negative_lambda_rejected),
        ("ICIR 不可算 → 0", check_zero_icir_gets_zero),
    ]
    for name, fn in checks:
        fn()
        print(f"  ✓ {name}")
    print(f"\n[ic-net] ✓ {len(checks)} 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
