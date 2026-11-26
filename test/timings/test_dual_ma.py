# -*- coding: utf-8 -*-
"""双均线择时自检（`src/timings/s5_composite/signals.py::DualMaTiming`，2026-11-12 新增）。

跑法：`python test/timings/test_dual_ma.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

背景：本模型是「择时不止多因子一条路」的第一块（用户 2026-11-12 要求）。历史上旧规则式
`dual_ma` 曾漏掉 `shift(1)`，把任何均线策略都测成「快线越短越好」——所以这里的**第一条硬断言
就是无前视**：本类只产出「t 日收盘可得的仓位值」，位移唯一发生在 `positions_from_series`。

覆盖：
① 仓位语义：快线在慢线上方 → `above_pos`；下方 → `below_pos`；
② 预热期（均线未形成）→ 仓位落 `default_pos`（不是 0、不是 1，也不返回 NaN 仓位）；
③ 参数校验：`fast >= slow` / 窗口 < 2 / 仓位越界 / 缺键 → `SystemExit`；
④ **无前视（截断重算反证）**：截断或篡改 t 之后的收盘价，`pos[≤t]` 逐位不变；
⑤ 位移口径：`pos[t] == value[t-1]`（首日 = `default_pos`），全项目只有那一处 `shift(1)`；
⑥ 注册表 / 档位名 / 「是否需要七步筛选」判定接线正确。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.s2_preprocess.timing_context import TimingContext  # noqa: E402
from timings.s5_composite.signals import (  # noqa: E402
    SIGNAL_REGISTRY, DualMaTiming, build_signal,
)
from timings.s5_composite.variants import needs_factor_screen, variant_label  # noqa: E402

#: 一份固定参数（五个参数全写，与 YAML 口径一致）
P = {"fast": 5, "slow": 20, "above_pos": 1.0, "below_pos": 0.0, "default_pos": 0.3}


def _days(n: int) -> list:
    return [f"2020{i:04d}" for i in range(1, n + 1)]


def _ctx(close) -> TimingContext:
    days = _days(len(close))
    return TimingContext(days, bench_frames=pd.DataFrame({"close": pd.Series(
        np.asarray(close, dtype="float64"), index=days)}, index=days))


def _pos(close, params=None) -> list:
    """仓位序列（按交易日顺序）。"""
    ctx = _ctx(close)
    p = dict(P if params is None else params)
    out = build_signal("dual_ma", p).position_series(ctx)
    return [out[d] for d in ctx.trade_days]


def _up(n: int = 60) -> list:
    """单调上涨：快线恒在慢线上方（除预热期）。"""
    return [10.0 + i * 0.1 for i in range(n)]


def _down(n: int = 60) -> list:
    """先涨 20 天后急跌：快线最终穿过慢线下方。"""
    return [10.0 + i * 0.1 for i in range(20)] + [12.0 - i * 0.2 for i in range(n - 20)]


def _self_test() -> None:
    # ① 仓位语义
    up = _pos(_up())
    assert set(up) == {0.3, 1.0}, f"上涨段只该出现 default_pos 与 above_pos：{sorted(set(up))}"
    assert up[-1] == 1.0, f"上涨末段快线在上 → above_pos：{up[-5:]}"
    down = _pos(_down())
    assert down[-1] == 0.0, f"跌穿后快线在慢线下方 → below_pos：{down[-5:]}"
    assert 1.0 in down and 0.0 in down, "穿越前后必须出现 above_pos 与 below_pos"

    # ② 预热期落 default_pos（均线未形成），且 score 本身是 NaN（不猜方向）
    ctx = _ctx(_up())
    sig = build_signal("dual_ma", dict(P))
    score = sig.score_series(ctx)
    first_valid = int(np.argmax(score.notna().to_numpy()))
    assert first_valid > 0, "预热期必须存在（fast/slow 都要满 min_periods）"
    assert score.iloc[:first_valid].isna().all(), "预热期 score 必须是 NaN"
    pos = sig.position_series(ctx)
    assert {pos[d] for d in ctx.trade_days[:first_valid]} == {0.3}, "预热期仓位必须落 default_pos"

    # ③ 参数校验（缺键 / 顺序 / 越界都当场报错，不退化成缺省）
    for bad, why in (
        ({"fast": 20, "slow": 20}, "fast 必须 < slow"),
        ({"fast": 1, "slow": 20}, "窗口必须 ≥ 2"),
        ({"fast": 5, "slow": 20, "above_pos": 1.5}, "above_pos 越界"),
        ({"fast": 5, "slow": 20, "below_pos": -0.1}, "below_pos 越界"),
        ({"fast": 5, "slow": 20, "default_pos": 2.0}, "default_pos 越界"),
    ):
        try:
            build_signal("dual_ma", {**P, **bad})
        except SystemExit:
            pass
        else:                                   # pragma: no cover - 走到这里说明校验失效
            raise AssertionError(f"{why} 必须报错：{bad}")
    for miss in ("fast", "slow", "above_pos", "below_pos", "default_pos"):
        p = {k: v for k, v in P.items() if k != miss}
        try:
            build_signal("dual_ma", p)
        except SystemExit:
            pass
        else:                                   # pragma: no cover
            raise AssertionError(f"缺参数 {miss} 必须报错（代码不留缺省）")

    # ④ 无前视（**截断重算反证**）：截断 / 篡改 t 之后的收盘价，pos[≤t] 逐位不变
    close = np.asarray(_down(80), dtype="float64")
    full = _pos(close)
    for cut in (40, 55, 70):
        trunc = _pos(close[:cut])
        assert trunc == full[:cut], f"截断到 {cut} 天后前 {cut} 天仓位变了（前视）"
        tampered = close.copy()
        tampered[cut:] *= 3.0                   # 把「未来」改成另一条完全不同的价格路径
        after = _pos(tampered)
        assert after[:cut] == full[:cut], f"篡改 {cut} 之后的价格影响了之前仓位（前视）"

    # ⑤ 位移只有一处：pos[t] == value[t-1]，首日 = default_pos
    ctx = _ctx(close)
    sig = build_signal("dual_ma", dict(P))
    value = sig.score_series(ctx).to_numpy(dtype="float64")
    pos = sig.position_series(ctx)
    seq = [pos[d] for d in ctx.trade_days]
    assert seq[0] == P["default_pos"], f"首日必须落 default_pos：{seq[0]}"
    for t in range(1, len(seq)):
        want = P["default_pos"] if not np.isfinite(value[t - 1]) else float(value[t - 1])
        assert abs(seq[t] - want) < 1e-12, f"第 {t} 日仓位应为 value[{t - 1}]：{seq[t]} vs {want}"

    # ⑥ 注册表 / 档位名 / 是否需要七步筛选
    assert SIGNAL_REGISTRY.get("dual_ma") is DualMaTiming
    assert variant_label("dual_ma", dict(P)) == "dual_ma:5-20", \
        variant_label("dual_ma", dict(P))
    assert variant_label("dual_ma", {**P, "above_pos": 0.8, "below_pos": 0.2}) == \
        "dual_ma:5-20-a0.8b0.2"
    assert needs_factor_screen([{"enabled": True, "signal": "dual_ma"}]) is False
    assert needs_factor_screen([{"enabled": True, "signal": "composite"}]) is True
    assert needs_factor_screen([{"enabled": False, "signal": "composite"}]) is False

    print("[timings.strategies.simple] ✓ self-test 通过（仓位语义 / 预热落 default_pos / 参数校验 / "
          "截断重算无前视 / 唯一 shift(1) / 注册表与筛选判定）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
