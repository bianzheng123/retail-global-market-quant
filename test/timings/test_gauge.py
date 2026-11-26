# -*- coding: utf-8 -*-
"""小微盘温度计自检（`src/timings/gauge/gauge.py`，2026-11-17 新增）。

两种跑法都支持：

    .venv/bin/python -m pytest test/timings/test_gauge.py -q      # pytest（函数名 test_*）
    .venv/bin/python test/timings/test_gauge.py                   # 直跑（`main()` 逐个调）

## 为什么这四条

温度计不产生仓位，因此没有「仓位对不对」这类断言；它的风险全在**口径**上：
① 温度与灯的边界（0/100、20/80）搞错 → 整张看板读数偏移；
② 相对表混进全市场共享列 → 分位差恒为 0，看板画出一条直线却报「正常」；
③ 时点泄漏 → 温度[t] 用了 t 之后的数据（`--asof` 回填历史时会静默改写过去）；
④ 载体没有估值就崩 → 换 `--asset zz2000` 直接不可用。

对应四条：`test_heat_and_light` / `test_relative_rejects_shared_column` +
`test_identical_carriers_are_rejected` / `test_truncation_invariance` /
`test_missing_valuation_is_na`。

运行成本：两次完整装配（`zz1000` + `hs300`，各 3100 交易日）约 4 秒，加 `zz2000` 一次约 3 秒。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.gauge.gauge import (  # noqa: E402
    _check_items, _heat, _light, _relative_panel, build_temperature, load_spec,
)
from timings.s2_preprocess.timing_context import TimingContext  # noqa: E402

#: 截断重算的两个截止日（都落在载体 zz1000 的交易日历内）
ASOF_EARLY = "20260630"
ASOF_LATE = "20261112"


def test_heat_and_light():
    """① 温度映射与红黄绿边界（纯函数，不读盘）。"""
    assert _heat(0.0, "high") == 0.0
    assert _heat(1.0, "high") == 100.0
    assert _heat(0.0, "low") == 100.0
    assert abs(_heat(0.25, "low") - 75.0) < 1e-12
    assert np.isnan(_heat(None, "high"))
    assert np.isnan(_heat(float("nan"), "high"))

    lights = {"cold_below": 20.0, "hot_above": 80.0}
    assert _light(10.0, lights) == "cold"
    assert _light(20.0, lights) == "cold"          # 断点本身算冷
    assert _light(20.1, lights) == "warm"
    assert _light(80.0, lights) == "hot"           # 断点本身算热
    assert _light(79.9, lights) == "warm"
    assert _light(float("nan"), lights) == ""
    print("[gauge] ✓ 温度映射 0/100 端点 + 20/80 灯断点")


def test_relative_rejects_shared_column():
    """② 相对表只允许载体私有量：共享列（macro/breadth/crowding/credit）必须被配置层拒绝。"""
    shared = [{"factor": "amount_hhi", "params": {"window": 20}, "hot_when": "high"}]
    try:
        _check_items(shared, "relative.items", relative=True)
    except SystemExit as err:
        assert "共享" in str(err), err
    else:
        raise AssertionError("共享列挤进相对表却没有被拒：分位差恒为 0 会被当成合法信号")

    private = [{"factor": "momentum_ts", "params": {"window": 60}, "hot_when": "high"}]
    out = _check_items(private, "relative.items", relative=True)
    assert out[0]["factor"] == "momentum_ts" and out[0]["hot_when"] == "high"

    # `erp_equity_bond` 依赖 valuation + credit：credit 是共享列，但 valuation 是私有的，
    # 相减时 credit 部分两侧相同、自动抵消 → 允许（并在 note 里写清楚）
    mixed = [{"factor": "erp_equity_bond", "params": {}, "hot_when": "high"}]
    out = _check_items(mixed, "relative.items", relative=True)
    assert "抵消" in out[0]["note"], out[0]["note"]
    print("[gauge] ✓ 相对表拒绝共享列 / 允许「私有+共享混合但共享部分抵消」")


def _fake_ctx(close: pd.Series) -> TimingContext:
    """只用 close 造一个最小上下文（相对表的防呆检查只碰量价列）。"""
    days = [str(d) for d in close.index]
    frame = pd.DataFrame({"close": close.to_numpy()}, index=pd.Index(days))
    return TimingContext(days, bench_frames=frame, nav=(close / close.iloc[0]).to_dict())


def test_identical_carriers_are_rejected():
    """②-补 两个载体完全相同时，相对温度必须硬失败（而不是画一条 50 的直线）。"""
    # 24 个月 × 20 天 = 480 个「交易日」，跨过 `MIN_DAYS=300` 的下限
    days = [f"2020{m:02d}{d:02d}" for m in range(1, 13) for d in range(1, 21)]
    days += [f"2021{m:02d}{d:02d}" for m in range(1, 13) for d in range(1, 21)]
    rng = np.random.default_rng(7)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), index=pd.Index(days))
    spec = {"norm": {"windows": [252, 756, 1260], "main": 20, "min_periods": 10,
                     "max_stale_days": 5},
            "relative": {"items": [{"factor": "momentum_ts", "params": {"window": 5},
                                    "hot_when": "high", "label": "动量", "note": ""}]}}
    ctx_a, ctx_b = _fake_ctx(close), _fake_ctx(close)
    try:
        _relative_panel(spec, ctx_a, ctx_b, days[-1])
    except SystemExit as err:
        assert "恒为 0" in str(err), err
    else:
        raise AssertionError("两载体完全相同却没有被拒：相对温度会退化成一条直线")
    print("[gauge] ✓ 同源载体 → 相对温度硬失败")


def test_truncation_invariance():
    """③ 截断重算反证：把 asof 截到更早的日期，`<= asof` 的温度序列必须逐位不变。"""
    spec = load_spec()
    early = build_temperature(spec, asof=ASOF_EARLY)
    late = build_temperature(spec, asof=ASOF_LATE)

    early_dims = early["frames"]["dims"].set_index("date")
    late_dims = late["frames"]["dims"].set_index("date")
    common = [d for d in late_dims.index if d <= ASOF_EARLY]
    assert common, "两个 asof 之间没有共同交易日，样本选错了"
    pd.testing.assert_frame_equal(
        early_dims.loc[common], late_dims.loc[common], check_exact=True,
        obj="温度序列 truncated==full")

    early_items = early["frames"]["items"]
    late_items = late["frames"]["items"]
    # 唯一实例键 = `factor(params)`（同一因子可带不同参数出现多次，如 momentum@60/120）
    keys = ["date", "scope", "dimension", "instance"]
    merged = early_items.merge(late_items, on=keys, suffixes=("_early", "_late"))
    diff = (merged["temp_early"] - merged["temp_late"]).abs()
    assert float(diff.max()) < 1e-12, f"逐指标温度在共同区间不一致：max|diff|={diff.max():.3e}"
    print(f"[gauge] ✓ 截断重算一致（{common[0]}~{common[-1]}，{len(common)} 个交易日，"
          f"{len(merged)} 条指标读数）")


def test_missing_valuation_is_na():
    """④ 载体没有指数估值（`zz2000`/`932000.CSI` 实测无 `index_dailybasic`）：
    赔率维度整列 N/A、状态为 `unavailable`，但**不抛错**，且总分按剩余权重归一。"""
    spec = load_spec()
    result = build_temperature(spec, asof=ASOF_LATE, asset="zz2000")
    odds = [d for d in result["dims"] if d["name"] == "odds"][0]
    assert odds["n_ok"] == 0, f"zz2000 不该有估值读数：{odds}"
    assert all(item["status"] == "unavailable" for item in odds["items"]), odds["items"]
    assert result["covered_weight"] < 1.0 - 1e-9, result["covered_weight"]
    assert result["total"] is not None, "剔除赔率后总分仍应由其余三维归一算出"
    assert any("覆盖" in note for note in result["notes"]), result["notes"]
    print(f"[gauge] ✓ 无估值载体：赔率 N/A、覆盖权重 {result['covered_weight']:.0%}、"
          f"总分 {result['total']:.1f} 仍可得")


def main() -> int:
    test_heat_and_light()
    test_relative_rejects_shared_column()
    test_identical_carriers_are_rejected()
    test_truncation_invariance()
    test_missing_valuation_is_na()
    print("[selftest] 小微盘温度计全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
