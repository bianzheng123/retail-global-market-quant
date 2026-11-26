# -*- coding: utf-8 -*-
"""三段式择时自检（`src/timings/three_stage/`，2026-11-17 新增）。

跑法：`python test/timings/test_three_stage.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

背景：本档是研报《微盘股择时：有效识别顶部风险，26 底部机遇的增强策略》的**独立实现**
（用户 2026-11-17 要求「独立于多因子择时之外」）。因此自检要同时守住两件事：
① **规则语义**（三层优先级、锁定窗口、逐层消融）；② **独立性与防前视**（不碰因子池/分位、
唯一位移在收尾函数、截断重算逐位不变）。

覆盖：
① 趋势锚语义：收盘 > MA15 → above_pos，否则 below_pos（三层全 null 的消融臂）；
② 底部锁定 20 日：触发后 20 个交易日内即使跌破均线也维持 above_pos；
③ 顶部锁定 10 日：触发后 10 个交易日内即使站上均线也维持 below_pos；
④ 层间优先级：同一天既能触发底部又能触发顶部时，底部生效（研报「启动确认最高优先级」）；
⑤ 唯一 `shift(1)`：`pos[t] == value[t−1]`、`pos[0] == default_pos`；
⑥ **无前视（截断重算反证）**：截断 t 之后的全部输入，`pos[≤t]` 逐位不变；
⑦ 参数校验：缺键 / 多键 / 非法 `atr_mode` / 仓位越界 → `SystemExit`；
⑧ 注册表 / 档位名 / 「是否需要七步筛选」接线；
⑨ 数据覆盖率守卫：宽度列全缺 → `SystemExit`（不静默落 default_pos）；
⑩ 危机型底部与顶部在构造场景里各触发一次（规则本身可达，不是死代码）。
"""
import os
import sys
import tempfile
import types

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util.io import save_any  # noqa: E402
from timings.s2_preprocess.timing_context import TimingContext  # noqa: E402
from timings.s5_composite.signals import (  # noqa: E402
    SIGNAL_REGISTRY, build_signal, positions_from_series,
)
from timings.s5_composite.variants import (  # noqa: E402
    needs_factor_screen, variant_label,
)
from timings.strategies.three_stage import ThreeStageSignal, ThreeStageTiming  # noqa: E402
from timings import registry  # noqa: E402

#: 研报最优参数（2026-11-17 照抄，不做网格）：MA15 / 0.85+0.05+exit10 / hold20 / lookback10
BOTTOM = {"lookback": 10, "dd_window": 60, "dd_max": -0.10, "ma_dist_max": -3.0,
          "rsi_window": 7, "rsi_max": 45.0, "flow_breadth_min": 0.55,
          "flow_improve_window": 5, "flow_improve_min": 0.05,
          "main_net_min": 0.0, "main_net_inclusive": False,
          "confirm_high_days_strict": 5, "confirm_high_days_agile": 3, "hold_days": 20}
CRISIS = {"window": 10, "drop_days": 5, "drop_max": -0.10, "atr_window": 20, "atr_lag": 5,
          "atr_expand_min": 0.20, "atr_mode": "ohlc", "dd_window": 60, "dd_max": -0.35,
          "ma_dist_max": -20.0, "rsi_window": 7, "rsi_max": 30.0,
          "flow_breadth_min": 0.40, "flow_improve_window": 5, "flow_improve_min": 0.05,
          "main_net_min": 0.0, "main_net_inclusive": True, "day_gain_min": 0.05,
          "hold_days": 20}
TOP = {"mode": "decay", "high_window": 20, "diffusion_high": 0.85, "decay_window": 5,
       "decay_max": -0.05, "flow_weaken_window": 5, "diffusion_ma_window": None,
       "exit_days": 10}
TOP_RIGHT = {"mode": "right_side", "high_window": None, "diffusion_high": None,
             "decay_window": None, "decay_max": None, "flow_weaken_window": None,
             "diffusion_ma_window": 20, "exit_days": 10}
ANCHOR = {"ma_window": 15, "above_pos": 1.0, "below_pos": 0.0, "hysteresis": 0.0,
          "mid_dev": None, "exit_dev": None, "mid_pos": None}
STYLE = {"peer": "hs300", "gap_window": 20, "ma_window": 5}


def _params(**override) -> dict:
    """完整六键参数（覆盖 = 逐层消融用）。"""
    base = {"anchor": dict(ANCHOR), "bottom": dict(BOTTOM), "crisis": dict(CRISIS),
            "top": dict(TOP), "style_gate": dict(STYLE), "default_pos": 1.0}
    base.update(override)
    return base


def _days(n: int) -> list:
    return [f"2020{index:04d}" for index in range(1, n + 1)]


def _breadth_file(rows: list, folder: str) -> str:
    """把宽度三列落成 records_list parquet（与生产同一 codec），返回路径。"""
    path = os.path.join(folder, "breadth_daily.parquet")
    save_any(rows, path, meta={"unit": "ratio"})
    return path


def _ctx(days: list, close: list, breadth_path: str, *, high: list = None, low: list = None,
         peer: list = None) -> TimingContext:
    frame = pd.DataFrame({"close": np.asarray(close, dtype="float64")}, index=pd.Index(days))
    if high is not None:
        frame["high"] = np.asarray(high, dtype="float64")
    if low is not None:
        frame["low"] = np.asarray(low, dtype="float64")
    index_closes = None
    if peer is not None:
        index_closes = {"hs300": pd.Series(np.asarray(peer, dtype="float64"), index=pd.Index(days))}
    return TimingContext(days, bench_frames=frame, breadth_path=breadth_path,
                         index_closes=index_closes)


# --------------------------------------------------------------------------- #
# ① 趋势锚 + ④ 层间优先级（用 monkeypatch 的掩码，专测状态机）
# --------------------------------------------------------------------------- #
def _self_test_anchor_and_state_machine() -> None:
    days = _days(60)
    close = [100.0] * 30 + [90.0] * 30          # 均线在 30 日后逐日下移
    with tempfile.TemporaryDirectory() as folder:
        rows = [{"trade_date": day, "above_ma15": 0.5, "flow_breadth": 0.5,
                 "main_net_ratio": 0.0} for day in days]
        path = _breadth_file(rows, folder)
        ctx = _ctx(days, close, path)

        # 消融臂：三层全 null = 纯 MA 趋势锚
        anchor_only = ThreeStageSignal(**_params(bottom=None, crisis=None, top=None,
                                                 style_gate=None))
        value = anchor_only.position_value(ctx)
        ma = pd.Series(close, index=pd.Index(days)).rolling(15, min_periods=8).mean()
        for day in days:
            if not np.isfinite(ma.loc[day]):
                assert np.isnan(value.loc[day]), f"预热期应为 NaN：{day}"
            else:
                expect = 1.0 if close[days.index(day)] > ma.loc[day] else 0.0
                assert value.loc[day] == expect, f"趋势锚口径错误：{day}"
    print("[timings.strategies.three_stage] ✓ 趋势锚（>MA15 满仓 / ≤ 空仓，预热 NaN）")

    # 状态机：把三层掩码换成固定掩码，专测锁定 / 优先级 / 位移
    days = _days(80)
    close = [100.0] * 80
    with tempfile.TemporaryDirectory() as folder:
        rows = [{"trade_date": day, "above_ma15": 0.5, "flow_breadth": 0.5,
                 "main_net_ratio": 0.0} for day in days]
        path = _breadth_file(rows, folder)
        ctx = _ctx(days, close, path)
        sig = ThreeStageSignal(**_params())

        def _fake_bottom(self, ctx_arg, days_arg, close_arg, ma_arg, high_arg):
            mask = pd.Series(False, index=days_arg)
            mask.iloc[10] = True                      # 底部：第 10 日
            return mask, int(self.bottom["hold_days"])

        def _fake_crisis(self, ctx_arg, days_arg, close_arg, ma_arg, high_arg, low_arg):
            mask = pd.Series(False, index=days_arg)
            mask.iloc[40] = True                      # 危机：第 40 日
            return mask, int(self.crisis["hold_days"])

        def _fake_top(self, ctx_arg, days_arg, close_arg, ma_arg):
            mask = pd.Series(False, index=days_arg)
            mask.iloc[60] = True                      # 顶部：第 60 日
            mask.iloc[70] = True                      # 顶部：第 70 日（与底部队列不重叠）
            return mask, int(self.top["exit_days"])

        sig._bottom_mask = types.MethodType(_fake_bottom, sig)
        sig._crisis_mask = types.MethodType(_fake_crisis, sig)
        sig._top_mask = types.MethodType(_fake_top, sig)
        value = sig.position_value(ctx)

        assert value.iloc[10] == 1.0
        assert value.iloc[11:30].eq(1.0).all(), "底部锁定 20 日未生效（跌不跌破均线都该满仓）"
        assert value.iloc[30] == 0.0, "底部锁定应在第 30 日（10+20）失效，回到趋势锚（空仓）"
        assert value.iloc[40] == 1.0 and value.iloc[41:60].eq(1.0).all(), "危机锁定 20 日未生效"
        assert value.iloc[60] == 0.0 and value.iloc[61:70].eq(0.0).all(), "顶部锁定 10 日未生效"
        assert value.iloc[70] == 0.0 and value.iloc[71:80].eq(0.0).all(), "第二次顶部锁定未生效"

        pos = pd.Series(positions_from_series(value, 1.0, days))
        assert pos.iloc[0] == 1.0, "首日仓位必须落 default_pos（没有 t−1 可用）"
        shifted = value.shift(1).fillna(1.0)
        assert np.allclose(pos.to_numpy(), shifted.to_numpy()), "位移口径错误：pos[t] 必须等于 value[t-1]"
    print("[timings.strategies.three_stage] ✓ 状态机（底部锁 20 / 危机锁 20 / 顶部锁 10 / 唯一位移）")


def _self_test_priority() -> None:
    """同一天底部与顶部都成立 → 底部优先（研报「启动确认最高优先级」）。"""
    days = _days(40)
    close = [100.0] * 40
    with tempfile.TemporaryDirectory() as folder:
        rows = [{"trade_date": day, "above_ma15": 0.5, "flow_breadth": 0.5,
                 "main_net_ratio": 0.0} for day in days]
        path = _breadth_file(rows, folder)
        ctx = _ctx(days, close, path)
        sig = ThreeStageSignal(**_params())

        def _both(self, ctx_arg, days_arg, *args):
            mask = pd.Series(False, index=days_arg)
            mask.iloc[5] = True
            return mask, 3

        sig._bottom_mask = types.MethodType(lambda self, c, d, cl, ma, hi: _both(self, c, d), sig)
        sig._crisis_mask = types.MethodType(
            lambda self, c, d, cl, ma, hi, lo: _both(self, c, d), sig)
        sig._top_mask = types.MethodType(
            lambda self, c, d, cl, ma: _both(self, c, d), sig)
        value = sig.position_value(ctx)
        assert value.iloc[5] == 1.0, "同日双触发时底部应优先（满仓）"
    print("[timings.strategies.three_stage] ✓ 层间优先级（同日底部优先于顶部）")


# --------------------------------------------------------------------------- #
# ② 真实规则可达：底部 / 危机 / 顶部各触发一次
# --------------------------------------------------------------------------- #
def _self_test_rules_fire() -> None:
    days = _days(140)
    close = []
    close += list(np.linspace(120.0, 100.0, 55))     # 0~54：缓跌（造 60 日高点 120）
    close += [84.0] * 12                             # 55~66：深跌横盘（超跌）
    close += [86.0, 88.0, 90.0, 95.0]                # 67~70：强反弹（突破前 5 日高点）
    close += list(np.linspace(95.0, 105.0, 30))      # 71~100：上行
    close += [105.0] * 4                             # 101~104：高位横盘
    close += list(np.linspace(100.0, 95.0, 15))      # 105~119：见顶回落
    close += list(np.linspace(94.0, 60.0, 11))       # 120~130：崩跌
    close += [63.0] * 9                              # 131~139：首日强反转后企稳
    close = [float(value) for value in close]
    assert len(close) == 140
    high = [value * 1.01 for value in close]
    low = [value * 0.99 for value in close]

    with tempfile.TemporaryDirectory() as folder:
        rows = []
        for index, day in enumerate(days):
            if index in (69, 70):                     # 普通底部的资金门（确认日）
                diffusion, flow, main_net = 0.4, 0.70, 0.01
            elif index == 131:                        # 危机型底部的资金门
                diffusion, flow, main_net = 0.2, 0.60, 0.01
            elif 100 <= index <= 104:                 # 顶部：扩散高位 + 资金高位
                diffusion, flow, main_net = 0.92, 0.80, 0.04
            elif 105 <= index <= 110:                 # 顶部：扩散衰减 + 资金恶化
                diffusion, flow, main_net = 0.70 - 0.02 * (index - 105), 0.40, -0.03
            else:
                diffusion, flow, main_net = 0.3, 0.30, -0.02
            rows.append({"trade_date": day, "above_ma15": diffusion,
                         "flow_breadth": flow, "main_net_ratio": main_net})
        path = _breadth_file(rows, folder)
        peer = [100.0] * 140                          # 大端不动 → gap = −self 收益 → 小盘占优
        ctx = _ctx(days, close, path, high=high, low=low, peer=peer)

        sig = ThreeStageSignal(**_params())
        close_series = pd.Series(close, index=pd.Index(days))
        ma = close_series.rolling(15, min_periods=8).mean()
        high_series = pd.Series(high, index=pd.Index(days))
        low_series = pd.Series(low, index=pd.Index(days))

        normal, _ = sig._bottom_mask(ctx, pd.Index(days), close_series, ma, high_series)
        crisis, _ = sig._crisis_mask(ctx, pd.Index(days), close_series, ma, high_series,
                                     low_series)
        top, _ = sig._top_mask(ctx, pd.Index(days), close_series, ma)
        assert bool(normal.iloc[70]), f"普通底部应在第 70 日触发（实际 {list(np.flatnonzero(normal))}）"
        assert bool(crisis.iloc[131]), f"危机型底部应在第 131 日触发（实际 {list(np.flatnonzero(crisis))}）"
        assert bool(top.iloc[105]), f"顶部应在第 105 日触发（实际 {list(np.flatnonzero(top))[:5]}）"
        # 顶部不应在低位段误触发（低位前提缺失）
        assert not bool(top.iloc[10:50].any()), "低位段不应触发顶部（高位前提未成立）"
    print("[timings.strategies.three_stage] ✓ 规则可达（普通底部 / 危机型底部 / 顶部各触发一次）")


# --------------------------------------------------------------------------- #
# ⑥ 无前视：截断重算反证
# --------------------------------------------------------------------------- #
def _self_test_no_lookahead() -> None:
    days = _days(120)
    rng = np.random.default_rng(20261117)
    close = list(100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=120)))
    with tempfile.TemporaryDirectory() as folder:
        rows = [{"trade_date": day,
                 "above_ma15": float(0.5 + 0.05 * np.sin(index / 9.0)),
                 "flow_breadth": float(0.45 + 0.08 * np.cos(index / 7.0)),
                 "main_net_ratio": float(0.01 * np.sin(index / 5.0))} for index, day in enumerate(days)]
        path = _breadth_file(rows, folder)
        sig = ThreeStageSignal(**_params(style_gate=None))
        high = [value * 1.005 for value in close]
        low = [value * 0.995 for value in close]

        full = pd.Series(sig.position_series(_ctx(days, close, path, high=high, low=low)))
        cut = 80
        truncated = pd.Series(sig.position_series(
            _ctx(days[:cut], close[:cut], path, high=high[:cut], low=low[:cut])))
        max_diff = float((full.iloc[:cut] - truncated).abs().max())
        assert max_diff < 1e-12, f"截断重算后前缀仓位发生变化（max diff={max_diff}）→ 存在前视"

        # 状态记号也必须逐位不变：滞回带/三档依赖上一期状态，若状态里混入未来信息，
        # 仓位本身可能是对的、而归因表全错（"今天的仓位配明天的原因"）。
        full_v, full_s = sig.position_and_state(_ctx(days, close, path, high=high, low=low))
        cut_v, cut_s = sig.position_and_state(
            _ctx(days[:cut], close[:cut], path, high=high[:cut], low=low[:cut]))
        state_diff = int((full_s.iloc[:cut].to_numpy() != cut_s.to_numpy()).sum())
        assert state_diff == 0, f"截断重算后前缀状态有 {state_diff} 天变化 → 状态含前视/状态记忆不稳定"
        value_diff = float((full_v.iloc[:cut] - cut_v).abs().max())
        assert value_diff < 1e-12, f"截断重算后前缀仓位值变化（max diff={value_diff}）"
    print("[timings.strategies.three_stage] ✓ 无前视（截断重算反证：前缀仓位与状态逐位不变）")


# --------------------------------------------------------------------------- #
# ⑦ 参数校验 / ⑧ 接线 / ⑨ 覆盖率守卫
# --------------------------------------------------------------------------- #
def _self_test_validation() -> None:
    def _expect_exit(callable_obj, keyword: str) -> None:
        try:
            callable_obj()
        except SystemExit as exc:
            assert keyword in str(exc), f"报错文案缺 {keyword!r}：{exc}"
            return
        raise AssertionError(f"应当 SystemExit 但成功返回（缺 {keyword!r}）")

    # 缺子块
    _expect_exit(lambda: ThreeStageSignal(**{key: value for key, value in _params().items()
                                             if key != "top"}), "top")
    # 缺子块内部键
    broken = _params()
    broken["bottom"] = {key: value for key, value in BOTTOM.items() if key != "hold_days"}
    _expect_exit(lambda: ThreeStageSignal(**broken), "hold_days")
    # 多键
    extra = _params()
    extra["top"] = {**TOP, "unknown_key": 1}
    _expect_exit(lambda: ThreeStageSignal(**extra), "unknown_key")
    # 非法 atr_mode
    bad_mode = _params()
    bad_mode["crisis"] = {**CRISIS, "atr_mode": "vwap"}
    _expect_exit(lambda: ThreeStageSignal(**bad_mode), "atr_mode")
    # 仓位越界
    _expect_exit(lambda: ThreeStageSignal(**_params(default_pos=1.5)), "越界")
    print("[timings.strategies.three_stage] ✓ 参数校验（缺子块 / 缺键 / 多键 / atr_mode / 仓位越界）")


def _self_test_wiring() -> None:
    assert SIGNAL_REGISTRY.get("three_stage") is ThreeStageSignal
    assert registry.entry_of("three_stage").wrapper_path == \
        "timings.strategies.three_stage:ThreeStageTiming"
    assert build_signal("three_stage", _params()).name == "three_stage"
    assert needs_factor_screen([{"enabled": True, "signal": "three_stage"}]) is False, \
        "三段式不需要七步筛选（进筛选会白烧几十分钟）"
    label = variant_label("three_stage", _params())
    assert label.startswith("three_stage:MA15-bot-cri-top-"), label
    anchor_label = variant_label("three_stage", _params(bottom=None, crisis=None, top=None))
    assert "-anchor-" in anchor_label, anchor_label
    assert ThreeStageTiming.name == "three_stage"
    print("[timings.strategies.three_stage] ✓ 接线（SIGNAL_REGISTRY / registry.entry_of / label / 免筛选）")


def _self_test_coverage_guard() -> None:
    days = _days(30)
    close = [100.0] * 30
    with tempfile.TemporaryDirectory() as folder:
        rows = [{"trade_date": day, "above_ma15": None, "flow_breadth": None,
                 "main_net_ratio": None} for day in days]
        path = _breadth_file(rows, folder)
        ctx = _ctx(days, close, path)
        sig = ThreeStageSignal(**_params())
        try:
            sig.position_value(ctx)
        except SystemExit as exc:
            assert "补数" in str(exc), exc
            print("[timings.strategies.three_stage] ✓ 覆盖率守卫（宽度全缺 → SystemExit 且给补数命令）")
            return
        raise AssertionError("宽度列全缺时必须报错，不能静默落 default_pos")


def _self_test_disable_layers() -> None:
    """逐层消融：在同一段「深跌 → 反弹」行情上，关掉三层与打开三层的仓位必须不同。"""
    days = _days(100)
    close = ([120.0] * 30 + [100.0] * 20 + [84.0] * 12 + [86.0, 88.0, 90.0, 95.0]
             + [96.0] * 34)
    close = [float(value) for value in close]
    assert len(close) == 100
    high = [value * 1.01 for value in close]
    low = [value * 0.99 for value in close]
    with tempfile.TemporaryDirectory() as folder:
        rows = []
        for index, day in enumerate(days):
            flow, main_net = ((0.70, 0.01) if index in (64, 65) else (0.30, -0.02))
            rows.append({"trade_date": day, "above_ma15": 0.3,
                         "flow_breadth": flow, "main_net_ratio": main_net})
        path = _breadth_file(rows, folder)
        ctx = _ctx(days, close, path, high=high, low=low)
        off = ThreeStageSignal(**_params(bottom=None, crisis=None, top=None, style_gate=None))
        on = ThreeStageSignal(**_params(style_gate=None))
        off_value = off.position_value(ctx)
        on_value = on.position_value(ctx)
        assert not off_value.equals(on_value), "关掉三层后仍与完整三段式相同 → 增强层没生效"
        # 消融臂必须逐位等于「收盘 > MA15」这条最朴素的规则
        ma = pd.Series(close, index=pd.Index(days)).rolling(15, min_periods=8).mean()
        for day in days:
            if np.isfinite(ma.loc[day]):
                expect = 1.0 if float(ma.loc[day]) < close[days.index(day)] else 0.0
                assert off_value.loc[day] == expect, f"消融臂不等于 MA15 趋势锚：{day}"
    print("[timings.strategies.three_stage] ✓ 逐层消融（仅趋势锚 = MA15 规则；打开三层后仓位不同）")


def _self_test_style_gate() -> None:
    """风格开关：大盘相对小盘 20 日收益差 MA5 > 0 → 用 5 日高（防御）；≤ 0 → 3 日高（敏捷）。"""
    days = _days(60)
    self_close = [100.0] * 60                      # 小盘不动 → 20 日收益 = 0
    peer_up = [100.0 + index for index in range(60)]      # 大盘持续上行 → 差 > 0
    peer_flat = [100.0] * 60                              # 差 = 0 → 敏捷档
    with tempfile.TemporaryDirectory() as folder:
        rows = [{"trade_date": day, "above_ma15": 0.5, "flow_breadth": 0.5,
                 "main_net_ratio": 0.0} for day in days]
        path = _breadth_file(rows, folder)
        sig = ThreeStageSignal(**_params())
        for peer, expect_strict, tag in ((peer_up, True, "大盘占优"), (peer_flat, False, "小盘占优")):
            ctx = _ctx(days, self_close, path, peer=peer)
            strict = sig._style_strict(ctx, pd.Index(days), pd.Series(self_close,
                                                                     index=pd.Index(days)))
            assert bool(strict.iloc[-1]) is expect_strict, f"{tag} 下风格开关判定错误"
    print("[timings.strategies.three_stage] ✓ 风格开关（大盘占优→5 日高；小盘占优→3 日高）")


# --------------------------------------------------------------------------- #
# ⑪ 样式旋钮：滞回带 / 三档 / 顶部右侧确认 / 状态记号 / 模式互斥
# --------------------------------------------------------------------------- #
def _no_locks(sig) -> None:
    """把底部/顶部掩码置空，只考察趋势锚本身。"""
    def _none(self, ctx_arg, days_arg, *args):
        return pd.Series(False, index=days_arg), 1

    sig._bottom_mask = types.MethodType(_none, sig)
    sig._crisis_mask = types.MethodType(_none, sig)
    sig._top_mask = types.MethodType(lambda self, c, d, cl, ma: _none(self, c, d), sig)


def _anchor_ctx(folder: str, close_list: list) -> TimingContext:
    days = _days(len(close_list))
    rows = [{"trade_date": day, "above_ma15": 0.5, "flow_breadth": 0.5,
             "main_net_ratio": 0.0} for day in days]
    path = _breadth_file(rows, folder)
    return _ctx(days, close_list, path)


def _reference_two(close: list, window: int, band: float, above: float, below: float) -> list:
    """滞回带参考实现（独立于被测代码）：带内保持、首日按无滞回重建。"""
    series_value = pd.Series(close, dtype="float64")
    ma = series_value.rolling(window, min_periods=8).mean()
    out, cur = [], None
    for index in range(len(close)):
        if not np.isfinite(ma.iloc[index]):
            out.append(np.nan)
            continue
        dev = close[index] / ma.iloc[index] - 1.0
        if band == 0.0:
            cur = above if close[index] > ma.iloc[index] else below
        elif cur is None:
            cur = above if dev > 0.0 else below
        elif dev > band:
            cur = above
        elif dev < -band:
            cur = below
        out.append(cur)
    return out


def _self_test_hysteresis() -> None:
    """滞回带：带内保持、只在穿越 ±band 时换向；`hysteresis: 0` 与旧口径逐位一致。"""
    close = ([100.0] * 20 + [102.0, 110.0, 101.0, 90.0, 96.0, 99.0, 104.0]
             + [100.0] * 10 + [98.0, 95.0, 120.0, 118.0, 116.0, 114.0])
    with tempfile.TemporaryDirectory() as folder:
        ctx = _anchor_ctx(folder, close)
        for band in (0.0, 0.02):
            sig = ThreeStageSignal(**_params(
                anchor={**ANCHOR, "hysteresis": band}, bottom=None, crisis=None, top=None,
                style_gate=None))
            _no_locks(sig)
            got = sig.position_value(ctx).to_list()
            want = _reference_two(close, 15, band, 1.0, 0.0)
            for index, (got_value, want_value) in enumerate(zip(got, want)):
                if not np.isfinite(want_value):
                    assert not np.isfinite(got_value), f"预热期应为 NaN：day{index}"
                else:
                    assert got_value == want_value, (
                        f"滞回 band={band} day{index} 仓位 {got_value} != 参考 {want_value}")

        def flips(band):
            sig = ThreeStageSignal(**_params(anchor={**ANCHOR, "hysteresis": band},
                                             bottom=None, crisis=None, top=None, style_gate=None))
            _no_locks(sig)
            values = sig.position_value(ctx).fillna(0.0).to_numpy()
            return int((np.abs(np.diff(values)) > 1e-12).sum())

        assert flips(0.02) < flips(0.0), "滞回带没有减少换向次数"
    print("[timings.strategies.three_stage] ✓ 滞回带（带内保持 / 只在穿越 ±band 换向 / 逐位对齐参考实现）")


def _self_test_three_level() -> None:
    """三档仓位：dev > mid_dev 满仓、dev > exit_dev 中间档、否则空仓。"""
    close = ([100.0] * 20 + [104.0, 102.0, 99.0, 95.0, 92.0, 99.0, 103.0]
             + [100.0] * 8 + [101.0, 106.0])
    anchor_three = {**ANCHOR, "hysteresis": None, "mid_dev": 0.01,
                    "exit_dev": -0.03, "mid_pos": 0.5}
    with tempfile.TemporaryDirectory() as folder:
        ctx = _anchor_ctx(folder, close)
        sig = ThreeStageSignal(**_params(anchor=anchor_three, bottom=None, crisis=None,
                                         top=None, style_gate=None))
        _no_locks(sig)
        value, state = sig.position_and_state(ctx)
        series_value = pd.Series(close, dtype="float64")
        ma = series_value.rolling(15, min_periods=8).mean()
        seen = set()
        for index, _day in enumerate(value.index):
            if not np.isfinite(ma.iloc[index]):
                assert not np.isfinite(value.iloc[index])
                continue
            dev = close[index] / ma.iloc[index] - 1.0
            expect = 1.0 if dev > 0.01 else (0.5 if dev > -0.03 else 0.0)
            assert value.iloc[index] == expect, f"三档映射错误 day{index}"
            seen.add(state.iloc[index])
        assert {"anchor_above", "anchor_mid", "anchor_below"} <= seen, (
            f"三档状态记号不全：{sorted(seen)}")
    print("[timings.strategies.three_stage] ✓ 三档仓位（+1% 满仓 / −3% 中间 0.5 / 其余空仓，状态记号齐全）")


def _self_test_right_side_top() -> None:
    """顶部右侧确认：扩散跌破自身 MA + 收盘跌破趋势锚均线 → 触发；收盘在上方不触发。"""
    days = _days(80)
    close = [100.0] * 40 + list(np.linspace(100.0, 110.0, 20)) + list(np.linspace(110.0, 104.0, 20))
    with tempfile.TemporaryDirectory() as folder:
        rows = []
        for index, day in enumerate(days):
            diffusion = 0.60 if index < 55 else 0.40      # 55 日起跌破自身 MA20
            rows.append({"trade_date": day, "above_ma15": diffusion,
                         "flow_breadth": 0.5, "main_net_ratio": 0.0})
        path = _breadth_file(rows, folder)
        ctx = _ctx(days, close, path)
        sig = ThreeStageSignal(**_params(top=dict(TOP_RIGHT)))
        close_series = pd.Series(close, dtype="float64", index=pd.Index(days))
        ma = close_series.rolling(15, min_periods=8).mean()
        mask, exit_days = sig._top_mask(ctx, pd.Index(days), close_series, ma)
        assert exit_days == 10
        fired = list(close_series.index[mask])
        assert fired, "右侧确认从未触发"
        assert all(close_series.loc[day] < ma.loc[day] for day in fired), \
            "右侧确认在收盘站上均线时也触发了（口径错）"
        assert fired[0] >= days[55], f"应在扩散跌破 MA 之后才触发，实际首个触发 {fired[0]}"
    print("[timings.strategies.three_stage] ✓ 顶部右侧确认（扩散跌破自身 MA 且收盘跌破均线才锁空仓）")


def _self_test_state_marks() -> None:
    """状态记号：与仓位同源——空串只在预热/缺数据日；anchor_* 与仓位值一一对应。"""
    days = _days(60)
    close = [100.0] * 30 + [90.0] * 30
    with tempfile.TemporaryDirectory() as folder:
        rows = [{"trade_date": day, "above_ma15": 0.5, "flow_breadth": 0.5,
                 "main_net_ratio": 0.0} for day in days]
        path = _breadth_file(rows, folder)
        ctx = _ctx(days, close, path)
        sig = ThreeStageSignal(**_params(bottom=None, crisis=None, top=None, style_gate=None))
        value, state = sig.position_and_state(ctx)
        for index in range(len(days)):
            finite = np.isfinite(value.iloc[index])
            assert bool(state.iloc[index] != "") == bool(finite), (
                f"day{index}: 仓位 {value.iloc[index]} 与状态 {state.iloc[index]!r} 不同源")
            if finite:
                expect = "anchor_above" if value.iloc[index] > 0.5 else "anchor_below"
                assert state.iloc[index] == expect, f"day{index} 状态 {state.iloc[index]} != {expect}"
    print("[timings.strategies.three_stage] ✓ 状态记号（anchor_* 与仓位一一对应；空串仅预热/缺数据）")


def _self_test_mode_validation() -> None:
    """模式互斥：滞回与三档、decay 与 right_side 的键必须互斥。"""
    def _expect_exit(callable_obj, keyword):
        try:
            callable_obj()
        except SystemExit as exc:
            assert keyword in str(exc), f"报错文案缺 {keyword!r}：{exc}"
            return
        raise AssertionError(f"应当 SystemExit 但成功返回（缺 {keyword!r}）")

    mixed = _params(anchor={**ANCHOR, "hysteresis": 0.02, "mid_dev": 0.01,
                            "exit_dev": -0.03, "mid_pos": 0.5})
    _expect_exit(lambda: ThreeStageSignal(**mixed), "互斥")
    partial = _params(anchor={**ANCHOR, "hysteresis": None, "mid_dev": 0.01})
    _expect_exit(lambda: ThreeStageSignal(**partial), "三者")
    bad_order = _params(anchor={**ANCHOR, "hysteresis": None, "mid_dev": -0.05,
                                "exit_dev": -0.01, "mid_pos": 0.5})
    _expect_exit(lambda: ThreeStageSignal(**bad_order), "exit_dev")
    decay_extra = _params(top={**TOP, "diffusion_ma_window": 20})
    _expect_exit(lambda: ThreeStageSignal(**decay_extra), "diffusion_ma_window")
    right_extra = _params(top={**TOP_RIGHT, "diffusion_high": 0.85})
    _expect_exit(lambda: ThreeStageSignal(**right_extra), "diffusion_high")
    bad_mode = _params(top={**TOP, "mode": "bogus"})
    _expect_exit(lambda: ThreeStageSignal(**bad_mode), "mode")
    print("[timings.strategies.three_stage] ✓ 模式互斥（滞回⇄三档 / decay⇄right_side / 非法 mode）")


def main() -> int:
    _self_test_anchor_and_state_machine()
    _self_test_priority()
    _self_test_rules_fire()
    _self_test_no_lookahead()
    _self_test_validation()
    _self_test_wiring()
    _self_test_coverage_guard()
    _self_test_disable_layers()
    _self_test_style_gate()
    _self_test_hysteresis()
    _self_test_three_level()
    _self_test_right_side_top()
    _self_test_state_marks()
    _self_test_mode_validation()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
