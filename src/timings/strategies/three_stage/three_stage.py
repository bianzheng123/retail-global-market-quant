# -*- coding: utf-8 -*-
"""timings/strategies/three_stage/three_stage：**三段式择时**（趋势锚 MA + 底部拐点 + 顶部扩散衰减）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/three_stage/three_stage.py

策略出处：华福证券《微盘股择时：有效识别顶部风险，26 底部机遇的增强策略》（37 页），
本模块是它的**独立实现**——与多因子择时（`signal: composite` / `levels`）零耦合：
不进因子池、不做滚动分位、不跑七步筛选、不定权合成，参数全部来自
`train.yaml::strategy_timings.items[i].params`（代码不留缺省）。

## 三层优先级（研报 p11 / p34）

```
① 底部启动确认（最高）  → 触发后锁定持有 hold_days(20) 日，期间忽略后续信号
② 顶部风险退出（次之）  → 触发后锁定空仓 exit_days(10) 日，期间忽略后续信号
③ 趋势锚 MA15（常态）   → 收盘价 > MA15 满仓 / ≤ MA15 空仓
```

底部有两套并列机制（p23）：

| 维度 | 普通底部 | 危机型底部 |
|---|---|---|
| 前置环境 | 无 | 近 `window` 日内出现 `drop_days` 日跌幅 ≤ `drop_max`，且 ATR 较 `atr_lag` 日前上升 ≥ `atr_expand_min` |
| 中期超跌 | 60 日回撤 ≤ `dd_max`(−10%) | ≤ −35% |
| 短期超跌 | 距 MA15 偏离 ≤ `ma_dist_max`(−3 点) | ≤ −20% |
| 情绪极值 | RSI(`rsi_window`=7) ≤ 45 | ≤ 30 |
| 资金承接 | 广度 ≥ 55% 且 Δ5 ≥ 5% 且 主力净流入率 > 0 | 广度 ≥ 40% 且 Δ5 ≥ 5% 且 主力净流入率 ≥ 0 |
| 价格确认 | 收盘 > 前 N 日最高价（N 由风格开关在 3/5 间切换） | 当日涨幅 ≥ 5%（不等慢均线） |

普通底部的三条超跌条件只需在 `lookback`(10) 日窗口内**同日出现过**（超跌记忆），
资金与价格必须在**确认日当天**成立；危机型四组条件同日成立。

顶部三门（p26 / p31）：扩散指数（站上自身 MA15 家数占比）近 `high_window`(20) 日最高
≥ `diffusion_high`(0.85) ∧ 当日相对前 `decay_window`(5) 日均值回落 ≤ `decay_max`(−0.05)
∧（资金流广度或主力净流入率的 `flow_weaken_window` 日均值边际走弱）。

## 样式旋钮（2026-11-17 新增，全部在 params 里显式给，代码不留缺省）

| 旋钮 | 作用 | 取值 |
|---|---|---|
| `anchor.hysteresis` | 趋势锚**滞回带**：开仓需 `dev > +h`、平仓需 `dev < −h`，带内保持；`0.0` = 逐位等价旧口径 | 0 / 0.015 / 0.02 / 0.03 |
| `anchor.mid_dev` / `exit_dev` / `mid_pos` | **三档仓位**：`dev > mid_dev` 满仓、`> exit_dev` 中间档、否则空仓（与滞回带互斥） | 0.01 / −0.03 / 0.5 |
| `top.mode` | 顶部两种模式：`decay`（研报原口径）/ `right_side`（扩散跌破自身均线 **且** 收盘跌破趋势锚均线） | decay / right_side |
| `top.diffusion_ma_window` | `right_side` 模式下扩散指数的均线窗口 | 20 |

为什么要有滞回带：训练集实测 132 个空仓段里 **55% ≤5 个交易日**、139 次平仓里 **68% 卖飞后又更高价买回**
（平均多付 2.20%），MA15 的「避险」与「卖飞」几乎完全对冲 —— 滞回带治的就是这批假出场。
`state` 记号（`anchor_above` / `anchor_mid` / `anchor_below` / `bottom_lock` / `top_lock`）随仓位一起落盘，
使「某个空仓日被谁打的」可逐日复核。

## 风格开关（p21）

`大盘相对小盘过去 gap_window(20) 日收益差的 MA(ma_window=5) > 0`（大盘占优/强防御）→
价格确认用「前 `confirm_high_days_strict`(5) 日最高价」；≤ 0（小盘占优/高敏捷）→
前 `confirm_high_days_agile`(3) 日最高价。`style_gate: null` = 不开风格过滤，固定用 5 日。
大端 = `style_gate.peer`（默认 `hs300`），小端 = 择时载体自身。

## 数据依赖（缺则硬失败，不静默退化成基线）

| 数据 | 用途 | 取法 |
|---|---|---|
| 载体 close（必需） | MA / 回撤 / 偏离 / RSI / 涨幅 | `ctx.col("close")` |
| 载体 high / low | ATR（`atr_mode: ohlc`）与前 N 日最高价 | `ctx.col("high")` / `col("low")`；high 缺失时价格确认退化为「前 N 日收盘最高」并告警 |
| `above_ma15` | 扩散指数（顶部高位前提 + 结构衰减） | `ctx.breadth_value("above_ma15", t)` |
| `flow_breadth` | 资金流广度（底部资金门 + 顶部资金恶化） | `ctx.breadth_value("flow_breadth", t)` |
| `main_net_ratio` | 主力净流入率（底部资金门 + 顶部资金恶化） | `ctx.breadth_value("main_net_ratio", t)` |
| 大端指数 close | 大小盘风格开关 | `ctx.index_close(peer)` |

本信号不走 `variants.guard_data_needs`（那只覆盖因子 `needs`），因此在 `position_value`
入口自带覆盖率守卫：所需列在本段的有效日占比 < `MIN_DATA_COVERAGE`(0.50) 直接报错并给补数命令。

## 防前视（硬契约）

本模块只产出「t 日收盘可得」的仓位值（0~1 / NaN），**位移一次也不做**：
唯一位移在 `timings.s5_composite.signals.positions_from_series`（`pos[t]` 由 `value[t−1]` 决定）。
所有窗口右端含 t、做差用的均值一律 `shift(1)`（「前 N 日」不含当日），
超跌记忆窗口与顶部高位窗口都只看 ≤ t。
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from timings.timing_signal import TimingStrategy, _to_timing

#: 必需数据的有效日占比下限（与 `timings/s3_single_filter/sufficiency.py` 的覆盖率口径同量级）。
#: 低于它说明「补数没跑」或「列名写错」，此时任何读数都是 default_pos 造成的假象。
MIN_DATA_COVERAGE = 0.50

#: 六个子块的键集真身（`check_train_template.py` 按构造签名反射，子块内部由本模块严格校验）
_ANCHOR_KEYS = ("ma_window", "above_pos", "below_pos",
                "hysteresis", "mid_dev", "exit_dev", "mid_pos")
_BOTTOM_KEYS = ("lookback", "dd_window", "dd_max", "ma_dist_max", "rsi_window", "rsi_max",
                "flow_breadth_min", "flow_improve_window", "flow_improve_min",
                "main_net_min", "main_net_inclusive",
                "confirm_high_days_strict", "confirm_high_days_agile", "hold_days")
_CRISIS_KEYS = ("window", "drop_days", "drop_max", "atr_window", "atr_lag", "atr_expand_min",
                "atr_mode", "dd_window", "dd_max", "ma_dist_max", "rsi_window", "rsi_max",
                "flow_breadth_min", "flow_improve_window", "flow_improve_min",
                "main_net_min", "main_net_inclusive", "day_gain_min", "hold_days")
_TOP_KEYS = ("mode", "high_window", "diffusion_high", "decay_window", "decay_max",
             "flow_weaken_window", "diffusion_ma_window", "exit_days")
_STYLE_KEYS = ("peer", "gap_window", "ma_window")

#: 趋势锚的两种模式（互斥）：`two` = 二值（可用 `hysteresis` 滞回带）；`three` = 三档（满仓/中间/空仓）
ANCHOR_MODES = ("two", "three")

#: 顶部两种模式（互斥）：`decay` = 研报原口径（高位前提 + 5 日衰减 + 资金恶化）；
#: `right_side` = 右侧确认（扩散跌破自身均线 **且** 收盘跌破趋势锚均线）
TOP_MODES = ("decay", "right_side")

#: 仓位状态记号（落 `positions_<label>.csv::state`，供逐日归因「这个空仓日被谁打的」）
STATE_ABOVE = "anchor_above"
STATE_MID = "anchor_mid"
STATE_BELOW = "anchor_below"
STATE_BOTTOM_LOCK = "bottom_lock"
STATE_TOP_LOCK = "top_lock"
STATE_WARMUP = ""

#: ATR 计算口径：`ohlc` = 真实波幅（需 high/low）；`c2c` = |收盘 − 前收|（close-only 载体用）
ATR_MODES = ("ohlc", "c2c")

#: 「配置没写这个键」的哨兵：与显式 `null`（= 关闭该层）区分
_MISSING: Any = object()


def _need(raw: Any, key: str, where: str) -> Any:
    """取参数：**缺键即报错**（代码不留缺省，真身 = `train.yaml` 的 params）。"""
    if not isinstance(raw, Mapping) or key not in raw or raw[key] is None:
        raise SystemExit(
            f"[timings] three_stage.{where} 缺参数 {key}：真身 = `train.yaml` 的 "
            f"`strategy_timings.items[i].params.{where}`（代码不留缺省）")
    return raw[key]


def _sub_block(raw: Any, keys: tuple, where: str) -> dict | None:
    """子块解析：`None` = 关闭该层；给了就必须是映射且键集**恰好等于** `keys`。"""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise SystemExit(
            f"[timings] three_stage.{where} 必须是映射或 null（null = 关闭该层），"
            f"收到 {type(raw).__name__}")
    given = set(raw)
    missing = [key for key in keys if key not in given]
    extra = sorted(given - set(keys))
    if missing or extra:
        raise SystemExit(
            f"[timings] three_stage.{where} 键集不符：缺 {missing}，多 {extra}\n"
            f"  允许的键（恰好全给）：{list(keys)}")
    return dict(raw)


def _num(value: Any, where: str, cast: Any = float) -> Any:
    """数值参数校验：非数值直接报错（不静默 0）。"""
    try:
        return cast(value)
    except (TypeError, ValueError):
        raise SystemExit(f"[timings] three_stage.{where}={value!r} 不是数值") from None


def _position_of(value: Any, where: str) -> float:
    """仓位参数校验：必须落在 [0, 1]（本项目不用杠杆、不做空）。"""
    out = _num(value, where, float)
    if not (0.0 <= out <= 1.0):
        raise SystemExit(
            f"[timings] three_stage.{where}={out} 越界，只能落在 [0, 1]（不使用杠杆、不做空）")
    return out


def _window_of(value: Any, where: str, minimum: int = 2) -> int:
    """窗口参数校验：整数且 ≥ `minimum`。"""
    out = _num(value, where, int)
    if out < minimum:
        raise SystemExit(f"[timings] three_stage.{where}={out} 非法：必须 ≥ {minimum}")
    return out


def _rsi(close: pd.Series, window: int) -> pd.Series:
    """RSI（研报 p12 口径：`window` 日内上涨/下跌均值之比，非 Wilder 平滑）。

    全跌 → 0；全涨 → 100；两端都没有（窗口内无有效涨跌）→ NaN（不猜 50）。
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    min_periods = max(2, int(window) // 2)
    avg_up = gain.rolling(int(window), min_periods=min_periods).mean()
    avg_dn = loss.rolling(int(window), min_periods=min_periods).mean()
    out = pd.Series(np.nan, index=close.index, dtype="float64")
    both = avg_up.notna() & avg_dn.notna()
    has_loss = both & (avg_dn > 0)
    out[has_loss] = 100.0 - 100.0 / (1.0 + avg_up[has_loss] / avg_dn[has_loss])
    out[both & (avg_dn <= 0) & (avg_up > 0)] = 100.0
    out[both & (avg_dn <= 0) & (avg_up <= 0)] = 0.0
    return out


def _atr(close: pd.Series, high: pd.Series | None, low: pd.Series | None,
         window: int, mode: str) -> pd.Series:
    """ATR：`ohlc` = 真实波幅三项取大；`c2c` = |收盘 − 前收|（close-only 载体的显式降级口径）。"""
    prev = close.shift(1)
    if mode == "ohlc":
        if high is None or low is None:
            raise SystemExit(
                "[timings] three_stage: atr_mode=ohlc 需要载体 high/low，但当前 context 只有 close。\n"
                "  修法：① 换带 OHLCV 的载体（官方宽基 hs300/zz500/zz1000/zz2000）；"
                "或 ② 写 atr_mode: c2c（|收盘−前收| 口径，口径更粗但可跑）")
        true_range = pd.concat([(high - low).abs(), (high - prev).abs(), (low - prev).abs()],
                               axis=1).max(axis=1)
    elif mode == "c2c":
        true_range = (close - prev).abs()
    else:
        raise SystemExit(
            f"[timings] three_stage: atr_mode={mode!r} 非法，只能写 {list(ATR_MODES)}")
    return true_range.rolling(int(window), min_periods=max(2, int(window) // 2)).mean()


def _breadth_series(ctx: Any, days: pd.Index, column: str) -> pd.Series:
    """宽度列 → 与交易日对齐的 Series（缺失 None → NaN，不填 0）。"""
    values = [ctx.breadth_value(column, day) for day in days]
    return pd.Series([np.nan if value is None else float(value) for value in values],
                     index=days, dtype="float64")


def _require_coverage(series: pd.Series, label: str, command: str) -> None:
    """数据覆盖率守卫：有效日占比 < `MIN_DATA_COVERAGE` 直接报错（附补数命令）。"""
    if not len(series):
        raise SystemExit(f"[timings] three_stage: {label} 长度 0（择时交易日轴为空）")
    finite = int(np.isfinite(series.to_numpy(dtype="float64")).sum())
    rate = finite / float(len(series))
    if rate < MIN_DATA_COVERAGE:
        raise SystemExit(
            f"[timings] three_stage: {label} 在本段的有效日占比 {rate:.1%} < {MIN_DATA_COVERAGE:.0%}，"
            "无法计算该层条件。\n"
            f"  补数：{command}\n"
            "  （覆盖率不足时若硬跑，仓位会整段落 default_pos，择时实验会静默退化成基线）")


class ThreeStageSignal:
    """**三段式择时信号**（`signal: three_stage`）：状态机 + 规则，全部在本类内。

    与 `dual_ma` / `composite` 的关系：并列的第三种规则模型，**零复用**它们的算法，
    只与它们共用「唯一 shift(1)」的收尾函数。

    参数（`strategy_timings.items[i].params`，六键恰好全给）：
    `anchor` / `bottom` / `crisis` / `top` / `style_gate` / `default_pos`；
    其中 `bottom` / `crisis` / `top` / `style_gate` 可写 `null` 关闭该层（逐层消融对照）。
    """

    name = "three_stage"

    def __init__(self, anchor: Any = _MISSING, bottom: Any = _MISSING, crisis: Any = _MISSING,
                 top: Any = _MISSING, style_gate: Any = _MISSING,
                 default_pos: Any = _MISSING) -> None:
        # `_MISSING`（不是 None）才能区分「配置漏写」与「显式写 null 关闭该层」：
        # 漏写必须报错（否则会静默退化成单均线），显式 null 是合法的消融写法。
        _d: dict = {}
        self.anchor = self._parse_anchor(anchor if anchor is not _MISSING
                                         else _need(_d, "anchor", "root"))
        self.bottom = self._parse_bottom(bottom if bottom is not _MISSING
                                         else _need(_d, "bottom", "root"))
        self.crisis = self._parse_crisis(crisis if crisis is not _MISSING
                                         else _need(_d, "crisis", "root"))
        self.top = self._parse_top(top if top is not _MISSING else _need(_d, "top", "root"))
        self.style_gate = _sub_block(style_gate if style_gate is not _MISSING
                                     else _need(_d, "style_gate", "root"),
                                     _STYLE_KEYS, "style_gate")
        if self.style_gate is not None:
            peer = str(self.style_gate["peer"] or "").strip()
            if not peer:
                raise SystemExit("[timings] three_stage.style_gate.peer 不能为空（如 hs300）")
            self.style_gate = {
                "peer": peer,
                "gap_window": _window_of(self.style_gate["gap_window"], "style_gate.gap_window"),
                "ma_window": _window_of(self.style_gate["ma_window"], "style_gate.ma_window"),
            }
        self.default_pos = _position_of(
            default_pos if default_pos is not _MISSING else _need(_d, "default_pos", "root"),
            "default_pos")
        if self.bottom is None and self.crisis is None and self.top is None:
            # 允许（且必须允许）这种写法：「仅趋势锚」是**逐层消融**的第一臂，
            # 用来回答「底部/顶部增强究竟有没有贡献」。只告警，不改行为。
            print("[timings] three_stage: bottom / crisis / top 全为 null → 本档等价于「仅 MA 趋势锚」"
                  f"（MA{self.anchor['ma_window']}），用于逐层消融对照；"
                  "若这是无意为之，请检查 train.yaml", flush=True)

    # ------------------------------------------------------------------ #
    # 参数解析
    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_anchor(raw: Any) -> dict:
        """趋势锚：二值（可带滞回带）或三档（满仓 / 中间档 / 空仓）——两种模式互斥。"""
        block = _sub_block(raw, _ANCHOR_KEYS, "anchor")
        if block is None:
            raise SystemExit("[timings] three_stage.anchor 不能为 null（趋势锚是常态仓位来源）")
        above_pos = _position_of(block["above_pos"], "anchor.above_pos")
        below_pos = _position_of(block["below_pos"], "anchor.below_pos")
        if not (below_pos < above_pos):
            raise SystemExit(
                f"[timings] three_stage.anchor: below_pos({below_pos}) 必须小于 above_pos({above_pos})")

        mid_dev = block["mid_dev"]
        exit_dev = block["exit_dev"]
        mid_pos = block["mid_pos"]
        three_mode = [value is not None for value in (mid_dev, exit_dev, mid_pos)]
        if any(three_mode) and not all(three_mode):
            raise SystemExit(
                "[timings] three_stage.anchor: 三档模式必须同时给 mid_dev / exit_dev / mid_pos"
                "（三者要么全给，要么全写 null）")
        if all(three_mode):
            if block["hysteresis"] is not None:
                raise SystemExit(
                    "[timings] three_stage.anchor: 三档模式（mid_dev/exit_dev/mid_pos 非 null）"
                    "与 hysteresis 互斥，hysteresis 必须写 null。\n"
                    "  二值写法：{hysteresis: 0.02, mid_dev: null, exit_dev: null, mid_pos: null}\n"
                    "  三档写法：{hysteresis: null, mid_dev: 0.01, exit_dev: -0.03, mid_pos: 0.5}")
            mid_dev_value = _num(mid_dev, "anchor.mid_dev")
            exit_dev_value = _num(exit_dev, "anchor.exit_dev")
            mid_pos_value = _position_of(mid_pos, "anchor.mid_pos")
            if not (exit_dev_value < mid_dev_value):
                raise SystemExit(
                    f"[timings] three_stage.anchor: 要求 exit_dev({exit_dev_value}) < mid_dev({mid_dev_value})"
                    "（清仓线必须低于满仓线）")
            if not (below_pos < mid_pos_value < above_pos):
                raise SystemExit(
                    f"[timings] three_stage.anchor: 中间档 mid_pos({mid_pos_value}) 必须落在"
                    f" (below_pos, above_pos) = ({below_pos}, {above_pos}) 之间")
            return {"ma_window": _window_of(block["ma_window"], "anchor.ma_window"),
                    "above_pos": above_pos, "below_pos": below_pos, "mode": "three",
                    "hysteresis": None, "mid_dev": mid_dev_value,
                    "exit_dev": exit_dev_value, "mid_pos": mid_pos_value}

        if block["hysteresis"] is None:
            raise SystemExit(
                "[timings] three_stage.anchor.hysteresis 不能为 null（二值模式写 0.0 = 无滞回）。\n"
                "  二值写法：{hysteresis: 0.0, mid_dev: null, exit_dev: null, mid_pos: null}")
        hysteresis = _num(block["hysteresis"], "anchor.hysteresis")
        if not (0.0 <= hysteresis < 0.5):
            raise SystemExit(
                f"[timings] three_stage.anchor.hysteresis={hysteresis} 越界：必须落在 [0, 0.5)"
                "（小数口径，0.02 = ±2%）")
        return {"ma_window": _window_of(block["ma_window"], "anchor.ma_window"),
                "above_pos": above_pos, "below_pos": below_pos, "mode": "two",
                "hysteresis": hysteresis, "mid_dev": None, "exit_dev": None, "mid_pos": None}

    @staticmethod
    def _parse_bottom(raw: Any) -> dict | None:
        block = _sub_block(raw, _BOTTOM_KEYS, "bottom")
        if block is None:
            return None
        if bool(block["main_net_inclusive"]) not in (True, False):
            raise SystemExit("[timings] three_stage.bottom.main_net_inclusive 必须是 true/false")
        return {
            "lookback": _window_of(block["lookback"], "bottom.lookback", minimum=1),
            "dd_window": _window_of(block["dd_window"], "bottom.dd_window"),
            "dd_max": _num(block["dd_max"], "bottom.dd_max"),
            "ma_dist_max": _num(block["ma_dist_max"], "bottom.ma_dist_max"),
            "rsi_window": _window_of(block["rsi_window"], "bottom.rsi_window"),
            "rsi_max": _num(block["rsi_max"], "bottom.rsi_max"),
            "flow_breadth_min": _num(block["flow_breadth_min"], "bottom.flow_breadth_min"),
            "flow_improve_window": _window_of(block["flow_improve_window"],
                                              "bottom.flow_improve_window"),
            "flow_improve_min": _num(block["flow_improve_min"], "bottom.flow_improve_min"),
            "main_net_min": _num(block["main_net_min"], "bottom.main_net_min"),
            "main_net_inclusive": bool(block["main_net_inclusive"]),
            "confirm_high_days_strict": _window_of(block["confirm_high_days_strict"],
                                                   "bottom.confirm_high_days_strict"),
            "confirm_high_days_agile": _window_of(block["confirm_high_days_agile"],
                                                  "bottom.confirm_high_days_agile"),
            "hold_days": _window_of(block["hold_days"], "bottom.hold_days", minimum=1),
        }

    @staticmethod
    def _parse_crisis(raw: Any) -> dict | None:
        block = _sub_block(raw, _CRISIS_KEYS, "crisis")
        if block is None:
            return None
        mode = str(block["atr_mode"] or "").strip().lower()
        if mode not in ATR_MODES:
            raise SystemExit(
                f"[timings] three_stage.crisis.atr_mode={block['atr_mode']!r} 非法，"
                f"只能写 {list(ATR_MODES)}")
        if bool(block["main_net_inclusive"]) not in (True, False):
            raise SystemExit("[timings] three_stage.crisis.main_net_inclusive 必须是 true/false")
        return {
            "window": _window_of(block["window"], "crisis.window", minimum=1),
            "drop_days": _window_of(block["drop_days"], "crisis.drop_days"),
            "drop_max": _num(block["drop_max"], "crisis.drop_max"),
            "atr_window": _window_of(block["atr_window"], "crisis.atr_window"),
            "atr_lag": _window_of(block["atr_lag"], "crisis.atr_lag", minimum=1),
            "atr_expand_min": _num(block["atr_expand_min"], "crisis.atr_expand_min"),
            "atr_mode": mode,
            "dd_window": _window_of(block["dd_window"], "crisis.dd_window"),
            "dd_max": _num(block["dd_max"], "crisis.dd_max"),
            "ma_dist_max": _num(block["ma_dist_max"], "crisis.ma_dist_max"),
            "rsi_window": _window_of(block["rsi_window"], "crisis.rsi_window"),
            "rsi_max": _num(block["rsi_max"], "crisis.rsi_max"),
            "flow_breadth_min": _num(block["flow_breadth_min"], "crisis.flow_breadth_min"),
            "flow_improve_window": _window_of(block["flow_improve_window"],
                                              "crisis.flow_improve_window"),
            "flow_improve_min": _num(block["flow_improve_min"], "crisis.flow_improve_min"),
            "main_net_min": _num(block["main_net_min"], "crisis.main_net_min"),
            "main_net_inclusive": bool(block["main_net_inclusive"]),
            "day_gain_min": _num(block["day_gain_min"], "crisis.day_gain_min"),
            "hold_days": _window_of(block["hold_days"], "crisis.hold_days", minimum=1),
        }

    @staticmethod
    def _parse_top(raw: Any) -> dict | None:
        """顶部退出：`decay`（研报原口径）或 `right_side`（右侧确认）——两组键互斥。"""
        block = _sub_block(raw, _TOP_KEYS, "top")
        if block is None:
            return None
        mode = str(block["mode"] or "").strip().lower()
        if mode not in TOP_MODES:
            raise SystemExit(
                f"[timings] three_stage.top.mode={block['mode']!r} 非法，只能写 {list(TOP_MODES)}"
                "（关闭顶部层请把整个 top 写成 null）")
        decay_keys = ("high_window", "diffusion_high", "decay_window", "decay_max",
                      "flow_weaken_window")
        if mode == "decay":
            if block["diffusion_ma_window"] is not None:
                raise SystemExit(
                    "[timings] three_stage.top: mode=decay 时 diffusion_ma_window 必须写 null"
                    "（它是 right_side 模式的参数）")
            for key in decay_keys:
                if block[key] is None:
                    raise SystemExit(
                        f"[timings] three_stage.top: mode=decay 需要 {key} 非 null"
                        "（right_side 模式下才把这几个写 null）")
            return {
                "mode": "decay",
                "high_window": _window_of(block["high_window"], "top.high_window"),
                "diffusion_high": _num(block["diffusion_high"], "top.diffusion_high"),
                "decay_window": _window_of(block["decay_window"], "top.decay_window"),
                "decay_max": _num(block["decay_max"], "top.decay_max"),
                "flow_weaken_window": _window_of(block["flow_weaken_window"],
                                                 "top.flow_weaken_window"),
                "diffusion_ma_window": None,
                "exit_days": _window_of(block["exit_days"], "top.exit_days", minimum=1),
            }
        for key in decay_keys:
            if block[key] is not None:
                raise SystemExit(
                    f"[timings] three_stage.top: mode=right_side 时 {key} 必须写 null"
                    f"（decay 模式的参数，收到 {block[key]!r}）")
        return {
            "mode": "right_side",
            "high_window": None, "diffusion_high": None, "decay_window": None,
            "decay_max": None, "flow_weaken_window": None,
            "diffusion_ma_window": _window_of(block["diffusion_ma_window"],
                                              "top.diffusion_ma_window"),
            "exit_days": _window_of(block["exit_days"], "top.exit_days", minimum=1),
        }

    @property
    def params(self) -> dict:
        """本档全部参数（子块原样；供日志 / 报告 / 缓存键）。"""
        return {"anchor": dict(self.anchor), "bottom": self.bottom, "crisis": self.crisis,
                "top": self.top, "style_gate": self.style_gate, "default_pos": self.default_pos}

    # ------------------------------------------------------------------ #
    # 描述
    # ------------------------------------------------------------------ #
    def describe(self) -> str:
        """一行可读摘要（日志 / 结果表 / 报告统一用这一处）。"""
        anchor = self.anchor
        if anchor["mode"] == "three":
            anchor_text = (f"三段式：MA{anchor['ma_window']} 三档"
                           f"（>{anchor['mid_dev']:.2%}→{anchor['above_pos']:.0%} /"
                           f">{anchor['exit_dev']:.2%}→{anchor['mid_pos']:.0%} /"
                           f"≤{anchor['exit_dev']:.2%}→{anchor['below_pos']:.0%}）")
        else:
            band = anchor["hysteresis"] or 0.0
            band_text = f" ±{band:.1%} 滞回" if band > 0 else ""
            anchor_text = (f"三段式：MA{anchor['ma_window']}{band_text}"
                           f"（>{anchor['above_pos']:.0%} / ≤{anchor['below_pos']:.0%}）")
        parts = [anchor_text]
        if self.bottom is not None:
            parts.append(f"底部 dd{self.bottom['dd_window']}≤{self.bottom['dd_max']:.0%}"
                         f"+偏离≤{self.bottom['ma_dist_max']:g}+RSI≤{self.bottom['rsi_max']:g}"
                         f"+广度≥{self.bottom['flow_breadth_min']:.0%}"
                         f" → 锁 {self.bottom['hold_days']} 日")
        if self.crisis is not None:
            parts.append(f"危机 dd≤{self.crisis['dd_max']:.0%}"
                         f" → 锁 {self.crisis['hold_days']} 日")
        if self.top is not None:
            if self.top["mode"] == "right_side":
                parts.append(f"顶部 右侧确认 扩散<MA{self.top['diffusion_ma_window']}"
                             f" 且收盘<MA{anchor['ma_window']}"
                             f" → 锁 {self.top['exit_days']} 日")
            else:
                parts.append(f"顶部 扩散≥{self.top['diffusion_high']:.2f} 且"
                             f"{self.top['decay_window']}日跌{abs(self.top['decay_max']):.2f}"
                             f" → 锁 {self.top['exit_days']} 日")
        if self.style_gate is not None:
            parts.append(f"风格开关 {self.style_gate['peer']}"
                         f"（{self.style_gate['gap_window']}日差 MA{self.style_gate['ma_window']}）")
        parts.append(f"缺数据→{self.default_pos:.0%}")
        return " · ".join(parts)

    # ------------------------------------------------------------------ #
    # 信号：0~1 仓位值（未位移）
    # ------------------------------------------------------------------ #
    def score_series(self, ctx: Any) -> pd.Series:
        """仓位值（0~1，index=交易日）：即状态机输出，NaN = 预热不足 / 缺数据。"""
        return self.position_value(ctx)

    def position_value(self, ctx: Any) -> pd.Series:
        """状态机主入口：返回「t 日收盘可得」的仓位值（不位移、不做持有期平滑）。"""
        return self.position_and_state(ctx)[0]

    def position_and_state(self, ctx: Any) -> tuple[pd.Series, pd.Series]:
        """状态机主入口：一次遍历同时给出 **仓位值** 与 **状态记号**（供逐日归因）。

        输出
            ① `value`：0~1 仓位值（未位移，NaN = 预热 / 缺数据）；
            ② `state`：`anchor_above` / `anchor_mid` / `anchor_below` / `bottom_lock` /
               `top_lock`，预热或数据缺失为空串。

        为什么两者同源：归因要回答「这个空仓日是被趋势锚打的还是被顶部锁的」，
        如果分两次遍历算，滞回带的状态记忆可能漂移，`pos` 与 `state` 就不再指向同一个决策。
        """
        days = pd.Index([str(trade_date) for trade_date in ctx.trade_days])
        if not len(days):
            empty = pd.Series(dtype="float64")
            return empty, pd.Series(dtype="object")
        close = pd.Series(ctx.col("close"), dtype="float64").reindex(days)
        _require_coverage(close, "载体收盘价",
                          "python scripts/fetch.py refresh --boards cn_main,cn_gem")

        high = self._optional_col(ctx, "high")
        low = self._optional_col(ctx, "low")

        # ---- 趋势锚 ----
        ma_window = int(self.anchor["ma_window"])
        from timings.config.params import min_periods_of
        ma = close.rolling(ma_window, min_periods=int(min_periods_of(ma_window))).mean()

        # ---- 底部条件（普通 / 危机两套机制各自独立求掩码）----
        normal_arr = np.zeros(len(days), dtype=bool)
        crisis_arr = np.zeros(len(days), dtype=bool)
        hold_normal = 0
        hold_crisis = 0
        if self.bottom is not None:
            normal_mask, hold_normal = self._bottom_mask(ctx, days, close, ma, high)
            normal_arr = normal_mask.to_numpy(dtype=bool)
        if self.crisis is not None:
            crisis_mask, hold_crisis = self._crisis_mask(ctx, days, close, ma, high, low)
            crisis_arr = crisis_mask.to_numpy(dtype=bool)

        # ---- 顶部条件 ----
        top_arr = np.zeros(len(days), dtype=bool)
        exit_top = 0
        if self.top is not None:
            top_mask, exit_top = self._top_mask(ctx, days, close, ma)
            top_arr = top_mask.to_numpy(dtype=bool)

        # ---- 状态机（单遍 O(T)）：锁定期内忽略新信号，谁先触发谁生效 ----
        n = len(days)
        close_arr = close.to_numpy(dtype="float64")
        ma_arr = ma.to_numpy(dtype="float64")
        above_pos = float(self.anchor["above_pos"])
        below_pos = float(self.anchor["below_pos"])
        two_mode = self.anchor["mode"] == "two"
        hysteresis = float(self.anchor["hysteresis"] or 0.0)
        mid_dev = self.anchor["mid_dev"]
        exit_dev = self.anchor["exit_dev"]
        mid_pos = self.anchor["mid_pos"]
        out = np.full(n, np.nan, dtype="float64")
        state = np.full(n, STATE_WARMUP, dtype=object)
        lock_left = 0
        lock_pos = np.nan
        lock_state = STATE_WARMUP
        # 二值模式的锚状态（滞回带「带内保持」要用它）。`None` = 还没建立（预热期或刚脱离锁定）
        anchor_pos: float | None = None
        anchor_state = STATE_WARMUP
        for i in range(n):
            if lock_left > 0:
                out[i] = lock_pos
                state[i] = lock_state
                lock_left -= 1
                continue
            if normal_arr[i] or crisis_arr[i]:
                # 两套底部同日成立时取更长的锁定（危机确认更强）；否则各用各的 hold_days
                if normal_arr[i] and crisis_arr[i]:
                    lock_len = max(hold_normal, hold_crisis)
                elif crisis_arr[i]:
                    lock_len = hold_crisis
                else:
                    lock_len = hold_normal
                lock_left = max(1, int(lock_len)) - 1
                lock_pos = above_pos
                lock_state = STATE_BOTTOM_LOCK
                out[i] = above_pos
                state[i] = STATE_BOTTOM_LOCK
                # 锁定结束后要按「无滞回」重建锚状态，避免把锁定前的陈旧状态带回来
                anchor_pos = None
                continue
            if top_arr[i]:
                lock_left = max(1, int(exit_top)) - 1
                lock_pos = below_pos
                lock_state = STATE_TOP_LOCK
                out[i] = below_pos
                state[i] = STATE_TOP_LOCK
                anchor_pos = None
                continue
            if not (np.isfinite(close_arr[i]) and np.isfinite(ma_arr[i])):
                continue
            dev = close_arr[i] / ma_arr[i] - 1.0
            if two_mode:
                if hysteresis == 0.0:
                    # 与历史口径**逐位等价**：close > MA 即满仓（不做带内保持）
                    anchor_pos = above_pos if close_arr[i] > ma_arr[i] else below_pos
                elif anchor_pos is None:
                    # 刚脱离锁定 / 刚出预热：先按无滞回口径建立状态，之后才按带内保持
                    anchor_pos = above_pos if dev > 0.0 else below_pos
                elif dev > hysteresis:
                    anchor_pos = above_pos
                elif dev < -hysteresis:
                    anchor_pos = below_pos
                anchor_state = STATE_ABOVE if anchor_pos == above_pos else STATE_BELOW
                out[i] = anchor_pos
                state[i] = anchor_state
            else:
                if dev > float(mid_dev):
                    out[i] = above_pos
                    state[i] = STATE_ABOVE
                elif dev > float(exit_dev):
                    out[i] = mid_pos
                    state[i] = STATE_MID
                else:
                    out[i] = below_pos
                    state[i] = STATE_BELOW
        return (pd.Series(out, index=days, dtype="float64"),
                pd.Series(state, index=days, dtype="object"))

    # ------------------------------------------------------------------ #
    # 三层条件（各自返回布尔掩码 + 锁定天数）
    # ------------------------------------------------------------------ #
    def _bottom_mask(self, ctx: Any, days: pd.Index, close: pd.Series,
                     ma: pd.Series, high: pd.Series | None) -> tuple[pd.Series, int]:
        """普通底部：超跌记忆 ∧ 资金承接 ∧ 价格确认。"""
        cfg = self.bottom
        dd = self._drawdown(close, int(cfg["dd_window"]))
        ma_dist = (close / ma - 1.0) * 100.0
        rsi = _rsi(close, int(cfg["rsi_window"]))
        oversold_day = ((dd <= float(cfg["dd_max"]))
                        & (ma_dist <= float(cfg["ma_dist_max"]))
                        & (rsi <= float(cfg["rsi_max"])))
        # 超跌记忆：最近 lookback 日内出现过（含当日）
        memory = oversold_day.astype("float64").rolling(
            int(cfg["lookback"]), min_periods=1).max().fillna(0.0) > 0.0

        flow_breadth = _breadth_series(ctx, days, "flow_breadth")
        main_net = _breadth_series(ctx, days, "main_net_ratio")
        _require_coverage(flow_breadth, "资金流广度 flow_breadth",
                          "python scripts/fetch.py breadth-daily")
        _require_coverage(main_net, "主力净流入率 main_net_ratio",
                          "python scripts/fetch.py breadth-daily")
        improve = flow_breadth - flow_breadth.rolling(
            int(cfg["flow_improve_window"]), min_periods=2).mean().shift(1)
        main_ok = (main_net >= float(cfg["main_net_min"])) if cfg["main_net_inclusive"] \
            else (main_net > float(cfg["main_net_min"]))
        money_gate = ((flow_breadth >= float(cfg["flow_breadth_min"]))
                      & (improve >= float(cfg["flow_improve_min"]))
                      & main_ok)

        confirm = self._confirm_breakout(ctx, days, close, high, cfg)
        mask = (memory & money_gate & confirm).fillna(False)
        return mask.astype(bool), int(cfg["hold_days"])

    def _crisis_mask(self, ctx: Any, days: pd.Index, close: pd.Series, ma: pd.Series,
                     high: pd.Series | None, low: pd.Series | None) -> tuple[pd.Series, int]:
        """危机型底部：极端前置 ∧ 极值超跌 ∧ 资金反转 ∧ 当日强反弹。"""
        cfg = self.crisis
        drop = close / close.shift(int(cfg["drop_days"])) - 1.0
        drop_hit = (drop <= float(cfg["drop_max"]))
        atr = _atr(close, high, low, int(cfg["atr_window"]), str(cfg["atr_mode"]))
        atr_prev = atr.shift(int(cfg["atr_lag"]))
        atr_hit = ((atr / atr_prev - 1.0) >= float(cfg["atr_expand_min"])).fillna(False)
        pre_env = (drop_hit.astype("float64").rolling(
                       int(cfg["window"]), min_periods=1).max().fillna(0.0) > 0.0) \
            & (atr_hit.astype("float64").rolling(
                int(cfg["window"]), min_periods=1).max().fillna(0.0) > 0.0)

        dd = self._drawdown(close, int(cfg["dd_window"]))
        ma_dist = (close / ma - 1.0) * 100.0
        rsi = _rsi(close, int(cfg["rsi_window"]))
        extreme = ((dd <= float(cfg["dd_max"])) & (ma_dist <= float(cfg["ma_dist_max"]))
                   & (rsi <= float(cfg["rsi_max"])))

        flow_breadth = _breadth_series(ctx, days, "flow_breadth")
        main_net = _breadth_series(ctx, days, "main_net_ratio")
        improve = flow_breadth - flow_breadth.rolling(
            int(cfg["flow_improve_window"]), min_periods=2).mean().shift(1)
        main_ok = (main_net >= float(cfg["main_net_min"])) if cfg["main_net_inclusive"] \
            else (main_net > float(cfg["main_net_min"]))
        money_gate = ((flow_breadth >= float(cfg["flow_breadth_min"]))
                      & (improve >= float(cfg["flow_improve_min"]))
                      & main_ok)

        day_gain = (close / close.shift(1) - 1.0) >= float(cfg["day_gain_min"])
        mask = (pre_env & extreme & money_gate & day_gain).fillna(False)
        return mask.astype(bool), int(cfg["hold_days"])

    def _top_mask(self, ctx: Any, days: pd.Index, close: pd.Series,
                  ma: pd.Series) -> tuple[pd.Series, int]:
        """顶部退出：`decay` = 高位前提 ∧ 结构衰减 ∧ 资金恶化；`right_side` = 右侧确认。"""
        cfg = self.top
        diffusion = _breadth_series(ctx, days, "above_ma15")
        _require_coverage(diffusion, "扩散指数 above_ma15",
                          "python scripts/fetch.py breadth-daily")
        if cfg["mode"] == "right_side":
            # 右侧确认：扩散跌破自身均线（广度真的转弱）且收盘跌破趋势锚均线（价格同步走弱）。
            # 与 `decay` 的区别：不用「是否曾达高位」这个前提，因此不会在低位震荡里误触发。
            diff_ma = diffusion.rolling(int(cfg["diffusion_ma_window"]), min_periods=2).mean()
            mask = ((diffusion < diff_ma) & (close < ma)).fillna(False)
            return mask.astype(bool), int(cfg["exit_days"])

        flow_breadth = _breadth_series(ctx, days, "flow_breadth")
        main_net = _breadth_series(ctx, days, "main_net_ratio")
        _require_coverage(flow_breadth, "资金流广度 flow_breadth",
                          "python scripts/fetch.py breadth-daily")
        _require_coverage(main_net, "主力净流入率 main_net_ratio",
                          "python scripts/fetch.py breadth-daily")
        high_premise = diffusion.rolling(int(cfg["high_window"]), min_periods=2).max() \
            >= float(cfg["diffusion_high"])
        # 「5 日内回落」= 当日 − 前 decay_window 日均值（不含当日）
        prev_mean = diffusion.rolling(int(cfg["decay_window"]), min_periods=2).mean().shift(1)
        decay = (diffusion - prev_mean) <= float(cfg["decay_max"])
        weaken_window = int(cfg["flow_weaken_window"])
        fb_mean = flow_breadth.rolling(weaken_window, min_periods=2).mean()
        mn_mean = main_net.rolling(weaken_window, min_periods=2).mean()
        flow_worsen = ((fb_mean - fb_mean.shift(1)) < 0) | ((mn_mean - mn_mean.shift(1)) < 0)
        mask = (high_premise & decay & flow_worsen).fillna(False)
        return mask.astype(bool), int(cfg["exit_days"])

    # ------------------------------------------------------------------ #
    # 指标小件
    # ------------------------------------------------------------------ #
    @staticmethod
    def _drawdown(close: pd.Series, window: int) -> pd.Series:
        """`window` 日回撤：`close / rolling_max(window) − 1`（≤ 0）。"""
        peak = close.rolling(int(window), min_periods=max(2, int(window) // 2)).max()
        return close / peak.where(peak > 0) - 1.0

    def _style_strict(self, ctx: Any, days: pd.Index, close: pd.Series) -> pd.Series:
        """风格开关：`大盘相对小盘 gap_window 日收益差的 MA(...) > 0` → True（用严格 5 日高）。

        `style_gate: null` → 恒 True（不开风格过滤，固定用研报基准的 5 日高）。
        """
        if self.style_gate is None:
            return pd.Series(True, index=days)
        gap_window = int(self.style_gate["gap_window"])
        peer_close = ctx.index_close(str(self.style_gate["peer"])).reindex(days)
        _require_coverage(peer_close, f"大端指数 {self.style_gate['peer']} 收盘价",
                          "python scripts/fetch.py refresh --boards cn_main,cn_gem")
        peer_ret = peer_close / peer_close.shift(gap_window) - 1.0
        self_ret = close / close.shift(gap_window) - 1.0
        gap = peer_ret - self_ret                  # 大盘 − 小盘（研报 p21「大盘相对小盘」）
        gap_ma = gap.rolling(int(self.style_gate["ma_window"]), min_periods=2).mean()
        return (gap_ma > 0).fillna(True)

    def _confirm_breakout(self, ctx: Any, days: pd.Index, close: pd.Series,
                          high: pd.Series | None, cfg: Mapping[str, Any]) -> pd.Series:
        """价格确认：收盘价 > 前 N 日最高价（N 由风格开关在 strict / agile 间切换）。"""
        strict = self._style_strict(ctx, days, close)
        n_strict = int(cfg["confirm_high_days_strict"])
        n_agile = int(cfg["confirm_high_days_agile"])
        price = high if high is not None else close
        if high is None:
            print("[timings] ⚠️ three_stage: 载体没有 high 列，价格确认退化为「前 N 日收盘最高」"
                  "（口径更粗；要严格口径请换带 OHLCV 的载体）", flush=True)
        n_max = max(n_strict, n_agile)
        prev_high = price.rolling(n_max, min_periods=n_max).max().shift(1)
        prev_high_strict = price.rolling(n_strict, min_periods=n_strict).max().shift(1)
        prev_high_agile = price.rolling(n_agile, min_periods=n_agile).max().shift(1)
        threshold = pd.Series(
            np.where(strict.to_numpy(dtype=bool), prev_high_strict.to_numpy(dtype="float64"),
                     prev_high_agile.to_numpy(dtype="float64")),
            index=days, dtype="float64")
        return (close > threshold).fillna(False)

    @staticmethod
    def _optional_col(ctx: Any, name: str) -> pd.Series | None:
        """可选量价列：缺失返回 None（不报错；调用方决定降级口径并告警）。"""
        try:
            return pd.Series(ctx.col(name), dtype="float64")
        except SystemExit:
            return None

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    def position_series(self, ctx: Any) -> dict:
        """仓位序列 `{YYYYMMDD: 0~1}`：状态机值 → **唯一位移** `positions_from_series`。"""
        from timings.s5_composite.signals import positions_from_series

        return positions_from_series(self.position_value(ctx), self.default_pos, ctx.trade_days)


class ThreeStageTiming(TimingStrategy):
    """`signal: three_stage` 的**独立择时档**（与 `dual_ma` 同级，不继承多因子档）。

    职责
    ----
    ① `fit()`：把配置参数校验成 `ThreeStageSignal`（无可学参数，直接返回自身）；
    ② `inference()`：用它在**测试段 / 线上**出总仓位序列（`Timing`，已 `shift(1)`）。

    明确不做什么
        不看因子池、不做分位、不跑七步筛选、不二次 `shift(1)`、不给任何阈值缺省。
    """

    name = "three_stage"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (1, "build", "按配置建三段式信号（趋势锚 / 底部 / 危机 / 顶部 / 风格开关）"),
        (2, "position", "状态机给仓位（锁定期忽略新信号；末位 shift(1)）"),
    )

    def __init__(self, config: Any, params: Any, folder: Any = None) -> None:
        super().__init__(config, params, folder)
        self._signal: ThreeStageSignal | None = None

    @property
    def params(self) -> Any:
        """本档参数（六子块只读副本）。"""
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "ThreeStageTiming":
        """按本组参数建出信号对象（无可学内容 → 直接返回自身）。"""
        self._signal = ThreeStageSignal(**dict(self._params or {}))
        return self

    def inference(self, sample: Any, view: Any) -> Any:
        """已拟合的信号对象出总仓位序列（`Timing`，位移已在 `position_series` 内做）。"""
        if self._signal is None:
            raise RuntimeError("[ThreeStageTiming] 先 fit()：信号对象还没建出来")
        return _to_timing(self._signal.position_series(sample), sample)

    def __str__(self) -> str:
        """一行可读摘要：档名 · 实验目录 · 参数块数。"""
        built = "" if self._signal is None else self._signal.describe()
        return f"three_stage·{self.label or '-'}·{len(self._params or {})} 个参数块 {built}".strip()


__all__ = ["ATR_MODES", "MIN_DATA_COVERAGE", "ThreeStageSignal", "ThreeStageTiming"]
