# -*- coding: utf-8 -*-
"""timings/timing_spec：**择时配置块 + 解析即分派**（`strategy_timings`）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/timing_spec.py

`resolve()` 是**配置键 → 策略对象的解析处**；映射数据只在 `timings/registry.py` 写一次。

| 配置 `signal` | 对象 | 策略目录 |
|---|---|---|
| `null` / `none` / `enabled: false` | `NoTiming` | `timings/strategies/simple/` |
| `composite` | `MultifactorTiming` | `timings/strategies/multifactor/` |
| `levels` | `LevelsTiming` | `timings/strategies/simple/` |
| `dual_ma` | `DualMaTiming` | `timings/strategies/simple/` |
| `expr` | `RulesTiming` | `timings/strategies/simple/`（受限表达式：`vars` 原语 + `derived` + `expr`，见 `timings/expr/`） |
| `three_stage` | `ThreeStageTiming` | `timings/strategies/three_stage/`（**独立**：不进因子池/分位/七步筛选） |

本模块只负责「怎么读配置、怎么把参数递给对象」；别处不得再按 `signal` 分支造对象。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Mapping, Optional

from common.error.errors import ConfigError
from common.util.spec_base import SpecBlock
from timings import registry
from timings.timing_signal import TimingStrategy

def convert_timings(value: Any) -> Any:
    """`strategy_timings.items` 转换器：列表 → 具名档位元组；`auto` / null 原样透传。"""
    if isinstance(value, (list, tuple)):
        return tuple(TimingItemSpec.from_mapping(mapping_item) if isinstance(mapping_item, Mapping) else mapping_item
                     for mapping_item in value)
    return value


@dataclass(frozen=True)
class TimingItemSpec(SpecBlock):
    """`strategy_timings.items[i]`：**一档择时**（信号 + 参数 + 基准）。

    职责
    ----
    ① 声明这一档用哪个信号（`signal`）、参数（`params`，写数组 = 展开调参）、绑哪条指数（`bench`）；
    ② `resolve()`：按 `signal` 造出对应 `TimingStrategy`（**解析即分派**，不做别的判断）。

    输入输出
        `enabled: false` 或 `signal: null` → `NoTiming`（满仓对照）；
        `resolve(factors, folder)` → 一个 `TimingStrategy` 对象。

    谁调用它
        `StrategyTimingsSpec.resolve()`（逐档）、`TimingManager.train()`。

    明确不做什么
        不装配数据、不拟合、不回测、不动 `shift(1)`（每档 `inference()` 尾部唯一一次）。
    """

    enabled: Annotated[bool | None, "档位开关"] = None
    signal: Annotated[str | None,
                      "分派键：composite / levels / dual_ma / three_stage / expr / null"
                      "（null 或 enabled:false = 不择时）"] = None
    params: Annotated[Mapping[str, Any] | None,
                      "信号参数容器（逐信号不同；写数组=展开调参）"] = None
    bench: Annotated[str | None,
                     "择时基准（hs300 / zz500 / zz1000 / zz2000 / 自建指数名）；缺省跟 backtest.timing_bench"] = None

    def resolve(self, factors: Any = None, folder: Any = None) -> TimingStrategy:
        """按 `signal` 造出一个择时策略对象（`enabled: false` / `null` → `NoTiming`）。

        输入：`factors` = 因子库（因子合成档用；其余档忽略）；`folder` = 实验目录。
        输出：`TimingStrategy` 实例。
        禁止：未登记的 `signal` 静默兜底（会变成「配错信号却跑出满仓」）。
        """
        enabled = self.enabled
        if isinstance(enabled, (list, tuple)):
            enabled = bool(enabled[0]) if enabled else True
        signal = self.signal
        if isinstance(signal, (list, tuple)):
            signal = signal[0] if signal else None
        key = str(signal or "").strip().lower()
        params: dict[str, Any] = dict(self.params or {})

        if enabled is False or key in ("", "none", "null"):
            disabled = registry.DISABLED.wrapper_class()
            return disabled(config=self, params={"signal": "none"}, folder=folder)

        if key not in registry.KEYS:
            raise ConfigError(
                f"[timings] 未知择时信号 {signal!r}；可选 {sorted(registry.KEYS)}"
                "（不择时写 enabled: false 或 signal: null）")
        try:
            wrapper = registry.strategy_class(key)
        except ImportError as exc:                        # noqa: BLE001 该档尚未落地时明确报错
            raise ConfigError(
                f"[timings] 择时档 {key!r} 的实现尚未落地：{exc}（见 timings/registry.py）") from exc
        if "bench" in params or not self.bench:
            return wrapper(config=self, params=params, folder=folder)
        params = {**params, "bench": self.bench}
        return wrapper(config=self, params=params, folder=folder)


@dataclass(frozen=True)
class StrategyTimingsSpec(SpecBlock):
    """`strategy_timings`：**择时研究的顶层块**（档位列表）。

    职责
    ----
    ① 装一档或多档择时方案；多档 = 训练期候选组（也可混档横向比），定稿后只留一档；
    ② `resolve()`：逐档解析成一个 `TimingStrategy` 对象，返回元组（顺序同 `items`）。

    输入输出
        `items` 非空；不择时就写 `- {enabled: false}`；
        `resolve(factors, folder)` → `tuple[TimingStrategy, ...]`，**解析产物是对象不是名字**。

    谁调用它
        `TrainSpec.strategy_timings`；`TimingManager.train()`；线上 `Inference`（只解析定稿那一档）。

    明确不做什么
        不装配数据、不回测、不定档、不写报告；不判单档 / 多档（`grid_detect.is_grid`）；
        不自己做分派判断（一律委托 `TimingItemSpec.resolve()`）。
    """

    items: Annotated[tuple[TimingItemSpec, ...] | None,
                     "择时档位列表；档内 enabled/signal/params/bench"] = None

    _CONVERTERS: ClassVar[Mapping[str, Any]] = {"items": convert_timings}

    def resolve(self, factors: Any = None,
                folder: Any = None) -> tuple[TimingStrategy, ...]:
        """逐档调 `TimingItemSpec.resolve()`：一档一个对象，允许混档。

        `items` 为空即报错——「没配择时」与「配了不择时（`enabled: false`）」是两件事，
        前者是配置错误，必须显式写一档。
        """
        items = tuple(self.items or ())
        if not items:
            raise ConfigError(
                "[timings] strategy_timings.items 为空：不择时也要显式写一档 `- {enabled: false}`")
        return tuple(item.resolve(factors=factors, folder=folder) for item in items)


__all__ = ["StrategyTimingsSpec", "TimingItemSpec"]
