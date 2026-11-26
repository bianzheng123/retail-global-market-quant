# -*- coding: utf-8 -*-
"""timings/registry：**择时策略唯一登记表**（配置键 → 包装类 / 实现类）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/registry.py

## 为什么需要一张表

2026-11-19 之前是两张表并存：`timing_spec.SIGNALS`（配置键 → 包装类路径，供
`TimingItemSpec.resolve()` 用）与 `s5_composite/signals.py::SIGNAL_REGISTRY`
（配置键 → 实现类，供 `build_signal()` 用）。加一档要改两处，漏一处就变成
「配置校验通过但运行报错」。现在合成本文件一张表，两处消费同一份数据。

## 表里只放字符串（数据，不是 import 边）

隔离要求是「共享层不得 import 策略层」，而本表既被共享层（`signals.build_signal`）读，
又指向策略层（`timings.strategies.*`）。因此**表内全部是字符串路径，零 import**：
真正加载由 `importlib` 在调用期（`wrapper_class()` / `impl_class()`）完成。
`scripts/smoke.py` 的策略隔离校验按 AST 判断 import 边，字符串不会命中，无需白名单。

## 五个键 + 一个「不择时」条目

| 配置键 | 包装类（`TimingStrategy`，策略层） | 实现类（`position_series`） |
|---|---|---|
| `composite` | `timings.strategies.multifactor:MultifactorTiming` | `timings.s5_composite.signals:CompositeTiming` |
| `expr` | `timings.strategies.simple:RulesTiming` | `timings.s5_composite.signals:ExprSignal` |
| `levels` | `timings.strategies.simple:LevelsTiming` | `timings.s5_composite.signals:LevelsTiming` |
| `dual_ma` | `timings.strategies.simple:DualMaTiming` | `timings.s5_composite.signals:DualMaTiming` |
| `three_stage` | `timings.strategies.three_stage:ThreeStageTiming` | `timings.strategies.three_stage:ThreeStageSignal` |

`none`（满仓对照）**不进 `SIGNAL_REGISTRY`**：`tuple(SIGNAL_REGISTRY)` 是模板
`strategy_timings.items[].signal` 的枚举来源，把 `none` 加进去会让模板多出一个非法取值。
它只作为 `DISABLED` 条目供 `TimingItemSpec.resolve()` 在 `enabled: false` /
`signal: null` / `signal: none` 时兜底。
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Iterator, Mapping


def _load(path: str) -> type:
    """`"模块路径:类名"` → 类对象（惰性 import；路径写错立即报错，不静默兜底）。"""
    module_path, _, class_name = str(path).partition(":")
    if not module_path or not class_name:
        raise SystemExit(f"[timings] 注册表条目路径非法 {path!r}，应写成 `模块:类名`")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


@dataclass(frozen=True, slots=True)
class StrategyEntry:
    """一档可配置择时：配置键 + 包装类定位 + 实现类定位。

    * `key`：配置 `strategy_timings.items[].signal` 的取值；
    * `package` / `wrapper`：`TimingStrategy` 契约适配类的包与类名（策略层）；
    * `impl`：`position_series` 实现类的 `模块:类名`（共享信号层，或策略层内自带实现）。
      `none` 无实现类（满仓对照零算法），写空串。
    """

    key: str
    package: str
    wrapper: str
    impl: str = ""

    @property
    def wrapper_path(self) -> str:
        """包装类的 `模块:类名`。"""
        return f"{self.package}:{self.wrapper}"

    def wrapper_class(self) -> type:
        """加载 `TimingStrategy` 包装类（配置解析用）。"""
        return _load(self.wrapper_path)

    def impl_class(self) -> type:
        """加载信号实现类（`build_signal` 用）；无实现类时明确报错。"""
        if not self.impl:
            raise SystemExit(f"[timings] 档 {self.key!r} 没有信号实现类（只作不择时兜底）")
        return _load(self.impl)


#: 五档真信号（顺序 = 报错信息里的候选顺序）
ENTRIES: tuple[StrategyEntry, ...] = (
    StrategyEntry("composite", "timings.strategies.multifactor", "MultifactorTiming",
                  "timings.s5_composite.signals:CompositeTiming"),
    StrategyEntry("expr", "timings.strategies.simple", "RulesTiming",
                  "timings.s5_composite.signals:ExprSignal"),
    StrategyEntry("levels", "timings.strategies.simple", "LevelsTiming",
                  "timings.s5_composite.signals:LevelsTiming"),
    StrategyEntry("dual_ma", "timings.strategies.simple", "DualMaTiming",
                  "timings.s5_composite.signals:DualMaTiming"),
    StrategyEntry("three_stage", "timings.strategies.three_stage", "ThreeStageTiming",
                  "timings.strategies.three_stage:ThreeStageSignal"),
)

#: 不择时（满仓对照）：`enabled: false` / `signal: null` / `signal: none` 的兜底档
DISABLED: StrategyEntry = StrategyEntry("none", "timings.strategies.simple", "NoTiming")

#: 合法信号键（不含 `none`；模板枚举与报错文案都读它）
KEYS: tuple[str, ...] = tuple(entry.key for entry in ENTRIES)

_BY_KEY: dict[str, StrategyEntry] = {entry.key: entry for entry in ENTRIES}


def entry_of(key: str) -> StrategyEntry:
    """配置键 → 条目；未知键硬失败并列出可用键（不静默兜底成满仓）。"""
    name = str(key or "").strip()
    entry = _BY_KEY.get(name)
    if entry is None:
        raise SystemExit(
            f"[timings] 未知择时信号 {name!r}；可选 {sorted(KEYS)}"
            "（不择时写 enabled: false 或 signal: null）")
    return entry


def strategy_class(key: str) -> type:
    """配置键 → `TimingStrategy` 包装类（惰性 import）。"""
    return entry_of(key).wrapper_class()


class _SignalRegistry(Mapping[str, type]):
    """只读惰性映射：配置键 → 信号实现类（`build_signal` 与模板反射的消费面）。

    `Mapping` 已提供 `get` / `keys` / `items` / `values` / `__contains__`；
    这里只实现 `__getitem__` / `__iter__` / `__len__`，取值时才 import 目标类。
    `__getitem__` 按映射协议抛 `KeyError`（未知键的**友好报错**由 `entry_of` 给，
    调用方要的是「未知即 None」还是「未知即报错」各自决定）。
    """

    def __getitem__(self, key: str) -> type:
        entry = _BY_KEY.get(str(key))
        if entry is None:
            raise KeyError(key)
        return entry.impl_class()

    def __iter__(self) -> Iterator[str]:
        return iter(KEYS)

    def __len__(self) -> int:
        return len(KEYS)


#: 配置键 → 信号实现类（**不含 `none`**；迭代顺序 = `KEYS`）
SIGNAL_REGISTRY: Mapping[str, type] = _SignalRegistry()


__all__ = [
    "DISABLED", "ENTRIES", "KEYS", "SIGNAL_REGISTRY", "StrategyEntry",
    "entry_of", "strategy_class",
]
