# -*- coding: utf-8 -*-
"""timings.strategies.simple：四档简单择时策略（`none` / `levels` / `dual_ma` / `rules`）。

各档实现独立（`none.py` / `levels.py` / `dual_ma.py` / `rules.py`），**彼此零 import**；
`timings.registry` 的 `ENTRIES` / `DISABLED` 以字符串表指向本包类名，共享层不 import 本包。
"""
from __future__ import annotations

from timings.strategies.simple.dual_ma import DualMaTiming
from timings.strategies.simple.levels import LevelsTiming
from timings.strategies.simple.none import NoTiming
from timings.strategies.simple.rules import RulesTiming

__all__ = ["DualMaTiming", "LevelsTiming", "NoTiming", "RulesTiming"]
