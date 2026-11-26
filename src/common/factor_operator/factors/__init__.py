# -*- coding: utf-8 -*-
"""common.factor_operator.factors：**双形态因子的公式唯一实现**（中立层）。

「双形态」= 同一 id 既要能被选股侧按 T×N 面板算（截面），也要能被择时侧按 T×1 序列算
（时序）。这里的每个函数都只依赖 pandas 的**列内算子**（rolling / ewm / shift / 逐元素比较），
因此输入 `Series` 与 `DataFrame` 结果一致——面板取某一列 ≡ 该列单独计算，逐位相等。

## 边界（为什么阈值不进本层）

* 本层**不读配置**：`min_periods` / `annualize` / `band` / `cap` 一律由调用方显式传入；
  选股侧传 `window`（整窗口，与声明口径一致），择时侧传
  `timings.config.params.min_periods_of(window)`（ratio/floor 真身在 `config/timings/gates.yaml`）。
* 本层**不认识业务线**：不 import `equity_selection` / `timings` / `data`，只 import pandas、numpy。
* 本层**不做时间位移**：一律 `value[t]` 只用 t 日及之前的数据；防前视的位置在调用方（与
  `timings/factors/*` 的既有契约一致）。

## 注册表

`FORMULAS: dict[str, Callable]` 给出 `id → 纯函数`，键集必须与
`config/factor_library/**` 里带 `timing` 块（或带 `equity_selection` 块）的双形态因子一致，
由 `scripts/check_factor_library.py` 双向校验。新增双形态因子时：
① 在此登记公式；② 选股声明 `FormulaRef` 指向它；③ 择时 `@register` 薄封装转调它；
④ 配置里两侧块都写非 null。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping

import numpy as np
import pandas as pd

from common.factor_operator.factors import momentum as _momentum
from common.factor_operator.factors import position as _position
from common.factor_operator.factors import trend as _trend
from common.factor_operator.factors import volatility as _volatility
from common.factor_operator.factors import volume as _volume

#: 双形态因子 id → 纯函数（参数与 `@register(params=...)` 同名）
FORMULAS: Dict[str, Callable[..., Any]] = {
    # ---- 趋势 ----
    "dmi": _trend.dmi,
    "channel_breakout": _trend.channel_breakout,
    "ma_abs": _trend.ma_abs,
    # ---- 动量振荡 ----
    "kdj": _momentum.kdj,
    "williams_r": _momentum.williams_r,
    # ---- 波动率 ----
    "boll_width": _volatility.boll_width,
    "vol_abs": _volatility.vol_abs,
    # ---- 位置回撤 ----
    "range_pos": _position.range_pos,
    "drawdown": _position.drawdown,
    "nav_dd": _position.nav_dd,
    # ---- 量能资金 ----
    "obv": _volume.obv,
    "mfi": _volume.mfi,
    "pv_corr": _volume.pv_corr,
}


def ids() -> list[str]:
    """全部已下沉的双形态因子 id（升序）。"""
    return sorted(FORMULAS)


def get(fid: str) -> Callable[..., Any]:
    """取公式；未下沉的 id 直接报错并给出可选清单。"""
    key = str(fid)
    func = FORMULAS.get(key)
    if func is None:
        raise SystemExit(
            f"[dual-form] 因子 {fid!r} 的公式未下沉到 common/factor_operator/factors"
            f"（已下沉 {len(FORMULAS)} 个：{ids()}）。\n"
            f"  双形态因子必须在此登记唯一实现，选股/择时两侧只做薄封装。")
    return func


def compute(fid: str, ctx: Mapping[str, Any], **params: Any) -> Any:
    """按 id 计算：`ctx` 至少要含该因子需要的列（缺失即 KeyError，不静默补）。"""
    return get(fid)(ctx, **params)


def has(fid: str) -> bool:
    return str(fid) in FORMULAS


__all__ = ["FORMULAS", "compute", "get", "has", "ids"]
