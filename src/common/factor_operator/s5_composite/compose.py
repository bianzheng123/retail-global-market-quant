# -*- coding: utf-8 -*-
"""common.factor_operator.s5_composite.compose：**加权合成 + IC 族定权**的唯一实现（中立层）。

三个入口，口径差异全部显式：

* `normalize_weights(w)`：`Σ|w|=1` 归一（两域所有定权方案的收尾，逐字同一份）；
* `ic_style_weights(...)`：`w_i = sign(IC_i)·|ICIR_i| / (1 + λ·T_i)`——选股 `ic_net`
  （λ>0 按换手惩罚，λ=0 即纯 |ICIR| 比例加权）使用；
* `weighted_composite(...)`：加权合成，`mode` 分派两种**不可互换**的形态（选股流式 / 择时矩阵）。

自检：`python test/common/factor_operator/test_compose.py`
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

#: 合成形态（`stream` = 选股面板流式累加；`axis` = 择时分位矩阵行求和）
COMPOSITE_MODES = ("stream", "axis")

#: 负权重语义（`signed` = 直接乘负数；`flip` = 分位翻成 1−x）
NEG_WEIGHT_MODES = ("signed", "flip")

#: 形态 → 唯一允许的负权重语义（混用会静默改读数，所以直接拒）
_MODE_NEG = {"stream": "signed", "axis": "flip"}


def normalize_weights(weight_map: Mapping) -> dict:
    """按 `Σ|w|` 归一（保留符号）；全 0 → 原样返回全 0（由调用方决定是否退等权）。"""
    total = sum(abs(float(weight_value)) for weight_value in weight_map.values())
    if total <= 0:
        return {key_name: 0.0 for key_name in weight_map}
    return {key_name: float(weight_value) / total for key_name, weight_value in weight_map.items()}


def ic_style_weights(ids: Sequence[str],
                     icir: Mapping, sign_of: Any, *,
                     turnover: Optional[Mapping] = None,
                     lam: float = 0.0,
                     fallback_equal: bool = False) -> dict:
    """`w_i = sign_i · |ICIR_i| / (1 + λ·T_i)`，收尾 `Σ|w| = 1`。

    参数
    ----
    ids : 入选因子（顺序即输出 dict 顺序）
    icir : `{fid: float|None}`，训练段 ICIR；缺失 / 非有限 → **该因子权重 0**（两域一致）
    sign_of : `callable(fid) -> float`，返回 `+1` / `-1` / `0`（`0` = 该因子权重清零）。
        **符号策略必须由调用方注入**，因为两域在边界上不同：
        · 选股 `ic_net`：`1.0 if ic_mean > 0 else -1.0`（IC 恰为 0 → **-1**；
          IC 为 NaN 时同样落到 -1，仍按 |ICIR| 配权）
        · 择时侧（当前无调用方，保留语义供扩展）：`0`（IC 缺失，权重量零）／`1.0 if IC >= 0 else -1.0`
          （IC 恰为 0 → **+1**）
    turnover : `{fid: 日均换手}`，λ>0 时用于惩罚（选股 `ic_net` 用；择时不传）
    lam : 换手惩罚系数。**λ=0 时退化为纯 `sign·|ICIR|` 比例加权**（选股 `ic_net` 的
        docstring 把「λ=0 = 纯比例加权」当一致性自检）
    fallback_equal : 全部权重为 0 时是否退等权。择时原实现会退等权（历史 `ic_weighted`
        的兜底），选股**不退**（保持 0，由上层判断）——这个差异必须显式传，不能默认。

    **换手缺失时不做静默兜底**：`λ>0` 的缺记录检查由调用方（选股）在自己域内抛
    `SystemExit` 并给修复指引，本层不吞掉这个语义。
    """
    turn = dict(turnover or {})
    lam = float(lam)
    raw = {}
    for factor_id in [str(factor_id) for factor_id in ids]:
        sign_value = icir.get(factor_id)
        try:
            sf = float(sign_value)
        except (TypeError, ValueError):
            sf = float("nan")
        if not np.isfinite(sf):
            raw[factor_id] = 0.0
            continue
        sign = float(sign_of(factor_id))
        if not np.isfinite(sign) or sign == 0.0:
            raw[factor_id] = 0.0
            continue
        denom = 1.0 + lam * float(turn.get(factor_id) or 0.0)
        raw[factor_id] = sign * abs(sf) / denom
    out = normalize_weights(raw)
    if fallback_equal and all(abs(weight_value) <= 1e-12 for weight_value in out.values()):
        return normalize_weights({factor_id: 1.0 for factor_id in raw})
    return out


def weighted_composite(values: Any, weights: Any=None, *, mode: str = "stream",
                       missing: str = "renormalize",
                       neg_weight: Optional[str] = None) -> Any:
    """加权合成唯一入口（`mode` 分派两种形态，详见模块 docstring 的对照表）。

    `mode="stream"`（**选股**）：`values` = `(z_panel, w)` 的可迭代（生成器即可，逐项累加，
        内存 O(1) 个面板），返回 DataFrame。负权重按 `signed`（直接乘负数）。
        `missing="renormalize"`：`Σ(w·z)/Σ|w|`，分母只累加 z 非缺失的因子（该股票按其余
        有效因子重新归一）；`missing="zero"`：`Σ(w·z)`，缺失按 0 参与。
    `mode="axis"`（**择时**）：`values` = `DataFrame`（index=交易日、columns=实例），
        `weights` = `{label: w}`，返回 Series。负权重按 `flip`（该因子分位翻成 `1−pct`，
        权重取绝对值），合成值恒在 `[0,1]`；当日全部缺数 → NaN（由 `default_pos` 兜底）。

    两种形态的**负权重语义与求和路径都不同**，所以 `neg_weight` 只能是 `_MODE_NEG[mode]`：
    传错当场 `ValueError`，不允许「看起来能跑但口径错了」。
    """
    if mode not in COMPOSITE_MODES:
        raise ValueError(f"[compose] mode 只支持 {COMPOSITE_MODES}，收到 {mode!r}")
    neg = _MODE_NEG[mode] if neg_weight is None else str(neg_weight)
    if neg not in NEG_WEIGHT_MODES:
        raise ValueError(f"[compose] neg_weight 只支持 {NEG_WEIGHT_MODES}，收到 {neg!r}")
    if neg != _MODE_NEG[mode]:
        raise ValueError(
            f"[compose] mode={mode!r} 只对应负权重语义 {_MODE_NEG[mode]!r}，收到 {neg!r}："
            "选股是「乘负数」（合成值可跌破 0），择时是「翻分位」（仓位值必须在 0~1），两者不可互换")

    if mode == "axis":
        return _composite_axis(values, weights)
    return _composite_stream(values, missing=missing)


def _composite_stream(pairs: Any, *, missing: str = "renormalize") -> Any:
    """选股口径：流式累加（逐字搬自 `multifactor.s5_composite.scoring.composite_score`）。"""
    if missing not in ("renormalize", "zero"):
        raise ValueError(f"[compose] 未知 missing 口径 {missing!r}（应为 renormalize / zero）")
    numerator = None
    den = None
    for z, weight_map in pairs:
        weight_map = float(weight_map)
        if weight_map == 0.0 or z is None:
            continue
        contrib = z.astype("float64") * weight_map
        if missing == "zero":
            contrib = contrib.fillna(0.0)
        if numerator is None:
            numerator = contrib
            den = (z.notna().astype("float64") * abs(weight_map)) if missing != "zero" else None
        else:
            numerator = numerator.add(contrib, fill_value=0.0)
            if missing != "zero":
                den = den.add(z.notna().astype("float64") * abs(weight_map), fill_value=0.0)
    if numerator is None:
        raise ValueError("[compose] 全部因子权重为 0，无法合成打分")
    if missing == "zero":
        return numerator
    return numerator.div(den.replace(0.0, np.nan))


def _composite_axis(matrix: Any, weights: Any) -> Any:
    """择时口径：矩阵行求和 + 负权重翻分位（逐字搬自 `timings.s5_composite.signals.combine_scores`）。"""
    if matrix is None or matrix.empty or not len(weights):
        return pd.Series(np.nan, index=pd.Index([] if matrix is None else matrix.index),
                         dtype="float64")
    cols = [combo_item for combo_item in matrix.columns if combo_item in weights]
    if not cols:
        return pd.Series(np.nan, index=matrix.index, dtype="float64")
    mat = matrix[cols].astype("float64")
    weight_map = {combo_item: float(weights[combo_item]) for combo_item in cols}
    # 负权重 → 该因子分位翻转（1−pct），权重取绝对值；正权重原样
    flipped = mat.copy()
    neg = [combo_item for combo_item in cols if weight_map[combo_item] < 0]
    if neg:
        flipped[neg] = 1.0 - flipped[neg]
    mag = pd.Series({combo_item: abs(weight_map[combo_item]) for combo_item in cols}, dtype="float64")
    valid = flipped.notna()
    numerator = flipped.fillna(0.0).mul(mag, axis=1).sum(axis=1)
    den = valid.astype("float64").mul(mag, axis=1).sum(axis=1)
    return (numerator / den.where(den.abs() > 1e-12)).astype("float64")


__all__ = [
    "COMPOSITE_MODES", "NEG_WEIGHT_MODES",
    "normalize_weights", "ic_style_weights", "weighted_composite",
]
