# -*- coding: utf-8 -*-
"""timings.weights：**多因子择时的权重学习**（等权 / 固定 / 最大化组合 ICIR）。

**库模块**（无可执行入口）：被 `timings.signals.CompositeTiming`（运行期注入）与
`timings/s6_backtest/scan.py`（折内学习）import。`src/timings/` 已纳入 smoke 锚点扫描域（runner/report 带锚点，其余按相对路径跳过），
改这里必须人工同步 `docs/02_开发infra/模块_策略框架与择时.md` 的择时框架小节。

## 三档口径（2026-11-19 定稿）

| scheme | 权重 | 说明 |
|---|---|---|
| `equal` | 配置里的 `weight`（缺省 1.0），不做任何估计、不按 IC 翻向 | 等权基线；方向由因子 `direction` 在 `compute()` 统一，此处再翻会双重定向 |
| `fixed` | 配置里每个因子的 `weight` | 先验规则（固定清单 + 极端分档），不做估计 |
| `max_icir` | `w ∝ Σ̂⁻¹μ`（IC 序列协方差 + LW 收缩） | **最大化组合 ICIR**，与选股侧同名同口径；方向由 Σ̂⁻¹μ 自带，`Σ|w|=1` |

**`fwd` 用的是「执行口径」而不是因子自己的 predict_days**（2026-11-05 明确）：权重是给
**日频仓位**用的，`y` 必须回答「未来一个执行周期收益多少」；筛选阶段用因子 predict_days
（月频宏观看未来 20 日）是为了判「这个信号本身有没有信息」，两者目的不同，不能混。

**ICIR 的算法**：`timings.evaluate.ic_series`（滚动 IC）在训练窗内取 `均值 / 标准差`，
不是「日 IC 序列的 t 值」——滚动窗口让相邻 IC 互相关，t 值会虚高。

## 防前视（硬契约）

* 所有权重**只在训练窗上学**，且训练窗尾部先截掉 `rebalance_days` 个交易日
  （未来收益不能跨进测试窗）；
* 学到的权重由编排层（`timings/s6_backtest/scan.py`）**注入** `CompositeTiming(weights=...)`，
  信号类内部不碰「未来收益」，因此线上推理（只装配 close、没有训练窗）不会误用；
* 退化行为明确：样本不足 / 回归奇异 / 系数全 0 → **退回等权并打印告警**，
  绝不静默产出「全 0 权重 = 永远 NaN 仓位」。
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common.factor_operator.s5_composite.compose import normalize_weights
from common.factor_operator.s5_composite.ic_cov import max_icir_weights

#: 权重口径的取值域（写进 `strategy_timings.items[i].params.weight_scheme`，可写数组 = 网格）
#: `fixed`（2026-11-05）= 直接读配置里每个因子的 `weight`，不做任何估计；
#: 用于「固定因子清单 + 极端分档阈值」这类**先验规则**（见 `timings.yaml` 的 `params.factors`）。
WEIGHT_SCHEMES = ("equal", "fixed", "max_icir")


def _normalize(w: Mapping[str, float]) -> Dict[str, float]:
    """按 `Σ|w|` 归一（保留符号）；全 0 → 原样返回（由调用方决定是否退等权）。

    实现在 `common.factor_operator.s5_composite.compose.normalize_weights`
    （选股同一份，逐字相同）；本函数保留原名供域内调用。
    """
    return normalize_weights(w)


def equal(keys: Sequence[str], base: Optional[Mapping[str, float]] = None,
          ic: Optional[Mapping[str, Optional[float]]] = None) -> Dict[str, float]:
    """等权（可选**按 IC 符号定向**）：先取配置里逐因子的 `weight`（缺省 1.0），再归一。

    `ic` 给了且某个因子 `IC < 0`，它的权重取负（`combine_scores` 对负权重翻分位，
    等价于「反向使用」）。语义与 `max_icir` 的方向通道一致，只是强度改成等权。

    为什么必须定向（2026-11-05）：单调性步放开方向通道后，入选集合里会出现「反向有效」的因子
    （宏观 `cpi` / `ppi` / `scissors` / 两融实测 NW-t −8 ~ −10）。等权若全给 +1，就会把这类
    信号**做反**——过去因为 mono 只放正向因子、`sign` 恒为 +1，两种语义等价，现在不等价了。
    """
    base = dict(base or {})
    w = {}
    for factor_id in keys:
        sign = 1.0
        if ic is not None:
            ic_value = ic.get(str(factor_id))
            if ic_value is not None and float(ic_value) < 0:
                sign = -1.0
        w[str(factor_id)] = float(base.get(str(factor_id), 1.0)) * sign
    if not w:
        return {}
    out = _normalize(w)
    if all(abs(weight_value) <= 1e-12 for weight_value in out.values()):
        out = _normalize({factor_id: 1.0 for factor_id in w})
    return out


def fixed(keys: Sequence[str], base: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """固定权重：直接读配置清单里的 `weight`（缺省 1.0），按 Σ|w| 归一。

    与 `equal` 的唯一区别是**语义**：`equal` 表示「等权基线」，`fixed` 表示「人为指定的先验权重」
    （极端风控规则里给趋势因子与流动性因子各 0.5 这类）。实现复用 `equal`，避免两套归一逻辑。

    **不传 `ic`**：先验权重的正负是配置写的，不能由训练窗 IC 反向覆盖。
    """
    return equal(keys, base)


def learn_weights(scheme: str, matrix: pd.DataFrame, fwd: pd.Series, train_days: Sequence[str],
                  keys: Sequence[str], *, rebalance_days: int = 0,
                  base: Optional[Mapping[str, float]] = None,
                  ic_panel: Optional[pd.DataFrame] = None,
                  min_obs: int = 30) -> Dict[str, float]:
    """按口径学权重：`equal` / `fixed` / `max_icir`（需训练窗滚动 IC 面板）。

    参数
    ----
    scheme
        `WEIGHT_SCHEMES` 之一。
    matrix / fwd / train_days / keys
        因子分位矩阵（index=交易日、columns=实例）、**执行口径**未来收益、训练窗、参与定权的实例。
    base
        `equal` / `fixed` 的配置权重 `{实例: w}`。
    ic_panel
        `max_icir` 用：训练窗内的逐实例滚动 IC 序列面板（index=交易日、columns=实例）。
    min_obs
        `max_icir` 要求的共同有效期数下限（调用方传 `params.min_periods_of(ic_window)`，
        与筛选第 1 步同一把尺子）。
    """
    scheme_name = str(scheme or "equal").strip().lower()
    if scheme_name not in WEIGHT_SCHEMES:
        raise SystemExit(
            f"[timings] weight_scheme={scheme!r} 非法（可选 {list(WEIGHT_SCHEMES)}）")
    keys = [str(factor_id) for factor_id in keys]
    if not keys:
        return {}
    if scheme_name == "equal":
        # 等权 = 不做任何估计：权重只来自配置（`base`），不按 IC 符号翻向。
        # 方向已由每个因子的 `direction` 在 compute() 里统一，这里再翻一次会双重定向。
        return equal(keys, base)
    if scheme_name == "fixed":
        return fixed(keys, base)
    if scheme_name == "max_icir":
        if ic_panel is None or getattr(ic_panel, "empty", True):
            raise SystemExit(
                "[timings] weight_scheme=max_icir 需要训练窗内的滚动 IC 面板"
                "（调用方用 `timings.s3_single_filter.evaluate.ic_series` 现算）；"
                "没有它就等价于等权，配置请写 equal")
        panel = ic_panel.loc[ic_panel.index.isin([str(day) for day in train_days])]
        return max_icir_weights(keys, panel, min_obs=int(min_obs), shrinkage="ledoit_wolf")
    raise SystemExit(f"[timings] weight_scheme={scheme!r} 没有对应的定权分支")


def describe(scheme: str, weights: Mapping[str, float]) -> str:
    """人话描述（日志 / 报告权重表统一走这里）。"""
    if not weights:
        return f"权重（{scheme}）：无入选因子"
    parts = " + ".join(f"{factor_id}:{float(weight_value):+.3f}" for factor_id, weight_value in weights.items())
    return f"权重（{scheme}）：{parts}"


def to_frame(weights: Mapping[str, float], *, scheme: str = "", fold: int = 0) -> pd.DataFrame:
    """权重 → 长表（报告 / `weights_folds.csv` 用）：`折 / 权重档 / 实例 / 权重`。"""
    rows: List[Tuple[int, str, str, float]] = [
        (int(fold), str(scheme), str(factor_id), float(weight_value)) for factor_id, weight_value in weights.items()]
    return pd.DataFrame(rows, columns=["折", "权重档", "实例", "权重"])


__all__ = ["WEIGHT_SCHEMES", "describe", "equal", "fixed", "learn_weights", "max_icir_weights", "to_frame"]
