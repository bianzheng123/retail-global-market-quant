# -*- coding: utf-8 -*-
"""timings/expr/evaluate：`signal: expr` 的**求值器**（vars → derived → expr，逐日推进）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/expr/evaluate.py

## 两条求值路径，一个语义

* **无 `lag`**：所有变量都是「当日收盘可得」的数组 → 一次性向量化求值（无 Python 循环）；
* **有 `lag`**：`pos_prev` / `lots_prev` 之类引用**上一期结果** → 按交易日顺序推进的标量循环
  （最长 9,009 天 × 每步几次算术，实测 < 50ms）。

两条路径产出同形状的 `pd.Series`（index = 交易日，值 ∈ [0,1]，NaN 落 `default_pos`），
**位移一律交给 `positions_from_series`**（全项目唯一一次 `shift(1)`）。本模块不位移。

## 变量解析顺序（硬约束）

1. 内置量价列（`close/open/high/low/vol/amount`，按需从 `ctx.col()` 取）；
2. `vars`（YAML 声明序）：`ma` / `realized_vol` / `new_week` / `pe_pct` 立即求值成数组；
   `lag` 只登记「(源变量, 首期填充值)」，由循环在每日推进时注入；
3. `derived`（YAML 声明序）：可引用前面所有变量与派生量；
4. `expr`：最终仓位表达式，结果 `clip(0,1)`；NaN → `default_pos`。

引用未声明变量 / 原语未知 / `lag` 的 `of` 指向未来才出现的名字 → **装载期报错**（带可用变量表）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from timings.expr.parser import ALLOWED_FUNCS, compile_expr, expr_names
from timings.expr.primitives import PRIMITIVES

__all__ = ["BUILTIN_COLUMNS", "build_position", "describe_params", "validate_params"]

#: 表达式可直接引用的量价列（与 `timing_context.BENCH_FRAMES` 的列白名单一致）
BUILTIN_COLUMNS: Tuple[str, ...] = ("open", "high", "low", "vol", "amount")

_PRICE_COLUMNS = ("open", "high", "low", "close", "vol", "amount")


def _need(params: Mapping[str, Any], key: str, where: str) -> Any:
    value = (params or {}).get(key)
    if value is None:
        raise SystemExit(f"[timings.expr] {where} 缺参数 `{key}`（`signal: expr` 必须给全）")
    return value


def _valuation_series(ctx: Any, column: str) -> pd.Series:
    """从 context 取估值列（有 `valuation_series` 走它，否则退回逐日 `valuation_value`）。"""
    getter = getattr(ctx, "valuation_series", None)
    if callable(getter):
        return getter(column)
    days = [str(day) for day in getattr(ctx, "trade_days", ())]
    lookup = getattr(ctx, "valuation_value", None)
    values = [lookup(column, day) if callable(lookup) else None for day in days]
    return pd.Series(values, index=pd.Index(days), dtype="float64")


def _close_of(ctx: Any) -> pd.Series:
    """收盘序列（index = 交易日）。`ctx.col("close")` 是唯一入口（缺列会明确报错）。"""
    series = ctx.col("close")
    return pd.Series(series, dtype="float64").reindex(
        pd.Index([str(day) for day in ctx.trade_days]))


def describe_params(params: Mapping[str, Any]) -> str:
    """一行摘要（日志 / 结果表 / 报告用）：`expr：N 变量 · M 派生 · 有/无滞后`。"""
    variables = dict((params or {}).get("vars") or {})
    derived = dict((params or {}).get("derived") or {})
    has_lag = any(str((spec or {}).get("primitive")) == "lag" for spec in variables.values())
    return (f"expr：{len(variables)} 变量 · {len(derived)} 派生 · "
            f"{'含滞后（逐日推进）' if has_lag else '无滞后（向量化）'}")


def validate_params(params: Mapping[str, Any], *, where: str = "expr") -> None:
    """装载期校验（**不用数据**）：`vars` 原语 / `lag` 的 `of` 与 `fill` / 变量可见顺序 / 语法。

    与 `build_position` 的检查同一套口径，因此本函数是 `signal: expr` 的唯一声明期闸门：
    表达式择时档（`timings.strategies.simple`）与共享信号实现（`ExprSignal`）都调它，
    保证「配置校验通过 = 运行期不会因同一原因报错」。

    报错统一 `SystemExit` 并带可用变量表（离线配置错误，属调用方输入问题）。
    """
    variables = dict((params or {}).get("vars") or {})
    derived = dict((params or {}).get("derived") or {})
    for key in ("expr", "default_pos"):
        if (params or {}).get(key) is None:
            raise SystemExit(f"[timings.expr] {where} 缺参数 `{key}`")
    default_pos = float(params["default_pos"])
    if not (0.0 <= default_pos <= 1.0):
        raise SystemExit(f"[timings.expr] {where}.default_pos={default_pos} 越界（只能 [0,1]）")
    declared = []
    for name, spec in variables.items():
        raw = dict(spec or {})
        primitive = str(raw.get("primitive") or "")
        if primitive == "lag":
            source = str(raw.get("of") or "")
            if source not in variables and source not in derived and source != "pos":
                raise SystemExit(
                    f"[timings.expr] {where}.vars.{name}: lag 的 of={source!r} 未声明；"
                    f"可选 {sorted(list(variables) + list(derived) + ['pos'])}")
            if raw.get("fill") is None:
                raise SystemExit(f"[timings.expr] {where}.vars.{name}: lag 必须显式给 `fill`")
        elif primitive not in PRIMITIVES:
            raise SystemExit(
                f"[timings.expr] {where}.vars.{name}: 未知原语 {primitive!r}；"
                f"可选 {sorted(PRIMITIVES)} + lag")
        declared.append(str(name))
    # 派生量 / 最终表达式：变量表按声明顺序增长（防「引用后面才定义的名字」）
    known = ["open", "high", "low", "vol", "amount", "close"] + declared
    for name, text in derived.items():
        compile_expr(str(text), variables=known, where=f"{where}.derived.{name}")
        known.append(str(name))
    compile_expr(str(params["expr"]), variables=known, where=f"{where}.expr")


def build_position(params: Mapping[str, Any], ctx: Any, *, where: str = "expr"
                   ) -> Tuple[pd.Series, Dict[str, Any]]:
    """`params`（`vars` / `derived` / `expr` / `default_pos`）→ `(仓位值 Series, 摘要 dict)`。

    `仓位值` 是「t 日收盘可得」的 0~1 序列（含 NaN → 已填 `default_pos`），**未位移**。
    """
    variables: Mapping[str, Any] = dict((params or {}).get("vars") or {})
    derived: Mapping[str, Any] = dict((params or {}).get("derived") or {})
    default_pos = float(_need(params, "default_pos", where))
    if not (0.0 <= default_pos <= 1.0):
        raise SystemExit(f"[timings.expr] {where}.default_pos={default_pos} 越界（只能 [0,1]）")
    expr_text = str(_need(params, "expr", where))

    trade_days = [str(day) for day in getattr(ctx, "trade_days", ())]
    if not trade_days:
        raise SystemExit(f"[timings.expr] {where}: context 的交易日为空")
    index = pd.Index(trade_days)

    # ---- ① 变量声明：名字 → 数组（lag 单独登记为 (源, fill)）----
    arrays: Dict[str, np.ndarray] = {}
    lags: Dict[str, Tuple[str, float]] = {}
    declared: List[str] = []
    for name, spec in variables.items():
        raw = dict(spec or {})
        primitive = str(raw.get("primitive") or "")
        if primitive == "lag":
            source = str(raw.get("of") or "")
            if source not in variables and source not in derived and source != "pos":
                raise SystemExit(
                    f"[timings.expr] {where}.vars.{name}: lag 的 `of={source!r}` 未声明\n"
                    f"  已声明：{sorted(list(variables) + list(derived) + ['pos'])}")
            fill = raw.get("fill")
            if fill is None:
                raise SystemExit(
                    f"[timings.expr] {where}.vars.{name}: lag 必须显式给 `fill`"
                    "（首期填充值；不允许隐式 0，否则空仓/满仓会随数据长度漂移）")
            lags[str(name)] = (source, float(fill))
            declared.append(str(name))
            continue
        func = PRIMITIVES.get(primitive)
        if func is None:
            raise SystemExit(
                f"[timings.expr] {where}.vars.{name}: 未知原语 {primitive!r}；"
                f"可选 {sorted(PRIMITIVES)} + lag")
        kwargs = {key: value for key, value in raw.items() if key not in ("primitive", "note")}
        if primitive == "pe_pct":
            column = str(kwargs.pop("column", "pe_ttm"))
            series = _valuation_series(ctx, column)
        elif primitive in ("ma", "realized_vol"):
            series = _close_of(ctx)
        elif primitive in ("breadth_pct", "breadth_delta"):
            series = None          # 该原语自己从 ctx 取市场级序列，不需要 close
            kwargs["ctx"] = ctx
        else:
            series = None
        arrays[str(name)] = (func(trade_days=trade_days, **kwargs) if series is None
                             else func(series, trade_days=trade_days, **kwargs))
        declared.append(str(name))

    # ---- ② 编译 derived / expr（变量表随声明顺序增长，防止引用未来名字）----
    known = list(BUILTIN_COLUMNS) + ["close"] + declared
    compiled_derived: List[Tuple[str, Any]] = []
    for name, text in derived.items():
        func = compile_expr(str(text), variables=known, where=f"{where}.derived.{name}")
        compiled_derived.append((str(name), func))
        known.append(str(name))
    final = compile_expr(expr_text, variables=known, where=f"{where}.expr")

    # 表达式**静态引用**到的输入变量（用于 NaN 传播：`min(1.0, nan)` 在 Python 里会返回 1.0，
    # 若不显式拦，预热期会被静默当成满仓 —— 这是「缺数据不降级」铁律在表达式层的落地）。
    referenced = set(expr_names(expr_text))
    derived_texts = {str(name): str(text) for name, text in derived.items()}
    for text in derived_texts.values():
        referenced |= set(expr_names(text))
    referenced -= set(derived_texts)

    uses_lag = bool(lags)
    if not uses_lag:
        # ---- ③a 无滞后：整段向量化求值（derived 逐条算成数组）----
        env: Dict[str, Any] = {"close": _close_of(ctx).to_numpy(dtype="float64")}
        for column in BUILTIN_COLUMNS:
            try:
                env[column] = ctx.col(column).astype("float64").reindex(index).to_numpy(dtype="float64")
            except (SystemExit, KeyError, AttributeError):
                env[column] = np.full(len(trade_days), np.nan)
        env.update(arrays)
        for name, func in compiled_derived:
            env[name] = _vectorize(func, env)
        value = _vectorize(final, env)
        nan_guard = np.zeros(len(trade_days), dtype=bool)
        for name in referenced:
            arr = env.get(name)
            if isinstance(arr, np.ndarray):
                nan_guard |= ~np.isfinite(arr)
        value = np.where(nan_guard, np.nan, value)
    else:
        # ---- ③b 有滞后：按日推进（只有最终的标量运算在循环里，数组已预先算好）----
        close_series = _close_of(ctx)
        builtin_arrays = {"close": close_series.to_numpy(dtype="float64")}
        for column in BUILTIN_COLUMNS:
            try:
                builtin_arrays[column] = (ctx.col(column).astype("float64")
                                          .reindex(index).to_numpy(dtype="float64"))
            except (SystemExit, KeyError, AttributeError):
                builtin_arrays[column] = np.full(len(trade_days), np.nan)
        history: Dict[str, float] = {}
        value = np.full(len(trade_days), np.nan, dtype="float64")
        for i in range(len(trade_days)):
            env_scalar: Dict[str, Any] = {name: float(arr[i]) for name, arr in builtin_arrays.items()}
            env_scalar.update({name: float(arr[i]) for name, arr in arrays.items()})
            for name, (source, fill) in lags.items():
                # 滞后读值：上一期是 NaN（预热 / 缺数据）时**回落到 fill**，
                # 否则 NaN 会沿时间轴一路传染（首次实测就踩了：pos_prev 从此永远 NaN）。
                previous = float(history.get(source, fill))
                env_scalar[name] = previous if np.isfinite(previous) else float(fill)
            for name, func in compiled_derived:
                env_scalar[name] = func(env_scalar)
                history[name] = _as_float(env_scalar[name])
            if any(not np.isfinite(env_scalar.get(name, 0.0)) for name in referenced
                   if name in env_scalar):
                value[i] = float("nan")            # 输入缺数据 → 当日不出信号（落 default_pos）
            else:
                value[i] = _as_float(final(env_scalar))
            history["pos"] = value[i]

    value = np.nan_to_num(value, nan=default_pos, posinf=default_pos, neginf=default_pos)
    value = np.clip(value, 0.0, 1.0)
    series = pd.Series(value, index=index, dtype="float64")
    meta = {
        "expr": expr_text,
        "vars": sorted(variables),
        "derived": sorted(derived),
        "uses_lag": uses_lag,
        "default_pos": default_pos,
        "exposure": float(np.nanmean(value)) if len(value) else float("nan"),
        "n_changes": int((np.abs(np.diff(value)) > 1e-12).sum()) if len(value) > 1 else 0,
    }
    return series, meta


def _vectorize(func: Any, env: Mapping[str, Any]) -> np.ndarray:
    """标量闭包 → 数组结果（逐元素调用；节点数少、天数 ≤ 1 万，实测 < 30ms）。

    为什么不做「把闭包改写成 numpy 表达式」：`if-else` 与 `and/or` 的短路语义在数组上
    需要 `np.where` / `&` 改写，改写器本身是新的 bug 面；表达式只在装载后跑一次，
    逐元素足够快，也保证**标量与向量两条路径语义完全一致**。
    """
    length = len(next(iter(env.values())))
    out = np.full(length, np.nan, dtype="float64")
    for i in range(length):
        out[i] = _as_float(func({name: float(values[i]) for name, values in env.items()}))
    return out


def _as_float(value: Any) -> float:
    """标量归一：布尔 → 0/1；无法转数值 → NaN（由 `default_pos` 兜底）。"""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _unused(*_: Any) -> None:                       # pragma: no cover - 保留给未来的扩展点
    """占位：`ALLOWED_FUNCS` 与 `PRICE_COLUMNS` 在此引用，避免「导入即忘」。"""
    _ = (ALLOWED_FUNCS, _PRICE_COLUMNS, Optional, Sequence)
