# -*- coding: utf-8 -*-
"""common.factor_operator.dual_form.capability：**能不能当时序因子用**的机械判定。

判据只有一条：公式体里有没有**跨列（截面）算子**。有 → 单序列上退化（`rank` 对一列
恒为常数），不能进择时；没有 → 列内算子，面板取单列 ≡ 单列单独算。

## 为什么是 AST 扫描而不是人工打标

人工打标会随公式改动漂移（改了公式忘了改标记）。扫描源码的函数调用名与关键字
（`axis=1` / `axis="columns"`）是机械的、可复核的；`fail-closed`：命中一个就判不可，
**拿不准一律判不可**（宁可漏一个可时序因子，也不让纯截面因子混进择时）。

## 边界

本模块只做静态分析，不执行公式、不 import 策略线；`scripts/check_factor_library.py`
用它产出的清单核对「配置里写了 timing 的双形态因子是否真的列内可算」。
"""
from __future__ import annotations

import ast
import functools
import inspect
from typing import Any, Callable, Dict, Tuple

#: 截面算子（同一行跨列比较；单序列上退化）
CROSS_SECTION_CALLS = frozenset({
    "rank", "scale", "z_score", "cross_zscore", "zscore_rows", "demean",
    "winsorize_rows", "combo_w80", "combo_w90",
})

#: 截面算子的名字前缀（`rank_*` / `combo_*` / `half_*` / `expo_*` / `sty_*` 等按需扩展）
CROSS_SECTION_PREFIXES: Tuple[str, ...] = ("rank_", "combo_", "half_", "expo_")

#: 每个因子都允许调用、且确定是列内实现的白名单（避免把公共算子误判成截面）
SAFE_CALLS = frozenset({
    "shift", "diff", "pct_change", "rolling", "ewm", "mean", "std", "sum", "max", "min",
    "abs", "where", "replace", "fillna", "cumsum", "cummax", "clip", "astype", "notna",
    "isna", "reindex", "copy", "apply", "concat", "maximum", "minimum", "sign", "sqrt",
    "log", "exp", "nan", "isnan", "isfinite", "DataFrame", "Series", "to_numpy", "float64",
})


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _axis_one(node: ast.Call) -> bool:
    for keyword in node.keywords:
        if keyword.arg != "axis":
            continue
        value = keyword.value
        if isinstance(value, ast.Constant) and value.value in (1, "columns"):
            return True
    return False


def scan_source(source: str) -> Dict[str, Any]:
    """扫描一段公式源码：`{"capable": bool, "hits": [...], "reason": str}`。"""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"capable": False, "hits": ["<源码无法解析>"], "reason": "fail-closed"}
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name in CROSS_SECTION_CALLS or name.startswith(CROSS_SECTION_PREFIXES):
            hits.append(name)
        elif _axis_one(node):
            hits.append(f"{name or '<call>'}(axis=1)")
    unique = sorted(set(hits))
    return {
        "capable": not unique,
        "hits": unique,
        "reason": "命中跨列算子，单序列上退化" if unique else "全列内算子",
    }


def _lambda_tail(source: str) -> str:
    """从「`fn=lambda ctx: ...`」这种同行写法里截出 `lambda` 起的表达式。

    因子库声明常把计算体写成 `fn=lambda ctx: ...` 与其他关键字参数同一行；
    `inspect.getsource(lambda)` 会返回**整行**（含 `fn=` 与尾部逗号），直接
    `ast.parse` 必失败。截到 `lambda` 之后并剥掉尾部逗号即可正常解析。
    """
    index = source.find("lambda")
    if index < 0:
        return ""
    return source[index:].rstrip().rstrip(",").rstrip()


def _scan_parsed(source: str) -> Dict[str, Any] | None:
    """能解析就返回扫描结果，不能解析返回 `None`（交给上层兜底）。"""
    try:
        ast.parse(source)
    except SyntaxError:
        return None
    return scan_source(source)


def _scan_code_names(func: Callable[..., Any]) -> Dict[str, Any]:
    """源码不可解析时的兜底：扫代码对象引用的名字（`rank` / `scale` 等）。

    只认「跨列算子被杀」这一个方向，因此**仍然 fail-closed**：命中即判不可；
    但 `axis=1` 这类关键字语义看不到（源码可解析时才会走精确路径）。
    """
    code = getattr(func, "__code__", None)
    if code is None:
        return {"capable": False, "hits": ["<无代码对象>"], "reason": "fail-closed"}
    names = set(code.co_names)
    hits = sorted(name for name in names
                  if name in CROSS_SECTION_CALLS or name.startswith(CROSS_SECTION_PREFIXES))
    return {
        "capable": not hits,
        "hits": hits,
        "reason": "命中跨列算子（co_names 兜底）" if hits else "全列内算子（co_names 兜底）",
    }


@functools.lru_cache(maxsize=None)
def scan_callable(func: Callable[..., Any]) -> Dict[str, Any]:
    """扫描一个可调用体（工厂标记优先 → 源码 → 代码对象名字兜底）。

    工厂返回的闭包源码是工厂函数体、不含因子特异性代码，因此**必须**由工厂写入
    `_dual_capable` 标记；无标记的普通函数/lambda 才走源码扫描。
    """
    marker = getattr(func, "_dual_capable", None)
    if marker is not None:
        return {
            "capable": bool(marker),
            "hits": [str(getattr(func, "_factory", "<factory>"))],
            "reason": "工厂标记",
        }
    try:
        source = inspect.getsource(func)
    except (OSError, TypeError):
        source = ""
    if source:
        for candidate in (source, _lambda_tail(source)):
            if candidate:
                result = _scan_parsed(candidate)
                if result is not None:
                    return result
    return _scan_code_names(func)


def timing_capable(func: Callable[..., Any] | None, fid: str = "") -> bool:
    """该公式能否作为时序因子使用（`func=None` = 尚未下沉，直接判不可）。"""
    if func is None:
        return False
    return bool(scan_callable(func)["capable"])


def explain(func: Callable[..., Any] | None) -> str:
    """一行可读判定（校验脚本与报错信息用）。"""
    if func is None:
        return "未下沉（无公式可分析）"
    result = scan_callable(func)
    return f"{'可时序' if result['capable'] else '不可时序'}：{result['reason']}"


__all__ = ["CROSS_SECTION_CALLS", "CROSS_SECTION_PREFIXES", "explain", "scan_callable",
           "scan_source", "timing_capable"]
