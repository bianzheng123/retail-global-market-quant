# -*- coding: utf-8 -*-
"""timings/expr/parser：**受限表达式解析**（`signal: expr` 的语法边界，只此一处）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/expr/parser.py

## 为什么不用 `eval` / `exec`

`train.yaml` 是数据（会进实验目录、进台账、被别人复制），把它的一个字段交给 `eval`
等于给配置开了「任意代码执行 + 任意读盘」的口子，而且**前视审计无法静态证明**它没读未来。
本模块把表达式解析成 `ast`，只放行白名单节点，编成**闭包树**（不是字符串再解释），
非法节点在**装载期**就报错，报错带字符位置与该表达式可用的变量表。

## 允许的语法（最小集）

| 类别 | 允许 |
|---|---|
| 字面量 | 数字、`True` / `False` |
| 变量 | 声明在 `vars` / `derived` 的名字 + 内置量价列（`close/open/high/low/vol/amount`） |
| 运算 | `+ - * /`、`> >= < <= == !=`、`and or not`、`a if cond else b`、括号 |
| 函数 | `min` / `max` / `abs`（白名单，3 个） |

明确**禁止**（命中即 `SystemExit`）：`**` `//` `%`、位运算、比较链（`a < b < c`）、
属性访问 `.`、下标 `[]`、lambda、推导式、f-string、`import`、字符串、其它任何函数调用。
"""

from __future__ import annotations

import ast
from typing import Any, Callable, Dict, Mapping, Tuple

__all__ = ["ALLOWED_FUNCS", "compile_expr", "expr_names"]

#: 允许调用的函数（白名单；新增要同步 `docs/01_运维/训练运行_配置与执行命令.md` §10 的语法表）
ALLOWED_FUNCS: Mapping[str, Callable[..., Any]] = {
    "min": lambda *args: min(args),
    "max": lambda *args: max(args),
    "abs": lambda value: abs(value),
}

_AST_HINT = {
    ast.Attribute: "属性访问（如 `close.rolling`）",
    ast.Subscript: "下标（如 `arr[0]`）",
    ast.Lambda: "lambda",
    ast.ListComp: "列表推导", ast.SetComp: "集合推导", ast.DictComp: "字典推导",
    ast.GeneratorExp: "生成器表达式",
    ast.JoinedStr: "f-string",
    ast.Constant: "",
}


def _fail(text: str, node: ast.AST, reason: str, variables: Any) -> None:
    """统一报错：**位置 + 原因 + 可用变量表**（配置写错时一眼看出改哪）。"""
    col = int(getattr(node, "col_offset", 0)) + 1
    line = int(getattr(node, "lineno", 1))
    avail = ", ".join(sorted(str(name) for name in (variables or ()))) or "（无）"
    raise SystemExit(
        f"[timings.expr] 表达式非法（第 {line} 行第 {col} 列）：{reason}\n"
        f"  原文：{text!r}\n"
        f"  可用变量：{avail}\n"
        f"  可用函数：min / max / abs；允许运算 + - * / > >= < <= == != and or not if-else")


def _compile(node: ast.AST, text: str, variables: Any) -> Callable[[Dict[str, Any]], Any]:
    """AST 节点 → 闭包 `(env) -> 标量`（递归；每个节点只认白名单里的形状）。"""
    if isinstance(node, ast.Expression):
        return _compile(node.body, text, variables)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or isinstance(node.value, (int, float)):
            value = node.value
            return lambda env, _v=value: _v
        _fail(text, node, f"不允许的常量类型 {type(node.value).__name__}（只允许数字与 True/False）",
              variables)

    if isinstance(node, ast.Name):
        name = node.id
        if name in ("True", "False"):
            flag = name == "True"
            return lambda env, _f=flag: _f
        if name not in set(str(item) for item in (variables or ())):
            _fail(text, node, f"未声明的变量 `{name}`", variables)
        return lambda env, _n=name: env[_n]

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            _fail(text, node, f"不支持的运算符 {op_type.__name__}（只允许 + - * /）", variables)
        left = _compile(node.left, text, variables)
        right = _compile(node.right, text, variables)
        if op_type is ast.Add:
            return lambda env: left(env) + right(env)
        if op_type is ast.Sub:
            return lambda env: left(env) - right(env)
        if op_type is ast.Mult:
            return lambda env: left(env) * right(env)

        def _div(env: Dict[str, Any]) -> Any:
            den = right(env)
            if den == 0:
                return float("nan")           # 除零 → NaN（由 default_pos 兜底，不静默当 0）
            return left(env) / den
        return _div

    if isinstance(node, ast.UnaryOp):
        operand = _compile(node.operand, text, variables)
        if isinstance(node.op, ast.USub):
            return lambda env: -operand(env)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.Not):
            return lambda env: not operand(env)
        _fail(text, node, f"不支持的一元运算 {type(node.op).__name__}", variables)

    if isinstance(node, ast.BoolOp):
        items = [_compile(item, text, variables) for item in node.values]
        if isinstance(node.op, ast.And):
            def _and(env: Dict[str, Any]) -> Any:
                result = items[0](env)
                for item in items[1:]:
                    if not result:
                        return result
                    result = item(env)
                return result
            return _and

        def _or(env: Dict[str, Any]) -> Any:
            result = items[0](env)
            for item in items[1:]:
                if result:
                    return result
                result = item(env)
            return result
        return _or

    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            _fail(text, node, "不支持比较链（`a < b < c`）；请拆成 `and`", variables)
        left = _compile(node.left, text, variables)
        right = _compile(node.comparators[0], text, variables)
        op = node.ops[0]
        ops = {
            ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
            ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
            ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
        }
        for cls, func in ops.items():
            if isinstance(op, cls):
                return lambda env, _f=func: _f(left(env), right(env))
        _fail(text, node, f"不支持的比较运算 {type(op).__name__}", variables)

    if isinstance(node, ast.IfExp):
        cond = _compile(node.test, text, variables)
        then = _compile(node.body, text, variables)
        other = _compile(node.orelse, text, variables)
        return lambda env: then(env) if cond(env) else other(env)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
            shown = getattr(node.func, "id", "?")
            _fail(text, node,
                  f"不允许调用 `{shown}`（只允许 min / max / abs）", variables)
        if node.keywords:
            _fail(text, node, "函数调用不允许关键字参数", variables)
        func = ALLOWED_FUNCS[node.func.id]
        args = [_compile(arg, text, variables) for arg in node.args]
        if not args:
            _fail(text, node, f"`{node.func.id}()` 至少需要一个参数", variables)
        return lambda env, _f=func, _args=tuple(args): _f(*[arg(env) for arg in _args])

    reason = _AST_HINT.get(type(node)) or f"不支持的语法 {type(node).__name__}"
    _fail(text, node, reason, variables)
    raise AssertionError("unreachable")          # pragma: no cover


def compile_expr(text: str, *, variables: Any = (), where: str = "") -> Callable[[Dict[str, Any]], Any]:
    """表达式字符串 → 闭包 `(env: dict) -> 标量`（**装载期**即校验，不留到跑批时）。"""
    source = str(text or "").strip()
    if not source:
        raise SystemExit(f"[timings.expr] {where or 'expr'} 为空：`signal: expr` 必须给表达式")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise SystemExit(
            f"[timings.expr] {where or 'expr'} 语法错误（第 {exc.lineno} 行第 {exc.offset} 列）："
            f"{exc.msg}\n  原文：{source!r}") from None
    return _compile(tree, source, variables)


def expr_names(text: str) -> Tuple[str, ...]:
    """表达式里引用到的**变量名**（排序去重；只做静态收集，不求值）。

    用途：`expr` 档在 `fit()` 里交叉校验「表达式引用的名字 ⊆ vars/derived/内置列」，
    并给报错文案提供上下文。
    """
    tree = ast.parse(str(text or "").strip(), mode="eval")
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return tuple(sorted(names))
