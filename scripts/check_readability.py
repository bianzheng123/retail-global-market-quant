# -*- coding: utf-8 -*-
"""代码可读性扫描：函数注解覆盖率 + 简略变量名残留（只读，无副作用）。

📌 文档同步点: docs/02_开发infra/代码可读性与命名规范.md @ 第七节「进度度量」（本脚本是该节的机械化度量）

为什么需要它：`src/` 有 493 个 `.py`、4000 余个函数，靠人工判断「还剩多少没改」必然失真——
覆盖到一半时，没人能说清下一批该改哪里、上一批有没有改彻底。本脚本把两件事变成数字：

  · **注解覆盖率**——函数的参数缺注解、或返回值缺注解，都算「未注解函数」；
  · **简略名残留**——`df` / `s` / `cfg` / `idx` / `res` 这类见名不知意的绑定名出现几次、在哪几行。

判定口径（与规范文档逐条对应，改口径先改文档）：
  · 计入「未注解」：`def f(a, b)` 与 `def f(a: int)`（缺返回）与 `def f(a) -> int`（缺参数）。
    `self` / `cls` 天然不注解，不计；`*args` / `**kwargs` 缺注解照计。
  · 计入「残留」：函数形参、普通赋值目标、`for` 目标、`with ... as` 目标、
    `except ... as` 名、推导式目标、`global` / `nonlocal` 声明。
  · 不计入：属性（`self.x` / `obj.x`）、下标赋值（`d["k"] = ...`）、
    `i` / `j` / `k`（纯数字下标，规范明确允许保留）、`ctx` / `row` / `col`（规范明确保留）、`_`。

用法：
  .venv/bin/python scripts/check_readability.py                  # 按层汇总 + 逐文件一行
  .venv/bin/python scripts/check_readability.py --top 20         # 残留最多的 20 个文件
  .venv/bin/python scripts/check_readability.py --file <路径>     # 单文件明细（函数名 + 行号）
  .venv/bin/python scripts/check_readability.py --layer data     # 只看某一层
  .venv/bin/python scripts/check_readability.py --json           # 机读（供分批调度）
  .venv/bin/python scripts/check_readability.py --strict         # 仍有残留则退出码 1（收口用）

**默认退出码 0**：本脚本不参与 `scripts/smoke.py` 的阻塞门禁——改造半程时残留必然非零，
若默认判红，smoke 会在整个改造期失去「其它检查是否还绿」的信号。收口时显式加 `--strict`。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(_WS, "src")

#: 简略名黑名单（唯一口径见 docs/02_开发infra/代码可读性与命名规范.md 第四节 4.2 表）
#: 明确**不含** `i` / `j` / `k`（纯数字下标允许保留）、`ctx`（项目惯例）、`row` / `col`（已自解释）。
BRIEF_NAMES = frozenset({
    "df", "d", "s", "sr", "p", "v", "val", "m", "t", "c", "r",
    "x", "y", "f", "res", "ret", "idx", "arr", "cfg", "obj", "tmp", "buf", "data",
    "bt", "px", "num", "cnt", "lst", "dic", "seq",
})

#: 天然不注解、也不算残留的形参
_PARAM_SKIP = frozenset({"self", "cls"})

#: 模块级 `__dunder__` 与常见无语义名
_NAME_SKIP = frozenset({"_", "__all__", "__name__", "__file__"})


class FileStat:
    """单个文件的扫描结果。"""

    __slots__ = ("path", "layer", "n_funcs", "n_unannotated", "hits", "params")

    def __init__(self, path: str, layer: str) -> None:
        self.path = path
        self.layer = layer
        self.n_funcs = 0
        self.n_unannotated = 0
        #: 简略名 → 行号列表
        self.hits: dict[str, list[int]] = {}
        #: 缺注解的函数签名摘要（`名字(参数…)`），供 --file 明细用
        self.params: list[str] = []

    @property
    def n_residual(self) -> int:
        """简略名残留总数。"""
        return sum(len(rows) for rows in self.hits.values())

    @property
    def coverage(self) -> float:
        """已注解函数占比（0~100）；无函数时算 100。"""
        if not self.n_funcs:
            return 100.0
        return 100.0 * (self.n_funcs - self.n_unannotated) / self.n_funcs


def _layer_of(rel: str) -> str:
    """`equity_selection/multifactor/stages.py` → `equity_selection`。"""
    parts = rel.split(os.sep)
    return parts[0] if len(parts) > 1 else "(root)"


def _record(stat: FileStat, name: str, lineno: int) -> None:
    """登记一次简略名出现。"""
    if name in _NAME_SKIP or not name:
        return
    if name in BRIEF_NAMES:
        stat.hits.setdefault(name, []).append(lineno)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """把函数签名压成一行摘要（只用于明细输出，不求可解析）。"""
    args = [a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)]
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    return f"{node.name}({', '.join(args)})"


def _is_annotated(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """参数全部有注解**且**返回有注解，才算已注解。"""
    if node.returns is None:
        return False
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        if arg.arg in _PARAM_SKIP:
            continue
        if arg.annotation is None:
            return False
    # `*args` / `**kwargs` 默认值是 `None` 时意味着「未标注」，`annotation` 同样为 None
    for arg in (node.args.vararg, node.args.kwarg):
        if arg is not None and arg.annotation is None:
            return False
    return True


def scan_file(abs_path: str) -> FileStat | None:
    """解析单个文件；语法错误返回 `None`（语法问题归 smoke 第 1 项管，这里不重复报）。"""
    rel = os.path.relpath(abs_path, SRC)
    stat = FileStat(rel, _layer_of(rel))
    try:
        with open(abs_path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=abs_path)
    except (SyntaxError, UnicodeDecodeError):
        return None

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stat.n_funcs += 1
            if not _is_annotated(node):
                stat.n_unannotated += 1
                stat.params.append(_signature(node))
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                        *(x for x in (node.args.vararg, node.args.kwarg) if x is not None)):
                if arg.arg not in _PARAM_SKIP:
                    _record(stat, arg.arg, arg.lineno)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _record(stat, node.id, node.lineno)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _record(stat, node.name, node.lineno)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                _record(stat, name, node.lineno)
    return stat


def iter_src_files(only_layer: str | None = None):
    """遍历 `src/` 下全部 `.py`（跳过 `__pycache__`）。"""
    for root, dirs, files in os.walk(SRC):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            abs_path = os.path.join(root, name)
            rel = os.path.relpath(abs_path, SRC)
            if only_layer and _layer_of(rel) != only_layer:
                continue
            yield abs_path


def _fmt_file_line(stat: FileStat) -> str:
    return (f"  {stat.coverage:6.1f}%  {stat.n_unannotated:4d}/{stat.n_funcs:<4d}  "
            f"{stat.n_residual:5d}   {stat.path}")


def print_detail(stat: FileStat) -> None:
    """单文件明细。"""
    print(f"文件: src/{stat.path}")
    print(f"函数: {stat.n_funcs} 个，缺注解 {stat.n_unannotated} 个（覆盖率 {stat.coverage:.1f}%）")
    print(f"简略名残留: {stat.n_residual} 处")
    if stat.params:
        print("  未注解函数:")
        for sig in stat.params:
            print(f"    {sig}")
    if stat.hits:
        print("  残留明细（名字 → 行号）:")
        for name in sorted(stat.hits, key=lambda k: (-len(stat.hits[k]), k)):
            rows = ", ".join(str(x) for x in stat.hits[name][:20])
            more = "" if len(stat.hits[name]) <= 20 else f" …共 {len(stat.hits[name])} 处"
            print(f"    {name:<6} {rows}{more}")


def main(argv: list[str] | None = None) -> int:
    """入口：扫描 → 汇总 / 明细 / JSON。"""
    parser = argparse.ArgumentParser(description="代码可读性扫描（注解覆盖率 + 简略名残留）")
    parser.add_argument("--file", help="只看单个文件（相对仓库根或相对 src/）")
    parser.add_argument("--layer", help="只看某一层（src/ 下的一级目录名）")
    parser.add_argument("--top", type=int, default=0, help="只列残留最多的 N 个文件")
    parser.add_argument("--json", action="store_true", help="输出 JSON（机读）")
    parser.add_argument("--strict", action="store_true", help="仍有残留或缺注解则退出码 1")
    parser.add_argument("--quiet", action="store_true", help="只打汇总")
    args = parser.parse_args(argv)

    # ---- 单文件模式 ----
    if args.file:
        target = args.file
        if not os.path.isabs(target):
            target = os.path.join(_WS, target)
        if not os.path.isfile(target):
            print(f"[readability] 文件不存在：{args.file}", file=sys.stderr)
            return 2
        stat = scan_file(target)
        if stat is None:
            print(f"[readability] 无法解析（语法错误？）：{args.file}", file=sys.stderr)
            return 2
        print_detail(stat)
        if args.strict and (stat.n_residual or stat.n_unannotated):
            return 1
        return 0

    # ---- 全量扫描 ----
    stats: list[FileStat] = []
    for abs_path in iter_src_files(args.layer):
        stat = scan_file(abs_path)
        if stat is not None:
            stats.append(stat)

    total_funcs = sum(s.n_funcs for s in stats)
    total_unannotated = sum(s.n_unannotated for s in stats)
    total_residual = sum(s.n_residual for s in stats)
    coverage = 100.0 * (total_funcs - total_unannotated) / total_funcs if total_funcs else 100.0
    clean = sum(1 for s in stats if not s.n_residual and not s.n_unannotated)

    if args.json:
        print(json.dumps({
            "files": len(stats), "functions": total_funcs, "unannotated": total_unannotated,
            "coverage": round(coverage, 2), "residual": total_residual, "clean_files": clean,
            "detail": [
                {"path": s.path, "layer": s.layer, "functions": s.n_funcs,
                 "unannotated": s.n_unannotated, "residual": s.n_residual,
                 "coverage": round(s.coverage, 2), "hits": {k: len(v) for k, v in s.hits.items()}}
                for s in stats
            ],
        }, ensure_ascii=False, indent=2))
        return 0

    print(f"[readability] {len(stats)} 个文件 · {total_funcs} 个函数 · "
          f"缺注解 {total_unannotated} · 覆盖率 {coverage:.1f}% · "
          f"简略名残留 {total_residual} 处 · 已达标文件 {clean} 个")

    if not args.quiet:
        # ---- 按层汇总 ----
        print("\n按层:")
        print(f"  {'覆盖率':>7}  {'缺注解':>8}  {'残留':>6}   层")
        layers: dict[str, list[FileStat]] = {}
        for stat in stats:
            layers.setdefault(stat.layer, []).append(stat)
        for layer in sorted(layers):
            group = layers[layer]
            n_f = sum(s.n_funcs for s in group)
            n_u = sum(s.n_unannotated for s in group)
            n_r = sum(s.n_residual for s in group)
            cov = 100.0 * (n_f - n_u) / n_f if n_f else 100.0
            print(f"  {cov:6.1f}%  {n_u:4d}/{n_f:<4d}  {n_r:6d}   {layer}")

        # ---- 逐文件 ----
        picked = sorted(stats, key=lambda s: (-s.n_residual, -s.n_unannotated, s.path))
        if args.top > 0:
            picked = picked[:args.top]
            print(f"\n残留最多的 {len(picked)} 个文件:")
        else:
            print("\n逐文件（按残留降序）:")
        print(f"  {'覆盖率':>7}  {'缺注解':>8}  {'残留':>6}   文件")
        for stat in picked:
            print(_fmt_file_line(stat))

    if args.strict and (total_residual or total_unannotated):
        return 1
    return 0


if __name__ == "__main__":
    try:
        _code = main()
    except BrokenPipeError:          # `| head` 提前关管道：正常退出，不打印堆栈
        try:
            sys.stdout.close()
        except BrokenPipeError:
            pass
        _code = 0
    raise SystemExit(_code)
