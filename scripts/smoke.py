#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""`scripts/smoke.py`：港美股仓的**机械冒烟**（纯离线，不联网、不改盘）。

## 检查项

| # | 检查 | 判据 |
|---|---|---|
| 1 | 语法 | `src/**/*.py` + `scripts/*.py` + 根 `train.py` / `predict.py` 全部 `compile()` 通过 |
| 2 | 关键模块 import | `data.refresh` / `data.requirements` / `data.scope` / `equity_candidates` / `benchmark.registry` / `validation.backtest` 可导入 |
| 3 | 数据集注册表 | `dataset_registry.validate()` 无异常，且每个数据集恰好一个 `primary` |
| 4 | 市场口径 | `board.MARKETS == ("us","hk")`；无 A 股板块名（`cn_main` / `cn_gem` / `cn_star` / `cn_bj`）残留 |
| 5 | `src/` 禁 CLI | 无 `argparse` / `sys.argv` / `__main__` |
| 6 | 文档锚点 | 每个脚本 docstring 的 `📌 文档同步点` 指向的篇存在（不校验反向，文档仍在补齐中） |

退出码：0 = 全绿；1 = 有失败。
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
sys.path.insert(0, _SRC)

CLI_PAT = re.compile(r"^\s*(import argparse|from argparse|import sys\b.*argv|if __name__)")
DOC_PAT = re.compile(r"文档同步点:\s*(docs/[^\s@]+)")
ANCHOR_PAT = re.compile(r"📌\s*文档同步点:\s*(docs/[^\s@]+)")
CN_BOARDS = ("cn_main", "cn_gem", "cn_star", "cn_bj")


def _py_files():
    for base in (_SRC, os.path.join(_WS, "scripts")):
        for root, _dirs, files in os.walk(base):
            for name in files:
                if name.endswith(".py"):
                    yield os.path.join(root, name)
    for extra in ("train.py", "predict.py"):
        path = os.path.join(_WS, extra)
        if os.path.exists(path):
            yield path


def check_syntax() -> list[str]:
    bad = []
    for path in _py_files():
        try:
            compile(open(path, encoding="utf-8").read(), path, "exec")
        except SyntaxError as exc:
            bad.append(f"{os.path.relpath(path, _WS)}:{exc.lineno} {exc.msg}")
    return bad


def check_imports() -> list[str]:
    mods = ["data.refresh", "data.requirements", "data.scope", "data.contract.board",
            "equity_candidates", "benchmark.registry", "validation.backtest",
            "timings.timings", "inference", "rendering"]
    bad = []
    for mod in mods:
        try:
            __import__(mod)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{mod}: {type(exc).__name__}: {exc}")
    return bad


def check_registry() -> list[str]:
    from data.sources import dataset_registry as registry

    problems = []
    try:
        registry.validate()
    except Exception as exc:  # noqa: BLE001
        problems.append(f"validate: {type(exc).__name__}: {exc}")
    for dataset in registry.datasets():
        primaries = [e.key for e in registry.ENTRIES if e.dataset == dataset and e.primary]
        if len(primaries) != 1:
            problems.append(f"{dataset}: primary 数量 {len(primaries)}（应为 1）")
    return problems


def check_markets() -> list[str]:
    from data.contract import board

    problems = []
    if board.MARKETS != ("us", "hk"):
        problems.append(f"board.MARKETS = {board.MARKETS}（应为 ('us','hk')）")
    leaked = [name for name in CN_BOARDS if name in board.ALL_BOARDS]
    if leaked:
        problems.append(f"ALL_BOARDS 含 A 股板块 {leaked}")
    return problems


def check_src_no_cli() -> list[str]:
    problems = []
    for root, _dirs, files in os.walk(_SRC):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            for lineno, line in enumerate(open(path, encoding="utf-8"), 1):
                if CLI_PAT.search(line):
                    problems.append(f"{os.path.relpath(path, _WS)}:{lineno} 命中 CLI/入口模式")
    return problems


def check_doc_anchors() -> list[str]:
    problems = []
    for root, _dirs, files in os.walk(_SRC):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            text = open(path, encoding="utf-8").read()
            for doc in set(ANCHOR_PAT.findall(text)):
                if not os.path.exists(os.path.join(_WS, doc)):
                    problems.append(f"{os.path.relpath(path, _WS)} → {doc} 不存在")
    return problems


FETCH_SUBCOMMANDS = {
    "us-stock-list", "us-pool", "us-kline", "us-kline-sina", "us-index",
    "us-earnings", "us-shares", "us-mv", "us-delisted", "us-treasury",
    "hk-stock-list", "hk-kline", "hk-index", "hk-index-pe",
    "security", "refresh", "lock-status", "index-list", "trigger-list", "trigger-render",
}


def check_fetch_cli() -> list[str]:
    """`scripts/fetch.py` 的子命令集合必须等于港美白名单（防 A 股子命令回流）。"""
    import ast

    src = pathlib.Path(_WS, "scripts", "fetch.py").read_text()
    tree = ast.parse(src)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name == "add" and node.args and isinstance(node.args[0], ast.Constant):
                found.add(str(node.args[0].value))
    problems = []
    extra = sorted(found - FETCH_SUBCOMMANDS)
    missing = sorted(FETCH_SUBCOMMANDS - found)
    if extra:
        problems.append(f"多出子命令 {extra}")
    if missing:
        problems.append(f"缺少子命令 {missing}")
    return problems


CHECKS = [
    ("语法", check_syntax),
    ("关键模块 import", check_imports),
    ("数据集注册表", check_registry),
    ("市场口径", check_markets),
    ("src 禁 CLI", check_src_no_cli),
    ("fetch 子命令白名单", check_fetch_cli),
]


def main() -> int:
    failed = 0
    for name, func in CHECKS:
        try:
            problems = func()
        except Exception as exc:  # noqa: BLE001
            problems = [f"{type(exc).__name__}: {exc}"]
        if problems:
            failed += 1
            print(f"✗ {name}：{len(problems)} 处问题")
            for item in problems[:10]:
                print(f"    - {item}")
        else:
            print(f"✓ {name} 通过")
    # 文档锚点：文档册仍在重建，暂列为**告警**（不参与退出码）
    try:
        anchor_problems = check_doc_anchors()
    except Exception as exc:  # noqa: BLE001
        anchor_problems = [f"{type(exc).__name__}: {exc}"]
    if anchor_problems:
        print(f"⚠ 文档锚点存在性（告警）：{len(anchor_problems)} 处待补")
        for item in anchor_problems[:5]:
            print(f"    - {item}")

    print()
    print("smoke 通过" if not failed else "smoke 失败")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
