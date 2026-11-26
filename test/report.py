#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
**只重出 HTML 报告**（第 7 步 `s7_report` 的重渲染分支）。

为什么不直接用 `test/stages.py <yaml> s7_report`：那一步会**先重写 `predict.yaml`** 再渲染，
本入口只读 `result/` 里已有的产物渲染 HTML，**不碰 `predict.yaml`**（口径定稿与出报告是两件事）。

    python test/report.py "experiment/keep/选股-A股-多因子策略-基准smallFreeCapLiqEtf/A股_低流动池_小市值_研发强度_周频10只_7折/train.yaml"
    python test/report.py <yaml> --title "自定义标题"
    python test/report.py <yaml> --result-dir <其它 result> --doc-dir <其它 doc>

目录缺省取自 YAML：`out` → result，`<out>/../doc` → 报告目录。本文件不参与 `test_*.py` 自检收集。
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))          # test/
_WS = os.path.dirname(_HERE)                                # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.stages import load_inputs  # noqa: E402
from equity_selection.multifactor.s7_report.wfo_report import build as build_report  # noqa: E402


def _resolve(path: str) -> str:
    """相对路径一律按工作区根解析（与 train.py 同一口径）。"""
    return path if os.path.isabs(path) else os.path.join(_WS, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="test/report.py",
        description="只重出 HTML 报告（读已有 result/，不重写 predict.yaml）")
    ap.add_argument("yaml", metavar="TRAIN_YAML",
                    help="train.yaml 路径（相对路径按工作区根解析）")
    ap.add_argument("--result-dir", default=None, help="result 目录（缺省取 YAML 的 out）")
    ap.add_argument("--doc-dir", default=None, help="报告输出目录（缺省 <实验>/doc）")
    ap.add_argument("--title", default=None, help="报告标题（同时决定 HTML 文件名）")
    args = ap.parse_args(argv)

    p = load_inputs(_resolve(args.yaml))
    result_dir = args.result_dir or p.result_dir
    doc_dir = args.doc_dir or p.doc_dir
    title = args.title or str(p.spec.report.title or p.pool_label)
    build_report(result_dir, doc_dir, title=title)
    return 0


if __name__ == "__main__":
    sys.exit(main())
