#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""scripts.report_index_family：**指数择时族级汇总报告**的唯一可执行入口。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md（§10「族级汇总报告」小节）

## 它是什么

把一个择时主题目录下各档 `result/` 的折外读数拼成**一份** HTML，
回答「这个主题里各指数各自的择时表现如何、谁值得继续用」。单档报告由 `train.py` 自动重出，
本脚本只在人要横向比族内各档时手动跑；**不重算任何指标**（只转写各档已落盘产物）。
档数、市场分组与残样本提示由报告模块按实际成员动态生成，因此同一入口可用于单市场主题。

## 用法

```bash
# A 股指数择时主题：扫该主题下各档 result/，写 <主题目录>/doc/汇总_族内表现.html
.venv/bin/python scripts/report_index_family.py --root experiment/keep/择时-A股-指数择时

# 港股指数择时主题
.venv/bin/python scripts/report_index_family.py --root experiment/keep/择时-港股-指数择时

# 换输出路径
.venv/bin/python scripts/report_index_family.py --root experiment/keep/择时-港股-指数择时 \
    --out /tmp/择时_港股_汇总.html
```

`--root` **必传**：不同市场分属不同主题目录，没有可用的通用默认值（写死默认值等于让
「忘了传参」的人误读另一市场的报告）。

## 前置条件

每档必须有 `result/{report.json,scan.csv,wfo_folds.csv,wfo_oos_nav.csv}`；缺任一即报错并给出
该档的重跑命令（不渲染半份报告）。

## 不做什么

不选档、不排名次、不给仓位建议；不修改任何 `result/` 或 `doc/` 下的既有文件。
"""
from __future__ import annotations

import argparse
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

DEFAULT_NAME = "汇总_族内表现.html"


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(_WS, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="指数择时族级汇总报告：扫主题目录下各档 result/，输出一份 HTML（只转写不重算）")
    parser.add_argument("--root", required=True,
                        help="主题目录（含若干 <档>/result/ 子目录），如 experiment/keep/择时-A股-指数择时")
    parser.add_argument("--out", default=None,
                        help="输出 html；默认 <root>/doc/%s" % DEFAULT_NAME)
    args = parser.parse_args(argv)

    from timings.s7_report.family import build_family_report

    root = _resolve(args.root)
    out_html = _resolve(args.out) if args.out else os.path.join(root, "doc", DEFAULT_NAME)
    path = build_family_report(root, out_html)
    print("[index-family] 族目录 %s" % os.path.relpath(root, _WS))
    print("[index-family] 报告 %s" % os.path.relpath(path, _WS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
