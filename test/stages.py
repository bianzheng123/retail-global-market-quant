#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分步运行入口（调试用）：只跑 8 步里的**某一步**，或列出步骤表。

    python test/stages.py <train.yaml>          # 列出 s1~s8（步号 · 阶段 · 职责）
    python test/stages.py <train.yaml> s3       # 只跑第 3 步（单因子筛选）
    python test/stages.py <train.yaml> s8       # 只跑第 8 步（定稿 predict.yaml + 报告）

步骤名三种写法等价：全名 `s3_single_filter` / 简写 `s3` / 序号 `3`。
归一化在 `equity_selection.multifactor.stages.resolve_step`；**旧业务别名（`screen` / `pool` /
`factors` / `strategy` …）已下线**，写了直接报错。

**与 `train.py` 的分工**：`train.py --config <yaml>` 一次跑完 8 步（正式训练）；
本脚本是调试口，**直接调 `stages.py` 的 8 个步骤函数**——与全链路是同一份代码，
不存在第二份编排（旧版这里复制过一遍 8 段，已删除）。入参从 `load_inputs()` 的派生结果取
（同一份池/候选/口径，不会跑出两套配置）。

**没有 `--out`**：结果目录恒取 YAML 的 `out`（与 `train.py` 一致，避免「结果落在哪」两个来源）。

本目录不放 `__init__.py`（根级 `test` 与标准库同名），一律按脚本直跑。
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))          # test/
_WS = os.path.dirname(_HERE)                                # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.stages import (  # noqa: E402
    STEPS, load_inputs, resolve_step,
    step1_stock_candidates, step2_preprocess, step3_single_filter, step4_group_filter,
    step5_composite, step6_backtest, step7_report,
)
from common.util import monitor as mon  # noqa: E402

#: 步骤名 → 编排层的同一个函数（`run_stages()` 调的就是这些）
STEP_FUNCS = {
    "s1_stock_candidates": step1_stock_candidates,
    "s2_preprocess": step2_preprocess,
    "s3_single_filter": step3_single_filter,
    "s4_group_filter": step4_group_filter,
    "s5_composite": step5_composite,
    "s6_backtest": step6_backtest,
    "s7_report": step7_report,
}


def _pad(text: str, width: int) -> str:
    """按显示宽度补齐（中文占 2 列）。"""
    w = sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)
    return text + " " * max(width - w, 1)


def print_steps(yaml_path: str) -> None:
    print(f"[stages] {os.path.relpath(yaml_path, _WS)} 的 7 步（顺序固定）：")
    print(f"  {_pad('步号 · 阶段', 30)}职责")
    for order, name, duty in STEPS:
        print(f"  {_pad(f'{order}. {name}', 30)}{duty}")
    print("\n用法：python test/stages.py <yaml> <步骤>（如 s3 / 3 / s3_single_filter）；"
          "\n全链路请用：python train.py --config <yaml>")


def run_step(p, name: str):
    """跑单步：直调 `stages.py` 的步骤函数（与全链路同一份代码）。

    `p` 是 `TrainInputs`（`load_inputs()` 的产物）。第 ④ 步不传 state，编排层会按
    同一契约重建 s3 的内存 state（单步没在本进程跑过 ③）。
    """
    return STEP_FUNCS[name](p)


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="test/stages.py",
        description="分步运行（调试用）：只跑 7 步里的某一步；全链路请用 train.py",
        epilog="步骤名：s3_single_filter / s3 / 3；旧别名 screen、pool、factors 等已下线。"
               "结果目录恒取 YAML 的 out。")
    ap.add_argument("yaml", metavar="TRAIN_YAML",
                    help="train.yaml 路径（相对路径按工作区根解析）")
    ap.add_argument("step", nargs="?", default=None, metavar="STEP",
                    help="要跑的步骤（缺省 = 只列步骤表，不执行）")
    args = ap.parse_args()

    yaml_path = args.yaml if os.path.isabs(args.yaml) else os.path.join(_WS, args.yaml)
    if not os.path.exists(yaml_path):
        raise SystemExit(f"[stages] 找不到配置：{yaml_path}")
    if args.step is None:
        print_steps(yaml_path)
        return 0

    p = load_inputs(yaml_path)
    name = resolve_step(args.step)
    print(f"[stages] {os.path.relpath(yaml_path, _WS)} → 只跑 {name}"
          f"（结果目录 {os.path.relpath(p.result_dir, _WS)}）", flush=True)
    # 旁路监控：单步执行也是一个「运行」，开跑/收尾都记一笔（看板与全链路同一种卡片）
    mon.begin_run(experiment=os.path.basename(str(p.result_dir).rstrip(os.sep)),
                  config=str(yaml_path), result_dir=str(p.result_dir), workspace=_WS,
                  method="multifactor", mode="single-step", line=mon.LINE_MULTIFACTOR)
    mon.emit("run_start", stage=name, stages=list(name for _, name, _ in STEPS),
             start=str(getattr(p.pool_spec, "start", "") or ""),
             end=str(getattr(p.pool_spec, "end", "") or ""))
    try:
        run_step(p, name)
    except BaseException as exc:                       # 失败也要在看板上收尾（含 Ctrl-C）
        mon.emit("run_end", ok=False, error=f"{type(exc).__name__}: {exc}")
        raise
    mon.emit("run_end", ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
