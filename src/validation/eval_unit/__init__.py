# -*- coding: utf-8 -*-
"""validation.eval_unit：**评估单元**与评估单元册（训练流程第二段的输入契约）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: validation/eval_unit/eval_unit.py

原名 `validation.sample`（`Sample` / `SampleSet`）：改名只为消除「sample」与「数据样本」的歧义，
字段（三段显式区间 + 月数 + 溯源 `meta`）、校验（`train < valid < test`、`id` 唯一）与
用法一律不变。`id` 同时是产物目录名（`fold<YYYYMM>`）与断点续跑键，`to_fold_window()` 仍是
折产物契约的入口。2026-11-15 起只有 `kind="fold"` 一种（「只切一次」的 `single` 已下线）。
"""
from validation.eval_unit.eval_unit import (  # noqa: F401
    DEFAULT_MONTHS,
    FOLD,
    Span,
    KINDS,
    EvalUnit,
    EvalUnitSet,
)

__all__ = ["Span", "FOLD", "KINDS", "DEFAULT_MONTHS", "EvalUnit", "EvalUnitSet"]
