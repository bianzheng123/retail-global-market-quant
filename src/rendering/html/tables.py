# -*- coding: utf-8 -*-
"""tables：DataFrame → HTML 表格 + 共用数字格式化（渲染中立层的 **HTML 分支**）。

各报告线原先各自实现了一遍 `pct/num/cnt` 与 `_table`；这里收敛成唯一实现。
**邮件侧不复用本模块**（纯文本用 `rendering.email.text` 的定宽格式化，两者口径不同）。
表格口径（版式真身 `src/rendering/html/style.py`）：`to_html(index=False, classes="grid", border=0)`。
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import pandas as pd


# --------------------------------------------------------------------------- #
# 格式化
# --------------------------------------------------------------------------- #
def fmt_pct(raw_value: Any, nd: int = 2) -> str:
    """百分比文本；兼容「止损档位是网格列表」的既有口径（逐项展开）。"""
    if isinstance(raw_value, (list, tuple)):
        return "/".join(fmt_pct(item_value, nd) for item_value in raw_value)
    if raw_value is None:
        return "—"
    try:
        item_value = float(raw_value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(item_value):
        return "—"
    return f"{item_value * 100:.{nd}f}%"


def fmt_signed_pct(raw_value: Any, nd: int = 1) -> str:
    """带正负号的百分比（结论句里必须一眼分出 +/−）。"""
    if raw_value is None:
        return "—"
    try:
        item_value = float(raw_value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(item_value):
        return "—"
    return f"{item_value * 100:+.{nd}f}%"


def fmt_pp(raw_value: Any, nd: int = 2) -> str:
    """百分点差值（带正负号 + `pp` 后缀）：`0.0123` → `+1.23pp`。

    超额收益、超额年化这类「两个百分比相减」的列用它；百分比本身用 `fmt_pct`。
    """
    if raw_value is None:
        return "—"
    try:
        item_value = float(raw_value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(item_value):
        return "—"
    return f"{item_value * 100:+.{nd}f}pp"


def fmt_num(raw_value: Any, nd: int = 2) -> str:
    if raw_value is None:
        return "—"
    try:
        item_value = float(raw_value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(item_value):
        return "—"
    return f"{item_value:.{nd}f}"


def fmt_cnt(raw_value: Any) -> str:
    if raw_value is None:
        return "—"
    try:
        return f"{int(raw_value)}"
    except (TypeError, ValueError):
        return "—"


# --------------------------------------------------------------------------- #
# 表格
# --------------------------------------------------------------------------- #
EMPTY = '<p class="chart-note">（无数据）</p>'


def df_table(panel_df: Optional[pd.DataFrame], *, columns: Optional[Sequence[str]] = None,
             escape: bool = True, empty: str = EMPTY, fmt: Any=None) -> str:
    """DataFrame → HTML 表。

    escape=False 用于单元格内已含 `<b>` / `<code>` 的表格（如「← 定稿」加粗），
    传 False 前请确保内容来自代码而不是外部输入。
    """
    if panel_df is None or len(panel_df) == 0:
        return empty
    out = panel_df.reindex(columns=list(columns)) if columns else panel_df
    if fmt is not None:
        out = fmt(out)
    html = out.to_html(index=False, classes="grid", border=0, escape=escape, na_rep="—")
    # 宽表（如 13 列的达标明细）在 1060px 报告宽度里会溢出：包一层横向滚动容器
    return f'<div class="table-scroll">{html}</div>'


__all__ = ["fmt_pct", "fmt_signed_pct", "fmt_pp", "fmt_num", "fmt_cnt", "df_table", "EMPTY"]
