# -*- coding: utf-8 -*-
"""text：**纯文本邮件正文**的排版构件（`rendering.email` 的纯文本分支）。

为什么单独一个模块：邮件正文走 SMTP 纯文本（`common.util.mail.send_mail`），HTML 那套标签/样式
在这里全无用武之地；而定宽对齐（`%-16s` / `%6.1f%%`）是纯文本邮件唯一能用的「表格」手段，
各调用方原先各写一套（每日收盘信号、IC 衰减告警各一份），对齐口径容易漂。

**只吃纯数据**（格式化函数收 `float` / `None`，构件收 `str`），不 import 任何业务包。
HTML 报告请用 `rendering.html.*`；HTML 邮件请用 `rendering.email.html`。

用法：
    from rendering.email import TextMail, pct, score
    m = TextMail()
    m.line("【每日收盘信号】").line()
    m.section("一、结论").bullet("今日换仓：无")
    body = m.render()
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence, Tuple

#: 缺值占位（与 HTML 侧 `tables.EMPTY` 的「—」同字形，避免同一份报告两种占位符）
EMPTY = "—"


# --------------------------------------------------------------------------- #
# 数值格式化（纯文本口径）
# --------------------------------------------------------------------------- #
def _as_float(raw_value: Any) -> Optional[float]:
    if raw_value is None:
        return None
    try:
        float_value = float(raw_value)
    except (TypeError, ValueError):
        return None
    return float_value if math.isfinite(float_value) else None


def pct(raw_value: Any, nd: int = 1) -> str:
    """`0.1234` → `12.3%`（纯文本邮件用；不做正负号）。"""
    float_value = _as_float(raw_value)
    return EMPTY if float_value is None else f"{float_value * 100:.{nd}f}%"


def pct_signed(raw_value: Any, nd: int = 2) -> str:
    """带正负号的百分比（`-0.0123` → `-1.23%`），用于盈亏列。"""
    float_value = _as_float(raw_value)
    return EMPTY if float_value is None else f"{float_value * 100:+.{nd}f}%"


def score(raw_value: Any, nd: int = 6) -> str:
    """打分（强制带号，便于一眼分辨正负）。"""
    float_value = _as_float(raw_value)
    return EMPTY if float_value is None else f"{float_value:+.{nd}f}"


def num(raw_value: Any, nd: int = 1) -> str:
    float_value = _as_float(raw_value)
    return EMPTY if float_value is None else f"{float_value:.{nd}f}"


def pad(value: object, width: int, *, align: str = "<") -> str:
    """定宽补空格（`<` 左对齐 / `>` 右对齐）；超宽**不截断**（与 `%*s` 一致）。"""
    text = "" if value is None else str(value)
    return f"{text:{align}{int(width)}}"


def columns(cells: Sequence[object], specs: Sequence[Tuple[str, int]], *,
            sep: str = " ") -> str:
    """按 `[(align, width), …]` 逐列定宽拼一行（纯文本「表格」）。"""
    return sep.join(pad(column_name, w, align=a) for column_name, (a, w) in zip(cells, specs))


# --------------------------------------------------------------------------- #
# 正文构件
# --------------------------------------------------------------------------- #
class TextMail:
    """纯文本邮件正文装配器：**逐行追加，不做折行、不做自动缩进**。

    刻意保持「所见即所得」：每行内容由调用方决定，本类只统一
    「分节标题 / 缩进符号 / 定宽列」这三种跨邮件通用的版式，避免各调用方各写一份。
    """

    #: 分节标题两侧的装饰（`—— 一、结论 ——`）
    SECTION_WRAP = "—— {} ——"

    def __init__(self) -> None:
        self._lines: list[str] = []

    # ---- 基础 ---------------------------------------------------------- #
    def line(self, text: str = "") -> "TextMail":
        self._lines.append(text)
        return self

    def lines(self, items: Iterable[str]) -> "TextMail":
        for it in items:
            self._lines.append(it)
        return self

    def blank(self) -> "TextMail":
        self._lines.append("")
        return self

    def section(self, title: str) -> "TextMail":
        """分节标题（`—— 一、结论 ——`）。"""
        self._lines.append(self.SECTION_WRAP.format(title))
        return self

    # ---- 行内构件 ------------------------------------------------------ #
    def bullet(self, text: str, *, indent: int = 0, mark: str = "·") -> "TextMail":
        """缩进 + 圆点；`mark=""` 时只缩进。"""
        head = " " * indent + mark
        self._lines.append(f"{head} {text}" if mark else f"{head}{text}")
        return self

    def indent(self, text: str, *, indent: int = 3) -> "TextMail":
        self._lines.append(" " * indent + text)
        return self

    def kv(self, label: str, value: str, *, width: int = 10) -> "TextMail":
        """键值行（`策略      ：xxx`）。"""
        self._lines.append(f"{pad(label, width)}：{value}")
        return self

    def row(self, cells: Sequence[object], specs: Sequence[Tuple[str, int]], *,
            prefix: str = "", suffix: str = "", sep: str = " ") -> "TextMail":
        """定宽列行（`prefix + 各列 + suffix`）。"""
        self._lines.append(prefix + columns(cells, specs, sep=sep) + suffix)
        return self

    # ---- 输出 ---------------------------------------------------------- #
    def render(self) -> str:
        return "\n".join(self._lines)


__all__ = ["EMPTY", "pct", "pct_signed", "score", "num", "pad", "columns", "TextMail"]
