# -*- coding: utf-8 -*-
"""html：**HTML 邮件正文**的版式构件（`rendering.email` 的 HTML 分支）。

与 `rendering.html` 的分工（很重要，别混用）：

| | `rendering.html` | `rendering.email.html`（本模块） |
|---|---|---|
| 载体 | 落盘的 `.html` 报告（浏览器打开） | 邮件正文（QQ 邮箱 / Gmail / Outlook 客户端渲染） |
| 样式 | `<head><style>` 外置 CSS + 内嵌 JS 图表 | **只能内联 `style=`**：邮件客户端会剥掉 `<style>`、`<script>`、`class` |
| 宽度 | 1060px 卡片报告 | ≤ 820px 单列，窄屏可读 |
| 交互 | lightweight-charts（悬停 / 缩放） | 无（邮件里不能跑 JS） |

所以本模块不 import `rendering.html` 的 CSS，也不复用它的 class——它给的是
「邮件里能用的最小版式集」：外壳 / 标题 / 信息块 / 表格 / 脚注 / 转义。

**只吃纯数据**（`str` / `int`），单元格值请调用方先用 `esc()` 转义（本模块对 `rows`
里的 HTML 片段按原样拼接，不二次转义）。

用法：
    from rendering.email import html as H
    body = H.box("持仓 <b>2</b>/8 只")
    body += H.table(["代码", "操作"], H.tr(["AAPL", "卖出"]), head_bg="#ffe6e6")
    mail = H.page("<h2>标题</h2>" + body)
"""
from __future__ import annotations

import html as _html
from typing import Iterable, Optional, Sequence

# --------------------------------------------------------------------------- #
# 版式常量（内联样式；改这里 = 改所有 HTML 邮件的观感）
# --------------------------------------------------------------------------- #
#: `<body>` 内联样式：等宽上限 820px、居中、深灰正文
BODY_STYLE = ("font-family:-apple-system,'PingFang SC',Arial;max-width:820px;"
              "margin:auto;color:#222")
#: 表格属性：描边 + 单元格留白 + 满宽 + 13px（邮件客户端只认这种老式写法）
TABLE_ATTRS = ('border="1" cellpadding="6" cellspacing="0" '
               'style="border-collapse:collapse;width:100%;font-size:13px"')
#: 主标题（章节底的粗分隔线）
H2_STYLE = "border-bottom:2px solid #333;padding-bottom:8px"
#: 子标题（①②③ 节）
H3_STYLE = ""
#: 信息块默认底色 / 左边条
BOX_BG = "#f5f5f5"
BOX_BORDER = "#666"
#: 弱化说明文字
NOTE_STYLE = "font-size:12px;color:#666"
#: 页脚（细上分隔线）
FOOTER_STYLE = ("font-size:11px;color:#999;margin-top:20px;"
                "border-top:1px solid #ddd;padding-top:8px")
#: 表格「无数据」行文字色
EMPTY_COLOR = "#888"


# --------------------------------------------------------------------------- #
# 基础构件
# --------------------------------------------------------------------------- #
def esc(value: object) -> str:
    """HTML 转义（含引号，便于直接放进属性）。单元格里的 `<b>` 请自行保留原样。"""
    return _html.escape("" if value is None else str(value), quote=True)


def page(body: str, *, body_style: Optional[str] = None) -> str:
    """邮件外壳：`<html><body style=…>` + 正文 + 收尾（无 `<head>`，邮件不需要）。"""
    style = BODY_STYLE if body_style is None else body_style
    return f'<html><body style="{style}">{body}</body></html>'


def h2(text: str, *, style: Optional[str] = None) -> str:
    return f'<h2 style="{H2_STYLE if style is None else style}">{text}</h2>'


def h3(text: str, *, style: Optional[str] = None) -> str:
    st = H3_STYLE if style is None else style
    return f"<h3>{text}</h3>" if not st else f'<h3 style="{st}">{text}</h3>'


def box(inner: str, *, bg: str = BOX_BG, border: str = BOX_BORDER) -> str:
    """信息块（灰底 + 左色条），用于「持仓 N/8 · 总仓位 …」这类摘要行。"""
    return (f'<p style="background:{bg};padding:10px;'
            f'border-left:4px solid {border}">{inner}</p>')


def note(inner: str, *, style: Optional[str] = None) -> str:
    return f'<p style="{NOTE_STYLE if style is None else style}">{inner}</p>'


def footer(inner: str, *, style: Optional[str] = None) -> str:
    return f'<p style="{FOOTER_STYLE if style is None else style}">{inner}</p>'


# --------------------------------------------------------------------------- #
# 表格
# --------------------------------------------------------------------------- #
def tr(cells: Iterable[str], *, bg: Optional[str] = None) -> str:
    """一行（`cells` 已是 HTML 片段：“用前先 `esc()`”）。"""
    style = f' style="background:{bg}"' if bg else ""
    return f"<tr{style}>" + "".join(f"<td>{cell_html}</td>" for cell_html in cells) + "</tr>"


def th_row(headers: Iterable[str], *, bg: Optional[str] = None) -> str:
    """表头行（`headers` 是纯文字，本函数负责转义）。"""
    style = f' style="background:{bg}"' if bg else ""
    return f"<tr{style}>" + "".join(f"<th>{esc(h)}</th>" for h in headers) + "</tr>"


def empty_row(colspan: int, text: str) -> str:
    """「本表无数据」占位行（灰字、跨列）。"""
    return (f'<tr><td colspan="{int(colspan)}" '
            f'style="color:{EMPTY_COLOR}">{esc(text)}</td></tr>')


def table(headers: Sequence[str], body: str, *, head_bg: Optional[str] = None) -> str:
    """带表头的表：`<table …>` 换行 + 表头行 + body + `</table>`（与历史邮件逐字一致）。"""
    return f"<table {TABLE_ATTRS}>\n{th_row(headers, bg=head_bg)}{body}</table>"


__all__ = ["BODY_STYLE", "TABLE_ATTRS", "H2_STYLE", "H3_STYLE", "BOX_BG", "BOX_BORDER",
           "NOTE_STYLE", "FOOTER_STYLE", "EMPTY_COLOR",
           "esc", "page", "h2", "h3", "box", "note", "footer",
           "tr", "th_row", "empty_row", "table"]
