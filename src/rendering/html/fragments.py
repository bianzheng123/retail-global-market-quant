# -*- coding: utf-8 -*-
"""fragments：HTML 片段构件与转义（报告正文的原子件，`rendering.html` 的底层件）。

报告正文**直接用 HTML 组织**（不再经过 Markdown），本模块只做两件事：
1. 统一转义（数据里可能带 `<` / `&`，不转义会污染结构）；
2. 统一标签与 class，保证所有报告的版式一致。

约定：`raw=False` 时对文本做 HTML 转义；文案里需要内嵌 `<code>` / `<strong>` 时显式传 `raw=True`。
"""
from __future__ import annotations

import html as _html
from typing import Iterable, Optional, Sequence


def esc(value: object) -> str:
    """HTML 转义（不转引号，属性值场景请自行处理）。"""
    return _html.escape("" if value is None else str(value), quote=False)


def attr(value: object) -> str:
    """HTML 属性值转义（含引号）。"""
    return _html.escape("" if value is None else str(value), quote=True)


def h(level: int, text: str, *, raw: bool = True) -> str:
    """`<h1>`~`<h4>`；默认按 HTML 处理（标题里常含 `<code>`）。"""
    lv = max(1, min(int(level), 4))
    return f"<h{lv}>{text if raw else esc(text)}</h{lv}>"


def p(text: str, *, raw: bool = False, cls: Optional[str] = None) -> str:
    attr_html = f' class="{attr(cls)}"' if cls else ""
    return f"<p{attr_html}>{text if raw else esc(text)}</p>"


def ul(items: Iterable[str], *, raw: bool = False, cls: Optional[str] = None) -> str:
    lis = "".join(f"<li>{i if raw else esc(i)}</li>" for i in items)
    if not lis:
        return ""
    attr_html = f' class="{attr(cls)}"' if cls else ""
    return f"<ul{attr_html}>{lis}</ul>"


def quote(text: str, *, raw: bool = True) -> str:
    """引用块；默认按 HTML 处理（口径说明里几乎都带 `<code>`）。"""
    return f"<blockquote>{text if raw else esc(text)}</blockquote>"


def code_block(text: str) -> str:
    """命令/代码块（整体转义，避免 `<` 被当标签）。"""
    return f"<pre><code>{esc(text)}</code></pre>"


def div(inner: str, *, cls: Optional[str] = None) -> str:
    attr_html = f' class="{attr(cls)}"' if cls else ""
    return f"<div{attr_html}>{inner}</div>"


def tag(text: str, *, cls: str = "tag") -> str:
    """小圆角标签（如「← 定稿」「2 次止损」）。"""
    return f'<span class="{attr(cls)}">{esc(text)}</span>'


def muted(text: str) -> str:
    return f'<span class="muted">{esc(text)}</span>'


def cards(items: Sequence[dict]) -> str:
    """指标卡组：items = [{"label": str, "value": str, "sub": str|None}]。"""
    if not items:
        return ""
    out = []
    for it in items:
        sub = f'<div class="card-s">{it["sub"]}</div>' if it.get("sub") else ""
        out.append('<div class="card">'
                   f'<div class="card-v">{it.get("value", "—")}</div>'
                   f'<div class="card-l">{esc(it.get("label", ""))}</div>{sub}</div>')
    return f'<div class="card-grid">{"".join(out)}</div>'


def legend(entries: Sequence[tuple], *, lid: Optional[str] = None) -> str:
    """图例：[(颜色, 文字)] 或 [(颜色, 文字, 数值槽序号)]，颜色用小色条表示（与图内系列同色）。

    `lid` 给定时容器带 id，且 3 元组的第三项（数值槽序号）渲染成
    `<span class="chart-legend-v" data-i="k">` 占位——由图表脚本在鼠标悬停时把该序列
    当日值写进去（跨图统一由 `charts._legend_js` 生成）。序号给 `None` 的条目（参考线、
    事件标记这类没有对应数据序列的条目）只显示文字，不占数值槽。
    """
    if not entries:
        return ""
    items = []
    for e in entries:
        color_html, lb = e[0], e[1]
        slot = e[2] if len(e) > 2 else None
        value_html = (f'<span class="chart-legend-v" data-i="{int(slot)}"></span>'
               if slot is not None else "")
        items.append('<span class="chart-legend-item">'
                     f'<i style="background:{attr(color_html)}"></i>{esc(lb)}{value_html}</span>')
    id_attr = f' id="{attr(lid)}"' if lid else ""
    return f'<div class="chart-legend"{id_attr}>{"".join(items)}</div>'


__all__ = ["esc", "attr", "h", "p", "ul", "quote", "code_block", "div", "tag", "muted",
           "cards", "legend"]
