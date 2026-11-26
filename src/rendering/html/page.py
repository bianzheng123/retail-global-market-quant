# -*- coding: utf-8 -*-
"""page：报告装配器（HTML 直出，中立层）。

`Report` 收集**有序块**（标题 / 段落 / 列表 / 引用 / 代码 / 表格 / 图表），最后一次性输出
完整 HTML：骨架 + 统一 CSS + **内嵌** lightweight-charts + 各图表挂载脚本。

设计要点：
* **章节顺序 = 调用顺序**（旧实现把表格统一堆到文末，属于渲染缺陷）；
* 只产出 HTML，不再生成 Markdown；写盘时若同目录存在同名历史 `.md` 会一并删除，
  避免同一份报告两种载体并存；
* 图表库只在 `<head>` 里内嵌一次（`rendering.html.assets`），图表块自身只带挂载脚本。

用法：
    from rendering.html import Report, charts
    r = Report("XX 回测报告")
    r.h1("XX 回测报告").p("口径说明 …")
    r.h2("一、净值").chart(charts.lines(dates, {"策略": nav}, title="净值", base=1.0))
    r.write("experiment/xx/doc/报告_xx.html")

📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（「不参与锚点扫描的库包」清单）
"""
from __future__ import annotations

import os
from typing import Any, Iterable, Optional

from rendering.html import fragments as F
from rendering.html.assets import inline_script
from rendering.html.style import CSS
from rendering.html.tables import df_table


class Report:
    """报告构建器：块按调用顺序拼接，`html()` 产出完整文档。"""

    def __init__(self, title: str, subtitle: Optional[str] = None) -> Any:
        self.title = title
        self.subtitle = subtitle
        self._blocks: list[str] = []

    # ---- 章节构件 -------------------------------------------------------- #
    def h1(self, text: str, *, raw: bool = True) -> "Report":
        self._blocks.append(F.h(1, text, raw=raw))
        return self

    def h2(self, text: str, *, raw: bool = True) -> "Report":
        self._blocks.append(F.h(2, text, raw=raw))
        return self

    def h3(self, text: str, *, raw: bool = True) -> "Report":
        self._blocks.append(F.h(3, text, raw=raw))
        return self

    def p(self, text: str, *, raw: bool = False, cls: Optional[str] = None) -> "Report":
        self._blocks.append(F.p(text, raw=raw, cls=cls))
        return self

    def ul(self, items: Iterable[str], *, raw: bool = True) -> "Report":
        frag = F.ul(items, raw=raw)
        if frag:
            self._blocks.append(frag)
        return self

    def quote(self, text: str, *, raw: bool = True) -> "Report":
        self._blocks.append(F.quote(text, raw=raw))
        return self

    def code(self, text: str) -> "Report":
        self._blocks.append(F.code_block(text))
        return self

    def table(self, panel_df: Any, *, columns: Optional[Sequence[str]] = None,
              escape: bool = True, empty: Optional[str] = None) -> "Report":
        kw = {"columns": columns, "escape": escape}
        if empty is not None:
            kw["empty"] = empty
        self._blocks.append(df_table(panel_df, **kw))
        return self

    def chart(self, fragment: str) -> "Report":
        """插入 `rendering.html.charts` 返回的片段（空串会被忽略）。"""
        if fragment:
            self._blocks.append(fragment)
        return self

    def cards(self, items: Sequence[dict]) -> "Report":
        frag = F.cards(items)
        if frag:
            self._blocks.append(frag)
        return self

    def raw(self, html: str) -> "Report":
        """原样插入 HTML（自定义构件用，调用方自行保证转义）。"""
        if html:
            self._blocks.append(html)
        return self

    # ---- 输出 ------------------------------------------------------------ #
    def body(self) -> str:
        return "\n".join(self._blocks)

    def html(self) -> str:
        return ("<!DOCTYPE html>\n<html lang=\"zh\">\n<head>\n<meta charset=\"utf-8\">\n"
                f"<title>{F.esc(self.title)}</title>\n<style>{CSS}\n</style>\n"
                f"{inline_script()}\n</head>\n<body>\n"
                f"{self.body()}\n</body>\n</html>\n")

    def write(self, path: str) -> str:
        """写 HTML（utf-8）；顺带删除同目录同名历史 `.md`。返回实际路径。"""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as file_handle:
            file_handle.write(self.html())
        if path.lower().endswith(".html"):
            stale = path[:-5] + ".md"
            if os.path.exists(stale):
                os.remove(stale)
        return path


def page(title: str, blocks: Sequence[str]) -> str:
    """一次性版本：给定块列表直接返回完整 HTML。"""
    row_item = Report(title)
    row_item._blocks = list(blocks)
    return row_item.html()


# --------------------------------------------------------------------------- #
# 自检：`python test/rendering/test_page.py`
# --------------------------------------------------------------------------- #




__all__ = ["Report", "page"]

# 自检不在本模块：2026-11-02 起 `src/` 不保留自检代码，断言见 `test/rendering/test_page.py`。
