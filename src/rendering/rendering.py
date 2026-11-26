# -*- coding: utf-8 -*-
"""rendering/rendering：**渲染门面**（纯数据 → 人读 HTML）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: rendering/rendering.py

渲染层只吃**纯数据**：
本模块不 import `common` / 策略包 / 回测，只把声明式 `payload` 装配成单文件 HTML。
基础件仍在 `rendering/html/`（`fragments` 的转义与标签原语、`assets` 的样式、`charts` 的图）。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from rendering.html import fragments as F

#: 单文件输出的骨架（样式由 `html/assets` 提供时由调用方注入 `css`，缺省内联最小样式）
_SHELL = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style></head><body><main>{body}</main></body></html>
"""

_DEFAULT_CSS = ("body{font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif;"
                "margin:24px;color:#1f2328;line-height:1.6}main{max-width:1100px;margin:0 auto}"
                "h1{border-bottom:2px solid #d0d7de;padding-bottom:8px}"
                "table{border-collapse:collapse;margin:12px 0;width:100%}"
                "th,td{border:1px solid #d0d7de;padding:6px 10px;text-align:right}"
                "th{background:#f6f8fa;text-align:left}")


class Rendering:
    """渲染：**把纯数据装配成人读 HTML**（不重算、不读行情）。

    职责
    ----
    ① 章节装配：`payload["sections"]` 逐节出「标题 → 段落 → 要点 → 表格」；
    ② 表格：`payload` 里的 `{"columns": [...], "rows": [[...]]}` 直接转 HTML 表；
    ③ 单文件输出：样式内联，无外部依赖。

    输入输出
        `render(payload, title="")` →**HTML 字符串**（落盘由 `ExperimentFolder` 决定路径）。

    谁调用它
        `Strategy.store()`（训练报告）、`Inference.report()`（每日人读页）。

    明确不做什么
        不计算指标（`validation.backtest` / `validation.metrics`）、不 import 策略与回测、不发邮件；
        不拼输出路径（`ExperimentFolder` 唯一负责）。

    约定
        `payload` 是**声明式**的：本类只做「字段 → 标签」的机械映射，
        任何数值都必须在进来之前算好（避免「渲染层偷偷改数字」）。
    """

    def render(self, payload: Any, title: str = "") -> Any:
        """把 `payload` 装配成单文件 HTML。

        输入：`payload` = `{"title"?, "sections": [{"title"?, "paragraphs"?, "bullets"?, "table"?,
        "code"?}], "css"?}`；也接受已渲染好的字符串（原样返回，便于上层拼接）。
        输出：HTML 字符串。
        禁止：在这里改数值、在这里拼落盘路径。
        """
        if isinstance(payload, str):
            return payload
        report_data = dict(payload or {}) if isinstance(payload, Mapping) else {"sections": payload}
        doc_title = str(title or report_data.get("title") or "报告")
        parts: list[str] = [F.h(1, doc_title)]
        for section in (report_data.get("sections") or ()):
            parts.extend(self._section(section))
        body = "\n".join(part for part in parts if part)
        css = str(report_data.get("css") or _DEFAULT_CSS)
        return _SHELL.format(title=F.esc(doc_title), css=css, body=body)

    def __str__(self) -> str:
        """一行可读摘要（无 payload 时给静态说明）。"""
        return "Rendering · 声明式章节 → 单文件 HTML（样式内联、无外部依赖）"

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _section(self, section: Any) -> list[str]:
        """一节 → 若干 HTML 片段（标题 / 段落 / 要点 / 表格 / 代码块）。"""
        if isinstance(section, str):
            return [F.p(section)]
        section_data = dict(section or {}) if isinstance(section, Mapping) else {}
        out: list[str] = []
        head = section_data.get("title")
        if head:
            out.append(F.h(2, str(head)))
        for text in (section_data.get("paragraphs") or ()):
            out.append(F.p(str(text)))
        bullets = list(section_data.get("bullets") or ())
        if bullets:
            out.append(F.ul([str(b) for b in bullets]))
        table = section_data.get("table")
        if table:
            out.append(self._table(table))
        code = section_data.get("code")
        if code:
            out.append(F.code_block(str(code)))
        return out

    def _table(self, table: Any) -> str:
        """`{"columns": [...], "rows": [[...]]}` → `<table>`（单元格一律转义）。"""
        section_data = dict(table or {}) if isinstance(table, Mapping) else {}
        cols: Sequence[Any] = section_data.get("columns") or ()
        rows = section_data.get("rows") or ()
        head = "".join(f"<th>{F.esc(column_name)}</th>" for column_name in cols)
        body = "".join(
            "<tr>" + "".join(f"<td>{F.esc(cell)}</td>" for cell in row) + "</tr>"
            for row in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


__all__ = ["Rendering"]
