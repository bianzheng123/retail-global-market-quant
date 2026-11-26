# -*- coding: utf-8 -*-
"""rendering.html：**HTML 报告直出 + 交互式图表**（中立层，按输出载体分类的 HTML 分支）。

定位（见 `docs/02_开发infra/源码架构与契约.md`）：
* 中立层，**不 import** `equity_selection.multifactor.*` / `equity_selection.earnings_event.*` / `inference.*` / `data.*`；
* 被三条报告线单向调用：多因子滚动样本外报告（`equity_selection/multifactor/s7_report/wfo_report.py`）、
  事件策略报告（`equity_selection/earnings_event/report.py`）、指数择时报告（`timings/s7_report/report.py`）；
* 邮件正文（纯文本 / HTML 邮件）不在本包，见 `rendering.email`；
* 图表统一交给本包内自带的 `lightweight-charts.standalone.production.js`（v4.2.3）渲染。

模块：
    style     唯一 CSS 模板 + 语义色常量
    fragments  HTML 片段构件与转义
    tables    DataFrame → HTML 表 + 共用数字格式化
    assets    图表库内嵌（本包自带 `lightweight-charts.*.js`；缺失即 SystemExit）
    charts    声明式图表：lines / area / bars / candles / panes
    page      Report 装配器（章节顺序 = 调用顺序）

示例：
    from rendering.html import Report, charts
    r = Report("XX 回测报告")
    r.h2("一、净值").chart(charts.lines(dates, {"策略": nav, "基准": bench}, base=1.0))
    r.write("doc/报告_xx.html")

自检：`python test/rendering/test_page.py`
"""
from rendering.html import charts, fragments, style, tables
from rendering.html.page import Report, page
from rendering.html.style import CSS, PALETTE
from rendering.html.tables import df_table, fmt_cnt, fmt_num, fmt_pct, fmt_signed_pct

__all__ = ["Report", "page", "charts", "fragments", "style", "tables",
           "CSS", "PALETTE",
           "df_table", "fmt_pct", "fmt_signed_pct", "fmt_num", "fmt_cnt"]
