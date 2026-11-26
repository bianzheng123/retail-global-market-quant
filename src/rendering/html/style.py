# -*- coding: utf-8 -*-
"""style：报告的唯一 CSS 模板与语义色常量（`rendering.html` 专用，不 import 任何策略包）。

**本文件就是版式真身**：CSS 与语义色只在这里维护，报告一律由生成器产出（禁止手改 HTML、禁止另发明配色）；
需要新语义色就在这里加常量，并确认没有第二处登记同一色值。

📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（「不参与锚点扫描的库包」清单）
"""
from __future__ import annotations

# --------------------------------------------------------------------------- #
# 语义色（版式真身，唯一登记处）
# --------------------------------------------------------------------------- #
C_MAIN = "#0f3a6e"        # 主色：标题 / 强调
C_ACCENT = "#2f6fbf"      # 辅助主色：二级标题 / 策略曲线 / 买入标记
C_HEAD = "#1d4e89"        # 表头底色（白字）
C_BENCH = "#9aa9bb"       # 基准 / 参照线（灰）
C_UP = "#c0392b"          # 涨 / 正收益（红涨）
C_DN = "#1e8449"          # 跌 / 负收益（绿跌）
C_STOP = "#b4232a"        # 止损 / 风险标记
C_EARN = "#7d3c98"        # 财报事件
C_MA = "#5f6e80"          # 慢均线
C_MA_FAST = "#2f6fbf"     # 快均线
C_STOP_MA = "#e08a1e"     # 均线止损线
C_TEXT = "#26303b"        # 正文
C_MUTED = "#8a97a6"       # 弱化文字 / 图注
C_GRID = "#e6ebf2"        # 网格线
C_CARD = "#fbfcfe"        # 图表卡片底色

#: 多序列折线默认配色（按声明顺序取用，超出循环）
PALETTE = (C_ACCENT, C_BENCH, C_EARN, C_STOP_MA, C_DN, C_STOP, C_MA)

# --------------------------------------------------------------------------- #
# CSS
# --------------------------------------------------------------------------- #
_BASE_CSS = """html{background:#eef1f5;color-scheme:light}
body{font-family:-apple-system,'PingFang SC','Microsoft YaHei','Segoe UI',sans-serif;
     max-width:1060px;margin:28px auto;padding:40px 48px;background:#fff;
     border-radius:12px;box-shadow:0 2px 12px rgba(15,42,77,.10);
     color:#26303b;line-height:1.8}
h1{color:#0f3a6e;font-size:26px;border-bottom:3px solid #0f3a6e;padding-bottom:10px;margin:0 0 6px}
h2{color:#0f3a6e;font-size:19px;margin-top:34px;padding:6px 12px;background:#eaf1fa;
   border-left:5px solid #2f6fbf;border-radius:0 6px 6px 0}
h3{color:#2f6fbf;font-size:16px;margin-top:24px}
blockquote{margin:14px 0;padding:10px 16px;background:#f4f6f9;color:#5b6773;
           border-left:4px solid #b9c6d6;border-radius:0 6px 6px 0;font-size:13.5px}
table{border-collapse:collapse;margin:16px 0;font-size:13px;width:100%;
      border-radius:8px;overflow:hidden;box-shadow:0 1px 2px rgba(15,42,77,.06)}
th{background:#1d4e89;color:#fff;padding:9px 14px;text-align:right;font-weight:600;white-space:nowrap}
td{border-bottom:1px solid #e6ebf2;padding:8px 14px;text-align:right;
   font-variant-numeric:tabular-nums}
tr:nth-child(even) td{background:#f7f9fc}
tr:hover td{background:#eaf1fa}
th:first-child,td:first-child{text-align:left}
code{background:#eef2f7;color:#9a3412;padding:2px 6px;border-radius:4px;font-size:12.5px}
ul{margin:10px 0;padding-left:24px}
li{margin:4px 0}
@media print{body{box-shadow:none;margin:0;max-width:none}}"""

#: 报告专用构件（图表格 / 指标卡 / 标签）；新语义样式先登记再落到这里
_EXTRA_CSS = """pre{background:#f4f6f9;border:1px solid #e6ebf2;border-radius:8px;
    padding:10px 14px;overflow-x:auto;font-size:12.5px}
.table-scroll{overflow-x:auto;margin:16px 0}
.table-scroll table{margin:0}
pre code{background:none;color:#26303b;padding:0}
.chart-box{margin:18px 0;padding:10px 12px 6px;background:#fbfcfe;
    border:1px solid #e6ebf2;border-radius:10px}
.chart-title{font-size:13.5px;font-weight:600;color:#0f3a6e;margin:0 0 6px 2px}
/* 必须 relative：lightweight-charts 的 canvas 是绝对定位，容器 static 时时间轴 canvas
   会相对 body 定位、超出容器底部被下个元素压住（刻度只剩一条缝）。
   line-height:0 必须给：报告正文 line-height 1.8 会给内联级 wrapper 留出行距，
   整块图表下沉十几像素、时间轴被 overflow:hidden 裁掉。 */
.chart{position:relative;width:100%;line-height:0;font-size:0}
/* lightweight-charts 内部用 <table> 做布局：正文 table/th/td 样式（margin:16px、
   padding、斑马纹）会污染它，导致整块图表下移 16px、时间轴被 overflow:hidden 裁掉。
   图表容器内必须整体重置表格样式。 */
.chart table,.chart thead,.chart tbody,.chart tr,.chart th,.chart td{
    margin:0;padding:0;border:0;background:none;box-shadow:none;border-radius:0;
    text-align:left;font-variant-numeric:normal;white-space:normal;line-height:0}
.chart table{border-collapse:separate;border-spacing:0;width:100%;overflow:visible}
.chart tr:nth-child(even) td,.chart tr:hover td{background:none}
.chart-note{font-size:12px;color:#8a97a6;margin:6px 2px 2px;line-height:1.6}
.chart-empty{margin:18px 0;padding:14px 16px;background:#f7f9fc;border:1px dashed #dbe3ec;
    border-radius:10px;color:#8a97a6;font-size:13px}
.chart-legend{font-size:12.5px;color:#5b6773;margin:0 2px 6px;
    display:flex;flex-wrap:wrap;align-items:center;row-gap:4px}
.chart-legend-item{white-space:nowrap}
.chart-legend i{display:inline-block;width:10px;height:3px;border-radius:2px;
    margin:0 5px 0 12px;vertical-align:middle}
.chart-legend-item:first-child i{margin-left:0}
/* 图例数值槽：hover 时逐项显示当日值（charts._legend_js 填 textContent）。
   tabular-nums 防数字宽度变化抖动；is-hover 时才预留宽度，平时不白占版面。 */
.chart-legend-v{display:inline-block;margin-left:5px;font-weight:600;
    color:#26303b;font-variant-numeric:tabular-nums}
.chart-legend.is-hover .chart-legend-v{min-width:3.6em}
.card-grid{display:flex;gap:14px;margin:18px 0;flex-wrap:wrap}
.card{flex:1 1 200px;background:#f7f9fc;border:1px solid #e6ebf2;border-radius:10px;
    padding:14px 18px}
.card-v{font-size:24px;font-weight:700;color:#0f3a6e;
    font-variant-numeric:tabular-nums;letter-spacing:-.5px}
.card-l{font-size:12px;color:#5b6773;margin-top:2px}
.card-s{font-size:12px;color:#8a97a6;margin-top:4px}
.tag{font-size:11.5px;font-weight:500;color:#b4232a;background:#fdecec;
    border-radius:999px;padding:2px 8px;vertical-align:middle}
.muted{font-size:12px;color:#8a97a6;font-weight:400;margin-left:6px}
.grid2{display:flex;gap:22px;flex-wrap:wrap;align-items:flex-start}
.grid2>div{flex:1 1 420px}"""

CSS = _BASE_CSS + "\n" + _EXTRA_CSS

__all__ = ["CSS", "PALETTE", "C_MAIN", "C_ACCENT", "C_HEAD", "C_BENCH", "C_UP", "C_DN",
           "C_STOP", "C_EARN", "C_MA", "C_MA_FAST", "C_STOP_MA", "C_TEXT", "C_MUTED",
           "C_GRID", "C_CARD"]
