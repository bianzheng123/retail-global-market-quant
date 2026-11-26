# -*- coding: utf-8 -*-
"""inference.report：统一推理的**人读呈现适配层**（HTML 报告 + 纯文本邮件正文，同源）。

## 分工（2026-11-11 起）

| 谁 | 做什么 |
|---|---|
| `rendering.html` | HTML 报告的骨架 / CSS / 表格 / 图表（本模块只往里塞章节） |
| `rendering.email.signal_daily` | 纯文本邮件正文的排版与文案（收 payload，返回 `(subject, body)`） |
| **本模块** | 「`RunReport` / `StrategySignal` → 纯数据 payload」的**唯一**映射点 + 本报告局部样式 |

渲染层是中立层，不认识 `RunReport`（反过来 import 会形成环，也会被 `scripts/smoke.py`
第 19 项拦下），所以「取字段」这段必须留在这里。

## 为什么只渲染一份数据

旧链路里「控制台打印」「邮件正文」「报告」是三套格式串，任何一处改字段都要改三遍，
且经常出现「邮件说换仓、报告说没换」这类不同步。本模块只接受 `RunReport`，
HTML 与纯文本都由它派生——**数据只有一份**，展示分两块。

## 视觉约定

- 复用 `rendering.html.Report` 的骨架与 CSS（`src/rendering/html/` 是项目唯一标准实现），
  只在本报告内追加 `inv-*` 局部样式（不改进 `rendering/html/style.py`，避免影响其它报告）；
- **状态双编码**：颜色块 + 文字徽章（色弱也能读），失败原因用等宽字体便于复制命令；
- 表格数值右对齐 + 等宽数字（`tabular-nums`），窄屏横向滚动而不是压缩字号；
- 打印友好：卡片 `break-inside: avoid`，A4 可读。

## 不做的事

- 不画曲线（本报告没有时间序列；调 `charts.*` 会内嵌图表库，白增体积）；
- 不写 `.md`（项目规范：报告只产 HTML，`rendering.html.Report.write` 会自动清理同名 `.md`）；
- 不碰账户（手数 / 金额 / 买卖差额一概没有——账户状态由用户自己对照券商）。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from rendering.email.signal_daily import (
    rebalance_dates,
    rebalance_text,
    render_text as render_text_mail,
)
from rendering.html import Report
from rendering.html.fragments import attr, esc

from . import history as history_mod
from .contract import (
    STATUS_FAILED,
    STATUS_OK,
    StrategySignal,
)
from .orchestrator import RunReport

#: 状态 → (人读标签, 主色, 底色)
_STATUS_STYLE: Dict[str, Tuple[str, str, str]] = {
    STATUS_OK: ("成功", "#1e8e5a", "#e8f6ee"),
    STATUS_FAILED: ("失败", "#c0392b", "#fdecec"),
}

_MARKET_LABEL = {"cn": "A股", "hk": "港股", "us": "美股"}

#: 本报告局部样式（只影响 `inv-*` 类，不改 rendering.html 全局 CSS）
_LOCAL_CSS = """
<style>
.inv-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px;margin:18px 0}
.inv-card{background:#fff;border:1px solid #e6ebf2;border-left:4px solid #8a97a6;border-radius:10px;
  padding:14px 18px 10px;break-inside:avoid}
.inv-card.ok{border-left-color:#1e8e5a}
.inv-card.stale{border-left-color:#c9861a;background:#fffdf8}
.inv-card.failed{border-left-color:#c0392b;background:#fffafa}
.inv-h{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.inv-name{font-size:17px;font-weight:600;color:#0f3a6e}
.inv-badge{font-size:12px;font-weight:600;border-radius:999px;padding:2px 9px;margin-left:auto}
.inv-badge.ok{color:#1e8e5a;background:#e8f6ee}
.inv-badge.stale{color:#c9861a;background:#fdf3e2}
.inv-badge.failed{color:#c0392b;background:#fdecec}
.inv-tag{font-size:11.5px;color:#5b6773;background:#f2f5fa;border-radius:6px;padding:1px 7px}
.inv-meta{font-size:13px;color:#4a5160;margin:4px 0 10px;line-height:1.7}
.inv-meta b{color:#1a1d24;font-variant-numeric:tabular-nums}
.inv-meta .hl{color:#b4232a;font-weight:600}
.inv-card table.grid{font-size:13px;width:100%}
.inv-card table.grid td.num,.inv-card table.grid th.num{text-align:right;font-variant-numeric:tabular-nums}
.inv-err{background:#fdecec;border:1px solid #f3c8c4;border-radius:8px;padding:10px 12px;margin:8px 0;
  font-size:13px;color:#7d1d16;white-space:pre-wrap}
.inv-err code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}
.inv-note{font-size:12.5px;color:#5b6773;margin:6px 0 0}
.inv-note li{margin:2px 0}
@media (max-width:780px){.inv-grid{grid-template-columns:1fr}
  .inv-card .table-scroll{overflow-x:auto}.inv-card table.grid{min-width:420px}}
@media print{.inv-grid{display:block}.inv-card{margin:10px 0;break-inside:avoid}}
</style>
"""


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _pct(metric_value: Any, nd: int = 1) -> str:
    if metric_value is None:
        return "—"
    try:
        return f"{float(metric_value) * 100:.{nd}f}%"
    except (TypeError, ValueError):
        return "—"


def _score(metric_value: Any) -> str:
    if metric_value is None:
        return "—"
    try:
        return f"{float(metric_value):+.6f}"
    except (TypeError, ValueError):
        return "—"


def _rebalance_text(sig: StrategySignal) -> str:
    """换仓说法：口径实现在 `rendering.email.signal_daily`（HTML 与纯文本共用一套文案）。"""
    return rebalance_text(sig.is_rebalance)


def _rebalance_dates(sig: StrategySignal) -> str:
    return rebalance_dates(sig.rebalance)


def _holdings_table(sig: StrategySignal) -> str:
    return _holdings_table_payload([
        {"rank": h.rank, "code": h.code, "name": h.name, "score": h.score,
         "position": h.position, "level": h.extras.get("level")} for h in sig.holdings])


def _holdings_table_payload(rows_in: List[Dict[str, Any]]) -> str:
    """持仓明细表（单策略页与卡片共用；`rows` 是 payload 里的纯数据行）。"""
    if not rows_in:
        return '<p class="inv-note">（空仓：目标持仓 0 只）</p>'
    rows: List[str] = []
    for h in rows_in:
        name = esc(h.get("name") or "—")
        extras = ""
        if h.get("level"):
            extras = f' <span class="inv-tag">第 {int(h["level"])} 档</span>'
        rows.append(
            f"<tr><td>{int(h.get('rank') or 0)}</td><td>{esc(h.get('code') or '')}</td>"
            f"<td>{name}{extras}</td>"
            f'<td class="num">{_score(h.get("score"))}</td>'
            f'<td class="num">{_pct(h.get("position"))}</td></tr>')
    return (
        '<div class="table-scroll"><table class="grid">'
        "<thead><tr><th>名次</th><th>代码</th><th>名称</th>"
        '<th class="num">打分</th><th class="num">仓位（占总资产）</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>")


def _diff_table(diff_dict: Dict[str, Any], *, left: str, right: str) -> str:
    """两块持仓对比的小表（新增 / 剔除 / 保留同表，靠「变化」列区分）。"""
    if not diff_dict or not diff_dict.get("ok"):
        notes = "；".join(str(n) for n in (diff_dict or {}).get("notes") or ["暂无可比数据"])
        return f'<p class="inv-note">{esc(notes)}</p>'
    b, o = diff_dict.get("base") or {}, diff_dict.get("other") or {}
    sw = diff_dict.get("stock_weight") or {}
    head = (
        f'<p class="inv-note">{esc(left)} <b>{esc(b.get("exec_day") or "—")}</b>'
        f'（信号日 {esc(b.get("asof") or "—")}） → {esc(right)} '
        f'<b>{esc(o.get("exec_day") or "—")}</b>'
        f'（信号日 {esc(o.get("asof") or "—")}）<br>'
        f'持仓 <b>{int(b.get("n") or 0)} 只 → {int(o.get("n") or 0)} 只</b>'
        f'（新增 {int(diff_dict.get("n_added") or 0)} / 剔除 {int(diff_dict.get("n_removed") or 0)}）'
        f' ｜ 股票仓位 <b>{_pct(sw.get("base"), 0)} → {_pct(sw.get("other"), 0)}</b>'
        f'（{("+" if (sw.get("delta") or 0) >= 0 else "")}'
        f'{(sw.get("delta") or 0) * 100:.1f}pp）</p>')
    rows: List[str] = []
    for h in diff_dict.get("added") or []:
        rows.append(f'<tr><td>新增</td><td>{esc(h.get("code") or "")}</td>'
                    f'<td>{esc(h.get("name") or "—")}</td><td class="num">—</td>'
                    f'<td class="num">{int(h.get("rank") or 0)}</td>'
                    f'<td class="num">—</td><td class="num">{_pct(h.get("position"))}</td></tr>')
    for h in diff_dict.get("removed") or []:
        rows.append(f'<tr><td>剔除</td><td>{esc(h.get("code") or "")}</td>'
                    f'<td>{esc(h.get("name") or "—")}</td>'
                    f'<td class="num">{int(h.get("rank") or 0)}</td>'
                    f'<td class="num">—</td><td class="num">{_pct(h.get("position"))}</td>'
                    f'<td class="num">—</td></tr>')
    for h in diff_dict.get("kept") or []:
        rows.append(f'<tr><td>保留</td><td>{esc(h.get("code") or "")}</td>'
                    f'<td>{esc(h.get("name") or "—")}</td>'
                    f'<td class="num">{int(h.get("prev_rank") or 0)}</td>'
                    f'<td class="num">{int(h.get("rank") or 0)}</td>'
                    f'<td class="num">{_pct(h.get("prev_position"))}</td>'
                    f'<td class="num">{_pct(h.get("position"))}</td></tr>')
    if not rows:
        rows.append('<tr><td colspan="7" style="color:#888">持仓完全一致</td></tr>')
    table = (
        '<div class="table-scroll"><table class="grid">'
        "<thead><tr><th>变化</th><th>代码</th><th>名称</th>"
        '<th class="num">上期名次</th><th class="num">本期名次</th>'
        '<th class="num">上期仓位</th><th class="num">本期仓位</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>")
    tail = ""
    for n in diff_dict.get("notes") or []:
        tail += f'<p class="inv-note">· {esc(n)}</p>'
    return head + table + tail


def _ic_table(ic: Dict[str, Any]) -> str:
    """在线 IC 表（每个因子一行；告警因子排前，由 `history.load_live_ic` 保证顺序）。"""
    if not ic or not ic.get("ok"):
        notes = "；".join(str(n) for n in (ic or {}).get("notes") or ["没有可展示的在线 IC 数据"])
        return f'<p class="inv-note">{esc(notes)}</p>'
    windows = list(ic.get("windows") or [])
    rows: List[str] = []
    for row_item in ic.get("rows") or []:
        roll = " ｜ ".join(
            f"{w} 日 {_score_nd(row_item.get('ic_roll%s' % w), 4)}"
            f"（分位 {_pct(row_item.get('pct%s' % w), 1)}"
            + ("" if row_item.get("icir%s" % w) is None
               else f"，ICIR {_score_nd(row_item.get('icir%s' % w), 3)}")
            + "）"
            for w in windows)
        badge = ('<span class="inv-tag" style="color:#b4232a">⚠ 告警</span>'
                 if row_item.get("alert") else "正常")
        rows.append(
            f'<tr><td>{esc(row_item.get("factor_id") or "—")}</td>'
            f'<td class="num">{_score_nd(row_item.get("ic_last"), 4)}</td>'
            f"<td>{roll}</td>"
            f'<td class="num">{row_item.get("neg_streak")}</td>'
            f'<td class="num">{row_item.get("n")}</td>'
            f"<td>{badge}</td></tr>")
    head = (
        f'<p class="inv-note">截止 <b>{esc(ic.get("through") or "—")}</b> ｜ '
        f'forward {esc(ic.get("forward_days") or "—")} 个交易日 ｜ 截面 Rank IC ｜ '
        f'告警 <b>{int(ic.get("n_alert") or 0)}/{int(ic.get("n_factors") or 0)}</b> 个因子 ｜ '
        f'判据：滚动均值历史分位 &lt; {_pct(ic.get("pct_threshold"), 0)} 或连续负 &gt;= '
        f'{esc(ic.get("neg_streak"))} 期</p>')
    return (
        head + '<div class="table-scroll"><table class="grid">'
        "<thead><tr><th>因子</th><th class=\"num\">最新 IC</th><th>滚动均值（分位）</th>"
        '<th class="num">连续负</th><th class="num">有效样本</th><th>状态</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>")


def _candidates_html(cand: Dict[str, Any], held_codes: set) -> str:
    """候选股全量清单（默认折叠）。

    2026-11-13 用户口径修正：**邮件**不再列个股（见 `rendering/email/signal_daily.py`），
    但 HTML 报告是详读入口，本表保留全量折叠视图（人读需要能查「今天池里都有谁」）。
    """
    if not cand or not cand.get("ok"):
        notes = "；".join(str(n) for n in (cand or {}).get("notes") or ["暂无可展示的候选股"])
        return f'<p class="inv-note">{esc(notes)}</p>'
    rows: List[str] = []
    for row_item in cand.get("rows") or []:
        code = str(row_item.get("code") or "")
        rows.append(
            f"<tr><td>{int(row_item.get('rank') or 0)}</td><td>{esc(code)}</td>"
            f"<td>{esc(row_item.get('name') or '—')}</td>"
            f'<td class="num">{_score(row_item.get("score"))}</td>'
            f'<td>{"★" if code in held_codes else ""}</td></tr>')
    pool = str(cand.get("pool") or "").strip() or "当日池"
    return (
        f'<p class="inv-note">候选池：{esc(pool)}<br>'
        f'当日成分 <b>{len(rows)}</b> 只 ｜ ★ = 该期持仓 ｜ '
        f'打分 = 池内因子截面 z 加权合成（越高越优先） ｜ 池定义固定，名次与打分都只在池内</p>'
        f'<details><summary>展开全量候选股（{len(rows)} 只）</summary>'
        '<div class="table-scroll"><table class="grid">'
        "<thead><tr><th>池内名次</th><th>代码</th><th>名称</th>"
        '<th class="num">打分</th><th>持仓</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div></details>")


def _score_nd(metric_value: Any, nd: int) -> str:
    if metric_value is None:
        return "—"
    try:
        return f"{float(metric_value):+.{int(nd)}f}"
    except (TypeError, ValueError):
        return "—"


# --------------------------------------------------------------------------- #
# 单卡
# --------------------------------------------------------------------------- #
def _card(sig: StrategySignal, payload: Optional[Dict[str, Any]] = None) -> str:
    label, color, _bg = _STATUS_STYLE.get(sig.status, ("未知", "#8a97a6", "#f6f8fc"))
    # 策略线的人读标签由策略模块 `STRATEGY.label` 声明，第 4 步写进 `provenance["label"]`；
    # 本模块不认识任何具体策略（`sig.kind` 只作兜底）。
    kind = str(sig.provenance.get("label") or sig.kind or "—")
    market = _MARKET_LABEL.get(sig.market, sig.market or "—")

    head = (
        '<div class="inv-h">'
        f'<span class="inv-name">{esc(sig.strategy)}</span>'
        f'<span class="inv-tag">{esc(kind)}</span>'
        f'<span class="inv-tag">{esc(market)}</span>'
        f'<span class="inv-badge {attr(sig.status)}">● {esc(label)}</span>'
        "</div>"
    )

    if sig.status == STATUS_FAILED:
        body = (
            f'<div class="inv-meta">信号日 <b>{esc(sig.asof or "—")}</b>'
            f" ｜ 数据最新 <b>{esc(sig.latest_trade_day or '—')}</b></div>"
            f'<div class="inv-err"><b>本策略本次没有可用信号</b>\n<code>{esc(sig.error)}</code></div>'
        )
        if sig.notes:
            body += '<ul class="inv-note">' + "".join(f"<li>{esc(n)}</li>" for n in sig.notes) + "</ul>"
        return f'<section class="inv-card failed">{head}{body}</section>'

    meta = (
        f'<div class="inv-meta">信号日 <b>{esc(sig.asof)}</b>'
        f" ｜ 数据最新 <b>{esc(sig.latest_trade_day or sig.asof)}</b>"
        f" ｜ 今日是否换仓 <span class='hl'>{esc(_rebalance_text(sig))}</span>"
        f' ｜ 股票仓位 <b>{_pct(sig.stock_weight, 0)}</b>'
        f' ｜ 现金 <b>{_pct(sig.cash_weight, 0)}</b>'
        + (f"（融资 {sig.financing():.0%}，杠杆 {sig.leverage():.2f}x）"
           if sig.financing() > 0 else "")
        + f" ｜ 持仓 <b>{sig.n_holdings()}</b> 只"
        + (f"<br>{esc(_rebalance_dates(sig))}" if _rebalance_dates(sig) else "")
        + "</div>"
    )
    body = meta + _holdings_table(sig)
    if payload:
        body += '<p class="inv-note"><b>调仓日持仓变化（上一 → 最近）</b></p>'
        body += _diff_table(payload.get("rebalance_change") or {},
                            left="上一调仓日", right="最近调仓日")
        body += '<p class="inv-note"><b>今日模型 top N vs 最近调仓日持股</b></p>'
        body += _diff_table(payload.get("drift") or {}, left="最近调仓日", right="今日模型")
        body += '<p class="inv-note"><b>因子在线 IC</b></p>'
        body += _ic_table(payload.get("live_ic") or {})
    if sig.notes:
        body += '<ul class="inv-note">' + "".join(f"<li>{esc(n)}</li>" for n in sig.notes) + "</ul>"
    return f'<section class="inv-card {attr(sig.status)}">{head}{body}</section>'


# --------------------------------------------------------------------------- #
# 汇总条
# --------------------------------------------------------------------------- #
def _conclusion_cards(report: RunReport) -> List[dict]:
    counts = report.counts()
    rebal = [series_value.strategy for series_value in report.signals
             if series_value.status != STATUS_FAILED and series_value.is_rebalance]
    pos = "、".join(
        f"{series_value.strategy} 股 {_pct(series_value.stock_weight, 0)}/现 {_pct(series_value.cash_weight, 0)}"
        for series_value in report.signals if series_value.status != STATUS_FAILED) or "—"
    return [
        {"label": "今日换仓策略", "value": f"{len(rebal)} 条",
         "sub": "、".join(rebal) if rebal else "均不需要动手"},
        {"label": "股票 / 现金仓位", "value": pos,
         "sub": "个股仓位 × 总资产 = 实际投入；现金为负 = 融资"},
        {"label": "状态", "value": f"成功 {counts[STATUS_OK]} / 失败 {counts[STATUS_FAILED]}",
         "sub": "失败策略不要执行，按正文里的补数命令处理后重跑"},
    ]


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _build(report: RunReport) -> Report:
    """组装报告（HTML 与写盘共用一份，避免两处各写一遍导致版式漂移）。"""
    title = f"每日收盘信号 · {report.run_date}"
    row_item = Report(title)
    row_item.h1(title)
    row_item.raw(_LOCAL_CSS)
    row_item.cards(_conclusion_cards(report))

    row_item.h2("一、逐策略信号")
    if not report.signals:
        row_item.p("本次没有可跑的线上策略。检查 predict/ 下是否有「策略名」/predict.yaml。")
    else:
        cards = "".join(_card(series_value, _signal_payload(report, series_value)) for series_value in report.signals)
        row_item.raw(f'<div class="inv-grid">{cards}</div>')

    if report.notes:
        row_item.h2("二、运行说明")
        row_item.ul(report.notes)

    row_item.h2("三、口径")
    row_item.quote(_method_note(report))
    return row_item


def _method_note(report: RunReport) -> str:
    """口径小节（汇总页与单策略页共用一份文案）。"""
    return (
        "个股仓位 = 该股<b>占总资产</b>的比例（0.10 = 10%）；"
        "股票总仓位 = 全体个股仓位之和；现金仓位 = 1 − 股票总仓位。"
        "<br><b>三者恒等：Σ 个股仓位 + 现金仓位 = 100%</b>。现金为负表示<b>融资买入</b>"
        "（如股票 150% / 现金 −50% = 使用 1.5 倍杠杆）。"
        "<br>成交时点：A 股为信号日收盘出信号、<b>下一交易日开盘</b>成交；"
        "美股财报线同样按 T+1 开盘。参考价为信号日收盘价。"
        "<br>「调仓日持仓变化」按<b>执行日前一交易日（信号日）</b>的归档对比："
        "周频执行日是周一开盘，实盘持有的是上周五收盘算出的那套。"
        "<br>成本假设：A 股单边 0.2%（回测口径）；本页面所有数字均为<b>目标</b>，"
        "不是账户事实——不含手数、金额、买卖差额。"
        "<br>状态两态：成功 / 失败（数据落后 / 守卫不通过 / 契约非法一律判失败，不出可用信号）。"
        f"参数真身 <code>{esc(report.params_source or 'predict/&lt;策略名&gt;/predict.yaml + config/inference/data_ready.yaml')}</code>。")


def write_html(report: RunReport, path: str) -> str:
    """渲染并写汇总页（`rendering.html.Report.write` 负责建目录与清理同名 `.md`）。"""
    return _build(report).write(path)


# --------------------------------------------------------------------------- #
# 单策略页（2026-11-13：每天每策略一份，落到该策略 result 目录）
# --------------------------------------------------------------------------- #
def _build_one(report: RunReport, sig: StrategySignal) -> Report:
    """单策略日报页：抬头 + 两块对比 + 当前应持持仓 + 口径 + 在线 IC。"""
    payload = _signal_payload(report, sig)
    label, _color, _bg = _STATUS_STYLE.get(sig.status, ("未知", "#8a97a6", "#f6f8fc"))
    kind = str(sig.provenance.get("label") or sig.kind or "—")
    market = _MARKET_LABEL.get(sig.market, sig.market or "—")
    title = f"{sig.strategy} · 每日收盘信号 {report.run_date}"
    row_item = Report(title)
    row_item.h1(title)
    row_item.raw(_LOCAL_CSS)

    if sig.status == STATUS_FAILED:
        row_item.cards([
            {"label": "状态", "value": label, "sub": "本次没有可用信号，不要据此下单"},
            {"label": "信号日", "value": sig.asof or "—",
             "sub": "数据最新 " + (sig.latest_trade_day or "—")},
            {"label": "策略线 / 市场", "value": f"{kind} / {market}",
             "sub": "按 error 里的补数命令处理后重跑"},
        ])
        row_item.h2("一、失败原因")
        row_item.raw(f'<div class="inv-err"><b>本策略本次没有可用信号</b>\n<code>{esc(sig.error)}</code></div>')
        if sig.notes:
            row_item.ul(sig.notes)
        row_item.h2("二、口径")
        row_item.quote(_method_note(report))
        return row_item

    target = (payload.get("rebalance_change") or {}).get("target") or {}
    target_rows = target.get("holdings") or []
    n_show = len(target_rows) if target_rows else sig.n_holdings()
    row_item.cards([
        {"label": "状态", "value": label, "sub": _rebalance_text(sig)},
        {"label": "信号日 / 持仓", "value": f"{sig.asof} ｜ {n_show} 只",
         "sub": _rebalance_dates(sig) or "无固定换仓日"},
        {"label": "股票 / 现金仓位",
         "value": f"{_pct(sig.stock_weight, 0)} / {_pct(sig.cash_weight, 0)}",
         "sub": "个股仓位 × 总资产 = 实际投入；现金为负 = 融资"},
    ])

    row_item.h2("一、结论")
    row_item.p(f"今日换仓：{_rebalance_text(sig)}；目标持仓 {n_show} 只。"
        + ("当前应持 = 最近调仓日的目标持仓。" if target_rows
           else "⚠ 没有最近调仓日归档，下方持仓为今日模型重算的观察值。"))

    row_item.h2("二、调仓日持仓变化（上一调仓日 → 最近调仓日）")
    row_item.raw(_diff_table(payload.get("rebalance_change") or {},
                      left="上一调仓日", right="最近调仓日"))

    # 三、今日模型预测结果（2026-11-13 用户口径：与「四、对比」拆成两节）
    row_item.h2("三、今日模型预测结果（信号日 %s）" % (sig.asof or "—"))
    row_item.raw(_holdings_table(sig))
    row_item.p("本节是模型按信号日收盘数据重算的<b>观察值</b>（目标组合与仓位），"
        "不是账户里已执行的持仓；下次调仓才按它执行。")

    row_item.h2("四、今日模型 vs 最近调仓日持股")
    row_item.raw(_diff_table(payload.get("drift") or {}, left="最近调仓日", right="今日模型"))
    row_item.p("今日一列是模型每日重算的<b>观察值</b>，不是实际持仓；下次调仓才按它执行。")

    row_item.h2("五、当前应持持仓")
    if target_rows:
        row_item.raw(_holdings_table_payload(target_rows))
    else:
        row_item.raw(_holdings_table(sig))

    row_item.h2("六、调仓日候选股（执行日 %s · 信号日 %s）"
         % (target.get("exec_day") or "—", target.get("asof") or "—"))
    row_item.raw(_candidates_html(
        (payload.get("rebalance_change") or {}).get("candidates") or {},
        {str(h.get("code")) for h in (target_rows or [])}))

    row_item.h2("七、今日模型候选股（信号日 %s）" % (sig.asof or "—"))
    row_item.raw(_candidates_html(payload.get("candidates") or {},
                           {str(h.code) for h in sig.holdings}))

    row_item.h2("八、口径")
    row_item.quote(_method_note(report))

    row_item.h2("九、因子在线 IC")
    row_item.raw(_ic_table(payload.get("live_ic") or {}))

    if report.notes:
        row_item.h2("附：运行说明")
        row_item.ul(report.notes)
    return row_item


def render_signal_html(report: RunReport, sig: StrategySignal) -> str:
    """`RunReport` + 单条信号 → 完整 HTML 文本（单策略页）。"""
    return _build_one(report, sig).html()


def write_signal_html(report: RunReport, sig: StrategySignal, path: str) -> str:
    """渲染并写单策略页（`Report.write` 建目录并清理同名 `.md`）。"""
    return _build_one(report, sig).write(path)


# --------------------------------------------------------------------------- #
# 持仓与监控页（`scripts/predict_holdings.py` 的四块结果 → 本地查看件）
# --------------------------------------------------------------------------- #
#: 该页的口径声明（顶部一句话，避免把「目标」读成「账户事实」）
_HOLDINGS_DISCLAIMER = (
    "本页是<b>本地查看件</b>：由 <code>scripts/predict_holdings.py</code> 用当前数据重算后落盘，"
    "不是线上正式产物（不发邮件、不写 <code>signal_&lt;asof&gt;.json</code>）。"
    "所有仓位都是「占总资产」的<b>目标值</b>，不含手数 / 金额 / 买卖差额，也不代表账户事实。"
)

#: payload 里要 round 到 6 位的持仓数值键（与 `signal_<asof>.json` 同精度）
_SNAP_NUM_KEYS = ("position", "prev_position", "position_delta", "score", "prev_score")


def _snap_of(sig: StrategySignal) -> Dict[str, Any]:
    """`StrategySignal` → 持仓快照（与 `history.diff_holdings` 的输入结构一致）。"""
    return {
        "asof": str(sig.asof or ""), "exec_day": "", "n": int(sig.n_holdings()),
        "stock_weight": None if sig.stock_weight is None else float(sig.stock_weight),
        "status": str(sig.status or ""),
        "holdings": [
            {"rank": int(h.rank), "code": str(h.code), "name": str(h.name or ""),
             "position": float(h.position),
             "score": None if h.score is None else float(h.score)}
            for h in sig.holdings
        ],
    }


def _round_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """持仓行数值 round 到 6 位（payload 要能 `json.dumps`，且与归档同精度）。"""
    out: List[Dict[str, Any]] = []
    for h in rows or []:
        rec = dict(h)
        for k in _SNAP_NUM_KEYS:
            if rec.get(k) is not None:
                try:
                    rec[k] = round(float(rec[k]), 6)
                except (TypeError, ValueError):
                    pass
        out.append(rec)
    return out


def _round_snap(snap: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(snap, dict):
        return snap
    out = dict(snap)
    if out.get("stock_weight") is not None:
        out["stock_weight"] = round(float(out["stock_weight"]), 6)
    out["holdings"] = _round_rows(out.get("holdings") or [])
    return out


def _round_diff(diff: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(diff, dict):
        return {}
    out = dict(diff)
    for key in ("added", "removed", "kept"):
        out[key] = _round_rows(out.get(key) or [])
    sw = dict(out.get("stock_weight") or {})
    for k in ("base", "other", "delta"):
        if sw.get(k) is not None:
            sw[k] = round(float(sw[k]), 6)
    out["stock_weight"] = sw
    out["notes"] = [str(n) for n in (out.get("notes") or [])]
    return out


def holdings_payload(*, sig: StrategySignal, target: Optional[Dict[str, Any]] = None,
                     diff: Optional[Dict[str, Any]] = None,
                     live_ic: Optional[Dict[str, Any]] = None,
                     run_date: str = "", generated_at: str = "",
                     data_source: str = "fetch", basis: str = "current_target",
                     extra_notes: Tuple[str, ...] = (),
                     today_snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """把一条策略的四块结果组装成**纯数据 payload**（HTML 与 JSON 共用，`json.dumps` 可序列化）。

    只做装载、不读盘：`today_snapshot` / `target` / `diff` / `live_ic` 都由调用方（脚本）算好传进来，
    避免这里再读一次归档或重算 IC（那会与终端打印的数字分叉）。
    `target` / `diff` / `live_ic` 允许 `None`（无归档 / 无快照），由渲染层降级成一句人话。
    """
    today = _round_snap(dict(today_snapshot) if today_snapshot else _snap_of(sig)) or {}
    notes = [str(n) for n in (sig.notes or ()) if str(n).strip()]
    notes += [str(n) for n in extra_notes if str(n).strip()]
    return {
        "schema_version": "holdings.report/1",
        "strategy": str(sig.strategy or ""),
        "market": str(sig.market or ""),
        "status": str(sig.status or ""),
        "asof": str(sig.asof or ""),
        "is_rebalance": sig.is_rebalance,
        "stock_weight": (None if sig.stock_weight is None
                         else round(float(sig.stock_weight), 6)),
        "cash_weight": (None if sig.cash_weight is None else round(float(sig.cash_weight), 6)),
        "rebalance": {str(k): value for k, value in dict(sig.rebalance or {}).items()},
        "notes": notes,
        "error": str(sig.error or ""),
        "today": today,
        "target": _round_snap(target) if target else None,
        "diff": _round_diff(diff) if diff else None,
        "diff_basis": str(basis or "none"),
        "live_ic": dict(live_ic or {}),
        "run_date": str(run_date or ""),
        "generated_at": str(generated_at or ""),
        "data_source": str(data_source or ""),
        "disclaimer": _HOLDINGS_DISCLAIMER,
    }


def _basis_label(basis: str) -> str:
    b = str(basis or "none")
    if b == "current_target":
        return "当前目标持仓（线上应持）"
    if b.startswith("custom:"):
        return "指定基准 %s" % b.split(":", 1)[1]
    return "（无可比期）"


def _build_holdings(payload: Dict[str, Any]) -> Report:
    """持仓与监控页：今日持仓 / 当前应持 / 换仓预告 / IC-ICIR（本地查看件）。"""
    strategy = str(payload.get("strategy") or "—")
    run_date = str(payload.get("run_date") or "—")
    asof = str(payload.get("asof") or "—")
    src = "抓数" if str(payload.get("data_source") or "") == "fetch" else "仅已落盘（--no-fetch）"
    title = f"线上持仓与监控 · {strategy}"
    row_item = Report(title, subtitle=f"运行日 {run_date} ｜ 信号日 {asof} ｜ 数据：{src}")
    row_item.h1(title)
    row_item.raw(_LOCAL_CSS)

    if str(payload.get("status") or "") == STATUS_FAILED:
        row_item.h2("一、本次失败")
        row_item.raw('<div class="inv-err"><b>本次没有可用信号</b>\n<code>%s</code></div>'
              % esc(payload.get("error") or "（无错误信息）"))
        if payload.get("notes"):
            row_item.ul(payload["notes"])
        row_item.h2("二、口径")
        row_item.quote(_HOLDINGS_DISCLAIMER)
        return row_item

    rb = dict(payload.get("rebalance") or {})
    today = payload.get("today") or {}
    target = payload.get("target") or {}
    diff = payload.get("diff") or {}
    ic = payload.get("live_ic") or {}
    basis_label = _basis_label(str(payload.get("diff_basis") or "none"))

    has_next = bool(rb.get("next_rebalance"))
    row_item.cards([
        {"label": "今日持仓（模型目标）", "value": "%d 只" % int(today.get("n") or 0),
         "sub": "股票 %s / 现金 %s" % (_pct(payload.get("stock_weight"), 0),
                                    _pct(payload.get("cash_weight"), 0))},
        {"label": "今日是否换仓执行日", "value": "是" if payload.get("is_rebalance") else "否",
         "sub": "周期 %s" % (rb.get("mode") or "—")
                + ("｜下次换仓 %s%s" % (rb.get("next_rebalance"),
                                      "（按日历估算）" if rb.get("next_rebalance_estimated") else "")
                   if has_next else "")},
        {"label": "线上应持（对比基准）",
         "value": (str(target.get("asof")) if target else "无归档"),
         "sub": ("执行日 %s" % (target.get("exec_day") or "—")) if target
                else "无可比期，不编造持仓"},
    ])

    row_item.h2("一、今日运行得到的持仓（模型目标）")
    row_item.p("信号日 %s ｜ %s ｜ 当日重算的目标组合（不是账户事实）。"
        % (esc(asof), src), raw=True)
    row_item.raw(_holdings_table_payload(today.get("holdings") or []))

    row_item.h2("二、当前目标持仓（线上应持）")
    if target:
        row_item.p("口径：最近换仓执行日 <b>%s</b> 开盘执行的那套（信号日 <b>%s</b>）；今天%s换仓执行日。"
            % (esc(target.get("exec_day") or "—"), esc(target.get("asof") or "—"),
               "是" if payload.get("is_rebalance") else "不是"), raw=True)
        row_item.raw(_holdings_table_payload(target.get("holdings") or []))
    else:
        row_item.raw('<p class="inv-note">归档里没有最近换仓执行日之前的信号，无法定位线上应持；'
              '不编造持仓。</p>')

    row_item.h2("三、换仓预告（今日模型 vs %s）" % esc(basis_label))
    row_item.raw(_diff_table(diff, left="基准持仓", right="今日模型"))
    row_item.p("「新增 / 剔除」是相对上面这套目标持仓的差异，下一次换仓执行日才生效；"
        "执行日前的每一天都会按当日数据重算，名单可能再变。", raw=True, cls="inv-note")

    row_item.h2("四、在线 IC / ICIR 监控")
    row_item.raw(_ic_table(ic))
    row_item.p("IC = 池内截面 Rank IC（因子值 vs 未来 forward 日收益的秩相关）；"
        "ICIR = 窗口内 IC 的 mean/std(ddof=1)（与训练侧同一实现）。"
        "快照截止日见上表抬头；<code>--no-fetch</code> 时是上次运行的快照。",
        raw=True, cls="inv-note")

    row_item.h2("五、口径与数据来源")
    row_item.quote(_HOLDINGS_DISCLAIMER + "<br>数据来源：<b>%s</b>。" % esc(src))
    if payload.get("notes"):
        row_item.ul(payload["notes"])
    return row_item


def render_holdings_html(payload: Dict[str, Any]) -> str:
    """持仓与监控 payload → 完整 HTML 文本。"""
    return _build_holdings(payload).html()


def write_holdings_html(payload: Dict[str, Any], path: str) -> str:
    """渲染并写持仓与监控页（`Report.write` 建目录并清理同名 `.md`）。"""
    return _build_holdings(payload).write(path)


# --------------------------------------------------------------------------- #
# 纯文本邮件（一封一个策略）
# --------------------------------------------------------------------------- #
def _signal_payload(report: RunReport, sig: StrategySignal) -> Dict[str, Any]:
    """单条 `StrategySignal` → 纯数据 payload（邮件与 HTML 的唯一映射点）。

    渲染层不认识 `RunReport` / `StrategySignal`，字段增删只改这里
    （payload 契约见 `rendering/email/signal_daily.py` docstring）。

    两块对比与在线 IC 从**该策略自己的 result 目录**读（`history.py`），
    只读 `asof < 当前信号日` 的归档，`through > asof` 的 IC 快照整块跳过。
    """
    out_dir = report.output_dirs.get(sig.strategy) or ""
    out: Dict[str, Any] = {
        "strategy": sig.strategy,
        "market": sig.market,
        "status": sig.status,
        "asof": sig.asof,
        "latest_trade_day": sig.latest_trade_day,
        "is_rebalance": sig.is_rebalance,
        "stock_weight": sig.stock_weight,
        "cash_weight": sig.cash_weight,
        "rebalance": dict(sig.rebalance or {}),
        "error": sig.error,
        "notes": list(sig.notes),
        "holdings": [{"rank": h.rank, "code": h.code, "name": h.name,
                      "score": h.score, "position": h.position,
                      "level": h.extras.get("level")} for h in sig.holdings],
    }
    if sig.status == STATUS_OK:
        rc = history_mod.rebalance_change(out_dir, sig)
        out["rebalance_change"] = rc
        out["drift"] = history_mod.model_drift(out_dir, sig)
        out["live_ic"] = history_mod.load_live_ic(out_dir, asof=sig.asof)
        # 候选股两节（2026-11-13 用户口径）：
        #   ① 调仓日那期 = 最近调仓日所用**信号日**的归档（与「二、调仓日持仓变化」同一口径）；
        #   ② 今日 = 本次信号日（模型今天真的从这些票里选）。
        target = (rc.get("target") or {})
        target_asof = str(target.get("asof") or "")
        out["rebalance_change"]["candidates"] = (
            history_mod.load_candidates(out_dir, target_asof) if target_asof
            else {"ok": False, "asof": "", "pool": "", "n": 0, "rows": [],
                  "notes": ["没有最近调仓日的信号日，读不到那期候选股"]})
        out["candidates"] = history_mod.load_candidates(out_dir, str(sig.asof or ""))
    else:
        out["rebalance_change"] = {"ok": False,
                                   "notes": ["失败：本次没有可用信号，不做调仓日对比"]}
        out["drift"] = {"ok": False, "notes": ["失败：本次没有可用信号"]}
        out["live_ic"] = {"ok": False, "notes": ["失败：不展示在线 IC"]}
        out["candidates"] = {"ok": False, "asof": "", "pool": "", "n": 0, "rows": [],
                             "notes": ["失败：不展示候选股"]}
        # 失败语义分流（2026-11-13）：策略侧抛 `SignalBlocked` 时会在 provenance 里带
        # `failure_kind` / `prev_advice`；信件据此区分「今天本来就不该有新信号」与「异常」。
        prov = dict(sig.provenance or {})
        out["failure_kind"] = str(prov.get("failure_kind") or "")
        out["prev_advice"] = dict(prov.get("prev_advice") or {})
    return out


def render_mail_items(report: RunReport) -> List[Dict[str, str]]:
    """`RunReport` → **每策略一份** `{"strategy", "subject", "body"}`（发信与落盘共用一份）。

    2026-11-13 起邮件的正文除了发送，还要落到该策略的
    `predict/<策略>/result/mail_<run_date>.txt`（`output.write_mails`），
    所以这里必须把 `strategy` 一并带上——只返回 `(subject, body)` 时落盘方无从知道归谁。
    `strategy` 为空串 = 本次没有任何策略（落到汇总目录，见 `output.write_mails`）。
    """
    base = {"run_date": report.run_date, "params_source": report.params_source,
            "notes": list(report.notes)}
    if not report.signals:
        subject, body = render_text_mail(dict(base, signal={
            "strategy": "（无策略）", "status": "failed", "asof": "",
            "error": "本次没有可跑的线上策略：检查 predict/ 下是否有「策略名」/predict.yaml"}))
        return [{"strategy": "", "subject": subject, "body": body}]
    out: List[Dict[str, str]] = []
    for series_value in report.signals:
        subject, body = render_text_mail(dict(base, signal=_signal_payload(report, series_value)))
        out.append({"strategy": series_value.strategy, "subject": subject, "body": body})
    return out


__all__ = [
    "write_html",
    "render_signal_html", "write_signal_html", "render_mail_items",
]
