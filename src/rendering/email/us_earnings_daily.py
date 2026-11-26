# -*- coding: utf-8 -*-
"""us_earnings_daily：**美股财报趋势**策略每日 HTML 邮件正文（收盘后推送）。

来源：2026-11-11 从 `equity_selection/earnings_event/daily.py::render_html` 迁入（策略侧只留一行转发）。
之所以能整体搬进中立层：入参全是**纯数据**（`buys/adds/sells/holds_out` 是 `list[dict]`、
`info` 是 `dict`、`strategy` 是 `train.yaml` 的 `strategy` 块），零业务对象。

## 入参契约（都由 `equity_selection.earnings_event.daily.build_advice` 产出，本模块**只读不造**）

* `buys`：[{code, weight, ref_close, earn_date, slope_pct}]
* `adds`：[{code, delta_weight, new_weight, level, reason}]
* `sells`：[{code, reason}]
* `holds_out`：[{code, weight, pnl}]
* `info`：{date, n, w0, max_gross, holdings_n, gross_now, gross_after, headroom_pct,
  timing_pos, prev_html}
* `strategy`：`{"pyramid": {"step_days", "min_profit", "step_weight"}, "stop_loss": {"fixed_pct"}}`

## 口径（不在邮件里编数字）

* 权重一律「占**总资金**的比例」，与 A 股线上策略同名口径（见 `docs/03_策略研究/需求与约束.md`）；
* 金额、手数一概不出现（账户规模由用户自己乘）；
* 六节固定：①卖出 ②买入 ③加仓 ④当前持有 ⑤上期 vs 本期 ⑥规则；
* 样式全部内联（邮件客户端不认 `<style>`），外壳与表格构件见 `rendering.email.html`。

📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（「不参与锚点扫描的库包」清单）
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import pandas as pd

from rendering.email import html as H


def _rows_buy(buys: Sequence[Dict[str, Any]]) -> str:
    return "".join(
        H.tr([f"<b>{b['code']}</b>", f"<b>{b['weight'] * 100:.1f}%</b>",
              f"${b['ref_close']:.2f}", b["earn_date"], f"{b['slope_pct']:+.2f}%"])
        for b in buys) or H.empty_row(5, "今日无新建仓")


def _rows_add(adds: Sequence[Dict[str, Any]]) -> str:
    return "".join(
        H.tr([f"<b>{a['code']}</b>",
              f"<b>+{a['delta_weight'] * 100:.1f}%</b> → {a['new_weight'] * 100:.1f}%",
              f"第 {a['level']} 档", a["reason"]])
        for a in adds) or H.empty_row(4, "无加仓")


def _rows_sell(sells: Sequence[Dict[str, Any]]) -> str:
    return "".join(
        H.tr([f"<b>{sell_row['code']}</b>", "全部卖出", sell_row["reason"]])
        for sell_row in sells) or H.empty_row(3, "无卖出")


def _rows_hold(holds_out: Sequence[Dict[str, Any]]) -> str:
    """当前持有：浮动盈亏按颜色双编码（红亏绿盈），样式必须内联。"""
    return "".join(
        f"<tr><td>{h['code']}</td><td>{h['weight'] * 100:.1f}%</td>"
        f"<td style='color:{'#c00' if h['pnl'] < 0 else '#080'}'>{h['pnl']:+.2%}</td></tr>"
        for h in holds_out) or H.empty_row(3, "当前空仓")


def render_daily_html(buys: Sequence[Dict[str, Any]],
                      adds: Sequence[Dict[str, Any]],
                      sells: Sequence[Dict[str, Any]],
                      holds_out: Sequence[Dict[str, Any]],
                      info: Dict[str, Any],
                      strategy: Dict[str, Any]) -> str:
    """只讲「选哪些票、各占多少权重」——账户规模与金额一概不出现（同 A 股线上策略口径）。"""
    dt = pd.to_datetime(info["date"])
    pyr = (strategy.get("pyramid") or {})
    sl_cfg = (strategy.get("stop_loss") or {})
    sw = pyr.get("step_weight")
    sw_first = float(sw[0]) if isinstance(sw, list) and sw else float(sw or 0.0)
    sw_last = float(sw[-1]) if isinstance(sw, list) and sw else float(sw or 0.0)

    gross_now = info["gross_now"] * 100
    gross_after = info["gross_after"] * 100
    lev_after = max(0.0, info["gross_after"] - 1.0)
    _tp = info.get("timing_pos")
    row_timing = ("" if _tp is None else
                  f"<tr><td><b>择时</b></td><td>池内等权净值择时建议仓位 "
                  f"<b>{_tp * 100:.0f}%</b>（只影响新开仓权重，不主动平仓）</td></tr>")

    body = f"""
{H.h2(f'''
  美股财报趋势策略 · {dt:%Y-%m-%d} 收盘信号''')}

{H.box(f'''
  持仓 <b>{info['holdings_n']}</b>/{info['n']} 只
  ｜ 当前总仓位 <b>{gross_now:.0f}%</b>
  → 执行后 <b>{gross_after:.0f}%</b>
  ｜ 杠杆 <b>{lev_after:.2f}x</b>（上限 {info['max_gross'] * 100:.0f}%）
  ｜ 剩余额度 <b>{info['headroom_pct'] * 100:.0f}%</b>
''')}

{H.h3("① 卖出（T+1 开盘执行）")}
{H.table(["代码", "操作", "原因"], _rows_sell(sells), head_bg="#ffe6e6")}

{H.h3("② 买入（T+1 开盘执行）")}
{H.table(["代码", "目标权重", "参考收盘价", "财报日", "MA20斜率"], _rows_buy(buys),
         head_bg="#e6f5e6")}
{H.note("※ 权重 = 占<b>总资金</b>的比例（不是占总仓位）。按你自己的本金相乘即可。")}

{H.h3("③ 加仓（T+1 开盘执行）")}
{H.table(["代码", "权重变化", "档位", "触发原因"], _rows_add(adds), head_bg="#e6f0ff")}

{H.h3("④ 当前持有")}
{H.table(["代码", "权重", "浮动盈亏"], _rows_hold(holds_out), head_bg="#f0f0f0")}

{H.h3("⑤ 上期 vs 本期")}
{info.get('prev_html') or '<p style="color:#888">（首期，无上期建议）</p>'}

{H.h3("⑥ 规则")}
<table {H.TABLE_ATTRS}>
<tr><td style="width:150px"><b>单只基准</b></td><td>{info['w0'] * 100:.1f}%（占<b>总资金</b>）</td></tr>{row_timing}
<tr><td><b>加仓触发</b></td><td>持有每 {pyr.get('step_days', 5)} 个交易日 + 收盘在 MA50 上方 + 浮盈 ≥ {float(pyr.get('min_profit', 0)):.0%}</td></tr>
<tr><td><b>加仓幅度</b></td><td>第 1 档 → {info['w0'] * (1 + sw_first) * 100:.0f}%；第 2 档 → 再 +{sw_last * 100:.0f}%</td></tr>
<tr><td><b>硬止损</b></td><td>成本价 −{float(sl_cfg.get('fixed_pct') or 0):.0%}（盘中触及即卖，不等收盘）</td></tr>
<tr><td><b>趋势离场</b></td><td>收盘跌破 MA50 → 次日开盘卖</td></tr>
<tr><td><b>总仓位上限</b></td><td><b>{info['max_gross'] * 100:.0f}%</b>（= {info['max_gross']:.2f}x 杠杆；超过 100% 的部分为融资）</td></tr>
<tr><td><b>期权</b></td><td style="color:#c00"><b>不用</b>：1 张 = 100 股，单只仓位买不起 1 张合约</td></tr>
</table>

{H.footer(f'''
  本邮件由脚本自动生成，信号基于 {dt:%Y-%m-%d} 收盘数据。账户状态请自行对照券商。<br>
  纪律：收盘后确认 → 次日开盘执行，<b>不要盘中抢</b>（实测盘中买年化低 7pp）。
''')}
"""
    return "\n" + H.page(body)


__all__ = ["render_daily_html"]
