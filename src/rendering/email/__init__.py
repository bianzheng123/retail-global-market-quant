# -*- coding: utf-8 -*-
"""rendering.email：**邮件正文渲染**（中立层，按输出载体分类的邮件分支）。

只负责「把数据排成一段邮件正文」，**不负责发信**：
SMTP 发送仍在 `common.util.mail.send_mail`（纯文本）与各调用方自己的发送函数里（如财报线的
`equity_selection.earnings_event.daily.send_mail`，它要发 HTML 邮件、还要处理占位符配置）。

## 模块

| 模块 | 产物 | 用在哪 |
|---|---|---|
| `text` | 通用纯文本构件 `TextMail` + `pct/score/pad/columns` 格式化 | 所有纯文本邮件 |
| `html` | 通用 HTML 邮件构件（内联样式外壳 / 表格 / 信息块 / 脚注） | 所有 HTML 邮件 |
| `signal_daily` | 每日收盘信号正文 `render_text(payload) -> (subject, body)`（**单策略**、成功/失败两态：结论 + 调仓日持仓变化 + 今日 top N 对比 + 当前应持 + 口径 + 末尾在线 IC） | `inference/report.py::render_mails`（一策略一封）/ `render_text` |
| `us_earnings_daily` | 美股财报趋势每日邮件 `render_daily_html(...)` | `equity_selection/earnings_event/daily.py::render_html` |
| `ic_alert` | 因子 IC 衰减告警正文 `render_ic_alert(payload)` | `equity_selection/multifactor/predict/ic.py::_mail_body` |

## 两条硬约定

1. **只吃纯数据**：`dict` / `list` / `str` / `float`，绝不收业务对象（`RunReport`、
   `StrategySignal`、实验 `spec` 整块）。调用方负责「对象 → payload」的映射，
   payload 契约写在每个场景模块的 docstring 里。
2. **不读配置**：阈值（如 `LIVE_IC.pct_threshold`）由调用方从 `config/` 读出并格式化成
   一句话传进来，本包不 import 任何策略包（`scripts/smoke.py` 第 19 项会拦）。

示例：
    from rendering.email import TextMail, pct
    m = TextMail()
    m.section("一、结论").line(f"股票仓位：{pct(0.95, 0)}")
    body = m.render()
"""
