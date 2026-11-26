# -*- coding: utf-8 -*-
"""ic_alert：**因子 IC 衰减告警**邮件的纯文本正文。

来源：2026-11-11 从 `equity_selection/multifactor/predict/ic.py::_mail_body` 迁入。
阈值（`LIVE_IC.pct_threshold` / `neg_streak`）仍在策略包的 `config/` 里读取，
本模块只收**已格式化好的判据句**——否则渲染层要反向 import 策略包（smoke 第 19 项红线）。

## payload 契约

```python
{
  "strategy_id": "多因子_主策略",
  "mode": "weekly",                 # 调仓频率
  "forward_days": 5,                # forward 收益天数（与调仓周期对齐）
  "through": "20261030",            # 监控截止日
  "total": 12,                      # 参与监控的因子数
  "alerts": [{"factor_id": "f_mom20", "ic_roll60": 0.0123, "pct60": 0.05,
              "ic_roll120": 0.02, "pct120": 0.11, "neg_streak": 3,
              "last3": "+0.0100 +0.0050 -0.0020"}],
  "criteria": "滚动均值历史分位 < 5% 或连续负 >= 3 期。",   # 阈值文案由调用方拼
  "footer": "（本邮件由 src/equity_selection/multifactor/predict/ic.py 自动生成）",
}
```

版式与迁移前逐字一致（键值行的空格是对齐 CJK 宽度的手工口径，别「顺手」换成定宽补空格）。

📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（「不参与锚点扫描的库包」清单）
"""
from __future__ import annotations

from typing import Any, Dict, List

from rendering.email.text import TextMail

#: 默认落款（调用方可覆盖）
DEFAULT_FOOTER = "（本邮件由 src/equity_selection/multifactor/predict/ic.py 自动生成）"

#: 「口径说明」固定文案：解释「按调仓期限对齐」与「四步筛选按观测频率分档」的差异。
_METHOD_NOTE = ("口径说明：本监控按调仓期限对齐计算（forward 收益 = 调仓周期）；"
                "四步筛选按因子观测频率分档（strategy_equity_selection.para.single_filter.predict_days，"
                "daily/weekly/monthly → 1/5/20 日），两边周期一致时可直接比较。")


def render_ic_alert(payload: Dict[str, Any]) -> str:
    """payload → 邮件正文（纯文本；`subject` 由调用方按告警条数拼）。"""
    alerts: List[Dict[str, Any]] = list(payload.get("alerts") or [])
    forward_days = payload.get("forward_days")
    total = payload.get("total", len(alerts))

    mail_obj = TextMail()
    mail_obj.line("【因子 IC 衰减告警】").blank()
    mail_obj.line(f"策略      ：{payload.get('strategy_id')}")
    mail_obj.line(f"调仓频率  ：{payload.get('mode')}（forward 收益 {forward_days} 个交易日）")
    mail_obj.line(f"监控截止  ：{payload.get('through')}")
    mail_obj.line(f"告警因子  ：{len(alerts)} / {total}").blank()

    for row_item in alerts:
        mail_obj.line(f"· {row_item.get('factor_id')}：roll60={row_item.get('ic_roll60')} "
               f"(分位 {row_item.get('pct60')})，roll120={row_item.get('ic_roll120')} "
               f"(分位 {row_item.get('pct120')})，连续负 {row_item.get('neg_streak')} 期")
        mail_obj.line(f"    最近 3 期 IC：{row_item.get('last3')}")

    mail_obj.blank()
    mail_obj.line(f"判据：{payload.get('criteria') or '—'}")
    mail_obj.line(_METHOD_NOTE)
    mail_obj.blank()
    mail_obj.line(payload.get("footer") or DEFAULT_FOOTER)
    return mail_obj.render()


__all__ = ["DEFAULT_FOOTER", "render_ic_alert"]
