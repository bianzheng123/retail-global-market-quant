# -*- coding: utf-8 -*-
"""earnings_timing：财报事件后的价格确认时机策略（**与市场无关，独立支线**）。

**策略机制（为什么有效 —— 只写在这里与配置注释里，不设散文字段）**

财报发布改变公司对未来的基本面预期。大市值公司被机构研究得很透，散户不需要自己判断财报好坏，
只需要等**财报之后的价格**给出确认再跟随：

  1. **触发**：财报公布日 = 事件锚点（`strategy_equity_selection.para.events.anchor`）；
  2. **确认**：事件后观察窗口内，收盘价首次站上均线 = 市场认可这份财报 → 次日开盘买入；
  3. **否决**：持仓期收盘跌破同一条均线的一定幅度 = 确认失败 → 次日开盘卖出。

于是「选股」= 候选股块 `stock_candidates` + 选股块 `strategy_equity_selection.para`
（events / rank / confirm / cash，2026-11-11 起从顶层 `screen` 迁入），
「择时」= 调仓频率 / 持仓数 / 持仓权重 / 组合择时 / 个股止损（`strategy`）。

**模块分工**

  · `spec.py`    — 配置解析与校验（五块 + `market`；旧键硬报错；块间一致性；机制摘要由参数生成）；
                   选股块唯一读法 `selection_spec(spec)`
  · `data.py`    — 唯一市场入口 `load_market()`：us / a_share 两套装配（候选池由 `equity_candidates` 建）
  · `signals.py` — 纯函数：均线突破扫描 / 槽位调度 / 逐日目标权重（只吃 open/close 宽表，无市场概念）
  · `run.py`     — 回测入口（库）：读配置 → 装配 → 信号 → `validation.backtest.Portfolio/Backtest` → 落盘
                   （命令行壳是根 `train.py`；择时对象由 `timings[].bench` 决定）
  · `report.py`  — HTML 报告（只产 HTML；渲染委托 `src/rendering/html/`，版式真身 `src/rendering/html/style.py`）

**换市场只换装配层**：`data.load_market(market, ...)` 是唯一分派点；`signals.py` / `run.py` 的
信号与回测逻辑不出现任何市场判断，A 股接入只需补 `a_share` 装配分支（后复权宽表、公告日 `ann_date`
且注意年报滞后披露、涨跌停/停牌可成交性）。

回测执行与指标**全部复用通用层**（`validation.backtest.engine.Backtester` + `validation.metrics`），本子包不含记账逻辑。
"""
