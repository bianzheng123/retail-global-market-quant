# 地图 · `equity_selection/earnings_event/`（财报事件线） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：财报事件线的配置 / 信号 / 进出场 / 回测 / 每日信号 / 报告（19 个文件）。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`equity_selection/earnings_event/`（财报事件线）

- **职责**：财报事件后的价格确认时机策略（与市场无关）；配置 / 信号 / 进出场 / 回测 / 每日信号 / 报告。
- **可以做什么**：import `data` / `validation` / `rendering` / `common` / `structs`；自己的 `indicators.py`。
- **不许做什么**：import `multifactor`（方法论不同）；把事件扫描塞进 `validation.backtest.portfolio`。
- **文件树**：
```
earnings_event/
├── config_view.py       # 配置视图（缺省 + 方法校验）
├── earnings_config.py   # para 配置块
├── earnings_event.py    # 策略与管理器
├── strategy.py          # 策略实现（回测/线上共用）
├── signals.py           # 突破 + 止损信号层
├── trend.py             # 趋势确认（ADX + MA 斜率）
├── indicators.py        # 专属价格确认指标
├── primitives.py        # A 股板块原语成员表
├── s2_market_feed.py    # 第 2 步 行情读取
├── s3_schedule.py       # 排期：事件 → 交易日
├── s4_entry_exit.py     # 进出场 + 归因
├── event_run.py         # 回测 / 每日信号入口（库）
├── wfo.py               # 择时参数 WFO 选参
├── daily.py             # 每日持仓信号
├── daily_data.py        # 每日信号多源容错
├── delivery.py          # 交付物组装与校验
├── attribution.py       # 逐笔止损归因
└── report.py            # HTML 报告
```
