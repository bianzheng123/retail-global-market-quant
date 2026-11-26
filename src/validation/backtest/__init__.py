# -*- coding: utf-8 -*-
"""validation.backtest：**回测记账内核**（策略对象 → 唯一输入契约 → 门面 → GPU 执行内核）。

2026-11-11 由顶层 `src/backtest/` 整体迁入 `validation`：回测只承接策略给出的目标权重、
叠加择时给出的整体仓位，逐日模拟持仓并记账——它不产生跨轮业务状态，也不认识因子/择时，
所以属于「验证」这一段（见父包 `validation` 的分层说明）。

## 对外三层（2026-11-07 起）

```python
from validation.backtest import Portfolio, Backtest, run_backtests, BacktestSpec

# ① 策略：一条策略 = 一个对象（六段固定阶段）
portfolio = Portfolio("小市值周频", trade_days=days, exec_signal=exec_signal,
                      pools=pools, panels=panels, ret_panel=ret, top_n=10,
                      holding_weight="vol_inverse", hold_buffer=1.5)

# ② 门面：一条回测 = 策略 + 行情 + 配置
bt = Backtest.from_frames(portfolio, BacktestSpec(cost=0.002), days,
                          gap=gap, intra=intra, ret=ret, unit="week")
res = bt.run()                 # → BacktestResult

# ③ 批量：能合并则一次批量推进，否则逐条降级
batch = run_backtests(bt1, bt2, bt3)
batch.stats()                  # 策略 × 通用指标 表
batch.stats(include_extras=True)   # 并入策略专属指标列
```

## 唯一输入

`BacktestInput`：**逐日成分股**（`universe`）+ **逐迭代步目标权重**（`weights`，键=执行日）。
迭代单位 `unit ∈ {day, week, biweekly, month, event}` 由配置决定；**收益输出始终是日频**。

## 策略专属指标（2026-11-11，扩展点）

回测**不认识 IC / 事件漂移 / 信号命中率**这类「策略专属」指标，只提供一个钩子：

```python
from validation.backtest import MetricsContext, MetricProvider

def my_metric(ctx: MetricsContext) -> dict:      # ctx.result / ctx.inputs / ctx.trade_days / ctx.unit / ctx.meta
    return {"my_mean": ...}

res = Backtest.from_frames(..., metric_hooks=(my_metric,)).run()
res.extras        # {"my_mean": ...}（与执行计数器 `stats` 严格分开）
```

- 钩子实现住**策略包**（如 `equity_selection/multifactor/s6_backtest/strategy_metrics.py` 的测试段 IC）；
- 不传钩子 = 零开销，结果与引入该接口前逐位一致；
- 合并、校验、打印、落盘细节见 `metrics_api`。

## 成交时点（显式可调，缺省 T+1 开盘）

| `fill_at` | 执行日 | 成交价 |
|---|---|---|
| `next_open`（缺省） | 信号日 + 1 | 开盘价 |
| `same_close` | **信号日当天** | 收盘价（MOC 假设，**禁实盘**） |
| `breakout_close` | 信号日 + 1 | 收盘价 |
| `intraday` | 信号日 + 1 | 盘中触发价 |

偏移唯一定义处：`spec.EXEC_OFFSET`；日历只消费它（`calendar.IterationCalendar(exec_offset=…)`），
成交价由 `fills.FillPolicy` 负责。**不允许「决策与成交落在同一根 K 上」成为隐式默认**。

## 本包只回答「怎么记账」

给定「某段交易日 + 每天的目标权重」，逐日推进收益、调仓、成本、利息、止损并记账。
**不含**切分与选参（在父包 `validation`）、**不含**指数基准（在 `benchmark`）、
**不含**绩效口径（在 `validation.metrics`）。

## 模块分工

  · `portfolio.py` — **策略对象**（唯一）：`Portfolio`，六段固定阶段 + `composite`/`event` 两模式。
  · `facade.py` — **门面**：`Backtest`（一条回测）、`Result`（结果集）、`run_backtests`（批量入口）。
  · `engine.py` — **执行内核入口**：`BacktestEngine`（`run` / `run_batch` / `from_frames` / `metrics`）、
    `BacktestInput`、`SignalBook`（逐日成分股掩码 + 逐步权重 COO）、`BacktestResult`（含 `extras`）。
  · `metrics_api.py` — **策略专属指标扩展点**：`MetricsContext` / `MetricProvider` / `run_metric_hooks`。
  · `account.py` — 状态对象：`Account` / `PositionBook` / `TradeLedger` / `DailyStats`。
  · `simulator.py` — `SimulationLoop`：按步调仓、步内逐日七步记账（退市/成分股/收益/调仓/利息/成本/止损）。
  · `calendar.py` — `IterationCalendar`（迭代单位 + **执行日偏移** → 步序列）+ 调仓频率视图
    （`MODES` / `UNIT_OF_MODE` / `period_end_days` / `execution_signal_map` / `execution_days`）。
  · `panel.py` — `MarketPanel`：行情与可成交性张量（价格 / 封板 / 停牌 / 退市）；**不含成分股**。
  · `fills/` — `FillPolicy`：成交口径（四档，见上表），工厂 `of()`。
  · `cost/` — `CostModel`：A 股档位/结构化、美股扁平/按笔，工厂 `of()`。
  · `limits/` — `LimitRule`：涨跌停与新股窗口规则，工厂 `for_code()`。
  · `weighting/` — `WeightScheme`（等权 / 市值倒数 / 波动率倒数）+ `CrossSectionSelector`。
  · `rebalance.py` — `plan()`：调仓规划器（卖出优先、卖不出续持、买不进摊满或留现金、band）。
  · `market_data.py` — `ExecutionReturns`：开盘成交所需两段收益。
  · `backtest_spec.py` — `BacktestSpec` 配置唯一入口（常量从 `params.py` 取；`EXEC_OFFSET` 在此）。
  · `params.py` — **常量唯一真身**（唯一读 `config/validation/backtest/{engine,targets}.yaml` 的模块）。
  · `delist.py` — 退市日表（`stock_list.delist_date`）。

> 2026-11-11 三项归位：绩效 → `validation/metrics.py`；定稿排序白名单 → `validation/tuning/rank_rule.py`；
> 选股兼容壳 `assembly.py` 退役（`TargetBuilder` 冻结在 `test/validation/_legacy_target_builder.py` 做对拍）。

**依赖方向（硬约束）**：`portfolio.py → metrics_api.py`；`facade.py → portfolio.py + metrics_api.py + backtest_spec.py`。
反向禁止：`engine.py` / `simulator.py` / `panel.py` / `calendar.py` / `delist.py` 不得 import
`portfolio.py` 或 `facade.py`（否则内核被策略层污染）。本包不 import `validation.split/score/wfo/tuning`。

**无状态**：无跨轮业务状态；仅两处只读事实的进程级 memo（`api._PANEL_CACHE` 单槽、
`delist.DelistSchedule._cache`），均不改变计算结果。
"""
from validation.backtest.engine import (BacktestInput, BacktestEngine, BacktestResult,  # noqa: F401
                          SignalBook)
from validation.backtest.facade import Backtest, Result, run_backtests
from validation.backtest.metrics_api import (MetricsContext, MetricProvider,  # noqa: F401
                                             run_metric_hooks)
from validation.backtest.panel import MarketPanel
from validation.backtest.params import (DEFAULT_CAPITAL, DELIST_RECOVERY,  # noqa: F401
                             MARGIN_RATE_BY_MARKET, MAX_LEVERAGE, MDD_LIMIT,
                             MIN_EXCESS, NO_TRADE_BAND, TRADING_DAYS_PER_YEAR,
                             margin_rate_for)
from validation.backtest.portfolio import Portfolio
from validation.backtest.backtest_spec import EXEC_OFFSET, FILL_AT_CHOICES, BacktestSpec  # noqa: F401

__all__ = ["BacktestEngine", "BacktestInput", "BacktestResult",
           "SignalBook", "BacktestSpec", "MarketPanel",
           # 策略层与门面（2026-11-07）
           "Portfolio", "Backtest", "Result", "run_backtests",
           # 策略专属指标扩展点（2026-11-11）
           "MetricsContext", "MetricProvider", "run_metric_hooks",
           # 成交口径
           "FILL_AT_CHOICES", "EXEC_OFFSET",
           "MARGIN_RATE_BY_MARKET", "margin_rate_for", "MAX_LEVERAGE", "NO_TRADE_BAND",
           "DEFAULT_CAPITAL", "MIN_EXCESS", "MDD_LIMIT", "DELIST_RECOVERY",
           "TRADING_DAYS_PER_YEAR"]
