"""validation：**验证域**（数据集划分 / 滚动验证 / 选参 / **回测记账内核**）。

2026-11-11 起通用回测从顶层 `src/backtest/` 整体并入本包（`validation.backtest`）：
它只承接策略给出的「逐日成分股 + 逐步目标权重」、叠加择时仓位，逐日模拟持仓与记账。
理由：回测不产生跨轮业务状态、也不认识因子/择时/事件，天然属于「验证」这一段。

## 两块职责（并列，互不调用）

| 子包 | 职责 | 入口 |
|---|---|---|
| `validation.backtest` | **记账内核**：`BacktestInput`（逐日成分股 + 逐步目标权重）→ 日频收益 / 换手 / 逐笔交易 | `BacktestEngine` / `Backtest` |
| `validation.split` · `wfo` · `tuning` | 划分（两段 + 评估角色、折几何）、分段 IR、滚动执行与选参 | `split_plan` / `run_folds` / `tuning.fold_plan` |

- `validation.metrics`：绩效 / 交易 / 换手 / 毛收益的**唯一实现**（原 `backtest/metrics.py`，
  2026-11-11 上提），回测与验证两侧共用；`validation/wfo/metrics.py` 只是按窗口截段的薄包装。
- `validation/tuning/rank_rule.py`：网格定稿排序键白名单（4 键，`max_drawdown` 是门槛不是排序键）；
  与 `tuning/select.py` 的候选排序指标（6 键）**语义不同，禁止合并**。

## 两组参数决定一切（2026-11-15 精简口径）

| 参数 | 取值 | 含义 |
|---|---|---|
| `validation.fold_stride_months` | 正整数（缺省 `12`） | **折月步长**：`12` = 每年同一月滚、`6` = 每半年一折、`24` = 隔年滚；折数由步长与轴跨度派生 |
| `validation.split.{train_months,eval_months}` | 整数月（都 ≥1） | 每折训练窗 / 评估窗月数（两段） |
| `validation.eval_role` | `valid` / `test`（**必填**） | 评估段角色：`valid` 参与选参（训练期）／`test` 只评估（终测） |

> `validation.split_ratio` 与 `split.start_test_year/end_test_year` 已于 2026-11-08 下线
> （前者与段长重复且 WFO 分支从不消费，后者与折月重叠）；
> `validation.test_fold_years`（显式年份清单 / 末端 N 折 / 只切一次）于 2026-11-15 下线，折数只由步长派生；
> 2026-11-16 起段长与步长的单位由**自然年改为自然月**（旧 `*_years` 键删除，写了即未知字段）。

## 执行顺序：先 WFO，再按段打分

1. `validation.wfo` 按折几何滚出**折外日收益曲线**（每折只用训练窗拟合、测试窗评估）；
2. `validation.split` 按月数、以数据轴末端锚定切成 train /（valid）/ test 三段；
3. 选参依据 = 评估段 calmar（年化 ÷ |最大回撤|，平手看年化再看夏普）：
   由 `s6_backtest/strategy.py::RankPolicy` 一次排序。旧的 β 打分
   （`β·IR_valid − (1−β)·|IR_train − IR_valid|`）已随两段范式删除。
   - **测试段只进报告，永不参与选参**

## 无状态性的准确表述（回测并入时的用户口径）

回测**没有跨轮业务状态**：`Portfolio` / `BacktestSpec` 是不可变配置，运行期状态只活在
`Account` / `PositionBook` / `TradeLedger` 等**行内对象**里。只有两处**只读事实的进程级 memo**：

- `backtest.engine.BacktestEngine._PANEL_CACHE`：单槽，按 `id()` + `is` 双校验复用上卡后的行情面板
  （网格回测不重复上卡，显存只留一份）；
- `backtest.delist.DelistSchedule._cache`：退市日表，同进程内不随数据重抓刷新（只影响交互式调试）。

两者都只缓存只读事实，**不改变任何计算结果**。

## 分层（单向依赖）

```
validation.backtest ──▶ util / data.store（函数内延迟 import）
validation.split / wfo / tuning ──▶ validation.metrics
策略域（equity_selection.multifactor / timings / earnings_timing）──▶ validation
```

**红线**：

- 本包不得 import `equity_selection.multifactor.*` / `data.sources` / `timings.*` / `equity_selection.earnings_event.*` / `index.*`；
- `split` / `wfo` / `tuning` 不得 import `validation.backtest.portfolio` / `facade`
  ——划分与选参只认 `BacktestInput` 与日收益曲线，不认识「策略对象」；
- `validation.backtest` 不认识任何策略专属指标：策略指标由调用方以
  `metrics_api.MetricProvider` 钩子注入（见 `validation.backtest.metrics_api`），
  回测只负责合并、打印与落盘。

基准收益、行情、因子面板全部由调用方注入。
"""
from validation import metrics, split, wfo  # noqa: F401
from validation.split import (  # noqa: F401
    day_partition, describe, parse_ratio, partition_names,
    plan_summary, split_counts, split_plan, split_plan_by_months, split_plan_by_years,
    tail_holdout_plan, year_partition,
)
from validation.wfo import (  # noqa: F401
    FoldResult, FoldSpec, FoldWindow, WfoContext, WfoMethod,
    add_months, bench_compare, concat_oos, fold_dir_of, fold_done,
    fold_years_in, load_fold, load_folds, month_spans, perf_window, prepare_shared,
    run_folds, save_fold, set_shared, shared, summary_table,
    vids_of, window, write_summary, yearly_table, ym_index,
)
# 协调器：划分 / 预热归属 / 折循环 / 选参（放在最后 import，避免与 split / wfo 的循环导入）
from validation import tuning  # noqa: F401
from validation.tuning import (  # noqa: F401
    split_plan as tuning_plan, Segment, SegmentPlan, by_ratio, by_years, confirm,
    fold_plan, fold_plans,
)

__all__ = [
    # 协调器（2026-11-11：划分与选参的唯一对外入口）
    "tuning", "tuning_plan", "Segment", "SegmentPlan", "by_ratio", "by_years",
    "confirm", "fold_plan", "fold_plans",
    # 绩效（唯一实现；`wfo.metrics` 是窗口薄包装）
    "metrics",
    # 划分
    "split", "parse_ratio", "partition_names", "split_counts",
    "year_partition", "day_partition", "split_plan", "split_plan_by_years",
    "split_plan_by_months", "tail_holdout_plan", "describe", "plan_summary",
    # 滚动验证
    "wfo", "FoldSpec", "FoldWindow", "FoldResult", "WfoContext", "WfoMethod",
    "run_folds", "prepare_shared", "set_shared", "shared",
    "save_fold", "load_fold", "load_folds", "fold_done", "fold_dir_of",
    "concat_oos", "vids_of", "summary_table", "yearly_table", "bench_compare",
    "write_summary", "perf_window", "window", "month_spans",
    "fold_years_in", "add_months", "ym_index",
]
