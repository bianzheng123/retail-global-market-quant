# -*- coding: utf-8 -*-
"""validation.wfo：**通用滚动样本外验证骨架**（与市场、因子、策略无关）。

## 分层

| 模块 | 职责 |
|---|---|
| `window_spec.py` | 折几何参数 `FoldSpec`（train_months / eval_months / **eval_role** / **stride_months**）+ 折月派生 |
| `windows.py` | **折划分唯一实现**：`window()` / `month_spans()`（两段：train + eval）/ `fold_years_in()`（训练段内折外确认，仍按自然年）；纯函数，日历由调用方传入 |
| `protocol.py` | `WfoMethod` 协议 + `FoldWindow` / `FoldResult` / `WfoContext` + 折产物落盘契约（`save_fold` / `load_fold`，schema 校验） |
| `runner.py` | **折串行**执行器：模块级 `_SHARED`（一次装配、各折切片）、`run_folds()`、失败隔离、断点续跑 |
| `report.py` | 样本外汇总：`concat_oos`（重叠日期去重）/ `summary_table` / `yearly_table` / `bench_compare` / `write_summary` |
| `metrics.py` | 绩效窗口工具：`perf_window`（截区间算 `perf`） |

**没有「单次选股回测」入口**：一次回测的唯一入口是 `validation.backtest.engine.BacktestEngine.run(BacktestInput)`，
与策略无关。选股/择时各自装配自己的 `BacktestInput`（选股用 `validation.backtest.portfolio.Portfolio`），
本包只负责折循环与汇总。

## 用法（一个方法的最小实现）

```python
from validation.wfo import FoldSpec, WfoContext, FoldResult, runner, windows

class MyMethod:
    name = "my"
    def fold_window(self, fold_month, spec):
        w = windows.window(fold_month, self.cal, spec.train_months, spec.eval_months)
        return FoldWindow(month=fold_month, train=w["train"], eval=w["eval"],
                          role=spec.eval_role, months=spec.active_months)
    def prepare(self, axis): ...        # 父进程一次装配（可为 None）
    def fold_data(self, shared, fold): ...   # 折内切片
    def run_fold(self, fold, data, ctx): ... # 返回 FoldResult

ctx = WfoContext(out_dir="log/research/wfo", spec=FoldSpec(eval_role="test"), schema="my1")
results, fails = runner.run_folds(MyMethod(), ctx)
```

**分层红线**：本包不得 import `equity_selection.multifactor.*` / `data.*` / `timings.*` /
`equity_selection.earnings_event.*` / `index.*`，也不得 import `validation.backtest.portfolio` / `facade`；日历、行情、因子与策略
全部由调用方（策略域方法）通过 `method` 注入；方法实现者住
`equity_selection/multifactor/tuning/`（参数优化方法），本包不提供 CLI 与内置方法。
"""
from validation.wfo import metrics, protocol, report, runner, window_spec, windows  # noqa: F401
from validation.wfo.protocol import (  # noqa: F401
    FoldResult, FoldWindow, WfoContext, WfoMethod,
    fold_dir_of, fold_done, load_fold, load_folds, save_fold,
)
from validation.wfo.report import (  # noqa: F401
    bench_compare, concat_oos, per_fold_table, summary_table, vids_of,
    write_summary, yearly_table,
)
from validation.wfo.runner import (  # noqa: F401
    prepare_shared, run_folds, set_shared, shared,
)
from validation.wfo.metrics import perf_window  # noqa: F401
from validation.wfo.window_spec import FoldSpec  # noqa: F401
from validation.wfo.windows import (  # noqa: F401
    add_months, align_spans, axis_of, days_between, fold_years_in,
    month_spans, window, ym_index,
)

__all__ = [
    "window_spec", "windows", "protocol", "runner", "report", "metrics",
    "FoldSpec",
    "FoldWindow", "FoldResult", "WfoContext", "WfoMethod",
    "fold_dir_of", "save_fold", "load_fold", "load_folds", "fold_done",
    "run_folds", "prepare_shared", "set_shared", "shared",
    "concat_oos", "vids_of", "summary_table", "per_fold_table", "yearly_table",
    "bench_compare", "write_summary",
    "perf_window",
    "month_spans", "align_spans", "window",
    "add_months", "ym_index", "days_between", "axis_of", "fold_years_in",
]
