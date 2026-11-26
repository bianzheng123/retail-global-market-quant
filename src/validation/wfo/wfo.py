# -*- coding: utf-8 -*-
"""validation/wfo/wfo：**滚动验证**（折串行 → 折产物 → 汇总表）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/wfo/wfo.py

三件事各有实现，本类只做**唯一入口**：
折几何 `windows.py`（`window` / `month_spans` / `add_months` 等纯函数）、折串行与断点续跑 `runner.py`
（`prepare_shared` / `run_folds`，共享装配只在 `_SHARED` 里建一次）、汇总 `report.py`
（`summary_table` / `concat_oos`）。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence


class WalkForward:
    """**滚动验证**：把折几何 + 逐折执行 + 汇总表收成一次 `walk()`。

    职责
    ----
    ① 折推导：由 `years` 与日历算出每折三段区间（→ `windows.py`，本类不重算几何）
    ② 折串行：按年份逐折执行、断点续跑、单折失败隔离（→ `runner.run_folds`）
    ③ 汇总：把逐折读数拼成一张表与一条样本外序列（→ `report.summary_table` / `concat_oos`）

    输入输出
        `walk(years)` → 折结果序列（`FoldResult`）；`table(results)` → 汇总 `DataFrame`。

    谁调用它
        三条策略线的网格 / WFO 配置与 `DataSplitter`；报告只读汇总表。

    明确不做什么
        不做切分（`DataSplitter`）、不定稿（`Tuning`）、不画图（`rendering`）、不落盘路径（`ExperimentFolder`）。

    必须同对象
        折串行共享 `runner._SHARED` 装配（行情 / 日历 / 上下文）：拆开会让每折重新装配一次，
        既慢又会出现「各折跑在不同轴上」。
    """

    def __init__(self, method: Any, ctx: Any) -> None:
        """`method` = 一个策略对象（`Strategy` / `StrategyManager`，由调用方造好）；
        `ctx` = 折串行上下文（`WfoContext`：策略配置 + 日历 + 区间）。"""
        if method is None or ctx is None:
            raise ValueError("[WalkForward] method 与 ctx 都必须给（本类不造策略、不推几何）")
        self._method = method
        self._ctx = ctx

    def walk(self, years: Optional[Sequence[int]] = None) -> Any:
        """逐折执行并返回折结果序列。

        输入：`years` = 折年份序列（`None` = 由上下文里的折几何决定）。
        输出：`list[FoldResult]`（升序；单折失败只记在该折，不打断整轮）。
        禁止：在这里改折几何或改策略参数（几何在 `windows`、参数在候选组）。
        """
        from validation.wfo import runner

        return runner.run_folds(self._method, self._ctx, years)

    def _table(self, results: Any, min_annual: Optional[float] = None) -> Any:
        """折结果 → 汇总表（`DataFrame`，一行一折；`min_annual` 只做标注列，不做筛选）。"""
        from validation.wfo import report as report_mod

        return report_mod.summary_table(results, min_annual=min_annual)

    def __str__(self) -> str:
        """一行可读摘要：策略名 · 折数 · 是否续跑。"""
        name = str(getattr(self._method, "label", "") or getattr(self._method, "name", "")
                   or type(self._method).__name__)
        years = getattr(self._ctx, "years", None) or ()
        return f"WalkForward · {name} · 折 {len(years) or 'auto'}"


__all__ = ["WalkForward"]
