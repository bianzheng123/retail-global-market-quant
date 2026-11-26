# -*- coding: utf-8 -*-
"""validation.tuning.method：**三段行为契约**（训练 / 验证 / 测试各干什么，写在代码里而不是注释里）。

## 为什么有它

在此之前，「谁在训练段拟合、谁在验证段选参、谁在测试段只评估」这件事在 6 个地方各写一遍
（`tuning/field_spec.py` / `tuning/select.py` / `equity_selection/earnings_event/wfo.py`），接口上完全看不见「段的行为」，于是同一件事出现了 6 种写法。

本模块把这件事变成一个**抽象类**：三个 `abstractmethod` 就是三段行为，名字即语义：

| 方法 | 作用的段 | 硬约束 |
|---|---|---|
| `fit_train` | 训练段 | 只能读 `train`；禁止读 `valid` / `test` |
| `select_valid` | 验证段 | 只在候选里挑一组；`valid is None`（二分）时在训练段末尾选 |
| `evaluate_test` | 测试段 | **只评估一次**；禁止在此回选参数 |

策略域（`equity_selection.multifactor` / `equity_selection.earnings_event`）只实现这三段 + 两个数据装配钩子
（`prepare` / `fold_data`）+ 一个日历钩子（`calendar`），**不再自带折循环与划分逻辑**：
划分与折清单在 `validation.tuning.split_plan`，折循环在 `validation.tuning.loop`。

## 预热（W）

W 的**数值**依赖策略（因子域 = 入选因子最大 lookback；择时域 = 0），因此不能在切段前算出来。
约定：策略在 `fit_train` 内部调用 `train.effective(warm)` 取有效区间，并把实际用的 W
回报给协调器（`warmup_report()`）；协调器只做「`0 <= W < len(train.days)`」的校验与日志。

## 分层红线

本模块不 import 任何策略域模块；日历、行情、因子、基准全部由实现方注入。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from validation.tuning.split_plan import Segment, SegmentPlan
from validation.wfo import windows as _windows
from validation.wfo.protocol import FoldResult, FoldWindow


# --------------------------------------------------------------------------- #
# 一、行为说明（日志 / 报告用：不读代码就能看出两段各做什么）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SegmentBehavior:
    """一段的行为描述（`hook` = 对应的方法名）。"""

    segment: str        # train | eval(valid) | eval(test)
    hook: str           # fit_train | select_valid | evaluate_test
    what: str           # 人话说明

    def line(self) -> str:
        return f"{self.segment:<5} → {self.hook:<14} {self.what}"


#: 缺省的两段行为（子类可覆盖 `behaviors()` 描述自己的具体做法）
DEFAULT_BEHAVIORS: Tuple[SegmentBehavior, ...] = (
    SegmentBehavior("train", "fit_train",
                    "只用训练段拟合（禁止读评估段）"),
    SegmentBehavior("eval", "select_valid",
                    "role=valid：评估段参与选参；role=test：选参在训练段、评估段不参与"),
    SegmentBehavior("eval", "evaluate_test",
                    "role=test 专用：只评估一次（禁止在此回选参数）"),
)


class SegmentMethod(ABC):
    """两段式验证方法的抽象基类（策略域唯一需要实现的东西）。"""

    #: 方法名（日志前缀 / 产物溯源用）
    name: str = ""

    # ------------------------------------------------------------------ #
    # 两段行为（子类必须实现）
    # ------------------------------------------------------------------ #
    @abstractmethod
    def fit_train(self, train: Segment) -> Any:
        """**训练段**：只用这一段的交易日拟合。

        · `train.days` 是原始训练窗（含头部预热日），`train.effective(W)` 返回扣掉
          段内前 W 天后的有效区间——W 由本方法自己算（依赖因子 lookback 等），
          算完后通过 `warmup_report()` 回报给协调器；
        · 禁止读取评估段的任何行情、因子或收益。
        · 返回值自由（策略自定义的「已拟合模型」），原样传给 `select_valid`。
        """

    @abstractmethod
    def select_valid(self, fitted: Any, valid: Optional[Segment]) -> Any:
        """选参：在候选空间里挑一组参数（或因子集 / 权重方案）。

        · `valid is not None`（折的 `role=valid`）：候选评估只允许用评估段 `valid.days`；
        · `valid is None`（折的 `role=test`）：在训练段末尾的候选评估上选；
        · 返回值自由；`role=test` 时原样传给 `evaluate_test`。
        """

    def skip_fold(self, plan: SegmentPlan) -> Optional[str]:
        """该折是否太短/不可跑 → 返回原因字符串（不跑拟合与评估，记 `skipped` 而不是失败）。

        缺省 None = 照常跑。`equity_selection.earnings_event` 让它实现「训练窗 / 评估窗过短跳过」。
        """
        return None

    @abstractmethod
    def evaluate_test(self, chosen: Any, test: Segment) -> FoldResult:
        """**评估段（role=test）**：只评估一次，结果写进 `FoldResult.curves`。

        **禁止**在此回选参数——那等于把评估段变成训练段（WFO 白做）。
        """

    # ------------------------------------------------------------------ #
    # 数据装配 / 日历 / 预热回报（默认实现；子类按需覆盖）
    # ------------------------------------------------------------------ #
    def calendar(self) -> Sequence[str]:
        """交易日历（升序 `YYYYMMDD`）。默认空 = 不支持派生折（必须显式给折窗口）。"""
        return ()

    def fold_window(self, fold_month: int, fold_spec: Any) -> FoldWindow:
        """折窗口（唯一算法在 `validation.wfo.windows`；月数全部来自 `FoldSpec`）。"""
        cal = list(self.calendar())
        if not cal:
            raise SystemExit(f"[{self.name or 'method'}] 未提供交易日历（calendar()），无法派生折窗口")
        # 扩窗（2026-11-22）：训练窗起点钉在轴起点 ⇒ 训练月数随折递增。
        _ty = int(fold_spec.train_months)
        if bool(getattr(fold_spec, "expanding", False)):
            _a = int(getattr(fold_spec, "axis_start_month", 0) or 0)
            if _a > 0:
                _tmp = _windows.month_spans(int(fold_month), _ty, int(fold_spec.eval_months))
                _end = _tmp["train"][1]
                _n = (_end // 100 - _a // 100) * 12 + (_end % 100 - _a % 100) + 1
                if _n > _ty:
                    _ty = int(_n)
        w = _windows.window(int(fold_month), cal, _ty, int(fold_spec.eval_months))
        return FoldWindow(month=int(fold_month), train=w["train"], eval=w["eval"],
                          role=str(fold_spec.eval_role),
                          months=tuple(fold_spec.active_months))

    def prepare(self, axis: Tuple[str, str]) -> Any:
        """父进程**一次**装配全轴数据（返回值经 fork COW 共享，不序列化）；None = 各折自建。"""
        return None

    def fold_data(self, shared: Any, fold: FoldWindow) -> Any:
        """折内数据（`shared` 为 None 时按本折自建）。"""
        return shared

    def plan_warmup(self) -> int:
        """**切段前**的预热天数（给验证段/测试段取「前一段尾部」用）。

        因子域可用「候选因子最大 lookback」估一个保守值；`fit_train` 内部按实际入选因子
        重算的 W 通过 `warmup_report()` 回报。默认 0 = 不需要预热。
        """
        return 0

    def warmup_report(self) -> int:
        """`fit_train` 内部实际使用的预热交易日数 W（协调器只校验与记录）。"""
        return int(getattr(self, "_warmup", 0) or 0)

    def behaviors(self) -> Tuple[SegmentBehavior, ...]:
        """三段行为描述（日志用）；子类应覆盖成自己的具体做法。"""
        return DEFAULT_BEHAVIORS

    # ------------------------------------------------------------------ #
    def behavior_table(self) -> str:
        """多行可读的三段行为表（`loop` 开跑前打印一次）。"""
        name = self.name or self.__class__.__name__
        return "\n".join([f"[{name}] 三段行为："] + ["  " + b.line() for b in self.behaviors()])

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<{self.__class__.__name__} name={self.name!r}>"


# --------------------------------------------------------------------------- #
# 二、一折的执行结果（loop 返回值 / 日志）
# --------------------------------------------------------------------------- #
@dataclass
class FoldOutcome:
    """一折的完整产出（`FoldResult` + 本折的段计划与预热），供日志与报表使用。"""

    result: FoldResult
    plan: SegmentPlan
    warmup: int = 0

    @property
    def month(self) -> int:
        return int(self.result.window.month)

    def describe(self) -> str:
        return f"{self.result.window.label}：{self.plan.describe()}"


__all__ = ["SegmentBehavior", "DEFAULT_BEHAVIORS", "SegmentMethod", "FoldOutcome",
           "Segment", "SegmentPlan"]
