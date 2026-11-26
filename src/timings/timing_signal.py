# -*- coding: utf-8 -*-
"""timings/timing_signal：**择时单组策略基类**（一档择时 = 一组确定的择时参数）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/timing_signal.py

五个实现包
（`multifactor/` / `levels/` / `dual_ma/` / `three_stage/` / `none/`）一律继承本类，公开方法集合完全相同：
`fit` / `inference` + `__str__`（外加类属性 `name` / `STEPS` / `params` / `label`）。

```
structs/strategy/strategy.py::Strategy        ← 单组参数：fit / inference / describe
        ↑ 继承
timings/timing_signal.py::TimingStrategy      ← 一档择时 = 一组择时参数
        ↑ 由 TimingManager.train() 造出
timings/timings.py::TimingManager             ← 多档：prepare 一次装配 + train 只产出各档
```

## 与前视相关（不可含糊）

`inference()` 返回的 `Timing.positions[t]` 必须是 **t 日开盘可执行**的仓位：因子 / 分位窗口
右端可以含 `t`（t 日收盘可得），但每档在自己的 `inference()` 末尾统一 `shift(1)` **一次**，
之后任何地方都不再位移（包括回测与推理层）。

## 依赖方向（硬约束，破了就成环）

* 本模块 import `structs.strategy.strategy::Strategy` 与 `validation.backtest.timing::Timing`；
  **不 import 任何子类、不 import `timing_spec`**；
* 四个策略包反过来不 import `timing_spec`：构造入参只按属性读配置视图；
* `timing_spec.py`（配置层）→ 四个策略包 → 本模块，方向单向；策略包之间零 import。
"""
from __future__ import annotations

from abc import abstractmethod
from typing import Any, Mapping

from structs.strategy.strategy import Strategy
from validation.backtest.timing import Timing


class TimingStrategy(Strategy):
    """择时单组策略：**一档择时 = 一组确定的择时参数**。

    职责
    ----
    ① 持有一组择时参数（`params`：信号名与其参数、被择时的标的 `bench`）与档名（`label`）；
    ② `fit()`：只在**训练段**学本组需要的参数（因子集与权重 / 档位阈值 / 什么都不学）；
    ③ `inference()`：用已拟合的自身在**测试段（或线上当日）**只前向一次，
       返回**该资产的总仓位序列**（`Timing`，0~1，已 `shift(1)`）；
    ④ `__str__()`：一行可读摘要。

    输入输出
        构造：`TimingStrategy(config, params, folder=None)`；
        `fit(sample, view)`：`sample` 是管理器装配好的共享输入（目标序列、交易日轴、市场侧日收益、
        成本率、以及**只装配一次**的分位矩阵），`view` 是段视图；返回已拟合的自身；
        `inference(sample, view)` → `Timing`（期次 → 总仓位）。

    谁调用它
        构造：`timing_spec.TimingItemSpec.resolve()` / `StrategyTimingsSpec.resolve()`（解析即分派）、
        `TimingManager.train()`（多档展开）；
        执行：择时线逐档编排 `fit()` → `Backtesting.evaluate()` → `Tuning.pick()`；
        线上 `Inference` 只碰定稿那一档。

    必须同对象
        一档从 `fit()` 到 `inference()` 必须是同一个对象：拟合出的权重 / 阈值只存在于它自己身上，
        跨档不共享（否则「多档横向比」变成「互相偷看」）。

    明确不做什么
        不选股、不回测、不定稿、不渲染、不拼路径、不读测试段重拟合；
        子类只实现自己那几步，基类里不写「按 signal 分支」的默认实现。
    """

    #: 档位名（日志前缀与产物溯源）：`multifactor` / `levels` / `dual_ma` / `none`
    name: str = ""

    #: 步骤表（数据，不是方法）：`(步号, 过程名, 中文标题)`，顺序即执行顺序；步数各档可不同
    STEPS: tuple[tuple[int, str, str], ...] = ()

    @property
    def params(self) -> Mapping[str, Any]:
        """本档全部择时参数（信号名 / 因子清单与权重 / 分位窗口 / 分档 / 被择时标的）。

        输出：只读映射（原始类型，可 JSON 序列化）。
        禁止：含选股参数、持仓数、成本与成交口径（那些属其它域）。
        """
        return dict(self._params)

    def __init__(self, config: Any, params: Mapping[str, Any], folder: Any = None) -> None:
        """持有一档配置视图与本组参数快照，完成参数校验（不合法直接抛错）。"""
        super().__init__(config, params, folder)

    @abstractmethod
    def fit(self, sample: Any, view: Any) -> "TimingStrategy":
        """**训练段**：只学本档需要的参数，返回已拟合的自身（可学为空档）。

        禁止：读测试段；在验证段改判据（只能由 `Tuning` 在候选里挑一档）。
        """
        ...

    @abstractmethod
    def inference(self, sample: Any, view: Any) -> Timing:
        """**测试段 / 线上**：用已拟合的自身只前向一次，返回该资产的总仓位。

        输出：`Timing`（期次 → 0~1，**已 `shift(1)`**，全项目唯一一次位移）。
        禁止：重拟合、改参数、回读训练段、二次位移。
        """
        ...

    def __str__(self) -> str:
        """一行可读摘要：档位名 · 步骤数 · 参数个数。"""
        return (f"{self.name or type(self).__name__}·{self.label or '-'}"
                f"·{len(self.STEPS)} 步 / {len(self._params)} 个参数")


#: 可选能力（不实现也能跑）：`score()` = 分档前的 0~1 信号（评价 IC / 分位单调性用）；
#: 只有因子合成档成立，布尔规则与均线档没有连续得分，因此不进基类
OPTIONAL_METHODS = ("score",)


def _to_timing(series: Any, sample: Any = None) -> Timing:
    """把信号实现产出的仓位序列收敛成 `Timing`（**不再位移**：位移在信号里已做一次）。

    接受三种形态：
      · `{日期: 仓位}` 映射；
      · `{档名: 序列}` 映射（取第一档，档名由调用方选）；
      · `pandas.Series`（index = 交易日）。
    """
    if series is None:
        return Timing()
    if hasattr(series, "items") and not isinstance(series, dict):
        pairs = list(series.items())                       # Series
    elif isinstance(series, dict):
        vals = list(series.values())
        if vals and hasattr(vals[0], "items"):             # {档名: Series}
            pairs = list(vals[0].items())
        else:                                              # {日期: 仓位}
            pairs = list(series.items())
    else:
        raise TypeError(f"[timings] 无法把 {type(series).__name__} 收敛成 Timing")
    dates = tuple(str(day_text) for day_text, _ in pairs)
    pos = tuple(float(pos_value) for _, pos_value in pairs)
    return Timing(dates=dates, positions=pos)


def check_timing_strategy(strategy_obj: Any) -> str:
    """校验对象满足择时单策略契约（`params` / `fit` / `inference` 齐备），返回档名。

    输出：`label or name or 类名`；缺项直接抛错（不等第一次调用）。
    禁止：不做类型强转、不补默认实现。
    """
    missing = [market_name for market_name in ("params", "fit", "inference") if not hasattr(strategy_obj, market_name)]
    if missing:
        raise TypeError(
            f"[timings] {type(strategy_obj).__name__} 不满足择时策略契约：缺 {missing}"
            "（params / fit / inference 必须齐备，见 timings/timing_signal.py）")
    return str(getattr(strategy_obj, "label", "") or getattr(strategy_obj, "name", "") or type(strategy_obj).__name__)


__all__ = ["TimingStrategy", "OPTIONAL_METHODS", "check_timing_strategy"]
