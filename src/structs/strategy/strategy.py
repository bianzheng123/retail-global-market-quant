# -*- coding: utf-8 -*-
"""structs/strategy/strategy：**单组参数的策略抽象**。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: structs/strategy/strategy.py

## 类型主轴 = 参数粒度

| 参数形态 | 类型 | 谁造它 |
|---|---|---|
| 一组确定参数（全单值） | 本文件的 `Strategy` | `TrainSpec.resolve_strategy` |
| 多组参数（字段写数组） | `StrategyManager`（同目录 `strategy_manager.py`） | `TrainSpec.resolve_manager` |

**一个 `Strategy` = 一组参数**，它既是调参期的候选，也是生产期的模型——两种身份同一个类型，
因此不存在「候选载体」与「模型载体」两套对象。训练读数与达标集不挂在策略上，
由调参域 `validation.tuning.Tuning.pick` 的返回值（定稿一组 + 达标集 + 逐组读数）承载。

## 单策略只做三件事

```text
fit()       按本组参数做一次确定性拟合（建池/面板/筛选/定权，或学阈值）→ 已拟合的自身
inference() 只前向一次 → 选股：持仓；择时：仓位序列
describe()  一行可读摘要
```

**`Strategy` 没有 `train`**：调参（展开候选 / 逐组回测 / 定稿）不是单组参数的事，
它属于 `StrategyManager` + `validation.tuning`（选参 / 定稿），由策略线的步骤编排逐组驱动。

## 两条域共用本契约

选股与择时都收敛到本文件：选股侧继承 `StockSelectionStrategy`（多一个 `selection`），
择时侧继承 `Strategy` 并产出仓位序列。`Inference` 只接收**定稿的单个** `Strategy`
（选股一个 × 择时一个），不认管理器、不认解析器。

## 依赖方向

本模块只依赖标准库；**不 import 任何策略包**、不 import `Backtesting` / `Tuning` / `DataSplitter`。
三条策略域与 `validation`（切分 / 回测 / 调参）单向依赖本层。
两条域共用的形态判定在 `validation/tuning/grid_detect.py`（只吃参数字典），
造对象由各自的 `TrainSpec.resolve_strategy` / `resolve_manager` 分派。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Union


@dataclass(frozen=True)
class Selection:
    """选股结果（结构化，供存储与回测消费）。

    职责
    ----
    ① 记录每期持有哪些标的（代码 + **持仓内相对权重**）与当期总仓位，是 `store()` 落盘与
       `Backtesting.evaluate` 的唯一输入

    输入输出
        `dates` 升序；`holdings` 是 `{日期: ((代码, 相对权重), ...)}`，**口径写死**：
        每期的权重合计 ≈ 1（空仓期次给空元组，不给 `1.0` 的现金行）；
        `stock_weight` = 该期总仓位（`1.0` 满仓 / `<1` 留现金 / `>1` 融资，如美股财报 1.5x）。

    **两个口径必须分清（2026-11-20 用户决议）**：
    | 字段 | 口径 | 例 |
    |---|---|---|
    | `holdings[*][1]` | 持仓内相对权重（Σ≈1） | 两只票 0.6 / 0.4 |
    | `stock_weight` | 占总资产的总仓位 | `0.5` = 半仓；`1.5` = 融资 1.5 倍 |

    「占总资产」= 相对权重 × `stock_weight`，**乘法只允许在桥里做一次**
    （`validation/backtest/selection_bridge.py`）；择时/杠杆一律并进 `stock_weight`，
    不许在引擎里再乘一遍（乘两次会让净值整体平方）。

    谁调用它
        `StockSelectionStrategy.selection()` 产出；`StrategyOutput` 与回测层消费。

    明确不做什么
        不含净值、不含成交价（回测才定价）；不表达换手/缓冲带（那是策略内部状态）。
    """

    dates: tuple[str, ...] = ()
    holdings: Mapping[str, tuple[tuple[str, float], ...]] = field(default_factory=dict)
    #: 总仓位。**两种写法**（2026-11-20 实测后补）：
    #: · `float` —— 单期产出的标量（线上取最后一期用这个最省）；
    #: · `Mapping[日期, float]` —— **逐期**总仓位（回测必用：打板线平均 30%、近半交易日为 0，
    #:   一个标量表达不了）。
    #: 缺期次时按 `1.0` 兜底（只在「策略确定每期都满仓」时才可依赖兜底）。
    stock_weight: Union[float, Mapping[str, float]] = 1.0

    def gross_of(self, day_text: str) -> float:
        """某期的总仓位（`float` 原样返回；`Mapping` 按日期取，缺省 `1.0`）。"""
        raw = self.stock_weight
        if isinstance(raw, Mapping):
            return float(raw.get(str(day_text), 1.0))
        return float(raw)

    def describe(self) -> str:
        """作用：一行可读摘要（期数 · 平均持仓数 · 相对权重合计 · 平均总仓位）。

        输入：无。
        输出：字符串。
        禁止：重算净值或指标（这里只聚合已有字段）。
        """
        n = len(self.dates)
        if not n:
            return f"0 期 · 总仓位 {self._gross_label()}"
        rows = [self.holdings.get(day_text) or () for day_text in self.dates]
        avg_n = sum(len(holding_row) for holding_row in rows) / n
        avg_w = sum(sum(float(weight_value) for _, weight_value in holding_row) for holding_row in rows) / n
        return (f"{n} 期 · 平均持仓 {avg_n:.1f} 只 · 相对权重合计 {avg_w:.2f} · "
                f"总仓位 {self._gross_label()}")

    def _gross_label(self) -> str:
        """总仓位的可读描述（标量直接给数；逐期映射给均值）。"""
        raw = self.stock_weight
        if isinstance(raw, Mapping):
            if not raw:
                return "1.00（逐期·空表）"
            values = [float(value) for value in raw.values()]
            return f"{sum(values) / len(values):.2f}（逐期·均值）"
        return f"{float(raw):.2f}"


@dataclass(frozen=True)
class StrategyOutput:
    """一次策略运行的统一产物（`store()` 的唯一入参）。

    职责
    ----
    ① 把「选股 / 净值 / 指标 / 各阶段产物」装成一份可落盘的数据，
       让存储逻辑只写一次（择时仓位不进这里：它不是选股产物）

    输入输出
        `curves` 是净值与对照序列；`metrics` 是已算好的指标（`store()` 不重算）；
        `artifacts` 是阶段产物路径（供报告附目录）。

    谁调用它
        `StrategyManager` 的落盘步骤消费；`RunSummary` 由它派生。

    明确不做什么
        不做计算、不做格式化（报告排版属 `rendering`）。
    """

    selection: Selection = field(default_factory=Selection)
    curves: Any = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()


class Strategy(ABC):
    """**一个策略 = 一组确定的参数**（调参期是候选，生产期是模型）。

    职责
    ----
    ① 持有本组参数（`params` 只读快照）与档名（`label`），是「这一组参数」的唯一载体
    ② `fit()`：按本组参数做一次确定性拟合；`inference()`：只前向一次出域内产物
    ③ `describe()`：给日志 / 报告一行摘要

    输入输出
        构造入参 = 配置视图 + 本组参数 + 实验目录（可空）；
        `fit()` 返回已拟合的自身；`inference()` 返回域内产物（选股=持仓，择时=仓位序列）。

    谁调用它
        `TrainSpec.resolve_strategy` 造单组实例；`StrategyManager.train()` 造候选组；
        策略线的步骤编排逐组 `fit`；`Inference` 只碰定稿的那一个。

    明确不做什么
        **没有 `train`**（搜索与定稿属 `StrategyManager` + `validation.tuning`）；
        不跑回测（`Backtesting`）、不排序定稿（`Tuning`）、不渲染（`rendering`）、不拼路径（`ExperimentFolder`）。
    """

    #: 域内策略名（`multifactor` / `earnings_trend` / `index` / 各择时档）
    name: str = ""

    #: 本组参数的可读档名（日志 / 报告 / CSV 溯源；同一域内唯一）
    label: str = ""

    #: 步骤表（数据，不是方法）：`(步号, 过程名, 中文标题)`，顺序即执行顺序
    STEPS: tuple[tuple[int, str, str], ...] = ()

    @property
    @abstractmethod
    def params(self) -> Mapping[str, Any]:
        """作用：暴露本组全部选股 / 择时参数快照（推理期只认这一份）。

        输入：无。
        输出：只读映射（原始类型，可 JSON 序列化）。
        禁止：含持仓数、止损、成本与成交口径、择时仓位档、折几何等「非本域」参数。
        """
        ...

    def __init__(self, config: Any, params: Mapping[str, Any], folder: Any = None) -> None:
        """作用：绑定配置视图、本组参数与实验目录，完成参数校验（不合法直接抛错）。

        输入：`config` = 解析后的配置视图；`params` = 本组参数（单值，无数组）；
        `folder` = 实验目录（缺省按配置所在目录派生）。
        输出：无（实例携带 `config` / `params` / `folder`）。
        禁止：不读行情、不建池、不落盘（那是 `fit()` 之后的事）。
        """
        if not isinstance(params, Mapping):
            raise TypeError(f"{type(self).__name__} 的 params 必须是 Mapping，收到 {type(params).__name__}")
        if not params:
            raise ValueError(f"{type(self).__name__} 的 params 不能为空（一组参数至少要有一个字段）")
        self.config = config
        self.folder = folder
        self._params = dict(params)

    @abstractmethod
    def fit(self, sample: Any, view: Any) -> "Strategy":
        """作用：**按本组参数做一次确定性拟合**（选股：建池/面板/筛选/定权；择时：算信号参数）。

        输入：`sample` = 本段样本；`view` = 段视图（有效交易日、预热窗口）。
        输出：同一组参数的已拟合对象（参数不变，只补拟合结果），供 `inference()` 使用。
        禁止：改参数、读测试段、逐折重选（那属步骤编排与 `validation.tuning`）。
        """
        ...

    @abstractmethod
    def inference(self, sample: Any, view: Any) -> Any:
        """作用：用已拟合的自身**只前向一次**，产出域内结果。

        输入：`sample` = 本段样本；`view` = 段视图。
        输出：选股 = 逐期持仓；择时 = 期次 → 目标仓位。
        禁止：重拟合、改参数、回读训练段（否则测试段就变成训练段）。
        """
        ...

    def describe(self) -> str:
        """作用：一行可读摘要（策略名 · 档名 · 步骤数 / 参数个数）。

        输入：无。
        输出：字符串（可直接进日志）。
        禁止：重算指标、不含结论性判断（「最优」「第一」这类词不得出现）。
        """
        name = self.name or type(self).__name__
        label = self.label or "-"
        return f"{name}·{label}·{len(self.STEPS)} 步 / {len(self._params)} 个参数"


class StockSelectionStrategy(Strategy):
    """**选股策略 = 一组选股参数**（在 `Strategy` 之上多一个「持仓投影」）。

    职责
    ----
    ① 在单策略契约之上，额外要求 `selection()`：把推理产物投影成 `Selection`（期次 → 持仓 + 权重）
    ② 只关心「持有哪些票」：持仓数、停泊资金、加仓、止损、成本、择时仓位都不在本类
       （它们在 `validation/backtest` 与 `timings`）

    输入输出
        `selection(sample, view)` 返回 `Selection`；无持仓的期次给空元组，不省略键。

    谁调用它
        步骤编排与 `Inference` 在拿到 `inference()` 结果后调用；报告与回测只吃 `Selection`。

    明确不做什么
        不择时（`timings` 域的 `TimingStrategy`）、不定仓位（回测层按持仓数与权重缩放）、不产出净值。
    """

    @abstractmethod
    def selection(self, sample: Any, view: Any) -> Selection:
        """作用：把推理产物投影成**持仓结果**（期次 → (代码, 权重)）。

        输入：`sample` / `view` = 与 `inference()` 同一段。
        输出：`Selection`（`dates` 升序；空仓期次给空元组）。
        禁止：在此重算打分或改参数（成本必须为「只投影」）。
        """
        ...


def check_strategy(payload: object) -> str:
    """作用：校验对象满足单策略契约，返回档名（缺项直接报错，不等第一次调用才炸）。

    输入：`obj` = 待校验对象。
    输出：`label or name or 类名`。
    禁止：不做类型强转、不补默认实现（缺 `params` / `fit` / `inference` 一律失败；
    `StockSelectionStrategy` 子类还必须实现 `selection`）。
    """
    required = ("params", "fit", "inference")
    missing = [member_item for member_item in required if not hasattr(payload, member_item)]
    if missing:
        raise TypeError(f"{type(payload).__name__} 不满足策略契约：缺少 {missing}")
    for member_item in ("fit", "inference"):
        if not callable(getattr(payload, member_item)):
            raise TypeError(f"{type(payload).__name__}.{member_item} 必须是可调用方法")
    if isinstance(payload, StockSelectionStrategy) and not callable(getattr(payload, "selection", None)):
        raise TypeError(f"{type(payload).__name__} 是选股策略，必须实现 selection()")
    return str(getattr(payload, "label", "") or getattr(payload, "name", "") or type(payload).__name__)


__all__ = [
    "Selection", "StrategyOutput", "Strategy", "StockSelectionStrategy", "check_strategy",
]
