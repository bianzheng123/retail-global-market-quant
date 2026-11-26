# -*- coding: utf-8 -*-
"""structs/strategy/strategy_manager：**多组参数的管理者**。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: structs/strategy/strategy_manager.py

## 它只做两件事

```text
prepare(sample, view)  一次装配（池 / 面板 / 事件表 / 分位矩阵）→ 不透明装配态，供全部候选复用
train(sample, view)    把参数组合展开成候选组 → tuple[Strategy, ...]
```

**`train()` 只生成对象，不拟合、不回测、不挑档。** 训练链路的其余三步都是**公开接口**，
由策略线的步骤编排按顺序调用：

| 步骤 | 公开接口 | 归属 |
|---|---|---|
| 逐组拟合 | `Strategy.fit(sample, view)` | 策略自身 |
| 逐组回测取训练段读数 | `validation.backtest.Backtesting.evaluate(targets)` | 评估域 |
| 定稿一组 | `validation.tuning.Tuning.pick(candidates, readings)` | 调参域 |

这样换定稿规则、只重跑某一组、只重新挑一次，都不需要改本类；
本类也**不 import** `Backtesting` / `Tuning`（依赖方向保持单向）。

## 为什么 prepare 与 train 分开

N 组候选共用同一份池 / 面板 / 事件表：装配一次、逐组只重算与本组参数有关的部分。
若把装配塞进 `train()` 的循环里，就会出现「N 组候选各建一遍面板」的既有反模式。

## 与单策略、形态判定的关系

```text
grid_detect.is_grid(spec.param_blocks(domain), expand=expand_block, list_fields=GRID_LIST_FIELDS)
    ├─ 无数组 → 调用方 resolve_strategy(...) → Strategy      （没有本类）
    └─ 出现数组 → 调用方 resolve_manager(...) → StrategyManager（本类）
```
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .strategy import Strategy


class StrategyManager(ABC):
    """**多组参数的管理者**：一次装配 + 展开候选（不拟合 / 不回测 / 不挑档）。

    职责
    ----
    ① `prepare()`：把本域需要的东西一次装配好（池 / 面板 / 事件表 / 分位矩阵），多组复用
    ② `train()`：按 `FieldSpec` 的「列表 = 网格维」把参数组合展开成 `tuple[Strategy, ...]`
    ③ 保证档名（`Strategy.label`）在本域内唯一，且候选数量不超上限

    输入输出
        `prepare()` → 不透明装配态（编排方原样下传给 `Strategy.fit`）；
        `train()` → 非空 `tuple[Strategy, ...]`（元素已带本组参数，尚未拟合）。

    谁调用它
        `TrainSpec.resolve_manager()` 造实例（调用方先用 `grid_detect.is_grid` 判完「有网格」）；
        策略线的步骤编排调 `prepare` / `train`；
        `Inference` **不认**本类（它只要定稿的单个 `Strategy`）。

    明确不做什么
        不拟合（`Strategy.fit`）、不回测（`Backtesting`）、不定稿（`Tuning`）、不落盘
        （落盘归 `validation.experiment_folder` / `validation.summary`），也不读测试段。

    必须同对象
        装配态与候选展开必须出自同一个管理器实例：档名由它统一生成，
        拆开会出现「候选档名与实际参数不一致」，回测表与报告就再也对不上。
    """

    #: 域内管理器名（与 `Strategy.name` 同域，日志前缀用）
    name: str = ""

    #: 域标识：`stock_selection` / `timing`（解析器按它选参数块与候选展开方式）
    domain: str = ""

    #: 本域参数块的 `train.yaml` 路径前缀（`FieldSpec` 判定「写没写数组」的依据）
    frame: str = ""

    def __init__(self, config: Any, folder: Any = None) -> None:
        """作用：绑定配置视图与实验目录，完成参数块校验（不合法直接抛错）。

        输入：`config` = 解析后的配置视图；`folder` = 实验目录（缺省按配置目录派生）。
        输出：无（实例携带 `config` / `folder` / 参数块路径）。
        禁止：不装配行情、不展开候选、不读数据（装配留给 `prepare()`）。
        """
        if config is None:
            raise ValueError(f"{type(self).__name__} 的 config 不能为空")
        self.config = config
        self.folder = folder

    @abstractmethod
    def prepare(self, sample: Any, view: Any) -> Any:
        """作用：**一次装配**本域共享输入，供全部候选复用。

        输入：`sample` = 本段样本；`view` = 段视图（有效交易日、预热窗口）。
        输出：不透明装配态（各域自定：池 + 面板 / 事件表 + 行情宽表 / 分位矩阵）。
        禁止：展开候选、拟合、回测、落盘；禁止读测试段的任何信息。
        """
        ...

    @abstractmethod
    def train(self, sample: Any, view: Any) -> tuple[Strategy, ...]:
        """作用：把配置里的参数组合展开成**候选组**（只在内存造对象）。

        输入：`sample` / `view` = 与 `prepare()` 同一段（用于校验候选数量与档名唯一性）。
        输出：非空 `tuple[Strategy, ...]`，每个元素已带本组 `params` 与唯一 `label`，**尚未拟合**。
        禁止：不拟合、不回测、不挑档、不读测试段；候选数超上限必须报错，
        禁止静默截断（静默截断等于悄悄换了一个搜索空间，结论不可复现）。
        """
        ...

    def __str__(self) -> str:
        """作用：一行可读摘要（管理器名 · 域 · 参数块路径 · 候选数上限）。

        输入：无。
        输出：字符串（可直接进日志）。
        禁止：展开候选、读数据（只描述配置）。

        缺省实现：`f"{self.name}·{self.domain}·{self.frame}"`。
        """
        return f"{self.name}·{self.domain}·{self.frame}"


__all__ = ["StrategyManager"]
