# -*- coding: utf-8 -*-
"""timings/strategies/simple/rules：**表达式择时档**（`signal: expr`，2026-11-18 新增）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/strategies/simple/rules.py

## 它解决什么

同一批指数择时规则里，有的需要**锁存**（买入后一直持有到卖出条件成立）、有的需要**计数**
（定投 10 笔）、有的是**连续缩放**（波动率目标化）、有的只是**比大小**（双均线）。
四者无法用「阈值分档」表达（`levels` 无记忆）、也不值得为每条规则写一个专用类
（口味各不相同，审计成本翻倍）。本档把规则写成**一条表达式**：

```
vars（原语数组，可含 lag） → derived（按声明序的派生量） → expr（最终 0~1 仓位）
```

`expr` 的语法边界见 `timings/expr/parser.py`（白名单 AST，禁用 `eval`），
五个原语见 `timings/expr/primitives.py`（`pe_pct` / `realized_vol` / `ma` / `new_week` / `lag`）。

## 为什么允许「仓位是数值表达式」

若限定「条件 → 常数档位」，波动率目标化只能离散成 0.5 / 0.75 / 1.0，读数必然与研究侧
差开（`HSTECH_EXP` 的折外 Sharpe 0.3845 复现不出来）。所以 `expr` 允许返回**连续值**
（`min(1.0, 0.15 / vol20)`），但结果一律 `clip(0,1)`（无杠杆、不做空）。

## 前视（硬契约，与全项目一致）

* 原语里的窗口右端含 `t`（t 日收盘可得），`lag` 只允许 **1 期**且必须显式 `fill`；
* 位移**只发生在** `positions_from_series`（`pos[t]` 由 `value[t−1]` 决定），本类不再 shift；
* 配置非法（未声明变量 / 未知原语 / lag 缺 fill / 表达式语法错）在 `fit()` 就报错，
  错误信息带字符位置与该表达式可用的变量表。
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

from timings.expr.evaluate import describe_params, validate_params
from timings.timing_signal import TimingStrategy
from validation.backtest.timing import Timing

__all__ = ["RulesTiming"]


class RulesTiming(TimingStrategy):
    """表达式择时：**一条表达式 = 一档规则**（无可学参数，`fit()` 只做装载期校验）。

    参数（`strategy_timings.items[i].params`，全部必填且自解释）

    | 参数 | 含义 |
    |---|---|
    | `vars` | 变量声明 `{名字: {primitive, …}}`；`lag` 必须给 `of` 与 `fill` |
    | `derived` | 派生量 `{名字: 表达式}`，按 YAML 顺序求值，可引用前面所有名字 |
    | `expr` | 最终仓位表达式（0~1，连续值允许） |
    | `default_pos` | 预热期 / 缺数据 / 表达式给出 NaN 时的仓位（0~1，必填） |

    明确不做什么：不选股、不回测、不定稿；不做分档、不做 sigmoid、不二次位移；
    不在这里给原语缺省参数（缺参即报错，避免「同一规则两处缺省」）。
    """

    name = "expr"

    STEPS: tuple[tuple[int, str, str], ...] = (
        (1, "compile", "装载期校验：原语 / lag / 表达式语法（不用数据）"),
        (2, "position", "vars → derived → expr 求值，末位 shift(1)"),
    )

    def __init__(self, config: Any, params: Any, folder: Any = None) -> None:
        super().__init__(config, params, folder)
        self._params: Dict[str, Any] = dict(params or {})
        self._signal: Any = None

    @property
    def params(self) -> Mapping[str, Any]:
        """本档参数（只读副本）。"""
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "RulesTiming":
        """建出信号对象（无可学参数）：未知原语 / 未声明变量 / lag 缺 fill / 语法错都当场失败。"""
        from timings.s5_composite.signals import ExprSignal

        self._validate(self._params)
        self._signal = ExprSignal(**{key: self._params.get(key) for key in
                                     ("vars", "derived", "expr", "default_pos")})
        return self

    def inference(self, sample: Any, view: Any) -> Timing:
        """用已建好的信号对象出总仓位序列（0~1，已由收尾件 `shift(1)`）。"""
        from timings.timing_signal import _to_timing

        if self._signal is None:
            raise RuntimeError("[RulesTiming] 先 fit()：信号对象还没建出来")
        return _to_timing(self._signal.position_series(sample), sample)

    def __str__(self) -> str:
        """一行可读摘要：档名 · 变量数 · 是否有滞后。"""
        try:
            return f"expr·{self.label or '-'}·{describe_params(self._params)}"
        except Exception:                                    # noqa: BLE001 - 摘要不得阻断主流程
            return f"expr·{self.label or '-'}·{len(self._params)} 个参数"

    # ---- 内部：装载期校验（唯一实现在共享层 `timings/expr/evaluate.validate_params`）----
    @staticmethod
    def _validate(params: Mapping[str, Any]) -> None:
        validate_params(params, where="signal: expr")
