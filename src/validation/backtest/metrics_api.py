# -*- coding: utf-8 -*-
"""validation.backtest.metrics_api：**策略专属指标的扩展点**（回测层不认识任何策略）。

## 为什么单独成模块

通用指标（年化 / 回撤 / 夏普 / 胜率 / 换手 / 仓位）由 `validation.metrics` 统一算，
回测内核能自己算、自己打印。但「这条策略还该看什么」因策略线而异：

| 策略线 | 专属指标（示例） |
|---|---|
| 多因子 | 测试段截面 IC / ICIR / IC 胜率（实现在 `equity_selection/multifactor/s6_backtest/strategy_metrics.py`） |
| 财报事件 | 事件后 N 日漂移、胜率按事件类型分组 |
| 指数择时 | 信号命中率、空仓错过的涨幅 |

把这些逻辑塞进回测层，等于让「怎么记账」认识因子与事件——所以回测只留**一个可调用钩子**：
调用方把自己的指标算好、以 `{列名: 数值}` 交回来，回测负责合并、打印与落盘。

## 契约（三条，全部机械校验）

1. **输入** `MetricsContext`：已算好的结果 + 本次输入 + 交易日 + 迭代单位 + 调用方透传 `meta`；
2. **输出** `Mapping[str, 数值]`：键 = 落盘列名（建议带策略前缀，如 `test_ic_mean`，避免跨策略撞名）；
3. **失败模式**：非 Callable / 返回非 Mapping / 键为空 / 值不是数值 / 两个 provider 撞键
   → 一律报错（`SystemExit` 或带 provider 名重抛）；`None` 与 NaN 视为「该期无样本」，
   统一归一成 `None`，保证 `backtest_microcap.json` 仍是合法 JSON。

## 零开销

不传 `metric_hooks` 时本模块一行都不执行，`BacktestResult.extras == {}`，
回测数值与引入本接口之前**逐位一致**。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["MetricsContext", "MetricProvider", "run_metric_hooks", "format_extras"]


@dataclass(frozen=True)
class MetricsContext:
    """策略指标的输入上下文（回测只负责把「算完的东西」交出去，不做解释）。

    · `result`  —— 已算好的 `BacktestResult`（`port_ret` / `nav` / `turnover` / `trade_log` /
      `stats` / `gross` / `cost_ratio`）；provider 只读，不得原地修改；
    · `inputs`  —— 本次 `BacktestInput`（逐日成分股 `universe` + 逐步目标权重 `weights`）；
    · `trade_days` —— 本次回测覆盖的交易日（升序，已按 `start` 截好）；
    · `unit`    —— 迭代单位 `day/week/biweekly/month/event`（不是调仓频率名，二者同源于配置）；
    · `meta`    —— 调用方透传（如 scheme / mode / top_n / 段名），回测不解析。
    """

    result: Any
    inputs: Any
    trade_days: List[str]
    unit: str
    meta: Dict[str, Any] = field(default_factory=dict)


#: 策略专属指标的计算钩子：`MetricsContext → {列名: 数值}`。
MetricProvider = Callable[[MetricsContext], Mapping[str, Any]]


def _name_of(fn: Any, arg_index: int) -> str:
    """provider 的可读名（报错信息里必须能定位到是谁算错了）。"""
    name = getattr(fn, "__name__", None) or getattr(type(fn), "__name__", None)
    return "%s[#%d]" % (name or "provider", arg_index)


def _scalar(key: str, value: Any, who: str) -> Optional[float]:
    """单值归一：`None`/NaN → `None`（无样本）；其余必须能落成 float，bool 一律拒收。"""
    if value is None:
        return None
    if isinstance(value, bool):
        raise SystemExit(
            "[backtest.metrics] %s 返回的 `%s` 是布尔值：策略指标必须是数值"
            "（比例请写成 0~1 的 float）" % (who, key))
    try:
        raw_value = float(value)
    except (TypeError, ValueError):
        raise SystemExit(
            "[backtest.metrics] %s 返回的 `%s`=%r 不是数值（允许 int/float/None/NaN）"
            % (who, key, value))
    return None if math.isnan(raw_value) or math.isinf(raw_value) else raw_value


def run_metric_hooks(hooks: Optional[Sequence[MetricProvider]],
                     ctx: MetricsContext) -> Dict[str, Optional[float]]:
    """逐个执行 provider 并合并成一份 `extras`；任何异常语义问题都当场报错。

    设计取舍：**不吞异常**。策略指标算错（前视、对齐错、列名拼错）如果被静默跳过，
    报告里只会「少一列」，而这正是最难发现的那类错误。
    """
    out: Dict[str, Optional[float]] = {}
    owner: Dict[str, str] = {}
    for arg_index, fn in enumerate(hooks or ()):
        who = _name_of(fn, arg_index)
        if not callable(fn):
            raise SystemExit("[backtest.metrics] metric_hooks[%d] 不是可调用对象：%r" % (arg_index, fn))
        try:
            got = fn(ctx)
        except SystemExit:
            raise
        except Exception as exc:                      # noqa: BLE001  带 provider 名重抛
            raise RuntimeError(
                "[backtest.metrics] 策略指标 %s 计算失败：%s: %s" % (who, type(exc).__name__, exc)) from exc
        if not isinstance(got, Mapping):
            raise SystemExit(
                "[backtest.metrics] %s 必须返回 Mapping[str, 数值]，得到 %s"
                % (who, type(got).__name__))
        for raw_key, raw_val in got.items():
            key = str(raw_key).strip()
            if not key:
                raise SystemExit("[backtest.metrics] %s 返回了空列名" % who)
            if key in out:
                raise SystemExit(
                    "[backtest.metrics] 指标列 `%s` 被两个 provider 同时产出（%s 与 %s）："
                    "请给列名加前缀（如 test_ic_mean / train_ic_mean），不允许静默覆盖"
                    % (key, owner[key], who))
            out[key] = _scalar(key, raw_val, who)
            owner[key] = who
    return out


def format_extras(extras: Mapping[str, Any], digits: int = 4) -> str:
    """`extras` → 一行可打印文本（键按插入序，`None` 显示 `—`）。"""
    if not extras:
        return ""
    parts = []
    for k, value in extras.items():
        parts.append("%s=%s" % (k, "—" if value is None else ("%.*f" % (digits, float(value)))))
    return " ".join(parts)
