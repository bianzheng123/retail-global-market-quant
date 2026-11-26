# -*- coding: utf-8 -*-
"""validation.backtest.calendar：**迭代单位 → 步序列**的唯一实现（纯日期计算，零因子依赖）。

回测不是「只按天迭代」：配置文件（`strategy.rebalance_frequency`）决定单位，框架据此划步：

| unit | 步的划分 | 信号日 → 执行日 |
|---|---|---|
| `day` | 每个交易日一步 | 收盘出信号 → 次日开盘成交（缺省） |
| `week` | ISO 自然周一步 | 周最后交易日 → 下周首个交易日开盘 |
| `biweekly` | 隔周一步（第 1、3、5… 周） | 同上 |
| `month` | 自然月一步 | 月最后交易日 → 次月首个交易日开盘 |
| `event` | 不划周期，信号日即执行日（由策略给定） | 策略自定 |

**执行日偏移（`exec_offset`，2026-11-07）**：上表的「次日」是缺省偏移 `1`，由
`BacktestSpec.exec_offset`（唯一真身 `spec.EXEC_OFFSET`）推导：
`next_open` / `breakout_close` / `intraday` → `1`；`same_close` → `0`（信号日当天成交）。
**日历只消费这个数字，不再自己判断成交价口径**——否则会出现「成交价改了、执行日仍 +1」的错位。
偏移 `0` 时，段末最后一个信号日**也会成交**（没有「没有下一交易日」的丢弃），
因此训练/测试段边界必须按「段内执行日」界定，避免同一笔交易被两段各算一次。

**日频契约不变**：步只决定「哪些交易日会调仓」，收益仍按交易日逐日复利
（`perf` / `_split_perf` / 基准 / 择时全部依赖一天一条）。

**成分股粒度与步无关**：成分股按交易日给（`BacktestInput.universe`），
所以「周频调仓 + 每日池变动」不会把「掉出池」推迟到下一周，数值与重构前逐位一致。

## 用法

```python
cal = IterationCalendar(trade_days, "weekly")
cal.signal_days      # 信号日（周期最后交易日）
cal.execution_days   # 执行日（下个交易日开盘成交）
cal.weight_keys      # 允许出现目标权重的日期集合（event 单位返回 None = 不约束）
cal.validate(weights)
```
"""
from __future__ import annotations

import datetime
from typing import Dict, Iterable, List, Optional, Sequence

__all__ = ["IterationCalendar", "IterationStep", "MODES", "UNIT_OF_MODE",
           "period_end_days", "execution_signal_map", "execution_days", "rebalance_days"]

#: 调仓频率取值域（= `strategy.rebalance_frequency`；2026-11-07 由 `engine.MODES` 迁入）
MODES = ("daily", "weekly", "biweekly", "monthly")
#: 调仓频率 → 迭代单位（唯一映射；反向表由它派生，避免两处各写一份）
UNIT_OF_MODE = {"daily": "day", "weekly": "week", "biweekly": "biweekly", "monthly": "month"}

#: 迭代单位 → 调仓频率（`UNIT_OF_MODE` 的反向视图）
_MODE_OF = {u: mode_name for mode_name, u in UNIT_OF_MODE.items()}


class IterationStep:
    """一个迭代步：信号日 → 执行日。"""

    __slots__ = ("index", "signal_day", "exec_day", "exec_index")

    def __init__(self, index: int, signal_day: str, exec_day: str, exec_index: int) -> None:
        self.index = index
        self.signal_day = signal_day
        self.exec_day = exec_day
        self.exec_index = exec_index

    def __repr__(self) -> str:
        return f"IterationStep({self.index}, {self.signal_day}→{self.exec_day})"


class IterationCalendar:
    """按迭代单位把交易日划成步（`day` / `week` / `biweekly` / `month` / `event`）。

    `event` 单位不生成固定步：权重键由策略给定（执行日即信号日），
    `weight_keys` 返回 None（不约束），框架只校验键必须是交易日。
    """

    UNITS = ("day", "week", "biweekly", "month", "event")

    def __init__(self, trade_days: Sequence[str], unit: str = "day",
                 exec_offset: int = 1) -> None:
        self.trade_days: List[str] = [str(day_text) for day_text in trade_days]
        self.unit = str(unit or "day").strip().lower()
        if self.unit not in self.UNITS:
            raise SystemExit(f"[validation.backtest.calendar] unit={unit!r} 非法（可选 {list(self.UNITS)}）")
        self.exec_offset = int(exec_offset)
        if self.exec_offset not in (0, 1):
            raise SystemExit(f"[validation.backtest.calendar] exec_offset={exec_offset!r} 非法：只允许 0（信号日成交）"
                             f"或 1（下一交易日成交），真身在 spec.EXEC_OFFSET")
        self._pos: Dict[str, int] = {day_text: i for i, day_text in enumerate(self.trade_days)}
        self._signal_days: List[str] = []
        self._steps: List[IterationStep] = []
        if self.unit != "event":
            self._build_periodic()

    # ------------------------------------------------------------------ #
    def _build_periodic(self) -> None:
        mode = _MODE_OF[self.unit]
        self._signal_days = self._period_end_days(mode)
        last = len(self.trade_days) - 1
        step_index = 0
        for signal_day in self._signal_days:
            i = self._pos[signal_day] + self.exec_offset
            if i > last:                     # 区间末尾没有下一交易日 → 无成交机会
                continue
            self._steps.append(IterationStep(step_index, signal_day, self.trade_days[i], i))
            step_index += 1

    def _period_end_days(self, mode: str) -> List[str]:
        days = self.trade_days
        if mode == "daily":
            return list(days)
        if mode in ("weekly", "biweekly"):
            wids = self._iso_week_ids(days)
            last: Dict[int, str] = {}
            for day_text, w in zip(days, wids):
                if mode == "biweekly" and (w % 2) != 0:
                    continue
                last[w] = day_text
            return [last[w] for w in sorted(last)]
        last_m: Dict[str, str] = {}
        for day_text in days:
            last_m[day_text[:6]] = day_text
        return [last_m[mode_name] for mode_name in sorted(last_m)]

    @staticmethod
    def _iso_week_ids(trade_days: Sequence[str]) -> List[int]:
        """每个交易日 → 连续 ISO 周序号（跨年连续，按出现顺序编号）。"""
        day_seq: Dict[tuple, int] = {}
        out: List[int] = []
        for day_text in trade_days:
            wk = datetime.datetime.strptime(str(day_text), "%Y%m%d").isocalendar()[:2]
            if wk not in day_seq:
                day_seq[wk] = len(day_seq)
            out.append(day_seq[wk])
        return out

    # ------------------------------------------------------------------ #
    @property
    def signal_days(self) -> List[str]:
        """信号日（周期最后交易日）；`event` 单位返回空列表。"""
        return list(self._signal_days)

    @property
    def steps(self) -> List[IterationStep]:
        """步序列（`event` 单位返回空列表：步由策略的信号日决定）。"""
        return list(self._steps)

    @property
    def execution_days(self) -> List[str]:
        """执行日列表（升序）；`event` 单位返回空列表。"""
        return [signal_day.exec_day for signal_day in self._steps]

    @property
    def anchors(self) -> List[str]:
        """信号日别名（旧 `period_end_days` 的语义）。"""
        return self.signal_days

    def weight_keys(self) -> Optional[set]:
        """允许出现目标权重的日期集合；`event` 单位返回 None（不约束）。"""
        if self.unit == "event":
            return None
        return {signal_day.exec_day for signal_day in self._steps}

    def validate(self, weights: Optional[Iterable[str]]) -> None:
        """校验权重键：必须是交易日；周期单位下必须落在执行日集合内。"""
        keys = [str(k) for k in (weights or ())]
        bad = [k for k in keys if k not in self._pos]
        if bad:
            raise SystemExit(
                f"[validation.backtest.calendar] 目标权重的键 {bad[:5]} 不是交易日"
                f"（区间 {self.trade_days[0]}~{self.trade_days[-1]}）" if self.trade_days else
                "[validation.backtest.calendar] trade_days 为空")
        allowed = self.weight_keys()
        if allowed is not None:
            off = [k for k in keys if k not in allowed]
            if off:
                raise SystemExit(
                    f"[validation.backtest.calendar] unit={self.unit!r} 下这些日期不是执行日：{off[:5]}"
                    f"（执行日示例 {sorted(allowed)[:3]}…；事件驱动请用 unit='event'）")

    def step_of(self, day: str) -> Optional[IterationStep]:
        """某交易日所属的步（按执行日匹配）；不属于任何步返回 None。"""
        for signal_day in self._steps:
            if signal_day.exec_day == str(day):
                return signal_day
        return None

    def __len__(self) -> int:
        return len(self._steps)

    def __repr__(self) -> str:
        return (f"IterationCalendar(unit={self.unit!r}, offset={self.exec_offset}, "
                f"T={len(self.trade_days)}, steps={len(self._steps)})")


# --------------------------------------------------------------------------- #
# 公共函数（2026-11-07 由 `engine.py` 迁入，签名与数值口径逐字不变）
# --------------------------------------------------------------------------- #
def _calendar_of(trade_days: Sequence[str], mode: str,
                 fill_at: str = "next_open") -> IterationCalendar:
    """`mode` / `fill_at` 合法性校验 + 日历构造（四个公共函数的唯一前置）。"""
    if mode not in UNIT_OF_MODE:
        raise ValueError(f"未知调仓模式 {mode}（可选 {list(MODES)}）")
    from validation.backtest.backtest_spec import EXEC_OFFSET, FILL_AT_CHOICES

    fa = str(fill_at or "next_open").strip().lower()
    if fa not in EXEC_OFFSET:
        raise SystemExit(f"[validation.backtest.calendar] fill_at={fill_at!r} 非法"
                         f"（可选 {list(FILL_AT_CHOICES)}）")
    return IterationCalendar(trade_days, UNIT_OF_MODE[mode], exec_offset=EXEC_OFFSET[fa])


def period_end_days(trade_days: Sequence[str], mode: str) -> List[str]:
    """周期最后交易日（**信号日**）；`mode` 为调仓频率名（daily/weekly/biweekly/monthly）。

    信号日与成交口径无关（永远取周期最后一个交易日），因此本函数不吃 `fill_at`。
    """
    return _calendar_of(trade_days, mode).signal_days


def execution_signal_map(trade_days: Sequence[str], mode: str,
                         fill_at: str = "next_open") -> Dict[str, str]:
    """`{执行日: 信号日}`。

    执行日 = 信号日 + `EXEC_OFFSET[fill_at]`：缺省 `next_open` 为下一交易日；
    `same_close` 为信号日当天（2026-11-07 新增）。
    """
    return {signal_day.exec_day: signal_day.signal_day
            for signal_day in _calendar_of(trade_days, mode, fill_at=fill_at).steps}


def execution_days(trade_days: Sequence[str], mode: str,
                   fill_at: str = "next_open") -> List[str]:
    """调仓**执行日**（开盘/收盘成交）列表，按时间升序。"""
    return list(execution_signal_map(trade_days, mode, fill_at=fill_at).keys())


def rebalance_days(trade_days: Sequence[str], mode: str,
                   fill_at: str = "next_open") -> List[str]:
    """调仓日 = 执行日（`execution_days` 的函数式入口）。"""
    return execution_days(trade_days, mode, fill_at=fill_at)
