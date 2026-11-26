# -*- coding: utf-8 -*-
"""validation.metrics：绩效指标的**唯一实现**（组合级 `PerformanceMetrics` + 交易级 `TradeMetrics`）。

2026-11-11 由 `backtest/metrics.py` 上提：绩效属「验证 / 评估」，不属「记账」。
回测（`validation.backtest`）、划分与选参（`validation.split/score/wfo/tuning`）、
报告（`s7_report`）、择时与财报事件策略都从本模块取指标，**不要另写一套**。

## 与 `validation/wfo/metrics.py` 的分工

| 模块 | 内容 |
|---|---|
| **本模块** | 组合级 / 交易级 / 仓位级（`position_stats`）/ 换手级（`turnover_stats`）/ 毛收益（`gross_returns`），以及函数式入口 `perf` / `full_metrics` / `trade_stats` / `mean_turnover` |
| `validation/wfo/metrics.py` | 只有 `perf_window`：把一段日收益截出来再调本模块 `perf` 的**薄包装**（折内评估用） |

两类口径分开：
  · **组合级** `PerformanceMetrics.summary()` / `.full(...)`：按「一天一条日收益」算净值与风险指标
    （年化 / 总收益 / 年化波动 / 夏普 / 索提诺 / 最大回撤 / 卡玛 / 基准超额）。
  · **交易级** `TradeMetrics.stats()`：按逐笔交易的 `ret` 算胜率 / 赔率 / 盈亏比 / 期望值 /
    平均持仓天数 / 最大连亏。
  · **仓位级** `position_stats(gross)`：按每日收盘总仓位 `Σ持仓市值 / 净值` 算平均仓位 / 区间 /
    空仓天数占比（「平均仓位」的唯一实现）。
  · **换手级** `turnover_stats(turnover, n_days)`：单边换手序列 → 平均单边换手 / 年化换手倍数
    （「换手」的唯一聚合实现；口径与 `RebalancePlan.turn` 同源，成本同源可对账）。
  · **毛收益** `gross_returns(port_ret, cost_ratio)`：把当日成本占比按比例加回净收益，
    得到「不含交易成本」的日收益序列（同一成交路径，不重跑零成本回测；近似性见函数 docstring）。

术语（写死，报告里直接引用）：
  · 胜率 = 盈利笔数 / **参与统计笔数**；赔率（payoff_ratio）= 平均盈利幅度 / 平均亏损幅度；
  · 盈亏比（profit_factor）= 总盈利 / 总亏损；期望值 = 参与统计交易的平均收益；
  · 参与统计 = 已平仓 + （`include_open=True` 时的）未平仓；
  · 未平仓 = `exit_reason == "open_position"`，其 `ret` 是**最后交易日收盘的浮动收益**；
  · **2026-11-03 用户决议**：s7 网格回测口径 = `include_open=True`——未平仓按收盘浮盈判定
    （`ret > 0` 记胜、否则记负）**计入胜率与盈亏比**，否则「浮亏的持仓永远不算输」会高估胜率；
    平均持有天数始终**只统计已平仓**（未平仓持有期被截断，纳进去会低估平均时长）。

**兼容**：`perf()` / `full_metrics()` / `trade_stats()` 保留为一行委托（`validation/wfo/`、`s6_backtest/`、
事件策略分组统计都依赖它们）。新代码请用类。`stats()` 的 `include_open` 缺省仍是 `False`
（`src/equity_selection/earnings_event/event_run.py` 等既有调用方口径不变），要含未平仓的口径显式传 `True`。
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common.util import params as _params

TRADING_DAYS_PER_YEAR = 252.0

#: 年化无风险利率（**唯一真身** `config/validation/metrics.yaml::risk_free_rate_annual`）。
#: 2026-11-20 起全局口径：夏普 / 索提诺的分子一律减 `RISK_FREE_RATE_DAILY`。
#: 代码里**不再提供** `rf` 参数或 `sharpe_rf0` 之类开关（接口一改、旧形式不留痕）；
#: 历史产物（rf=0）与新读数跨时点不可直接比，换算关系
#: `sharpe(rf) = sharpe(0) - rf_annual / annual_vol`。
_RF_RAW = _params.load("validation/metrics.yaml")["risk_free_rate_annual"]
try:
    RISK_FREE_RATE_ANNUAL = float(_RF_RAW)
except (TypeError, ValueError):
    raise SystemExit("[validation.metrics] config/validation/metrics.yaml::risk_free_rate_annual "
                     f"必须是数值，得到 {_RF_RAW!r}") from None
if not np.isfinite(RISK_FREE_RATE_ANNUAL) or RISK_FREE_RATE_ANNUAL < 0:
    raise SystemExit("[validation.metrics] risk_free_rate_annual 必须是非负有限数，"
                     f"得到 {RISK_FREE_RATE_ANNUAL!r}（不静默回落 0）")
RISK_FREE_RATE_DAILY = RISK_FREE_RATE_ANNUAL / TRADING_DAYS_PER_YEAR

OPEN_REASON = "open_position"

__all__ = ["PerformanceMetrics", "TradeMetrics", "TRADING_DAYS_PER_YEAR", "OPEN_REASON",
           "RISK_FREE_RATE_ANNUAL", "RISK_FREE_RATE_DAILY",
           "perf", "full_metrics", "trade_stats", "bench_summary", "position_stats",
           "turnover_stats", "gross_returns", "calendar_days", "mean_turnover",
           "cum_return", "geometric_excess_pp", "yearly_excess_table",
           # 净值 / 日收益序列纯函数（2026-11-15 从 equity_selection/io/nav.py 迁入）
           "as_series", "nav_to_ret", "drawdown_of", "yearly_returns",
           "slice_range", "rebase", "align_to"]


def calendar_days(start: Any, end: Any) -> Optional[int]:
    """`YYYYMMDD` 字符串差 → 自然日数；任一为空/非法返回 None（不抛错，缺数据的笔跳过）。

    逐笔交易的「自然日持有天数」与 `hold_days`（交易日）口径并列，导出层（s7 的 trades JSON）
    与 `TradeMetrics.stats()` 共用这一份实现。
    """
    try:
        d0 = _dt.datetime.strptime(str(start), "%Y%m%d")
        d1 = _dt.datetime.strptime(str(end), "%Y%m%d")
    except (TypeError, ValueError):
        return None
    return int((d1 - d0).days)


def position_stats(gross: Optional[Mapping[str, float]]) -> dict:
    """组合总仓位的描述统计（「平均仓位」的唯一实现）。

    `gross` = `{日期: Σ持仓市值 / 净值}`（`BacktestResult.gross`，**收盘**口径；> 1 表示用了杠杆）：
      · `avg_gross`     平均仓位 = **日均总仓位**（择时空仓、涨停买不进留现金的日期一并拉低它）；
      · `max_gross` / `min_gross`  仓位区间（解释 `avg_gross` 为何低于 1）；
      · `n_flat_days` / `flat_day_ratio`  空仓日（总仓位 ≤ 1e-6）天数与占比；
      · `n_days`        参与统计的交易日数（NaN 不计）。

    NaN / inf 一律剔除（回测起算日之前是 NaN）；全部无效时返回各键为 None 的骨架，
    调用方无需分支。纯 numpy、O(T)，不进逐日热路径。
    """
    vals = []
    for value in (gross or {}).values():
        try:
            parsed_number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(parsed_number):
            vals.append(parsed_number)
    if not vals:
        return {"avg_gross": None, "max_gross": None, "min_gross": None,
                "n_days": 0, "n_flat_days": 0, "flat_day_ratio": None}
    values_array = np.asarray(vals, dtype="float64")
    n_flat = int((values_array <= 1e-6).sum())
    return {
        "avg_gross": round(float(values_array.mean()), 4),
        "max_gross": round(float(values_array.max()), 4),
        "min_gross": round(float(values_array.min()), 4),
        "n_days": int(values_array.size),
        "n_flat_days": n_flat,
        "flat_day_ratio": round(n_flat / float(values_array.size), 4),
    }


def turnover_stats(turnover: Optional[Sequence[float]] = None, n_days: int = 0) -> dict:
    """单边换手序列 → 「平均换手 + 年化换手倍数」（「换手」的唯一聚合实现）。

    `turnover` = `BacktestResult.turnover`：**每次真实换手**的单边换手率
    （口径 = `validation.backtest.rebalance.RebalancePlan.turn = max(卖出权重, 买入权重)`；
    引擎已过滤掉「空转调仓」的 0 换手项，所以这里只对真实换手的次数取均值）。

      · `avg_turnover`    真实换手日的单边换手率均值（0~1；1.0 = 把全部仓位换一遍）；
      · `annual_turnover` `Σ单边换手 ÷ (n_days / 252)` = 年化换手倍数
                          （1.0x = 一年换一遍全仓；`cost_amt = turn × 费率 × 净值`，故成本拖累 ≈ 该值 × 单边费率，
                          无杠杆/无现金腿时近似成立）；
      · `n_rebalance`     参与统计的真实换手次数。

    NaN / inf 剔除；**空序列 → `avg_turnover` / `annual_turnover` 为 None**（下游渲染「—」），
    不要伪装成 0（那会被误读成「一次都没换」，与「没调仓记录」混为一谈）。
    纯 numpy、O(调仓次数)，不进逐日热路径。
    """
    vals = []
    for value in (turnover or ()):
        try:
            parsed_number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(parsed_number) and parsed_number > 0:
            vals.append(parsed_number)
    try:
        nd = int(n_days or 0)
    except (TypeError, ValueError):
        nd = 0
    if not vals:
        return {"avg_turnover": None, "annual_turnover": None, "n_rebalance": 0}
    values_array = np.asarray(vals, dtype="float64")
    years = nd / TRADING_DAYS_PER_YEAR if nd > 0 else 0.0
    annual = float(values_array.sum() / years) if years > 0 else None
    return {
        "avg_turnover": round(float(values_array.mean()), 4),
        "annual_turnover": (round(annual, 4) if annual is not None else None),
        "n_rebalance": int(values_array.size),
    }


def gross_returns(port_ret: Optional[Mapping[str, float]] = None,
                  cost_ratio: Optional[Mapping[str, float]] = None) -> dict:
    """净日收益 + 当日成本占比 → **毛日收益** `{date: (1+r)(1+c)-1}`（不含交易成本）。

    为什么要加回而不是重跑一遍零成本：成本 `cost_amt` 与净值基数 `v_use` 都在引擎里算过，
    `cost_ratio = cost_amt / v_use` 就是当日成本占比；把它乘回去等价于「那天没付这笔钱」，
    而且是**同一条成交路径**（涨跌停、卖不出续持都不受成本影响）。
    多跑一遍 `cost=0` 反而会让两次回测的成交路径轻微分叉，毛/净不再同源。

    **近似性**：省下的成本若继续投资会有二次收益，本函数忽略（误差 `O(c²)`，单期 0.2% → 4e-6）。
    口径上限由 `test/validation/backtest/test_gross_returns.py` 的端到端对拍守住（对真跑 `cost=0` 的净年化，
    偏差应 < 0.05pp/年）。

    `cost_ratio` 缺失的日期按 0 处理（= 当日未付成本）；`port_ret` 为空 → 返回空 dict。
    纯 python 循环 O(T)，只跑一次，不在逐日热路径里。
    """
    rets = {str(k): float(value) for k, value in dict(port_ret or {}).items()}
    if not rets:
        return {}
    costs = {str(k): float(value) for k, value in dict(cost_ratio or {}).items()}
    out = {}
    for trade_date, daily_return in rets.items():
        cost_value = costs.get(trade_date)
        if cost_value is None or not np.isfinite(cost_value) or cost_value == 0.0:
            out[trade_date] = daily_return          # 无成本日**逐位**等于净收益（不做 (1+r)*1-1 的浮点绕行）
        else:
            out[trade_date] = (1.0 + daily_return) * (1.0 + cost_value) - 1.0
    return out


def _mdd_window(nav: Any, dates: Sequence[str]) -> dict:
    """最大回撤的峰/谷日期（便于报告标注）。"""
    peak = np.maximum.accumulate(nav)
    dd = (nav - peak) / peak
    k = int(dd.argmin())
    j = int(nav[:k + 1].argmax()) if k > 0 else 0
    return dates[j], dates[k], float(dd[k])


class PerformanceMetrics:
    """组合级绩效：`{日期: 日收益}` → 指标。"""

    def __init__(self, port_ret: Mapping[str, float]) -> None:
        self.port_ret = {str(k): float(value) for k, value in dict(port_ret or {}).items()}
        self._dates = sorted(self.port_ret)
        self._rets = np.array([self.port_ret[trade_date] for trade_date in self._dates], dtype=float)
        self._nav = np.cumprod(1 + self._rets) if len(self._rets) else np.zeros(0)

    @classmethod
    def from_dict(cls, series_dict: Mapping[str, float]) -> "PerformanceMetrics":
        return cls(series_dict)

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        """基础绩效（键集与旧 `engine.perf` 相同，含 `nav`）。"""
        rets, nav = self._rets, self._nav
        # 净值下限取 0：账户被成本磨平时现金可能略为负（费用封顶机制的残差），
        # 不夹紧会让回撤出现 −1.7e15 这种假数。
        nav = np.maximum(nav, 0.0) if len(nav) else nav
        total = float(nav[-1] - 1) if len(nav) else 0.0
        n = len(rets)
        # 净值被打光（1+total ≤ 0，例如「日频 + 单笔最低佣金」把账户磨平）时，
        # 幂运算会给出复数；按 −100%/年 如实报告，不做静默兜底之外的任何修饰。
        base = 1.0 + total
        if n <= 0:
            ann = 0.0
        elif base <= 0.0 or not np.isfinite(base):
            ann = -1.0
        else:
            ann = base ** (TRADING_DAYS_PER_YEAR / n) - 1
        vol = rets.std(ddof=1) if n > 1 else 0.0
        # 分子减日频无风险利率（`config/validation/metrics.yaml`）；分母仍是原始日波动，
        # 因此与历史 rf=0 读数只差常数项 `rf_annual / annual_vol`。
        sharpe = (((rets.mean() - RISK_FREE_RATE_DAILY) / vol
                   * np.sqrt(TRADING_DAYS_PER_YEAR)) if vol > 0 else 0.0)
        peak = np.maximum.accumulate(nav) if n else np.zeros(0)
        dd = (nav - peak) / np.where(peak > 0, peak, 1.0) if n else np.zeros(0)
        mdd = max(float(dd.min()), -1.0) if n else 0.0
        return {
            "n_days": int(n),
            "total_return": round(float(total), 4),
            "annual_return": round(float(ann), 4),
            "annual_vol": round(float(vol * np.sqrt(TRADING_DAYS_PER_YEAR)), 4),
            "sharpe": round(float(sharpe), 4),
            "max_drawdown": round(mdd, 4),
            "nav": {trade_date: round(float(value), 6) for trade_date, value in zip(self._dates, nav)},
        }

    # ------------------------------------------------------------------ #
    def full(self, bench_ret: Optional[Mapping[str, float]] = None,
             benches: Optional[Mapping[str, Mapping[str, float]]] = None,
             trade_log: Optional[Sequence[dict]] = None) -> dict:
        """完整指标 + 可选基准超额 + 可选交易级统计。"""
        summary_metrics = self.summary()
        rets, nav, dates = self._rets, self._nav, self._dates
        downside = rets[rets < 0]
        dvol = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
        sortino = (((float(rets.mean()) - RISK_FREE_RATE_DAILY) / dvol
                    * np.sqrt(TRADING_DAYS_PER_YEAR)) if dvol > 0 else 0.0)
        mdd = summary_metrics["max_drawdown"]
        calmar = (summary_metrics["annual_return"] / abs(mdd)) if mdd < 0 else float("nan")
        peak_d, trough_d, _ = _mdd_window(nav, dates) if len(nav) else ("", "", 0.0)

        out: Dict[str, Any] = {
            "n_days": summary_metrics["n_days"],
            "total_return": summary_metrics["total_return"],
            "annual_return": summary_metrics["annual_return"],
            "annual_vol": summary_metrics["annual_vol"],
            "sharpe": summary_metrics["sharpe"],
            "sortino": round(float(sortino), 4),
            "max_drawdown": summary_metrics["max_drawdown"],
            "calmar": round(float(calmar), 4) if np.isfinite(calmar) else None,
            "mdd_peak_date": peak_d,
            "mdd_trough_date": trough_d,
            "best_day": round(float(rets.max()), 6) if len(rets) else 0.0,
            "worst_day": round(float(rets.min()), 6) if len(rets) else 0.0,
            "win_day_ratio": round(float((rets > 0).mean()), 4) if len(rets) else 0.0,
        }

        if benches:
            out["benchmarks"] = {str(k): bench_summary(value) for k, value in benches.items() if value}

        if bench_ret:
            b = PerformanceMetrics(bench_ret).summary()
            out["bench"] = {
                "total_return": b["total_return"],
                "annual_return": b["annual_return"],
                "annual_vol": b["annual_vol"],
                "sharpe": b["sharpe"],
                "max_drawdown": b["max_drawdown"],
            }
            common = [trade_date for trade_date in dates if trade_date in bench_ret]
            if common:
                a = np.array([self.port_ret[trade_date] for trade_date in common], dtype=float)
                bench_value = np.array([float(bench_ret[trade_date]) for trade_date in common], dtype=float)
                diff = a - bench_value
                sd = diff.std(ddof=1)
                out["excess"] = {
                    "annual_excess_return": round(float(summary_metrics["annual_return"] - b["annual_return"]), 4),
                    "n_days": len(common),
                    "information_ratio": (
                        round(float(diff.mean() / sd * np.sqrt(TRADING_DAYS_PER_YEAR)), 4)
                        if sd > 0 else None),
                    "win_ratio_vs_bench": round(float((diff > 0).mean()), 4),
                }

        if trade_log is not None:
            out["trade"] = TradeMetrics(trade_log).stats()
        return out

    # ------------------------------------------------------------------ #
    def mdd_window(self) -> dict:
        """最大回撤的 `(峰日期, 谷日期, 回撤)`。"""
        return _mdd_window(self._nav, self._dates)


class TradeMetrics:
    """交易级统计：逐笔 `ret` → 胜率 / 赔率 / 盈亏比 / 期望值 / 最大连亏。"""

    def __init__(self, trade_log: Optional[Sequence[dict]]) -> None:
        self.trade_log = list(trade_log or ())

    def stats(self, include_open: bool = False) -> dict:
        """逐笔统计。

        `include_open=False`（缺省）：胜率/盈亏比等只用**已平仓**，未平仓单列计数。
        `include_open=True`：**未平仓也计入**（按最后交易日收盘浮动收益 `ret` 判定，`ret > 0`
        记胜、`<= 0` 记负），与已平仓共用同一分母——s7 网格回测走这一档（2026-11-03 用户决议）。

        两档共同点：
          · `n_round_trips` 恒为**已平仓**笔数，`n_open` 恒为未平仓笔数，
            `n_trades_scored` = 参与统计笔数（胜率分母）；
          · `avg_hold_days` / `avg_hold_calendar_days` **只算已平仓**（未平仓持有期被截断，
            纳入会低估平均时长）；自然日由 `entry_date` / `exit_date` 现算，不改 `trade_log` 结构。
        """
        rows = self.trade_log
        closed = [trade_row for trade_row in rows if trade_row.get("exit_reason") != OPEN_REASON]
        open_rows = [trade_row for trade_row in rows if trade_row.get("exit_reason") == OPEN_REASON]
        scored = list(rows) if include_open else list(closed)
        out = {
            "n_round_trips": len(closed),
            "n_open": len(open_rows),
            "n_trades_scored": len(scored),
            "win_rate": None, "avg_win": None, "avg_loss": None,
            "payoff_ratio": None, "profit_factor": None, "expectancy": None,
            "best": None, "worst": None, "median": None,
            "avg_hold_days": None, "avg_hold_calendar_days": None,
            "max_consecutive_losses": 0,
            "total_win": None, "total_loss": None,
        }
        if not scored:
            return out

        rets = [float(trade_row.get("ret") or 0.0) for trade_row in scored]
        wins = [return_value for return_value in rets if return_value > 0]
        losses = [return_value for return_value in rets if return_value < 0]
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        # 持有天数只取已平仓（未平仓的 hold_days 是「到回测末日」的截断值）
        holds = [float(trade_row.get("hold_days") or 0) for trade_row in closed]
        cal_holds = [calendar_day for calendar_day in (calendar_days(trade_row.get("entry_date"), trade_row.get("exit_date"))
                                 for trade_row in closed) if calendar_day is not None]
        ordered = sorted(scored, key=lambda trade_row: (trade_row.get("entry_date") or "", trade_row.get("code") or ""))
        return_sequence = [float(trade_row.get("ret") or 0.0) for trade_row in ordered]
        streak = worst_streak = 0
        for return_value in return_sequence:
            streak = streak + 1 if return_value <= 0 else 0
            worst_streak = max(worst_streak, streak)

        out.update({
            "win_rate": round(len(wins) / len(scored), 4),
            "avg_win": round(avg_win, 4),
            "avg_loss": round(avg_loss, 4),
            "payoff_ratio": (round(avg_win / abs(avg_loss), 4) if avg_loss < 0 else None),
            "profit_factor": (round(sum(wins) / abs(sum(losses)), 4) if losses else None),
            "expectancy": round(float(np.mean(rets)), 4),
            "best": round(float(max(rets)), 4),
            "worst": round(float(min(rets)), 4),
            "median": round(float(np.median(rets)), 4),
            "avg_hold_days": (round(float(np.mean(holds)), 1) if holds else None),
            "avg_hold_calendar_days": (round(float(np.mean(cal_holds)), 1) if cal_holds else None),
            "max_consecutive_losses": int(worst_streak),
            "total_win": round(float(sum(wins)), 4),
            "total_loss": round(float(sum(losses)), 4),
        })
        return out


def bench_summary(bench_ret: Mapping[str, float]) -> dict:
    """单条基准的摘要（年化/总收益/波动/夏普/MDD/卡玛）。"""
    b = PerformanceMetrics(bench_ret).summary()
    mdd = b["max_drawdown"]
    return {"total_return": b["total_return"], "annual_return": b["annual_return"],
            "annual_vol": b["annual_vol"], "sharpe": b["sharpe"],
            "max_drawdown": mdd,
            "calmar": round(float(b["annual_return"] / abs(mdd)), 4) if mdd < 0 else None,
            "n_days": b["n_days"]}


# --------------------------------------------------------------------------- #
# 函数式入口（薄委托到 `PerformanceMetrics` / `TradeMetrics`）
# --------------------------------------------------------------------------- #
def perf(series_dict: Any) -> dict:
    """日收益 → 基础绩效（`PerformanceMetrics.summary`）。"""
    return PerformanceMetrics(series_dict).summary()


def full_metrics(port_ret: Mapping[str, float],
                 bench_ret: Optional[Mapping[str, float]] = None,
                 benches: Optional[Mapping[str, Any]] = None,
                 trade_log: Optional[Sequence[dict]] = None) -> dict:
    """完整指标（`PerformanceMetrics.full`）。"""
    return PerformanceMetrics(port_ret).full(bench_ret=bench_ret, benches=benches,
                                             trade_log=trade_log)


def trade_stats(trade_log: Optional[Sequence[dict]],
                include_open: bool = False) -> dict:
    """逐笔交易统计（`TradeMetrics.stats`）。"""
    return TradeMetrics(trade_log).stats(include_open=include_open)


def mean_turnover(turnover: Any) -> float:
    """换手序列取均值（2026-11-07 由 `wfo/metrics.py` 迁入，实现逐字不变）。

    `turnover` 可能是调仓日列表（数值或 `{"turnover"/"turn"}` 字典）或 `{日: 值}` 字典；
    空输入返回 0.0。折内评估与网格回测共用这一份口径。
    """
    if not turnover:
        return 0.0
    if isinstance(turnover, dict):
        vals = [float(value) for value in turnover.values() if isinstance(value, (int, float))]
    else:
        vals = []
        for it in turnover:
            if isinstance(it, dict):
                value = it.get("turnover", it.get("turn"))
                if isinstance(value, (int, float)):
                    vals.append(float(value))
            elif isinstance(it, (int, float)):
                vals.append(float(it))
    return float(np.mean(vals)) if vals else 0.0

# --------------------------------------------------------------------------- #
# 净值 / 日收益序列的纯函数（**2026-11-15 从 `equity_selection/io/nav.py` 迁入**）
#
# 口径（改动前先读）：
# · `nav_to_ret` **含首日**：`nav[0] = 1 + r_0`，直接 `pct_change()` 会丢首日收益；
# · `slice_range` 的 `ffill` 只用于**画图前**补齐缺口，参与指标计算的切片不要开它；
# · `rebase` 段首归一为 1.0；段首缺失/为 0 时退化为 `bfill()` 后重取。
#
# 本段只做**数学**：不读文件、不拼路径、不抛业务报错（报错文案留在报告层）。
# --------------------------------------------------------------------------- #

def as_series(series: Any, *, sort: bool = False) -> pd.Series:
    """任意序列 → `float64` 且**索引转字符串**的 Series（日期键统一 `YYYYMMDD` 文本）。

    `sort=True` 时按索引排序（`oos_nav_*.csv` 落盘顺序不保证升序，WFO 报告用得到）。
    """
    out = series.astype("float64")
    out.index = out.index.astype(str)
    return out.sort_index() if sort else out


def nav_to_ret(nav: pd.Series) -> pd.Series:
    """净值 → 日收益，**含首日**（`nav[0] = 1 + r_0`）。

    直接 `pct_change()` 会丢掉首日收益（首值即 1+r_0），实测会让基准年化差 0.01pp，
    与回测落盘时用的口径对不上。
    """
    if nav.empty:
        return nav
    head = pd.Series({nav.index[0]: float(nav.iloc[0]) - 1.0})
    return pd.concat([head, nav.pct_change().dropna()]).sort_index()


def drawdown_of(nav: pd.Series) -> pd.Series:
    """净值 → 回撤序列（相对**区间内**历史峰值），用于回撤图/回撤指标。"""
    peak = nav.cummax()
    return (nav / peak - 1.0).astype("float64")


def yearly_returns(nav_series: pd.Series) -> pd.DataFrame:
    """净值 Series(index=YYYYMMDD) → 逐年收益与**年内**最大回撤（每年各自起算）。"""
    nav_float = nav_series.astype(float)
    nav_df = pd.DataFrame({"nav": nav_float})
    nav_df["y"] = nav_df.index.str[:4]
    nav_df["ret"] = nav_df["nav"].pct_change().fillna(0.0)
    out = []
    for year_value, g in nav_df.groupby("y"):
        nav = (1 + g["ret"]).cumprod()
        peak = nav.cummax()
        mdd = float(((nav - peak) / peak).min())
        out.append({"year": year_value, "ret": float(nav.iloc[-1] - 1), "mdd": mdd})
    return pd.DataFrame(out)


def _to_float_array(returns: Any) -> np.ndarray:
    """日收益序列 → 去掉 NaN 的一维 `float64` 数组（映射取 values，不排序）。"""
    if returns is None:
        return np.zeros(0, dtype=float)
    if isinstance(returns, pd.Series):
        values = returns.to_numpy(dtype=float)
    elif isinstance(returns, Mapping):
        values = np.array([float(v) for v in returns.values()], dtype=float)
    else:
        values = np.asarray(returns, dtype=float).ravel()
    return values[np.isfinite(values)]


def _as_ret_series(returns: Any) -> pd.Series:
    """日收益 → `float64` 且索引为字符串的 Series（索引缺失时用序号兜底，保证两条曲线可比）。"""
    if isinstance(returns, pd.Series):
        out = returns.astype("float64")
        out.index = out.index.astype(str)
        return out
    if isinstance(returns, Mapping):
        out = pd.Series({str(k): float(v) for k, v in returns.items()}, dtype="float64")
        return out
    values = np.asarray(returns, dtype=float).ravel()
    return pd.Series(values, index=[str(i) for i in range(values.size)], dtype="float64")


def _aligned_pair(strategy_ret: Any, bench_ret: Any) -> Tuple[np.ndarray, np.ndarray]:
    """策略/基准日收益 → 按策略日期轴对齐后的两条数组（基准缺失日补 0）。"""
    s_values, b_values, _ = _aligned_triple(strategy_ret, bench_ret)
    return s_values, b_values


def _aligned_triple(strategy_ret: Any,
                    bench_ret: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """策略/基准日收益 → `(策略, 基准, 日期轴)`；基准按策略日期轴 `reindex` 后缺失补 0。

    两侧都含 NaN 的日期整行剔除（不把缺失当 0 收益，避免虚构「零波动日」）。
    **任一侧为空 ⇒ 返回空数组**：基准一条数据都没有时，「超额」是没有定义的，
    不许把空基准补 0 之后算出一个「策略 vs 零收益」的假超额。
    """
    strategy = _as_ret_series(strategy_ret)
    bench = _as_ret_series(bench_ret)
    if strategy.empty or bench.empty:
        return (np.zeros(0, dtype=float), np.zeros(0, dtype=float),
                np.zeros(0, dtype=object))
    bench = bench.reindex(strategy.index).fillna(0.0)
    s_values = strategy.to_numpy(dtype=float)
    b_values = bench.to_numpy(dtype=float)
    keep = np.isfinite(s_values) & np.isfinite(b_values)
    if not keep.any():
        return (np.zeros(0, dtype=float), np.zeros(0, dtype=float),
                np.zeros(0, dtype=object))
    return (s_values[keep], b_values[keep],
            np.asarray(strategy.index, dtype=object)[keep])


def _year_row(year_value: str, n_days: int,
              s_values: np.ndarray, b_values: np.ndarray) -> dict:
    """单个自然年的策略/基准收益与几何超额（pp）。"""
    strategy_cum = float(np.prod(1.0 + s_values) - 1.0)
    bench_cum = float(np.prod(1.0 + b_values) - 1.0)
    denominator = 1.0 + bench_cum
    excess = (float((1.0 + strategy_cum) / denominator - 1.0) * 100.0
              if abs(denominator) > 1e-12 else float("nan"))
    return {"year": year_value, "n_days": n_days,
            "strategy": strategy_cum, "bench": bench_cum, "excess_pp": excess}


def cum_return(returns: Any) -> float:
    """日收益序列 → 区间**累计收益**（复利 `∏(1+r) − 1`；空序列返回 NaN）。

    参数
    ----
    returns
        日收益（小数，非净值）；接受 `{日期: 收益}` 映射或 Series/ndarray。

    返回
    ----
    累计收益（小数）。有效样本为 0 时返回 NaN（**不静默返回 0**——那会把「没数据」
    显示成「零收益」，是研究侧最常见的口径事故）。

    为什么单独给一个函数：`yearly_returns` 吃的是**净值**，而 WFO 折外产物
    (`oos_nav_*.csv::ret`) 与基准 (`6_1_nav_bench_*.csv::n`) 一个是收益、一个是净值，
    研究脚本过去各自写 `(1+r).prod()`，演算出「用净值当收益再复利」的错误（研究 66 即为此）。
    """
    values = _to_float_array(returns)
    if values.size == 0:
        return float("nan")
    return float(np.prod(1.0 + values) - 1.0)


def geometric_excess_pp(strategy_ret: Any, bench_ret: Any) -> float:
    """整段**几何超额**（**主判口径**，单位 pp）= `[(1+策略年化)/(1+基准年化) − 1] × 100`。

    参数
    ----
    strategy_ret
        策略日收益（小数）。`oos_nav_*.csv::ret` 就是这一列。
    bench_ret
        **基准日收益**（小数）。若手上是基准净值，先用 `nav_to_ret()` 转；
        基准按策略日期轴 `reindex` 后缺失日补 0（口径与 `wfo/report.py::bench_compare` 一致）。

    返回
    ----
    几何超额（pp，正数 = 策略跑赢）。任一侧无有效样本时返回 NaN。

    口径（**唯一**，与 `docs/03_策略研究/需求与约束.md` L149 与 `wfo/bench_compare.csv::excess_annual` 同源）
    ----------------------------------------------------------------------------------------
    · 分子分母都是**年化收益率**：`annual = (1+累计)^(252/n) − 1`，n = 有效交易日数；
    · **不是**整段累计之比——7 年整段累计之比会给出 800pp 量级的荒谬数（2026-11-22 实测踩过）；
    · **不是**「年化之差」，也不是「算术日超额 × 252」——两者在波动大时与主判口径差几个 pp；
    · 区间 = 调用方传入的整段（研究侧一律用**测试段**，不用全期）；
    · 逐年口径不同：逐自然年用**累计之比**（见 `yearly_excess_table`），因为该年已是一个区间，
      再年化会把「未走完的 2026」放大成全年（研究 66 的更正正是这一点）。
    """
    s_values, b_values = _aligned_pair(strategy_ret, bench_ret)
    if s_values.size == 0:
        return float("nan")
    n_days = int(s_values.size)
    s_annual = _annualized(s_values, n_days)
    b_annual = _annualized(b_values, n_days)
    denominator = 1.0 + b_annual
    if not np.isfinite(s_annual) or not np.isfinite(b_annual) or abs(denominator) < 1e-12:
        return float("nan")
    return float(((1.0 + s_annual) / denominator - 1.0) * 100.0)


def _annualized(values: np.ndarray, n_days: int) -> float:
    """日收益数组 → 年化收益（`(1+累计)^(252/n) − 1`；净值归零按 −100%/年 如实报告）。"""
    if n_days <= 0 or values.size == 0:
        return float("nan")
    base = 1.0 + float(np.prod(1.0 + values) - 1.0)
    if not np.isfinite(base) or base <= 0.0:
        return -1.0
    return float(base ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)


def yearly_excess_table(strategy_ret: Any, bench_ret: Any) -> pd.DataFrame:
    """按**自然年**切段，逐年给出策略/基准收益与几何超额（pp）。

    参数
    ----
    strategy_ret, bench_ret
        同 `geometric_excess_pp`（策略与基准都必须是**日收益**，索引 `YYYYMMDD`）。

    返回
    ----
    `DataFrame`，列 = `year` / `n_days` / `strategy` / `bench` / `excess_pp`，按年份升序。
    `n_days` 是该年的有效交易日数——**不完整年必须显式暴露**（研究 35 的教训：
    2026 只走到 11 月，把它与完整年并列排名会得出相反的结论）。

    口径
    ----
    逐年几何超额 = `[(1+该年策略累计)/(1+该年基准累计) − 1] × 100`，
    **不是** `策略年收益 − 基准年收益`（两者在涨幅大时差 1~2pp，研究 66 已实测）。
    """
    s_values, b_values, index = _aligned_triple(strategy_ret, bench_ret)
    if index.size == 0:
        return pd.DataFrame(columns=["year", "n_days", "strategy", "bench", "excess_pp"])
    years = np.array([str(d)[:4] for d in index])
    rows = []
    for year_value in sorted(set(years.tolist())):
        picked = years == year_value
        rows.append(_year_row(year_value, int(picked.sum()),
                              s_values[picked], b_values[picked]))
    return pd.DataFrame(rows)


def slice_range(series: pd.Series, rng: Tuple[Any, Any], *,
                sort: bool = False, ffill: bool = False) -> pd.Series:
    """按闭区间 `(lo, hi)` 切段（键统一按字符串比较，`YYYYMMDD`）。

    `sort` / `ffill` 只在**画图**时开（`s7_report/wfo_report.py`）；算指标时保持落盘顺序与缺口原样
    （缺口会被 `perf` 当成 0 收益，这是既有口径）。
    """
    lo, hi = rng
    segment_series = series.astype("float64")
    segment_series.index = segment_series.index.astype(str)
    segment_series = segment_series[(segment_series.index >= lo) & (segment_series.index <= hi)]
    if sort:
        segment_series = segment_series.sort_index()
    if ffill:
        segment_series = segment_series.ffill()
    return segment_series


def rebase(seg: pd.Series) -> pd.Series:
    """段首归一为 1.0；段首缺失/为 0 时先 `bfill()` 再取（不静默改成从 0 起算）。"""
    first = float(seg.iloc[0]) if np.isfinite(seg.iloc[0]) else np.nan
    if not np.isfinite(first) or first == 0:
        seg = seg.bfill()
        first = float(seg.iloc[0])
    return seg / first


def align_to(series: Any, date_axis: Sequence[Any]) -> np.ndarray:
    """把基准净值对齐到策略净值日期轴（前向填充缺失日，再后向补头部），返回 ndarray。

    两条曲线必须共用同一套 x 轴，否则图上的「同一时点」不是同一天。
    """
    if series is None or len(series) == 0:
        return np.full(len(date_axis), np.nan)
    segment_series = series.reindex(pd.Index(date_axis))
    segment_series = segment_series.ffill().bfill()
    return segment_series.to_numpy(dtype="float64")

