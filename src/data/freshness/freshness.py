# -*- coding: utf-8 -*-
"""data/freshness/freshness：**数据新鲜度检查**（能不能跑 / 够不够新 / 抓完对不对）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/freshness/freshness.py

三件事的唯一实现分散在本层各模块
（`session.guard` / `verify.verify_data` / `gaps.*`），外加原在 `inference/s4_position.py` 的
**信号日尺子**（`required_day` / `lag`）——数据够不够新**只在数据层判一次**，推理层只调用。
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Optional, Sequence

#: 市场 → 时区（判断「今天是否已收盘」用；收盘时刻真身在 `config/data/session.yaml`）
_TZ = {"cn": "Asia/Shanghai", "hk": "Asia/Shanghai", "us": "America/New_York"}

#: 有「周期末才出一次信号」语义的调仓频率 → 人读标签（缺省不含 = 每天都要新数据）
_PERIODIC_MODES = {"weekly": "周频", "biweekly": "双周频", "monthly": "月频"}


class Freshness:
    """新鲜度检查：**现在能不能跑、数据够不够新、抓完对不对**。

    职责
    ----
    ① 收盘守卫：该市场今天收盘了吗（→ `session.guard`）
    ② 缺口扫描：哪些票 / 哪些天还缺（→ `gaps.*`，由 `scripts/repair_data.py` 消费）
    ③ 信号日尺子：这次**必须有数据**的交易日是哪天、当前 `asof` 落后几天

    输入输出
        `check(markets)` → 各市场时点状态（盘中直接抛错，含解除条件）；
        `required_day(market, mode)` → 该策略本次必须有数据的交易日（`YYYYMMDD`）；
        `lag(asof, market, mode)` → 落后几个交易日（`0` = 够新，算不出也返回 `0`）。

    谁调用它
        `Inference.fetch()`（开跑前守卫）、`Sources.fetch()`（写入后）、`RawDataCollector.collect()`（抓后）。

    明确不做什么
        不下载数据、不修缺口（只报）、不判断策略是否该换仓，
        **也不决定是否发信号**——只给判定结论，调用方（入口）据此决定跳过本次。

    抓后校验（列名 / 单位 / 主键 / 区间覆盖）由 `verify.verify_data()` 承担，
    它是运维动作（`scripts/fetch.py verify` / smoke 第 12 项），不塞进每次 `check()`：
    推理前只判「今天能不能跑」，判完再决定要不要花十几秒读全盘数据。
    """

    def check(self, markets: Any) -> dict:
        """校验收盘；不通过抛错并给出解除条件，通过则返回各市场的时点状态。

        输入：`markets` = 市场名或市场名集合（`cn` / `hk` / `us`）。
        输出：`{市场: session.state(...)}`（`closed` / `in_session` / 时点读数）。
        禁止：盘中静默放行（写半根 bar 是数据层最贵的事故）；也禁止在这里抓数。
        """
        from data.freshness import session

        ms = [str(market_name) for market_name in (markets if isinstance(markets, (list, tuple, set)) else [markets]) if market_name]
        if not ms:
            return {}
        session.guard(ms)                                  # 盘中 → 抛错并给出解除条件
        return {market_name: session.state(market_name) for market_name in ms}

    def required_day(self, market: str, mode: str = "daily", *, now: Any = None) -> str:
        """该策略本次**必须有数据**的交易日（新鲜度比较的尺子）。

        日频 / `mode` 缺失 / 未知取值 / 美股 / 日历缺失 → 最近已收盘交易日（不放松）；
        `weekly` / `biweekly` / `monthly` → 最近一个**已到期的信号日**
        （执行日的前一交易日：非信号日不要求当日收盘，本周期的目标早已确定）。

        周期执行日的口径真身在 `validation/backtest/calendar.py::execution_days`（**不复制一份**）；
        日历不可用时退化为「不放松」，宁可多判失败。
        """
        expected = self._latest_closed(market, now=now)
        if not expected:
            return ""
        market_name = str(mode or "").strip().lower()
        mk = str(market or "").strip().lower()
        if market_name not in _PERIODIC_MODES or mk == "us":
            return expected
        days = self._trade_days()
        if not days:
            return expected
        day_index = {str(day_text): i for i, day_text in enumerate(days)}
        if expected not in day_index:
            return expected
        try:
            from validation.backtest.calendar import execution_days

            execs = [str(day_text) for day_text in execution_days(days, market_name)]
        except Exception:                                  # noqa: BLE001  日历不可用 → 不放松
            return expected
        pos = day_index[expected]
        prev_exec = next((day_text for day_text in reversed(execs) if day_index.get(day_text, 10 ** 9) <= pos), None)
        if prev_exec is None:
            return expected
        pi = day_index[prev_exec]
        return days[pi - 1] if pi > 0 else expected

    def lag(self, asof: str, *, market: str, mode: str = "daily", now: Any = None) -> int:
        """`asof` 落后 `required_day()` 几个交易日（`0` = 够新，算不出返回 `0`）。

        非 `0` 即「今天没有可执行信号」：由调用方按数据层异常语义上抛，
        本类只给读数，不产出任何中间状态。
        """
        required = self.required_day(market, mode, now=now)
        if not asof or not required or asof >= required:
            return 0
        mk = str(market or "").strip().lower()
        if mk in ("cn", "hk"):
            days = self._trade_days()
            day_index = {day_text: i for i, day_text in enumerate(days)}
            if asof in day_index and required in day_index:
                return max(0, day_index[required] - day_index[asof])
        return self._calendar_lag(mk, str(asof), required)

    # ------------------------------------------------------------------ #
    # 尺子的输入（时点 / 日历）
    # ------------------------------------------------------------------ #
    def _latest_closed(self, market: str, *, now: Any = None) -> str:
        """该市场**最近一个已收盘交易日**（`session.latest_closed_day` 的唯一包装）。

        守卫不可用（无日历 / 异常）时返回空串 = 不判新鲜度，宁可让调用方按 `failed` 处理。
        """
        mk = str(market or "").strip().lower()
        market_name = mk if mk in _TZ else "cn"
        try:
            from data.freshness import session

            return str(session.latest_closed_day(market_name, now=self._now(market_name, now)) or "")
        except Exception:                                  # noqa: BLE001
            return ""

    def _trade_days(self) -> list:
        """A 股交易日历（`data/meta/trade_cal`）；缺失返回空列表（退化「不判」）。"""
        try:
            from data.freshness import session

            return [str(day_text) for day_text in (session.cn_trade_days() or [])]
        except Exception:                                  # noqa: BLE001
            return []

    @staticmethod
    def _now(market: str, now: Any = None) -> Optional[_dt.datetime]:
        if now is not None:
            return now
        from zoneinfo import ZoneInfo

        return _dt.datetime.now(ZoneInfo(_TZ.get(market, "Asia/Shanghai")))

    @staticmethod
    def _calendar_lag(market: str, asof: str, required: str) -> int:
        """非 A 股日历的市场：按工作日近似（与改造前 `lag_days` 的兜底口径一致）。"""
        try:
            lo = _dt.datetime.strptime(asof, "%Y%m%d")
            hi = _dt.datetime.strptime(required, "%Y%m%d")
        except ValueError:
            return 0
        import pandas as pd

        try:
            return max(0, len(pd.bdate_range(lo, hi)) - 1)
        except Exception:                                  # noqa: BLE001
            return 0

    def __str__(self) -> str:
        """一行可读摘要：市场数 · 最近已收盘日 · 交易日历长度。"""
        days = self._trade_days()
        return (f"Freshness · 市场 {len(_TZ)} · 最近已收盘 {self._latest_closed('cn') or '—'}"
                f" · 日历 {len(days)} 天")


__all__ = ["Freshness"]
