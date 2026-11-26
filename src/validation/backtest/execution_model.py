# -*- coding: utf-8 -*-
"""validation/backtest/execution_model：**成交口径**（某日某标的能不能成交、按什么价成交）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/backtest/execution_model.py

它回答两个问题，别的都不管：

* **能不能成交**：停牌（价缺失）/ 涨跌停封板（买不进、卖不出）/ 退市 → `False`
* **按什么价成交**：`MarketPanel.fill_px`（缺省回退 `close_px` → `open_px`），口径由
  `BacktestSpec.fill_at` 决定（偏移在 `EXEC_OFFSET`，日历只消费它）

实现来源：`fills/`（口径与成交价）+ `limits/`（涨跌停掩码）+ `delist`（退市掩码），
本类只把 `(code, day)` 这两维**查表**暴露出来——向量化内核仍走自己的张量路径，
两条路径共用同一份 `MarketPanel`，因此不会出现「查表口径与内核口径不一致」。
"""
from __future__ import annotations

from typing import Any, Optional

from common.error.errors import ConfigError


class ExecutionModel:
    """成交口径：**某日某标的能不能成交、按什么价成交**。

    职责
    ----
    ① 成交价：开盘 / 收盘 / 均价口径（`MarketPanel.fill_px` 由 `fills/` 装配）
    ② 可成交性：停牌 / 涨跌停封板 / 退市（`MarketPanel` 的价缺失 / `up`·`down` / `delist` 掩码）
    ③ 成本与资金约束**不在这里**（`cost/` 与 `account.py`），本类只给价与可成交量

    输入输出
        `fill(code, day, side, qty)` → `(成交价, 可成交量)`，不能成交返回 `(0.0, 0.0)`；
        `tradable(code, day)` → 能否成交。

    谁调用它
        `Backtesting.evaluate()`（构造一次、多组共用）；`Portfolio` 下单时逐笔调用。

    明确不做什么
        不做资金分配、不算净值、不判断选股；不重新装行情（`MarketPanel` 是唯一行情源）。

    必须同对象
        成交口径与内核记账必须同一次推进：行内状态（现金 / 持仓 / 成本）拆开就会错账；
        且**口径只构造一次**，多组回测共用同一份，禁止每组重建。
    """

    def __init__(self, panel: Any, spec: Any = None) -> None:
        """`panel` = `MarketPanel`（行情与可成交性张量，构造一次常驻）；`spec` = `BacktestSpec`。"""
        if panel is None or not getattr(panel, "codes", None):
            raise ConfigError("[ExecutionModel] 需要 MarketPanel（行情张量构造一次、多组共用）")
        self._panel = panel
        self._spec = spec
        self._col = {str(code_text): i for i, code_text in enumerate(panel.codes)}
        self._row = getattr(panel, "day_index", {}) or {str(day_text): i
                                                        for i, day_text in enumerate(panel.trade_days)}

    # ------------------------------------------------------------------ #
    # 对外两个方法
    # ------------------------------------------------------------------ #
    def fill(self, code: str, day: str, side: str, qty: float) -> tuple[float, float]:
        """返回 `(成交价, 可成交量)`；不能成交时返回 `(0.0, 0.0)`。

        输入：`side` = `buy` / `sell`（买卖的封板方向不同：涨停买不进、跌停卖不出）。
        输出：成交价取 `fill_px → close_px → open_px` 的第一份可用值。
        禁止：在这里改仓位 / 改成本 / 二次校验涨跌停（掩码只说事实，缩放由内核做）。
        """
        if not self._tradable(code, day, side):
            return 0.0, 0.0
        price_value = self._price(code, day)
        if not price_value or price_value <= 0:
            return 0.0, 0.0
        return float(price_value), float(qty)

    def tradable(self, code: str, day: str) -> bool:
        """当日能否成交（停牌 / 封板 / 退市一律 `False`）。

        判据是「有没有可成交方向」：涨停仍有卖出方向、跌停仍有买入方向，因此只在
        两个方向都被封住时才算不可交易。逐笔买卖的方向判定走 `_tradable(code, day, side)`。
        """
        return self._tradable(code, day, None)

    def _tradable(self, code: str, day: str, side: Optional[str]) -> bool:
        """方向敏感的可成交性：`buy` 看涨停、`sell` 看跌停；`side` 为空看任一方向。"""
        ti, ci = self._loc(code, day)
        if _flag(self._panel, "delist", ti, ci):
            return False
        if not self._price(code, day):
            return False                                  # 停牌 / 无价
        can_buy = not _flag(self._panel, "up", ti, ci)    # 涨停：买不进
        can_sell = not _flag(self._panel, "down", ti, ci)  # 跌停：卖不出
        side_text = str(side or "").strip().lower()
        if side_text in ("buy", "b"):
            return can_buy
        if side_text in ("sell", "s"):
            return can_sell
        return bool(can_buy or can_sell)

    def __str__(self) -> str:
        """一行可读摘要：成交价口径 · 标的数 · 交易日数。"""
        mode = str(getattr(self._spec, "fill_at", "") or "next_open")
        return (f"ExecutionModel · 成交 {mode} · {len(self._panel.codes)} 只"
                f" · {len(self._panel.trade_days)} 个交易日")

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _loc(self, code: str, day: str) -> tuple[int, int]:
        """`(行, 列)`：日期不在轴内 / 标的不在列内直接报错（静默返回 0 会变成「偷偷成交」）。"""
        ci = self._col.get(str(code))
        if ci is None:
            raise ConfigError(f"[ExecutionModel] 标的 {code!r} 不在本次回测的行情列里")
        ti = self._row.get(str(day))
        if ti is None:
            raise ConfigError(f"[ExecutionModel] 交易日 {day!r} 不在本次回测的日历里")
        return int(ti), int(ci)

    def _price(self, code: str, day: str) -> float:
        """成交价：`fill_px → close_px → open_px` 的第一份可用值（全缺 → 0.0）。"""
        ti, ci = self._loc(code, day)
        for name in ("fill_px", "close_px", "open_px"):
            array_data = getattr(self._panel, name, None)
            cell_value = _value(array_data, ti, ci)
            if cell_value:
                return float(cell_value)
        return 0.0


def _value(array_data: Any, ti: int, ci: int) -> float:
    """取张量/数组的一个元素（`None` 或 NaN 记 0）。"""
    if array_data is None:
        return 0.0
    try:
        cell_raw = array_data[ti, ci]
    except (IndexError, TypeError):
        return 0.0
    try:
        cell_raw = float(cell_raw.item() if hasattr(cell_raw, "item") else cell_raw)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if cell_raw != cell_raw else cell_raw                            # NaN → 0


def _flag(panel: Any, name: str, ti: int, ci: int) -> bool:
    """布尔掩码取值（缺省视为 `False`：没有掩码 = 不拦）。"""
    return bool(_value(getattr(panel, name, None), ti, ci))


__all__ = ["ExecutionModel"]
