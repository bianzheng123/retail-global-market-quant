# -*- coding: utf-8 -*-
"""data/store/store：**宽表存储**（单票 parquet ↔ 日期×股票宽表）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/store/store.py

读写两个方向的实现分别在
`valuation.py`（估值字段宽表）与 `wide_store.py`（行情 / 状态宽表），本类只做**唯一入口**：
其余模块不许各自挑一个底层函数，否则「写入口」会再次分裂成好几套。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from data.store import valuation as valuation_mod
from data.store import wide_store as wide_mod


class Store:
    """存储：**单票 parquet ↔ 日期×股票宽表**（读、写两个方向）。

    职责
    ----
    ① 读：按字段 + 区间读宽表切片（→ `valuation.py::read_panel` / `read_slice`）
    ② 写：把一天的截面追加进当年增量片，维护分片元信息（→ `wide_store.py::append_wide`）
    ③ 校验：缺表 / 落后时报错并给补数命令（→ `wide_store.py::ensure`）

    输入输出
        `read(field, span)` → 只读面板（index=交易日、columns=股票；缺表返回 `None`）；
        `write(field, frame)` → 写流水结果（`append` / `skip` / `shrink_rejected`）；
        `_ensure(names, days)` → `{宽表名: hit}`（落后/缺表直接抛错）。

    谁调用它
        `Sources.fetch()` 落盘后、`Backtesting` 取行情、`RawDataCollector` 派生收益宽表。

    明确不做什么
        不下载（`Sources`）、不做新鲜度判断（`Freshness`）、不加锁（`_data_lock`）。
    """

    def read(self, field: str, span: Optional[Sequence[str]] = None) -> Any:
        """按字段与区间读宽表切片（只读；按年分片缓存由底层负责）。

        输入：`field` = 宽表字段名（`mv` / `pb` / `pe_ttm` …，取值见 `valuation.VALUATION_COLS`）；
        `span` = 交易日序列，或 `(起, 止)` 两个 `YYYYMMDD`（按 A 股交易日展开）；`None` = 全表。
        输出：`pandas.DataFrame`（index=交易日、columns=`ts_code`）；缺表返回 `None`。
        禁止：在这里做前向填充或对齐业务口径（那是调用方的事）。
        """
        days = self._days(span)
        return valuation_mod.read_panel(str(field), days=days)

    def write(self, field: str, frame: Any) -> str:
        """把一天的截面写入宽表的当年增量片，返回写流水结果。

        输入：`field` = 宽表名（`wide_store.TABLES` 的键）；`frame` = `pandas.DataFrame`
        （index=`YYYYMMDD` 且必须同一年、columns=`ts_code`）。
        输出：`append`（写入）/ `skip`（逐值全等，稳态零写）/ `shrink_rejected`（缩轴被拒）。
        禁止：跨年一次写（拆成多次调用）；缩轴（历史冻结片一行都不许动）。
        """
        return str(wide_mod.append_wide(str(field), frame, reason="Store.write"))

    def _ensure(self, names: Optional[Sequence[str]] = None,
               days: Optional[Sequence[str]] = None,
               codes: Optional[Sequence[str]] = None) -> dict:
        """校验宽表齐全，返回 `{宽表名: hit}`；缺表/落后直接抛 `RuntimeError`（附补数命令）。

        `codes` 仅为兼容冻结区调用签名保留，不参与新鲜度判定。
        """
        return dict(wide_mod.ensure(names=list(names) if names else None,
                                    days=list(days) if days else None,
                                    codes=list(codes) if codes else None))

    @staticmethod
    def _days(span: Optional[Sequence[str]]) -> Optional[list]:
        """`span` → 交易日列表：`(起, 止)` 用 A 股交易日展开，序列原样返回，`None` 保持 `None`。"""
        if span is None:
            return None
        span_seq = list(span)
        if len(span_seq) == 2 and all(isinstance(item, str) and len(str(item)) == 8 for item in span_seq):
            from data.freshness import session

            lo, hi = str(span_seq[0]), str(span_seq[1])
            return [day_text for day_text in session.cn_trade_days() if lo <= day_text <= hi]
        return [str(day_text) for day_text in span_seq]

    def __str__(self) -> str:
        """一行可读摘要：宽表数 · 估值字段数。"""
        return (f"Store · 宽表 {len(getattr(wide_mod, 'TABLES', {}) or {})}"
                f" · 估值字段 {len(getattr(valuation_mod, 'VALUATION_COLS', ()) or ())}")


__all__ = ["Store"]
