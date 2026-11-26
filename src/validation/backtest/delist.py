# -*- coding: utf-8 -*-
"""validation.backtest.delist：**退市日表**（执行域读盘入口，唯一实现）。

为什么单独成模块（2026-11-07 解耦）：退市日不是「选股装配」也不是「逐日记账」，
而是「证券与市场的事实」——归执行域。此前它在 `engine.py` 里与选股逻辑混住，
导致划分层只要碰一次 `engine` 就被迫拉进整个选股装配。

`stock_list` 来源：`data/meta/stock_list.parquet`（按 L/D/P 三段抓，含已退市股票）。
显式传 `stock_list` 时不写缓存，便于测试与单次覆盖。
"""
from __future__ import annotations

from typing import Dict, Optional

__all__ = ["DelistSchedule", "delisted_by"]


class DelistSchedule:
    """退市日表 `{ts_code: 'YYYYMMDD'}`（进程内缓存；拿不到返回空表 = 不启用）。

    `stock_list` 来源：`data/meta/stock_list.parquet`（按 L/D/P 三段抓，含已退市股票）。
    显式传 `stock_list` 时不写缓存，便于测试与单次覆盖。
    """

    _cache: Optional[Dict[str, str]] = None

    @classmethod
    def load(cls, stock_list: Any = None) -> Dict[str, str]:
        """取退市日表；文件缺失/损坏只提示一次、不抛异常（离线环境不该打断回测）。"""
        if stock_list is not None:
            return {str(stock_code): str(rec_value["delist_date"]) for stock_code, rec_value in dict(stock_list).items()
                    if isinstance(rec_value, dict) and rec_value.get("delist_date")}
        if cls._cache is not None:
            return cls._cache
        out: Dict[str, str] = {}
        try:
            from data.store import paths as data_config
            from common.util.io import load_json
            rec = load_json(data_config.STOCK_LIST, {}) or {}
            out = {str(stock_code): str(rec_value["delist_date"]) for stock_code, rec_value in rec.items()
                   if isinstance(rec_value, dict) and rec_value.get("delist_date")}
            if not out:
                print("[delist] ⚠️ stock_list 里没有 delist_date：退市归零结算不启用"
                      "（持仓退市将按最后有效价冻结）", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[delist] ⚠️ 退市日表加载失败（{exc}）：退市归零结算不启用", flush=True)
        cls._cache = out
        return out


def delisted_by(delist_map: Mapping[str, Any], code: str,
                day: str) -> bool:
    """`code` 在 `day` 是否已到/已过退市日（退市日当天即视为不可交易）。"""
    delist_day = (delist_map or {}).get(code)
    return bool(delist_day) and str(delist_day) <= str(day)


#: 旧名（`engine._delisted_by` 的等价物，迁移期供既有 import 复用）
_delisted_by = delisted_by
