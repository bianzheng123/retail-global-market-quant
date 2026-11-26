# -*- coding: utf-8 -*-
"""`run_mv` 的「按日截面 → 6 张估值宽表」写入契约回归测试（直跑脚本）。

跑法：`python test/data/test_valuation_mv_write.py`

## 为什么有它

2026-11-16 的变量去简写大重构把 `run_mv` 里的循环变量改成 `panel_row` /
`merge_result`，但循环体三行仍是旧名（`r` / `column_name` / `res`），
于是**线上每天**在 `cn·抓取估值（mv）` 抛 `NameError`，进而当日行情未写、
池条件「近 60 日日均成交额」全 NaN、池空、策略失败。
`compileall` 与既有单测都拦不住（该分支此前零覆盖），所以补这一条。

2026-11-25（`133b594b`）起估值与行情同粒度：唯一落点是 **6 张估值宽表**，
按票 raw 写入路径已下线。本用例因此守现役链路
`run_mv` → `_pivot_daily_basic` → `wide_store.append_valuation`：

- 每个目标日的截面必须转成 `{宽表名: 1 行 × 票}` 并交给 `append_valuation`；
- 表名只能由 `VAL_TABLES` 反推，列序与接口返回一致；
- 非正值口径走 `sanitize`（pb 负值置 None、dv_ttm 允许 0、负值置 None）；
- **变量名写错（`panel_row` / `codes` 等）会让本用例直接 NameError 失败**——这正是它存在的意义。
"""
from __future__ import annotations

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.sources.tushare import valuation as mvmod  # noqa: E402
from data.store import wide_meta, wide_store  # noqa: E402

_CODES = ["600000.SH", "000001.SZ", "300001.SZ"]


def _fake_panel() -> pd.DataFrame:
    """接口返回的截面：3 只票，含 `trade_date`（现役 `_pivot_daily_basic` 靠它定日期）。"""
    return pd.DataFrame({
        "ts_code": _CODES,
        "trade_date": ["20260102"] * len(_CODES),
        "total_mv": [1.0e6, np.nan, 3.0e6],
        "circ_mv": [8.0e5, 2.0e5, np.nan],
        "turnover_rate": [1.5, 2.5, np.nan],
        "total_share": [1.0e5, 2.0e5, 3.0e5],
        "pb": [-1.2, 2.0, np.nan],            # 负净资产 → sanitize 置 None
        "dv_ttm": [0.0, -0.5, 3.0],           # 0 保留、负值置 None
    })


def main() -> int:
    captured = {}
    panel = _fake_panel()

    def fake_append_valuation(frames, *args, **kwargs):
        captured.setdefault("calls", []).append({"frames": frames,
                                                 "args": args, "kwargs": kwargs})
        return {name: "append" for name in frames}

    originals = {
        "load_json": mvmod.load_json,
        "_pro_limiter": mvmod._pro_limiter,
        "call_api": mvmod.call_api,
        "_mv_pending": mvmod._mv_pending,
        "append_valuation": wide_store.append_valuation,
        "read_field_index": wide_meta.read_field_index,
    }
    try:
        mvmod.load_json = lambda path, default=None: ["20260101", "20260102"]
        mvmod._pro_limiter = lambda: (None, None)
        mvmod.call_api = lambda *a, **k: panel
        mvmod._mv_pending = lambda targets, boards=None: {}      # 空 dict → need=None → 全量写
        wide_store.append_valuation = fake_append_valuation
        # 末交易日断言：估值末日追平行情末日 → 不触发
        wide_meta.read_field_index = lambda market, field: {"last_day": "20260102"}

        mvmod.run_mv(limit=1, days_n=1)
    finally:
        mvmod.load_json = originals["load_json"]
        mvmod._pro_limiter = originals["_pro_limiter"]
        mvmod.call_api = originals["call_api"]
        mvmod._mv_pending = originals["_mv_pending"]
        wide_store.append_valuation = originals["append_valuation"]
        wide_meta.read_field_index = originals["read_field_index"]

    calls = captured.get("calls") or []
    assert len(calls) == 1, f"一个交易日只该写一次宽表，实写 {len(calls)} 次"
    frames = calls[0]["frames"]
    assert isinstance(frames, dict) and frames, "传给 append_valuation 的必须是 {表名: 截面}"

    expected_tables = set(wide_store.VAL_TABLES.values())
    assert set(frames) == expected_tables, \
        f"估值宽表集合不对：多 {set(frames) - expected_tables} / 少 {expected_tables - set(frames)}"

    for name, frame in frames.items():
        assert isinstance(frame, pd.DataFrame), f"{name} 不是 DataFrame"
        assert list(frame.index) == ["20260102"], f"{name} 的日期轴不对：{list(frame.index)}"
        assert list(frame.columns) == _CODES, f"{name} 的票轴不对：{list(frame.columns)}"

    # 非正值口径（sanitize）：pb 负值置 None、NaN 保持缺失；dv_ttm 的 0 保留、负值置 None
    pb = frames[wide_store.VAL_TABLES["pb"]].iloc[0].tolist()
    assert pb[0] is None, f"pb 负值未置 None：{pb[0]}"
    assert pb[1] == 2.0 and pd.isna(pb[2]), f"pb 正值/缺失口径不对：{pb}"

    dv = frames[wide_store.VAL_TABLES["dv_ttm"]].iloc[0].tolist()
    assert dv[0] == 0.0, f"dv_ttm=0（不分红）必须保留：{dv[0]}"
    assert dv[1] is None and dv[2] == 3.0, f"dv_ttm 负值/正值口径不对：{dv}"

    total_mv = frames[wide_store.VAL_TABLES["total_mv"]].iloc[0].tolist()
    assert total_mv[0] == 1.0e6 and pd.isna(total_mv[1]) and total_mv[2] == 3.0e6, \
        f"total_mv 透传不对：{total_mv}"

    print("[ok] run_mv 按日截面写 6 张估值宽表：表名/票轴/非正值口径全部合法")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
