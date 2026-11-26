# -*- coding: utf-8 -*-
"""涨停图谱重建（`data/sources/cross/limit_up_state.py`）的口径与无前视测试。

覆盖三类断言：
1. **取整口径**：价格 → 分必须用 `floor(x×100+0.5)`（`np.rint` 的银行家舍入会漏判涨停）；
2. **重建不变量**：`limit_pct` 取值域、封板行 `close == up_limit`、
   `prior_streak + is_limit_close == limit_streak`；
3. **无前视（截断重算反证）**：把数据截断到 t 重算，t 及之前的 `limit_streak` /
   `prior_streak` / `is_limit_close` 必须与全量重算**逐值一致**——这是「回测可信」红线的机械证据。

依赖本地已构建的宽表与 `data/cache/limit_up/`（缺数据时跳过，不联网）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.sources.cross import limit_up_state as lus  # noqa: E402


def _has_data() -> bool:
    from data.store import paths as config

    return os.path.exists(config.TRADE_CAL) and os.path.exists(config.LIMIT_UP_BOARD_STATE)


def _canon(code: object) -> str:
    """按 6 位数字归一（东财偶有把北交所 920 段写成 `.SH` 的，后缀不参与比对）。"""
    return str(code).split(".")[0]


def _local_universe() -> set:
    """本地全市场清单（含退市）的 6 位代码集合；清单缺失时返回空集（退化为严格比对）。"""
    from data.store import paths as config

    try:
        frame = pd.read_parquet(config.MARKET_CODES)
    except (OSError, ValueError):
        return set()
    if frame.empty:
        return set()
    return {_canon(code) for code in frame[frame.columns[0]].astype(str)}


pytestmark = pytest.mark.skipif(not _has_data(), reason="缺本地宽表/涨停图谱产物")


# --------------------------------------------------------------------------- #
# 1. 取整口径
# --------------------------------------------------------------------------- #
def test_cents_uses_half_up_not_bankers():
    """12.925 元必须取成 1293 分（`np.rint` 会给 1292 → 002205.SZ 20261113 涨停会漏判）。"""
    values = lus._cents([12.925, 5.5397, 2.01, np.nan])
    assert int(values[0]) == 1293
    assert int(values[1]) == 554
    assert int(values[2]) == 201
    assert int(values[3]) == -1


# --------------------------------------------------------------------------- #
# 2. 重建不变量（小窗口）
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def small_state():
    days = lus._trade_days("20240102", "20240229")
    tables = lus.build_tables(days, verbose=False)
    return tables


def test_rebuild_invariants(small_state):
    board = small_state["board_state"]
    assert len(board) > 0, "小窗口内应至少有一个触板日"

    allowed = {0.05, 0.1, 0.2, 0.3}
    assert set(board["limit_pct"].round(4).unique()) <= allowed

    sealed = board[board["is_limit_close"].astype(bool)]
    assert len(sealed) > 0
    # 封板行：收盘价 == 涨停价（分位精度）
    assert (sealed["close"].round(2) == sealed["up_limit"].round(2)).all()

    # 连板关系：封板行 = 先验连板 + 1；未封板行当日连板数归零（先验连板保留昨日值）
    sealed_mask = board["is_limit_close"].astype(bool)
    assert ((board.loc[sealed_mask, "prior_streak"].astype(int) + 1)
            == board.loc[sealed_mask, "limit_streak"].astype(int)).all()
    assert (board.loc[~sealed_mask, "limit_streak"].astype(int) == 0).all()

    # 触板行必然满足「最高价 >= 涨停价」
    assert (board["high"].round(2) >= board["up_limit"].round(2)).all()

    # 一字板：开=高=低=收=涨停价
    yizi = board[board["is_yizi"].astype(bool)]
    if len(yizi):
        for column in ("open", "high", "low", "close"):
            assert (yizi[column].round(2) == yizi["up_limit"].round(2)).all()


def test_market_state_consistency(small_state):
    board = small_state["board_state"]
    market = small_state["market_state"].set_index("trade_date")
    per_day = board.groupby("trade_date").agg(
        n_limit=("is_limit_close", "sum"), n_touch=("is_limit_close", "size"))
    for day, row in per_day.iterrows():
        assert int(market.at[day, "n_limit_close"]) == int(row["n_limit"])
        assert int(market.at[day, "n_touch"]) == int(row["n_touch"])


# --------------------------------------------------------------------------- #
# 3. 无前视：截断重算反证
# --------------------------------------------------------------------------- #
def test_no_lookahead_truncation(small_state):
    """截断到 t 重算 → t 及之前的封板/连板结果必须与全量一致（前视会在这里露出来）。"""
    full = small_state["board_state"]
    days = lus._trade_days("20240102", "20240229")
    cut = days[len(days) // 2]
    truncated = lus.build_tables(days[: days.index(cut) + 1], verbose=False)["board_state"]

    columns = ["is_limit_close", "is_broken", "limit_streak", "prior_streak", "up_limit"]
    left = full[full["trade_date"] <= cut].sort_values(["trade_date", "ts_code"])
    right = truncated.sort_values(["trade_date", "ts_code"])
    assert list(left["ts_code"]) == list(right["ts_code"]), "截断前后触板股票集合应一致"
    for column in columns:
        assert np.allclose(left[column].astype(float).to_numpy(),
                           right[column].astype(float).to_numpy(), equal_nan=True), column


# --------------------------------------------------------------------------- #
# 4. 与东财四池当日快照对撞（有快照才跑；快照只覆盖最近约 2 周）
# --------------------------------------------------------------------------- #
def test_cross_check_with_akshare_pool():
    from data.sources.akshare import limit_up_pool as pool
    from data.store import paths as config

    board_path = config.LIMIT_UP_BOARD_STATE
    available = pool.available_days("zt")
    if not available or not os.path.exists(board_path):
        pytest.skip("没有东财四池快照（先跑 python scripts/fetch.py limit-up-pool）")
    board = pd.read_parquet(board_path)
    checked = 0
    for day in available[-3:]:
        zt = pool.load_pool("zt", day)
        local = board[(board["trade_date"] == day) & (board["is_limit_close"].astype(bool))]
        if zt is None or not len(zt) or not len(local):
            continue
        checked += 1
        local_codes = set(local["ts_code"])
        ak_codes = set(zt["ts_code"])
        # 本地重建可**多于**东财池（实测东财偶有缺漏），但不应少于它；
        # 唯一例外是「本地全市场清单里根本没有的代码段」（如 920 段北交所新代码段尚未纳入
        # `meta/market_codes` 与日线）——那是数据缺口，不是重建漏判，单独计数不判红。
        known = _local_universe()
        absent = {code for code in (ak_codes - local_codes)
                  if known and _canon(code) not in known}
        missing = (ak_codes - local_codes) - absent
        if absent:
            print(f"[limit-up] {day} 本地清单未收录、跳过比对：{sorted(absent)}")
        assert not missing, f"{day} 东财涨停池里有本地未重建出的票：{sorted(missing)}"
    if not checked:
        pytest.skip("快照日期与本地日线不重叠（日线可能滞后几个交易日）")
