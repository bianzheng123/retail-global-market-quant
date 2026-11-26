# -*- coding: utf-8 -*-
"""年度候选股票集合（`data.store.universe_panel`）与「所有字段同年同列集」的口径。"""
import pandas as pd
import pytest

from data.store import paths as config, wide_store, universe_panel as universe, wide_meta


@pytest.fixture()
def mkt(tmp_path, monkeypatch):
    monkeypatch.setitem(config.MARKET_DAILY_DIRS, "utest", str(tmp_path / "utest"))
    monkeypatch.setattr(wide_store, "MARKET", "utest")
    monkeypatch.setattr(config, "META", str(tmp_path / "meta" / "x"))
    universe._load_cache.cache_clear()
    (tmp_path / "meta").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "META", str(tmp_path / "meta"))
    return tmp_path


def test_universe_is_that_year_rows(mkt):
    # 2025：A 有 bar、B 无（B 当年退市前无数据）；2026：B 出现、A 消失
    wide_store.append_wide("raw_vol", pd.DataFrame({"A": [1.0]}, index=["20250602"]))
    wide_store.append_wide("raw_vol", pd.DataFrame({"B": [1.0]}, index=["20260602"]))
    universe.rebuild("utest", ["2025", "2026"])
    assert universe.universe_year("2025", "utest") == ["A"]
    assert universe.universe_year("2026", "utest") == ["B"], "往年不在市的票不该出现在当年"


def test_other_fields_follow_universe(mkt):
    wide_store.append_wide("raw_vol", pd.DataFrame({"A": [1.0], "B": [2.0]}, index=["20260602"]))
    universe.rebuild("utest", ["2026"])
    # 只给 A 的估值 → B 必须被补成空列（不是整列消失）
    wide_store.append_wide("mv_total_mv", pd.DataFrame({"A": [9.9]}, index=["20260602"]))
    idx = wide_meta.codes_of_shard("utest", "mv_total_mv", "2026")
    assert set(idx) == {"A", "B"}, "同年所有字段的列集合必须等于候选集合"
    got = wide_store.load("mv_total_mv", ["20260602"], ["A", "B"])
    assert got.loc["20260602", "B"] != got.loc["20260602", "B"], "缺数据的票应为 NaN"


# --------------------------------------------------------------------------- #
# 写入列轴（2026-11-15）：column_axis = universe_year ∩ 板块成员
# --------------------------------------------------------------------------- #
_CN_CODES = ["000001.SZ", "300001.SZ", "600000.SH", "688001.SH", "830001.BJ"]


def test_column_axis_intersects_boards(monkeypatch):
    monkeypatch.setattr(universe, "universe_year", lambda y, m="cn": list(_CN_CODES))
    got = universe.column_axis("2026", "cn", ["cn_main", "cn_gem"])
    assert got == ["000001.SZ", "300001.SZ", "600000.SH"], "科创/北交必须被裁掉"
    assert universe.column_axis("2026", "cn", None) == _CN_CODES, "空 boards = 不裁（手工全量）"


def test_column_axis_rejects_cross_market_and_us():
    with pytest.raises(SystemExit):
        universe.column_axis("2026", "cn", ["hk_main"]), "跨市场板块必须报错"
    with pytest.raises(SystemExit):
        universe.column_axis("2026", "us", ["us_all"]), "美股列轴不按板块裁（来自 us_mv_panel / 清单快照）"

