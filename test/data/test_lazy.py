# -*- coding: utf-8 -*-
"""懒抓取判定（`data.freshness.lazy`）的六条分支。

为什么单测这么细：这套判定的失败方式是**静默的**——判错成"不用跑"会让财务数据停更几周，
判错成"天天跑"会让每日链路莫名其妙变长。所以每个分支都要钉住。
"""
import os

import pytest

from data.freshness import lazy


@pytest.fixture()
def wm(tmp_path):
    return str(tmp_path / "wm.json")


def test_no_watermark_runs_once(wm):
    ok, why = lazy.due("fundamental", expected="20261107", today="20261109", path=wm,
                       probe=False)
    assert ok and why == "无水位，建立基线"


def test_already_latest_skips(wm):
    lazy.write_watermark("futures", last_fetch_day="20261108", last_data_day="20261107", path=wm)
    ok, why = lazy.due("futures", expected="20261107", frontier="20261107",
                       today="20261109", path=wm, probe=False)
    assert not ok and why.startswith("已最新")


def test_interval_not_elapsed_skips(wm):
    lazy.write_watermark("fundamental", last_fetch_day="20261107", last_data_day="20260930", path=wm)
    # 数据确实落后（frontier < expected），才会走到"间隔"这一档
    ok, why = lazy.due("fundamental", expected="20261109", frontier="20261107",
                       today="20261109", path=wm, probe=False)
    assert not ok and why == "距上次 2 天 < 7"


def test_interval_elapsed_runs(wm):
    lazy.write_watermark("fundamental", last_fetch_day="20261101", last_data_day="20260930", path=wm)
    ok, why = lazy.due("fundamental", expected="20261109", frontier="20261107",
                       today="20261109", path=wm, probe=False)
    assert ok and why == "距上次 8 天到期"


def test_budget_exhausted_defers(wm):
    ok, why = lazy.due("futures", expected="20261109", today="20261109",
                       budget_left=0, path=wm, probe=False)
    assert not ok and "推迟到明天" in why


def test_corrupt_watermark_falls_back_to_run(wm):
    open(wm, "w", encoding="utf-8").write("not-json")
    ok, why = lazy.due("capital_flow", expected="20261109", today="20261109", path=wm,
                       probe=False)
    assert ok, "水位损坏必须退化为『下次必跑一次』，不能静默不抓"


def test_pick_runs_at_most_one_and_orders_by_priority(wm):
    run, skip = lazy.pick(["fundamental", "capital_flow", "futures"],
                          expected="20261109", frontier="20261107", today="20261109", path=wm,
                          probe=False)
    assert run == ["futures"], "优先级最高（futures=1）先跑，且每天只跑一步"
    assert {s for s, _ in skip} == {"fundamental", "capital_flow"}
    assert any("推迟到明天" in why for _, why in skip)
