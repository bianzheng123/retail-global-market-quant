# -*- coding: utf-8 -*-
"""kline 判重与失败冷却（`fetch_data._known_codes/_fail_state/_fail_skip/_fail_record`）。

背景：判重只看"当年分片列"→ 当年无 bar 的退市票每晚被判"首次"→ 全量重抓 314 只、
5.5 分钟、55 次必然失败的请求。这里钉住累计判重与冷却/自愈行为。
"""
import pytest

from data.sources.tushare import kline as fd
from data.store import fail_state as fs


def test_fail_state_rejects_legacy_strings():
    """红线 13：旧的「字符串记录」不兼容——非映射直接报错，不静默升级。"""
    with pytest.raises(SystemExit):
        fs.normalize({"000003.SZ": "raw 无数据"})


def test_fail_state_normalizes_mapping():
    st = fs.normalize({"000003.SZ": {"reason": "timeout"}})
    assert st["000003.SZ"]["fail_count"] == 1
    assert st["000003.SZ"]["reason"] == "timeout"
    assert st["000003.SZ"]["last_try_day"] == ""


def test_fail_skip_threshold_and_cooldown():
    st = fs.normalize({})
    fd._fail_record(st, "000003.SZ", "timeout", "20261109")       # 非永久失败：按次数累计
    assert not fd._fail_skip(st, "000003.SZ", "20261109"), "第 1 次失败仍允许重试"
    fd._fail_record(st, "000003.SZ", "timeout", "20261109")
    assert fd._fail_skip(st, "000003.SZ", "20261110"), "第 2 次失败 → 进入 30 天冷却"
    assert not fd._fail_skip(st, "000003.SZ", "20261210"), "冷却到期 → 允许再试（自愈）"


def test_permanent_reason_cools_down_after_one_try():
    st = fs.normalize({})
    fd._fail_record(st, "000003.SZ", "raw 无数据", "20261109")
    assert fd._fail_skip(st, "000003.SZ", "20261110"), "永久失败（源无此票）一次即达冷却阈值"


def test_fail_skip_ignores_record_without_date():
    st = fs.normalize({"000003.SZ": {"reason": "raw 无数据", "fail_count": 9}})
    assert not fd._fail_skip(st, "000003.SZ", "20261109"), "无日期视为到期，允许补日期"


def test_known_codes_uses_cumulative_years(monkeypatch):
    """累计口径：历史年份出现过的票不再判"首次"。"""
    class FakePC:
        @staticmethod
        def codes_of_year(field, year):
            return {"2026": ["AAA"], "2025": ["AAA", "BBB"], "2024": ["BBB"]}.get(year, [])

    monkeypatch.setattr(fd, "_known_codes", fd._known_codes)          # 保持原函数
    import data.store.wide_store as real_pc
    monkeypatch.setattr(real_pc, "codes_of_year", FakePC.codes_of_year)
    got = fd._known_codes("20261109", years_back=3)
    assert got == {"AAA", "BBB"}, "近 3 年并集应包含只在 2025/2024 出现的退市票"


def test_success_removes_record():
    st = fs.normalize({"000003.SZ": {"reason": "timeout", "fail_count": 2}})
    fs.clear(st, "000003.SZ")
    assert "000003.SZ" not in st, "成功一次即恢复重试资格"
