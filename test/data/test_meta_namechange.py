# -*- coding: utf-8 -*-
"""namechange 增量判据：ST 是随时间变化的区间，不能「拉过就永久跳过」。

背景（2026-11-25 事故）：`fetch_namechange` 原口径 `if ts_code in raw: continue` 让每票的
名称变更记录冻结在首次拉取时刻，新戴帽的 300500.SZ（ST启设 20261124~）永远进不了
`st_flags` → `status` 无 ST 位 → 池不剔除 → 信号邮件里躺着 ST 股。
这里钉住「今日 ST 状态与当前股票名不一致即重拉」的四类真实形态。
"""
from data.sources.tushare.meta import _name_is_st, _needs_refresh, _st_spans

KEYWORDS = ("ST", "退")
TODAY = "20261125"


def _needs(recs, cur_name, *, listed=True):
    return _needs_refresh(recs, cur_name, keywords=KEYWORDS, today=TODAY, listed=listed)


def test_st_spans_open_end_defaults_to_far_future():
    spans = _st_spans([["ST启设", "20261124", ""], ["启迪设计", "20170310", ""]], KEYWORDS)
    assert spans == [["20261124", "20991231"]]


def test_name_is_st_matches_keywords():
    assert _name_is_st("ST启设", KEYWORDS)
    assert _name_is_st("*ST中基", KEYWORDS)
    assert _name_is_st("退市海润", KEYWORDS)
    assert not _name_is_st("启迪设计", KEYWORDS)
    assert not _name_is_st(None, KEYWORDS)


def test_missing_record_needs_refresh():
    """首次拉取。"""
    assert _needs(None, "启迪设计")


def test_empty_record_trusted_unless_name_is_st():
    """拉过但无改名记录：非 ST 名可信；ST 名说明数据滞后，必须重拉。"""
    assert not _needs([], "启迪设计")
    assert _needs([], "ST启设")


def test_new_st_badge_needs_refresh():
    """新戴帽：本地只有正常名称记录，当前名已含 ST。"""
    recs = [["启迪设计", "20170310", ""], ["苏州设计", "20160204", "20170309"]]
    assert _needs(recs, "ST启设")


def test_st_removed_needs_refresh():
    """摘帽：本地区间仍开放，当前名已不含 ST。"""
    recs = [["ST星源", "20210506", ""]]
    assert _needs(recs, "星源材质")


def test_same_name_rebadge_needs_refresh():
    """摘帽后同名重新戴帽：最新记录 name 相同，但区间已闭合（本地漏了最新一段）。"""
    recs = [["中基健康", "20260629", "20261103"],
            ["*ST中基", "20250401", "20260628"],
            ["中基健康", "20230417", "20250331"]]
    assert _needs(recs, "*ST中基")


def test_plain_rename_needs_refresh():
    """普通更名：ST 状态未变，但最新记录名与当前名不同 → 保持数据集新鲜。"""
    recs = [["九号公司-UWD", "20201029", ""]]
    assert _needs(recs, "九号公司")


def test_delisted_not_refreshed_daily():
    """退市票状态已定格：名称含「退」不触发每日重拉；但首次（无记录）仍要拉一次。"""
    recs = [["PT金田A", "20010605", "20030630"]]
    assert not _needs(recs, "PT金田A(退)", listed=False)
    assert _needs(None, "PT金田A(退)", listed=False)


def test_consistent_record_skipped():
    """状态与名称都一致 → 不重拉（日常增量只付少数票的成本）。"""
    recs = [["ST启设", "20261124", ""], ["启迪设计", "20170310", "20261123"]]
    assert not _needs(recs, "ST启设")


def main() -> int:
    """直跑入口（`python test/run_all.py` 逐个执行 test_*.py，不走 pytest 收集）。"""
    checks = [value for name, value in sorted(globals().items())
              if name.startswith("test_") and callable(value)]
    for check in checks:
        check()
    print(f"[test] ✓ namechange 增量判据 {len(checks)} 项通过", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
