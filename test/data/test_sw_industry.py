# -*- coding: utf-8 -*-
"""申万一级行业归属采集（`data/sources/tushare/sw_industry.py`）的离线契约用例。

网络抓取不在这里测（需要 token 与额度）；这里锁住「落盘前必须过的六条自检」
以及「接口原样表 → 契约长表」的归一化，任何一条被改松都会让下游静默拿到脏行业表。
"""
import pandas as pd
import pytest

from data.sources.tushare import sw_industry as mod


def _frame(rows):
    return mod._normalize(pd.DataFrame(rows))


def _raw(l1_count: int = mod.EXPECTED_L1):
    """构造一份**合格**的接口原样表：每类 3 只当前成员 + 1 只历史成员。"""
    rows = []
    for i in range(l1_count):
        code = f"8010{i:02d}.SI"
        for j in range(3):
            rows.append({"ts_code": f"{600000 + i * 10 + j}.SH", "l1_code": code,
                         "l1_name": f"行业{i}", "l2_code": f"8011{i:02d}.SI", "l2_name": "二级",
                         "l3_code": f"8501{i:02d}.SI", "l3_name": "三级",
                         "in_date": "20100104", "out_date": None, "is_new": "Y"})
        rows.append({"ts_code": f"{600500 + i}.SH", "l1_code": code, "l1_name": f"行业{i}",
                     "l2_code": f"8011{i:02d}.SI", "l2_name": "二级",
                     "l3_code": f"8501{i:02d}.SI", "l3_name": "三级",
                     "in_date": "20050104", "out_date": "20100104", "is_new": "N"})
    return rows


def test_normalize_maps_dates_and_keeps_out_date_null():
    """接口日期形态多样 → 统一 YYYYMMDD；空 out_date 必须是 None（= 至今）。"""
    frame = _frame([{"ts_code": " 000001.SZ ", "l1_code": "801780.SI", "l1_name": "银行",
                     "l2_code": "801783.SI", "l2_name": "股份制银行", "l3_code": "857831.SI",
                     "l3_name": "股份制银行", "in_date": 19910403.0, "out_date": "nan",
                     "is_new": "Y"}])
    assert list(frame.columns) == list(mod.COLUMNS)
    assert frame.loc[0, "ts_code"] == "000001.SZ"
    assert frame.loc[0, "in_date"] == "19910403"
    assert frame.loc[0, "out_date"] is None or pd.isna(frame.loc[0, "out_date"])


def test_validate_accepts_clean_frame():
    stats = mod.validate_frame(_frame(_raw()))
    assert stats["l1"] == mod.EXPECTED_L1
    assert stats["current_rows"] == mod.EXPECTED_L1 * 3
    assert stats["history_rows"] == mod.EXPECTED_L1


def test_validate_rejects_wrong_class_count():
    """① 类别数不是 31 → 必须报错（源改分类体系时人要先看）。"""
    frame = _frame(_raw(l1_count=mod.EXPECTED_L1 - 1))
    with pytest.raises(SystemExit, match="自检失败①"):
        mod.validate_frame(frame)


def test_validate_rejects_bad_dates():
    """③ in_date 不可解析 / ④ out_date <= in_date → 必须报错。"""
    rows = _raw()
    rows[0]["in_date"] = "abc"
    with pytest.raises(SystemExit, match="自检失败③"):
        mod.validate_frame(_frame(rows))

    rows = _raw()
    rows[0]["out_date"] = "20000101"        # 早于 in_date 20100104
    with pytest.raises(SystemExit, match="自检失败④"):
        mod.validate_frame(_frame(rows))


def test_validate_rejects_class_without_current_member():
    """⑤ 某类只剩历史成员 → 必须报错（当期截面会整类缺席）。"""
    rows = [row for row in _raw() if not (row["l1_code"] == "801000.SI" and row["is_new"] == "Y")]
    with pytest.raises(SystemExit, match="自检失败⑤"):
        mod.validate_frame(_frame(rows))


def test_validate_rejects_overlapping_intervals():
    """⑥ 同一 (股票, 行业) 区间重叠 → 必须报错（as-of 展开会打架）。"""
    rows = _raw()
    rows.append(dict(rows[0], in_date="20150104", out_date=None))       # 与 [20100104, ∞) 重叠
    with pytest.raises(SystemExit, match="自检失败⑥"):
        mod.validate_frame(_frame(rows))


def test_empty_frame_rejected():
    with pytest.raises(SystemExit, match="抓到的表为空"):
        mod.validate_frame(pd.DataFrame(columns=list(mod.COLUMNS)))
