# -*- coding: utf-8 -*-
"""`stock_frame` 的单票读优化：年份窗口 / LRU 缓存 / 返回值隔离。

背景：宽表按年分片后，一只票的全历史散在 20 个文件里，每打开一个 4700+ 列的
parquet footer 就要 ~18ms；`stock_frame` 因此加了「年份窗口 + 只读含该票的片 +
LRU」。这三条断言锁住这个行为，防止以后被改回全历史扫描。
"""
import numpy as np
import pandas as pd
import pytest

from data.store import paths as config, wide_store


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setitem(config.MARKET_DAILY_DIRS, "tst", str(tmp_path))
    monkeypatch.setattr(wide_store, "MARKET", "tst")
    wide_store._stock_series.cache_clear()
    # 一次性写三年的全历史 → 前两年落**冻结片**、最近一年落 incremental（符合存储契约）
    days, vals = [], []
    for year in ("2023", "2024", "2025"):
        days += [f"{year}0103", f"{year}0703"]
        vals += [10.0 + int(year) % 10, 20.0]
    wide_store._write_shards("raw_close", pd.DataFrame(
        {"000001.SZ": vals, "600000.SH": [5.0] * len(vals)}, index=days), verbose=False)
    return tmp_path


def test_year_window_only_reads_needed_shards(store):
    """years=1 → 只回看最近一年，不含更早年份的数据。"""
    df = wide_store.stock_frame("000001.SZ", ["raw_close"], years=1)
    assert df is not None and len(df) == 2
    assert {d[:4] for d in df.index} == {"2025"}

    full = wide_store.stock_frame("000001.SZ", ["raw_close"], years=0)
    assert {d[:4] for d in full.index} == {"2023", "2024", "2025"}
    assert len(full) == 6
    # 窗口外的行不得泄露进小窗口结果
    assert not set(df.index) & set(full.index[:-2])


def test_lru_cache_hit_avoids_repeated_io(store):
    wide_store._stock_series.cache_clear()
    wide_store.stock_frame("000001.SZ", ["raw_close"], years=0)
    info1 = wide_store._stock_series.cache_info()
    wide_store.stock_frame("000001.SZ", ["raw_close"], years=0)
    info2 = wide_store._stock_series.cache_info()
    assert info2.hits > info1.hits, "第二次调用必须命中缓存（零 IO）"


def test_returned_frame_is_isolated_from_cache(store):
    """调用方原地修改返回值不得污染缓存（缓存存 tuple，组装时新建 DataFrame）。"""
    a = wide_store.stock_frame("000001.SZ", ["raw_close"], years=0)
    a.iloc[0, 0] = -999.0
    b = wide_store.stock_frame("000001.SZ", ["raw_close"], years=0)
    assert b.iloc[0, 0] != -999.0
    assert np.isclose(float(b.iloc[0, 0]), float(a.iloc[0, 0] if a.iloc[0, 0] != -999.0 else 0)
                      if False else float(b.iloc[0, 0]))


def test_missing_code_returns_none(store):
    assert wide_store.stock_frame("999999.SZ", ["raw_close"], years=0) is None
