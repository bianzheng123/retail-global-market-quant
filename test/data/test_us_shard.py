# -*- coding: utf-8 -*-
"""美股「按票目录 → us_daily 分片」同步（`data.sources.us_shard`）的三条防线。

背景：美股抓数只写按票文件，读侧已改分片；没有这条同步，us 分片末日会永久停在换底那天。
"""
import pandas as pd
import pytest

from data.store import paths as config, wide_store, wide_meta, universe_panel
from data.sources import us_shard


@pytest.fixture()
def store(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    hfq = tmp_path / "hfq"
    raw.mkdir(); hfq.mkdir()
    days = ["20251231", "20260102", "20260105"]
    for code, close in (("AAA", 10.0), ("BBB", 20.0)):
        n = len(days)
        pd.DataFrame({"trade_date": days, "close": [close] * n, "open": [close] * n,
                      "pre_close": [close] * n, "vol": [100.0] * n,
                      "amount": [1000.0] * n, "adj_factor": [1.0] * n}
                     ).to_parquet(raw / f"{code}.parquet")
        pd.DataFrame({"trade_date": days, "close": [close * 2] * n, "open": [close * 2] * n,
                      "high": [close * 2] * n, "low": [close * 2] * n}
                     ).to_parquet(hfq / f"{code}.parquet")
    monkeypatch.setattr(config, "US_RAW_DIR", str(raw))
    monkeypatch.setattr(config, "US_HFQ_DIR", str(hfq))
    monkeypatch.setitem(config.MARKET_DAILY_DIRS, "us", str(tmp_path / "us_daily"))
    monkeypatch.setattr(wide_store, "MARKET", "us")
    # 年度候选清单也要隔离：否则 `append_wide` 会拿仓库真实的美股清单（1637 只）
    # 去校验本用例的 AAA/BBB 截面，直接撞上「列集合与本次截面无交集」硬闸门。
    monkeypatch.setattr(config, "META", str(tmp_path / "meta"))
    (tmp_path / "meta").mkdir(parents=True, exist_ok=True)
    universe_panel._load_cache.cache_clear()
    yield tmp_path
    universe_panel._load_cache.cache_clear()


def test_sync_writes_window_and_is_idempotent(store):
    res = us_shard.sync_us_shards(days=["20260102", "20260105"], verbose=False)
    assert res.detail["tables"]["raw_close"] == "append"
    idx = wide_meta.read_field_index("us", "raw_close")
    assert idx["last_day"] == "20260105"
    # 第二次同一天再同步 → 全 skip（幂等、稳态零写）
    res2 = us_shard.sync_us_shards(days=["20260102", "20260105"], verbose=False)
    assert set(res2.detail["tables"].values()) <= {"skip"}


def test_cross_year_is_split_by_year(store):
    us_shard.sync_us_shards(days=["20251231", "20260102"], verbose=False)
    years = set(wide_meta.frozen_years("us", "raw_close")) | {wide_meta.incremental_year("us", "raw_close")}
    assert {"2025", "2026"} <= years, "跨年窗口必须按年分组（append_wide 一次只能写一年）"


def test_no_window_returns_skip(store):
    us_shard.sync_us_shards(days=["20240101"], verbose=False)   # 该日按票文件里没有数据
    res = us_shard.sync_us_shards(days=["20240101"], verbose=False)
    assert res.detail["tables"]["raw_close"] in ("no_data", "skip")
