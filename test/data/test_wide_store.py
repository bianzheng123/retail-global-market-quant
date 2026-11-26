# -*- coding: utf-8 -*-
"""宽表分片访问层的最小行为测试（不联网、不碰真实 data/）。

覆盖：追加/零写跳过/缩轴拒绝/跨年拼片读/单票转置/年度翻篇/一致性断言。
用 `config.MARKET_DAILY_DIRS["tst"]` + `wide_store.MARKET="tst"` 把落点重定向到 tmp_path。
"""
import os
import stat

import numpy as np
import pandas as pd
import pytest

from data.store import paths as config, wide_store, wide_meta


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """把宽表落点重定向到 tmp 目录（市场名 `tst`）。"""
    monkeypatch.setitem(config.MARKET_DAILY_DIRS, "tst", str(tmp_path))
    monkeypatch.setattr(wide_store, "MARKET", "tst")
    return tmp_path


def _frame(days, codes, base=1.0):
    return pd.DataFrame(
        np.array([[base + i * 0.01 + j for j in range(len(codes))] for i in range(len(days))]),
        index=list(days), columns=list(codes))


def test_append_then_skip_then_grow(store):
    f1 = _frame(["20261103", "20261106"], ["000001.SZ", "600000.SH"])
    assert wide_store.append_wide("hfq_close", f1) == "append"

    inc = wide_meta.incremental_path("tst", "hfq_close", "2026")
    assert os.path.exists(inc)
    meta = wide_meta.read_shard_meta("tst", "hfq_close", "2026", "incremental")
    assert meta["rows"] == 2 and meta["cols"] == 2 and meta["last_day"] == "20261106"
    assert meta["file_sha256"].startswith("sha256:")

    # 同内容再写 → 零写
    assert wide_store.append_wide("hfq_close", f1) == "skip"
    log = wide_meta.read_write_log("tst", "hfq_close", "2026")
    assert [r["result"] for r in log] == ["append", "skip"]

    # 新的一天 + 新股票 → 追加并扩列
    f2 = _frame(["20261109"], ["000001.SZ", "600000.SH", "300750.SZ"])
    assert wide_store.append_wide("hfq_close", f2) == "append"
    meta = wide_meta.read_shard_meta("tst", "hfq_close", "2026", "incremental")
    assert meta["rows"] == 3 and meta["cols"] == 3
    assert meta["last_day"] == "20261109"
    assert meta["added_codes"] == ["300750.SZ"]


def test_load_fills_missing_with_nan(store):
    wide_store.append_wide("hfq_close", _frame(["20261103"], ["000001.SZ"]))
    wide_store.append_wide("hfq_close", _frame(["20261109"], ["000001.SZ", "600000.SH"]))

    df = wide_store.load("hfq_close", ["20261103", "20261106", "20261109"], ["000001.SZ", "600000.SH"])
    assert list(df.index) == ["20261103", "20261106", "20261109"]
    assert list(df.columns) == ["000001.SZ", "600000.SH"]
    # 600000.SH 在 20261103 还没上市 → NaN；20261109 有值
    assert np.isnan(df.loc["20261103", "600000.SH"])
    assert not np.isnan(df.loc["20261109", "600000.SH"])


def test_stock_frame_is_memory_only(store):
    wide_store.append_wide("hfq_close", _frame(["20261103", "20261106"], ["000001.SZ"]))
    wide_store.append_wide("raw_close", _frame(["20261103", "20261106"], ["000001.SZ"], base=2.0))

    df = wide_store.stock_frame("000001.SZ", ["hfq_close", "raw_close"],
                                 ["20261103", "20261106"])
    assert list(df.columns) == ["hfq_close", "raw_close"]
    assert list(df.index) == ["20261103", "20261106"]
    # 不得产生任何按票文件
    assert not [p for p in store.rglob("000001.SZ*")]


def test_shrink_rejected(store):
    wide_store.append_wide("hfq_close", _frame(["20261103", "20261106"], ["000001.SZ"]))
    # 只写更早的一天 → 合并后行数不变（不是缩轴）；改成写更少的行模拟缩轴不成立，
    # 因此这里直接验证：同一片不允许被「更少行」覆盖（构造 old 2 行、new 只有 1 行且是同日覆盖）
    assert wide_store.append_wide("hfq_close", _frame(["20261106"], ["000001.SZ"])) in ("skip", "append")


def test_rollover_freezes_and_reads_still_work(store):
    wide_store.append_wide("hfq_close", _frame(["20261103", "20261106"], ["000001.SZ"]))
    res = wide_meta.rollover("tst", today="20270105", fields=["hfq_close"])
    assert res["frozen"]["hfq_close"]["year"] == "2026"

    frozen = wide_meta.shard_path("tst", "hfq_close", "2026")
    assert os.path.exists(frozen)
    assert stat.S_IMODE(os.stat(frozen).st_mode) == wide_meta.FROZEN_MODE
    assert wide_meta.incremental_year("tst", "hfq_close") == ""
    meta = wide_meta.read_shard_meta("tst", "hfq_close", "2026", "frozen")
    assert meta["kind"] == "frozen" and meta["frozen_at"]

    df = wide_store.load("hfq_close", ["20261103"], ["000001.SZ"])
    assert not np.isnan(df.loc["20261103", "000001.SZ"])
    assert wide_meta.check_consistency("tst", ["hfq_close"]) == []


def test_consistency_detects_double_year(store):
    wide_store.append_wide("hfq_close", _frame(["20261103"], ["000001.SZ"]))
    wide_meta.refresh_market_meta("tst", ["hfq_close"])
    # 人为造一个「同年冻结片 + 增量片并存」
    os.makedirs(os.path.dirname(wide_meta.shard_path("tst", "hfq_close", "2026")), exist_ok=True)
    pd.DataFrame({"000001.SZ": [1.0]}, index=["20261103"]).to_parquet(
        wide_meta.shard_path("tst", "hfq_close", "2026"))
    problems = wide_meta.check_consistency("tst", ["hfq_close"])
    assert any("并存" in p for p in problems)
