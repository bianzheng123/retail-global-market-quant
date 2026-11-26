# -*- coding: utf-8 -*-
"""从已删除的 `scripts/check_wide_store.py::self_test` 迁来的三条防线断言。

为什么单独一个文件：这三条是**踩过事故后加的**，脚本退役但防线不能跟着消失。
全部调用真实函数（不复制实现），并把落点重定向到 tmp 目录。
"""
import numpy as np
import pandas as pd
import pytest

from data.store import paths as config, wide_store, wide_meta


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setitem(config.MARKET_DAILY_DIRS, "tst", str(tmp_path))
    monkeypatch.setattr(wide_store, "MARKET", "tst")
    return tmp_path


def _frame(days, codes):
    return pd.DataFrame([[1.0 + j for j in range(len(codes))] for _ in days],
                        index=list(days), columns=list(codes))


# --------------------------------------------------------------------------- #
# ① 缩轴拒绝：3 天 < 现表 90% → 拒绝重建
# --------------------------------------------------------------------------- #
def test_shrink_guard_rejects_small_sample(store):
    # 造一张「90 天」的字段索引（分片模式下 `_shrink_reason` 只看索引里的 n_rows）
    idx = {"schema_version": 3, "market": "tst", "field": "hfq_close",
           "n_rows": 90, "n_cols": 1, "last_day": "20261106", "frozen": {}, "incremental": {}}
    wide_meta._write_json(wide_meta.field_index_path("tst", "hfq_close"), idx)

    tiny = ["2026110" + str(i) for i in (3, 4, 5)]          # 3 天
    assert wide_store._shrink_reason("hfq_close", tiny, {}) != ""     # 3/90 → 拒
    days100 = [f"2026{m:02d}{d:02d}" for m in range(1, 4) for d in range(1, 31)][:90]
    assert wide_store._shrink_reason("hfq_close", days100, {}) == ""  # 等长 → 放行


# --------------------------------------------------------------------------- #
# ② 时效判定：末交易日落后才重建；行情未到货不重建
# --------------------------------------------------------------------------- #
def test_need_refresh_uses_last_day_not_mtime(store):
    sample = _frame(["20261103"], ["000001.SZ"])
    wide_store.append_wide("raw_vol", sample)               # 行情末日基准（frontier）
    wide_store.append_wide("hfq_close", sample)             # 建出 2026 增量片 + 索引

    # 行情末日 = 20261103；问 20261105（日历已前进但行情没到）→ **不应重建**
    need, why = wide_store._need_refresh("hfq_close", ["20261103", "20261105"],
                                          ["000001.SZ"], {}, False)
    assert need is False, why

    # 行情末日前进到 20261105 → 该表落后 20261103 → 重建
    wide_store.append_wide("raw_vol", _frame(["20261103", "20261105"], ["000001.SZ"]))
    need, why = wide_store._need_refresh("hfq_close", ["20261103", "20261105"],
                                          ["000001.SZ"], {}, False)
    assert need is True and "新交易日" in why


# --------------------------------------------------------------------------- #
# ③ 容差等价：float32 落盘的往返误差必须判等，1% 偏差必须判不等
# --------------------------------------------------------------------------- #
def test_float32_roundtrip_tolerance(store):
    val = 352.96
    back = float(np.float32(val))
    assert np.isclose(val, back, rtol=1e-5, atol=5e-3)
    assert not np.isclose(100.0, 101.0, rtol=1e-5, atol=5e-3)

    # 真实链路：写 float32 表 → 读回 → 与原值仍在容差内
    df = pd.DataFrame({"000001.SZ": [val]}, index=["20261103"])
    wide_store.append_wide("raw_close", df)
    got = wide_store.load("raw_close", ["20261103"], ["000001.SZ"])
    assert np.isclose(float(df.iloc[0, 0]), float(got.iloc[0, 0]), rtol=1e-5, atol=5e-3)


# --------------------------------------------------------------------------- #
# ④ 新增：ST 位掩码的「未知 ≠ ST」（-1 位运算陷阱回归）
# --------------------------------------------------------------------------- #
def test_unknown_status_is_not_st(store):
    from data.store import dataset_status as status_mod

    wide_store.append_wide(status_mod.TABLE,
                            pd.DataFrame([[status_mod.UNKNOWN]], index=["20261103"],
                                         columns=["000001.SZ"]))
    from equity_candidates import pool_core as core

    flags = {"000001.SZ": [["20000509", "20010510"]]}       # 只在 2000~2001 是 ST
    mask = core.st_matrix(["000001.SZ"], np.array([20261103]), flags)
    assert mask.shape == (1, 1) and mask[0, 0] is np.False_ or not bool(mask[0, 0])
