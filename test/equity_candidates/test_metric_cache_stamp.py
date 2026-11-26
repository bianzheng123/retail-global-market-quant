# -*- coding: utf-8 -*-
"""门槛面板「磁盘版本戳」自检（2026-11-24 线上池为空事故的回归）。

跑法：`python test/equity_candidates/test_metric_cache_stamp.py`

## 锁什么

事故链路：抓数计划阶段为算「按票名单」先解了一次池（`fetch_request` → `pool_codes`），
那一刻盘上只有到上一交易日的数据，`resolve._METRIC_CACHE` 把「截至昨日」的门槛矩阵缓存住；
抓数随后写入当日，缓存未失效 → 深处解池时当日（t-1 口径）掩码整列为空 → 误报「当日池为空」。

本自检锁三条：

1. `wide_meta.field_stamp` = `_index.json::last_day` + 分片 `(mtime_ns, size)`，可直接当版本号比较；
2. `resolve._metric_panel` 的缓存**跟着戳走**：戳不变 → 命中（同一对象、不重读盘）；
   戳变 → 作废重算（这正是事故当天缺的那一步）；
3. `resolve.filter_coverage` 用戳判「是否覆盖目标日」——覆盖不足即 `covered=False`，
   推理侧据此报「数据未到」而不是「当日无合格成员」。
"""
from __future__ import annotations

import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_WS, "src"))

import pandas as pd  # noqa: E402

from data.store import wide_meta, wide_store  # noqa: E402
from equity_candidates import resolve as P  # noqa: E402


class _Swap:
    """最小 monkeypatch（本文件要能直跑，不引 pytest）。"""

    def __init__(self):
        self._old = []

    def set(self, owner, name, value):
        self._old.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)
        return value

    def undo(self):
        for owner, name, value in reversed(self._old):
            setattr(owner, name, value)
        self._old = []


def test_field_stamp_shape() -> None:
    """戳 = last_day + 分片 (mtime_ns, size)，且 last_day 与字段索引一致。"""
    info = wide_meta.field_stamp("cn", "raw_amount")
    for key in ("last_day", "mtime_ns", "size", "shard", "stamp"):
        assert key in info, f"field_stamp 缺字段 {key}：{info}"
    index = wide_meta.read_field_index("cn", "raw_amount")
    assert info["last_day"] == str(index.get("last_day") or ""), info
    parts = str(info["stamp"]).split("|")
    assert len(parts) == 3, f"戳格式应为 <last_day>|<mtime_ns>|<size>，实得 {info['stamp']!r}"
    assert parts[0] == info["last_day"], info
    if info["shard"]:
        assert parts[1] == str(info["mtime_ns"]) and parts[2] == str(info["size"]), info


def test_cache_follows_stamp() -> None:
    """戳不变 → 命中不重读；戳变 → 作废重算（事故当天的关键行为）。"""
    swap = _Swap()
    frames = []

    def fake_load(name, days=None, codes=None, strict=False, market=None):
        frame = pd.DataFrame([[1.0, 3.0]], index=["20261124"], columns=["000001.SZ", "600000.SH"])
        frames.append(frame)
        return frame

    try:
        P.clear_metric_cache()
        swap.set(wide_store, "load", fake_load)
        holder = {"stamp": "S1"}
        swap.set(P, "_table_stamp", lambda table: holder["stamp"])

        first = P._metric_panel("__stamp_test__", 0, 1)
        second = P._metric_panel("__stamp_test__", 0, 1)
        assert first is second, "戳未变时必须命中缓存（同一对象）"
        assert len(frames) == 1, f"戳未变时不应重复读盘，实际读了 {len(frames)} 次"

        holder["stamp"] = "S2"
        third = P._metric_panel("__stamp_test__", 0, 1)
        assert third is not first, "戳变化后必须重算，不能继续用旧矩阵"
        assert len(frames) == 2, f"戳变化应触发一次重读，实际读了 {len(frames)} 次"
    finally:
        swap.undo()
        P.clear_metric_cache()


def _spec_for_coverage() -> dict:
    return {
        "boards": ["cn_main", "cn_gem"],
        "market": "cn",
        "start": "20170103",
        "end": "now",
        "filters": {"all": [
            {"field": "circ_mv", "op": "<", "value": 250000.0, "unit": "万元", "window": 0},
            {"field": "avg_amount", "op": "<", "value": 50000.0, "unit": "千元", "window": 60},
        ]},
    }


def test_filter_coverage_gap() -> None:
    """门槛表只到 20261123 时，20261124 必须判为未覆盖（= 数据未到）。"""
    swap = _Swap()
    try:
        swap.set(wide_meta, "field_stamp", lambda market, field: {
            "field": field, "last_day": "20261123", "shard": "", "mtime_ns": 0, "size": 0,
            "stamp": "20261123|0|0"})
        coverage = P.filter_coverage(_spec_for_coverage(), ["20261124"])
        assert coverage, "带门槛条件的池必须返回覆盖信息"
        assert {item["table"] for item in coverage} == {"mv_circ_mv", "raw_amount"}, coverage
        assert all(item["covered"] is False for item in coverage), coverage
        assert all(item["need_day"] == "20261124" for item in coverage), coverage
    finally:
        swap.undo()


def test_filter_coverage_ok() -> None:
    """真实磁盘上，当前门槛表应覆盖最新信号日（否则说明数据真的没落盘）。"""
    last_day = str(wide_meta.field_stamp("cn", "raw_amount").get("last_day") or "")
    if not last_day:
        print("  · 跳过：本机没有 raw_amount 分片")
        return
    coverage = P.filter_coverage(_spec_for_coverage(), [last_day])
    assert all(item["covered"] is True for item in coverage), coverage


def main() -> int:
    cases = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in cases:
        try:
            fn()
        except AssertionError as exc:
            failed.append(name)
            print(f"  ✗ {name}: {exc}")
    print("[equity_candidates.metric_cache_stamp] %d/%d 通过" % (len(cases) - len(failed), len(cases)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
