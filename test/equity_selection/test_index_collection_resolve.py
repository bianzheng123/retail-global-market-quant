# -*- coding: utf-8 -*-
"""`stock_candidates.collection` 的**大小写归一**自检（2026-11-25 择时线红回归）。

背景：`equity_selection/index/{study,delivery}.py` 曾把 `collection` 先 `.lower()` 再与
`timing_bench_choices()` 比对，而注册表键是 camelCase（`smallFreeCap2k` / `smallFreeCapLiq` /
`smallCap500`）⇒ **任何 camelCase 自建指数都无法作为择时对象**，报
`collection='smallfreecap2k' 未知`。官方指数（`hs300` / `cyb` 全小写）不触发，缺陷因此长期隐身。

修法：改用 `benchmark.registry.canonical_timing_key()`（该函数本就是为这个坑写的）。
本用例锁住三条：① camelCase 能被接受；② 全小写也能被接受（大小写不敏感）；
③ 真正未知的名字仍然报错（不能因为归一把错误吞掉）。

跑法：`python -m pytest test/equity_selection/test_index_collection_resolve.py -q`
"""
import os
import sys

import pytest

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from benchmark import canonical_timing_key, timing_bench_choices  # noqa: E402


def _assert_resolves(raw: str) -> str:
    """复现 `study.py` 的解析两步：归一到规范键 → 比对白名单。"""
    key = canonical_timing_key(raw.strip())
    assert key in timing_bench_choices(), f"{raw!r} → {key!r} 不在择时可选值里"
    return key


def test_camelcase_custom_index_resolves():
    """camelCase 自建指数必须能当择时对象（本缺陷的直接回归）。"""
    for name in ("smallFreeCap2k", "smallFreeCapLiq", "smallCap500", "smallFreeCap1k"):
        assert _assert_resolves(name) == name


def test_case_insensitive_input_resolves():
    """全小写 / 全大写 / 带空格也要解析到同一个规范键。"""
    assert _assert_resolves("smallfreecap2k") == "smallFreeCap2k"
    assert _assert_resolves("SMALLFREECAP2K") == "smallFreeCap2k"
    assert _assert_resolves("  smallFreeCap2k  ") == "smallFreeCap2k"


def test_official_index_unchanged():
    """官方指数（全小写）行为不变：归一结果与原值逐位相同。"""
    for name in ("hs300", "zz2000", "cyb", "spx"):
        assert _assert_resolves(name) == name


def test_unknown_name_still_fails():
    """真未知的名字必须继续失败（归一不许把错误吞掉）。"""
    key = canonical_timing_key("not-an-index")
    assert key not in timing_bench_choices()


def test_simulated_etf_still_rejected():
    """模拟 ETF 仍不可作择时对象（2026-11-13 起写死）。"""
    assert canonical_timing_key("smallFreeCap2kEtf") not in timing_bench_choices()


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"✓ {name}")
    print("全部通过")
