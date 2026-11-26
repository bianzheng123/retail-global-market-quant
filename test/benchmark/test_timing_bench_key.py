# -*- coding: utf-8 -*-
"""择时对象 / 基准键的**大小写归一**自检（2026-11-19 线上红回归）。

背景：池/指数键 2026-11-19 起统一为 camelCase（`smallFreeCapLiq` / `smallCap500`）。两处旧代码
先 `.lower()` 再比白名单，导致：
  · `[live] 未知择时对象 bench='smallFreeCapLiq'`（线上每日推理必失败）；
  · `[backtest] 未知择时对象 timing_bench=…`（训练端同病）；
  · `[benchmark.scope] 未登记的基准 'smallFreeCapLiqEtf'`（只认 `_etf` 后缀，不认 `Etf`）。

跑法：`python test/benchmark/test_timing_bench_key.py`（目录下不放 `__init__.py`，按脚本直跑）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from benchmark import canonical_timing_key, timing_bench_choices  # noqa: E402
from benchmark.scope import bench_scope_of  # noqa: E402


def test_camelcase_timing_keys_survive_normalization():
    """camelCase 注册表键必须原样通过（不能被 lower() 打散）。"""
    choices = timing_bench_choices("cn")
    camel = [name for name in choices if any(ch.isupper() for ch in name)]
    assert camel, "A 股择时可选值里应存在 camelCase 自建指数键"
    for name in camel:
        assert canonical_timing_key(name, "cn") == name


def test_timing_key_case_insensitive_input():
    """用户写全小写 / 全大写也要能解析到规范键。"""
    assert canonical_timing_key("smallfreecapliq", "cn") == "smallFreeCapLiq"
    assert canonical_timing_key("SMALLFREECAPLIQ", "cn") == "smallFreeCapLiq"
    assert canonical_timing_key(" smallFreeCap1k ", "cn") == "smallFreeCap1k"


def test_timing_key_default_and_unknown():
    """空值落缺省 hs300；未知值原样返回（由调用方报错并列出可选项）。"""
    assert canonical_timing_key(None, "cn") == "hs300"
    assert canonical_timing_key("", "cn") == "hs300"
    assert canonical_timing_key("not-a-bench", "cn") == "not-a-bench"


def test_timing_choices_exclude_simulated_etf():
    """模拟 ETF 不可作择时对象（2026-11-13 起写死）。"""
    choices = timing_bench_choices("cn")
    assert not [name for name in choices if name.lower().endswith("etf")]


def test_scope_accepts_camelcase_etf_benchmark():
    """`primary_benchmark: smallFreeCapLiqEtf` 要归到自建指数 base key（旧代码只认 `_etf`）。"""
    doc = {
        "strategy_timings": {"items": [{"bench": "smallFreeCapLiq"}]},
        "backtest": {
            "primary_benchmark": "smallFreeCapLiqEtf",
            "benchmark_pool": ["smallFreeCapLiqEtf", "hs300"],
        },
    }
    benches, codes = bench_scope_of(doc, market="cn")
    assert benches == ("smallFreeCapLiq",)
    assert "000300.SH" in codes or "399300.SZ" in codes


def test_scope_accepts_snake_case_etf_benchmark():
    """旧写法 `*_etf` 仍要认（配置里可能存在历史键）。"""
    benches, _codes = bench_scope_of(
        {"strategy_timings": {"items": []}, "backtest": {"primary_benchmark": "smallcap_etf"}},
        market="cn")
    assert benches == ("smallCap",)


def test_scope_default_primary_benchmark_resolves():
    """不写 primary_benchmark 时按市场缺省（A 股 smallFreeCapLiqEtf）也要解析成功。"""
    benches, _codes = bench_scope_of({"strategy_timings": {"items": []}, "backtest": {}}, market="cn")
    assert benches == ("smallFreeCapLiq",)


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"✓ {name}")
    print("全部通过")
