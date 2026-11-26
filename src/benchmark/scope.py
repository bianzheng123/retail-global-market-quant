# -*- coding: utf-8 -*-
"""benchmark.scope：**策略配置 → 需要的基准**（自建指数 key + 官方指数日线代码）。

为什么要独立成一层（2026-11-13）：

抓数计划有两个维度，其中「基准」既不是纯数据层知识（它要读 `strategy_timings.bench` /
`backtest.primary_benchmark` 这类策略字段），也不该由每条策略线各写一份（多因子与美股财报
会各说一套）。放在中立层 `benchmark/` 的好处：

  · 策略层（`equity_selection.*`）→ 中立层（`benchmark`）是**允许方向**，三条策略线互不引用；
  · 数据层 `data/` 只接收已算好的 `benches` / 指数代码，不向上 import；
  · 未知 key 在这里**硬失败**，不会静默建错指数（历史事故：策略用 smallcap500、只建了 smallFreeCapLiq，
    择时闸门按 `default_pos` 满仓，什么都不报）。

来源（按优先级去重）：
  1. `strategy_timings.items[*].bench`（择时闸门对象）；
  2. `backtest.primary_benchmark`（超额收益分母；空则按市场缺省
     `benchmark.registry.PRIMARY_BENCHMARK_DEFAULTS`）；
  3. `backtest.benchmark_pool`（回测对照列表）。

`*_etf` / `*Etf` 是自建指数的派生件（`build_benchmark` 一次建齐）→ 去掉后缀取 base key
（2026-11-19：键名改 camelCase 后 `smallFreeCapLiqEtf` 不再以 `_etf` 结尾，两种写法都要认）。
"""
from __future__ import annotations

from typing import Any, List, Mapping, Tuple

from benchmark import registry as bm


def _base_key(key: Any) -> str:
    """去掉模拟 ETF 后缀取自建指数 base key（`smallFreeCapLiqEtf` / `smallfreecapliq_etf` 都认）。"""
    text = str(key or "").strip()
    low = text.lower()
    if low.endswith("_etf"):
        return text[:-4]
    if low.endswith("etf"):
        return text[:-3]
    return text


def bench_scope_of(doc: Mapping[str, Any], *, market: str = "cn"
                   ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """配置 → `(自建指数 base keys, 官方指数日线 codes)`；未知 key 硬失败。"""
    raw: List[str] = []
    for item in ((doc.get("strategy_timings") or {}).get("items") or ()):
        if isinstance(item, Mapping) and item.get("enabled", True):
            raw.append(str(item.get("bench") or "").strip())
    backtest_cfg = doc.get("backtest") or {}
    pb = str(backtest_cfg.get("primary_benchmark") or "").strip()
    if not pb:
        pb = str(bm.PRIMARY_BENCHMARK_DEFAULTS.get(str(market or "").strip().lower()) or "")
    raw.append(pb)
    for b in (backtest_cfg.get("benchmark_pool") or ()):
        raw.append(str(b or "").strip())

    benches: List[str] = []
    codes: List[str] = []
    for key in dict.fromkeys(k for k in raw if k):
        base = _base_key(key)
        canonical = next((name for name in bm.BENCHMARK_POOLS if name.lower() == base.lower()), None)
        if canonical is not None:                           # 自建指数（含其模拟 ETF 派生件）
            if canonical not in benches:
                benches.append(canonical)
            continue
        if key in bm.INDEX_BENCHMARKS:                      # 官方指数
            for code_text in bm.INDEX_BENCHMARKS[key][0]:
                if str(code_text) and str(code_text) not in codes:
                    codes.append(str(code_text))
            continue
        raise SystemExit(
            f"[benchmark.scope] 未登记的基准 {key!r}（market={market}）。\n"
            f"  自建指数：{sorted(bm.BENCHMARK_POOLS)}\n"
            f"  官方指数：{sorted(bm.INDEX_BENCHMARKS)}\n"
            f"  修法：检查 strategy_timings.items[*].bench / backtest.primary_benchmark "
            f"/ backtest.benchmark_pool")
    return tuple(benches), tuple(codes)


__all__ = ["bench_scope_of"]
