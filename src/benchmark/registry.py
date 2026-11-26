# -*- coding: utf-8 -*-
"""benchmark.registry：对照基准的**装配层 + 派生表 + 查询接口**（2026-11-12 重构）。

📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: benchmark/registry.py

## 本模块不含任何指数定义

基准的 key / label / 候选代码 / 门槛 / 守卫阶梯 / ETF 持仓只数全部在
`config/benchmark/{official_index.yaml, custom/*.yaml}`；本模块只做三件事：

1. **装配**：`runtime.RUNTIME_POOL` + `custom.indexes.CUSTOM_INDEXES` + `official.indexes.OFFICIAL_INDEXES`
   → `INDEXES`（key → `Index`）；
2. **顺序与参与规则（2026-11-13 起写死，配置里没有开关字段）**：
   * `BENCHMARK_KEYS` = 自建段（文件名升序，文件内「指数 → 其 ETF」）+ 官方段（yaml 列表序），
     顺序固定（历史产物行序依赖它）；**不含 `pool`**——「当前池等权」已从对照列表下线，
     要看池自身收益请用对应的自建指数 key（如 `smallFreeCapLiq`，或实验侧 `stock_candidates.collection`）；
   * `TIMING_KEYS` = 官方段（yaml 列表序）+ 自建段（文件名升序），**模拟 ETF 一律不出现**；
   * 两者都可按实验市场过滤：`benchmark_choices(market)` / `timing_bench_choices(market)`，
     `market=None` 返回全量（模板枚举与 `fetch.py index-list` 清单用）。
3. **派生表与查询**：`INDEX_BENCHMARKS` / `TIMING_BENCHES` / `BENCHMARK_POOLS` /
   `PRIMARY_BENCHMARK_DEFAULTS` / `get` / `bench_*` / `resolve_primary_benchmark`。

`PRIMARY_BENCHMARK_DEFAULTS`（`backtest.primary_benchmark` 的按市场缺省 = **超额收益的分母**）：
A 股 `smallFreeCapLiqEtf`（与默认池同风格、更集中的可交易载体）；美股 `spx`（真实标普500 指数日线，
2026-11-12 起取代已删除的美股原语代理）；港股等**没有缺省** → YAML 必须显式写，不静默降级。

自检：`python test/benchmark/test_registry.py`（配置 ↔ 注册表集合/顺序/文案一致性）。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from benchmark.index import Index, IndexContext
from benchmark.official.index_instances import OFFICIAL_INDEXES
from benchmark.official.index_spec import load_specs as load_official_specs
from benchmark.runtime_pool import RUNTIME_POOL


def _cmd_text(*args: str) -> str:
    """命令行展示串（`python <args...>`）：只用于报错/说明文案，**不执行**。"""
    return "python " + " ".join(args)


# =========================================================================== #
# 一、装配（key → Index）
# =========================================================================== #
#: 全部基准实例（key → Index）
INDEXES: Dict[str, Index] = {
    RUNTIME_POOL.key: RUNTIME_POOL,
    **OFFICIAL_INDEXES,
}


def _check_unique() -> None:
    """三类装配结果不得有重复 key（配置写错时在导入期就报，别等到产物对不上）。"""
    seen = [RUNTIME_POOL.key, *OFFICIAL_INDEXES]
    dup = sorted({key_name for key_name in seen if seen.count(key_name) > 1})
    if dup:
        raise SystemExit(f"[benchmark] 基准 key 重复：{dup}")


_check_unique()


# =========================================================================== #
# 二、派生表（顺序即对外可选值顺序，历史产物依赖它）
# =========================================================================== #
def _official_keys() -> list:
    """官方段顺序：`official_index.yaml` 列表序（有配置即参与）。"""
    return [spec_item.key for spec_item in load_official_specs()]


#: `backtest.benchmark_pool` 的全部可选值（**不含 `pool`**），**顺序固定**（报告行序依赖它）：
#: 自建段（文件名升序，指数→其 ETF）+ 官方段（yaml 列表序）。
BENCHMARK_KEYS = tuple(_official_keys())

#: 全部「指数」（自建基础指数 + 官方指数）。**只有指数可作择时对象**——模拟 ETF 只进对照列表。
INDEX_KEYS = tuple(_official_keys())

#: `backtest.timing_bench`（择时对象）的可选值：官方段（yaml 列表序）+ 自建段（文件名升序），
#: **剔除全部模拟 ETF**。官方宽基含 OHLCV（全部择时因子可用）；自建指数只有 close
#: （日收益复利成净值），依赖 high/low/vol 的因子会在因子层当场报错并列出可用因子。
TIMING_KEYS = tuple(_official_keys())

#: 本仓库（港美股）可用的 OHLCV 择时对象：官方指数里 market 属本仓库的那些。
TIMING_OHLCV_KEYS = tuple(
    spec_item.key for spec_item in load_official_specs() if spec_item.market in ("us", "hk"))

#: 同 `TIMING_OHLCV_KEYS`（本仓库没有「自建指数只有 close」这一类，保留名字给调用方）。
TIMING_OHLCV_ALL = tuple(TIMING_OHLCV_KEYS)

#: 官方指数基准：key -> (指数日线代码元组, 中文名)。代码来自 yaml 的 `codes`（不是成分股）
INDEX_BENCHMARKS = {spec_item.key: (tuple(spec_item.codes), spec_item.label) for spec_item in load_official_specs()}

#: 择时基准的**官方子集**：key -> (候选 ts_code 元组, 中文名)。自建指数没有 ts_code 候选，
#: 它们的可选性由 `TIMING_KEYS` 表达。
TIMING_BENCHES = {key_name: INDEX_BENCHMARKS[key_name] for key_name in TIMING_OHLCV_KEYS}

#: 缺省择时基准（不写 / 空 / null 一律落到这里 = 2026-11-01 之前的历史行为）
TIMING_BENCH_DEFAULT = "hsi"

#: `backtest.primary_benchmark`（主要比较基准 = 超额收益的分母）的**按市场缺省值**。
#: A 股缺省 = `smallFreeCapLiqEtf`（小市值低流动ETF（模拟））：与 A 股默认池同一风格、更集中
#: （池内流通市值最小的 20 只），超额回答的是「池内选股 + 交易成本能否打过该风格的可交易载体」。
#: 美股缺省 = `spx`（真实标普500 指数日线；2026-11-12 起取代已删除的原语代理）。
#: 港股等**没有缺省**（None）→ YAML 必须显式写，不静默降级。
PRIMARY_BENCHMARK_DEFAULTS = {"us": "spx"}

#: 沪深300 基准候选（Fama Rm 侧历史顺序，与 `official_index.yaml::hs300.codes`
#: 的「按序探测」顺序**不同**，勿统一）。
BENCH_INDEX_CANDIDATES = ("000300.SH", "399300.SZ")

#: 基准池文件登记（kind=benchmark：只作对比曲线，不参与选股、不每日刷新）。
#: 字段名与迁移前**逐字一致**（下游脚本按字段名取值）。只登记**基础池文件**：
#: 各自的 `*_etf` 持仓文件是它的派生件（同一命令一次建齐、抓数并集只取自指数）。
BENCHMARK_POOLS: dict = {}



# =========================================================================== #
# 三、查询接口（调用方只用这几个，不直接摸 INDEXES）
# =========================================================================== #
def get(key: Any) -> Optional[Index]:
    """按 key 取基准实例；未知 key 返回 None（调用方自己决定报错文案）。"""
    key_name = str(key).strip()
    return INDEXES.get(key_name) or INDEXES.get(key_name.upper()) or INDEXES.get(key_name.lower())


def _market_of(key: Any) -> str:
    """某个 key 实例的市场（`cn` / `us`；未知 key 返回空串）。"""
    index_pos = get(key)
    return str(getattr(index_pos, "market", "") or "").strip().lower() if index_pos is not None else ""


def _filter_market(keys: Any, market: Any) -> tuple:
    """按实验市场过滤可选值：`market` 空 = 全量（模板枚举 / 清单展示用）。"""
    mkt = str(market or "").strip().lower()
    if not mkt:
        return tuple(keys)
    return tuple(key_name for key_name in keys if _market_of(key_name) == mkt)


def benchmark_keys(market: Any=None) -> tuple:
    """`backtest.benchmark_pool` 的可选值（`market` 给定则只留该市场的指数，顺序固定）。"""
    return _filter_market(BENCHMARK_KEYS, market)


def benchmark_choices(market: Any=None) -> tuple:
    """同 `benchmark_keys(market)`（旧 `benchmark.benchmark_choices()` 的等价物）。"""
    return benchmark_keys(market)


def benchmark_label(key: str) -> str:
    """基准展示名；未知 key 原样返回（旧行为）。"""
    index_pos = get(key)
    return index_pos.label if index_pos is not None else str(key)


def benchmark_description(key: str) -> str:
    """基准的**构造口径人话**（报告「§1 口径与边界 → 基准构造口径」原样注入）。

    只对自建指数 / 模拟 ETF 有内容：文本真身是 `config/benchmark/custom/<名>.yaml::description`，
    经 `custom/rules.py` 的规则字典透传到 `Index.description`（本函数只做查表，不组装文案）。
    官方指数没有自定义口径 → 返回空串；未知 key 也返回空串（调用方按「官方/外部基准」展示）。
    """
    index_pos = get(key)
    return str(getattr(index_pos, "description", "") or "") if index_pos is not None else ""


def primary_benchmark_default(market: Any=None) -> Optional[str]:
    """按市场取「主要比较基准」缺省 key；该市场没有缺省时返回 None（调用方要求显式配置）。"""
    return PRIMARY_BENCHMARK_DEFAULTS.get(str(market or "").strip().lower())


def resolve_primary_benchmark(key: Any=None, market: Any=None) -> str:
    """解析 `backtest.primary_benchmark`：空 / null → 按市场缺省；非法 key 直接报错。

    超额收益必须有分母，因此**不做「解析不到就不出表」的静默降级**：该市场没有缺省、
    或写的 key 不在**该市场的** `benchmark_choices(market)` 内（含已下线的 `pool`）时，
    一律 `SystemExit` 并列出可选值与市场缺省。
    返回注册表里的**规范 key**（大小写按注册表，如 `spx`）。
    """
    raw = "" if key is None else str(key).strip()
    key_name = raw if raw.lower() not in ("", "none", "null") else ""
    default = primary_benchmark_default(market)
    allowed = benchmark_choices(market)
    if not key_name:
        if not default:
            raise SystemExit(
                f"[index] market={market!r} 没有缺省的「主要比较基准」"
                f"（有缺省的市场：{PRIMARY_BENCHMARK_DEFAULTS}）；"
                f"请在 train.yaml 的 backtest.primary_benchmark 显式指定，"
                f"可选 {list(allowed)}")
        key_name = default
    index_pos = get(key_name)
    if index_pos is None or index_pos.key not in allowed:
        raise SystemExit(
            f"[index] backtest.primary_benchmark={key_name!r} 不可用"
            f"（可选 {list(allowed)}；market={market!r} 的缺省是 {default!r}）。"
            f"注意：`pool`（当前池等权）已于 2026-11-13 从对照基准下线，"
            f"要看池自身收益请用对应的自建指数 key")
    return index_pos.key


def _require(key: Any, what: str) -> Index:
    index_pos = get(key) if key not in (None, "") else INDEXES[TIMING_BENCH_DEFAULT]
    if index_pos is None:
        raise SystemExit(f"[index] 未知{what} key={key!r}（可选 {list(BENCHMARK_KEYS)}）")
    return index_pos


def bench_close(trade_days: Any=None, key: Any=None, *, strict: bool = True,
                allow_fetch: Optional[bool] = None) -> Any:
    """官方指数收盘价 `(Series, code)` 的便捷入口（缺省 hs300；择时链路最常用）。"""
    return _require(key, "基准").close(trade_days, strict=strict, allow_fetch=allow_fetch)


def bench_returns(trade_days: Any, start: Any, key: Any=None, ctx: Optional[IndexContext] = None, *,
                  strict: bool = True, allow_fetch: Optional[bool] = None) -> dict:
    """任意基准日收益的便捷入口（缺省 hs300）。"""
    return _require(key, "基准").returns(trade_days, start, ctx,
                                         strict=strict, allow_fetch=allow_fetch)


def bench_frames(trade_days: Any=None, key: Any=None, ctx: Optional[IndexContext] = None, *,
                 strict: bool = True, allow_fetch: Optional[bool] = None) -> Any:
    """择时因子的**量价宽表**便捷入口（缺省 hs300）。

    官方宽基 → OHLCV；自建指数 → close-only（需 `ctx = IndexContext(pools=…, ret_panel=…)`）。
    逐项口径见 `Index.frames()`（本函数只是「key → 实例 → frames」的一跳）。
    """
    index_pos = get(key) if key not in (None, "") else INDEXES[TIMING_BENCH_DEFAULT]
    if index_pos is None:
        raise SystemExit(
            f"[index] 未知择时对象 key={key!r}（可选 {list(TIMING_KEYS)}）")
    return index_pos.frames(trade_days, strict=strict, allow_fetch=allow_fetch, ctx=ctx)


def timing_bench_choices(market: Any=None) -> tuple:
    """`backtest.timing_bench`（择时对象）的可选值：只有指数、模拟 ETF 不出现（`market` 可过滤）。"""
    return _filter_market(TIMING_KEYS, market)


def canonical_timing_key(key: Any, market: Any=None) -> str:
    """把择时对象键归一到注册表**规范键**（大小写不敏感；未知值原样返回）。

    为什么需要：注册表键是 camelCase（`smallFreeCapLiq` / `smallCap500` / `smallFreeCap1k`），
    调用方若先 `.lower()` 再比白名单，会得到 `smallfreecapliq` 而永远失配（2026-11-19 线上
    「未知择时对象 bench='smallFreeCapLiq'」即此因）。空值 → `TIMING_BENCH_DEFAULT`。
    """
    raw = str(key).strip() if key not in (None, "") else TIMING_BENCH_DEFAULT
    for name in timing_bench_choices(market):
        if name.lower() == raw.lower():
            return name
    return raw


def timing_bench_label(key: Any) -> str:
    """择时基准展示名；未知 key 原样返回。"""
    index_pos = get(key)
    return index_pos.label if index_pos is not None else str(key)


__all__ = [
    "BENCHMARK_KEYS", "BENCHMARK_POOLS", "BENCH_INDEX_CANDIDATES", "INDEXES",
    "INDEX_BENCHMARKS", "INDEX_KEYS", "PRIMARY_BENCHMARK_DEFAULTS",
    "TIMING_BENCHES", "TIMING_BENCH_DEFAULT",
    "TIMING_KEYS", "TIMING_OHLCV_KEYS", "TIMING_OHLCV_ALL",
    "bench_close", "bench_frames", "bench_returns",
    "benchmark_choices", "benchmark_description", "benchmark_keys", "benchmark_label", "get",
    "primary_benchmark_default", "resolve_primary_benchmark",
    "canonical_timing_key", "timing_bench_choices", "timing_bench_label",
]
