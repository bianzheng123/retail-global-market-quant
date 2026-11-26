# -*- coding: utf-8 -*-
"""对照基准注册表自检（`src/benchmark/registry.py` 的 `Index` 注册与数值口径）。

跑法：`python test/benchmark/test_registry.py`（本目录不放 `__init__.py`——根级 `test` 会与
标准库的 `test` 包同名，一律按脚本直跑，不用 `python -m test.x`）。

> 2026-11-02 从 `src/benchmark/registry.py` 迁移至此：`src/` 不再保留任何自检代码，
> 自检一律是 `test/` 下的可直跑脚本（`python test/run_all.py` 会自动收集本文件）。

覆盖：
  1. 注册表顺序 / 中文名 / 择时基准 / 池文件登记一致性（纯静态）
  1b. 主要比较基准（`backtest.primary_benchmark` 的分母口径）：按市场缺省 + 显式覆盖 + 报错路径
  2. 单类合规：`benchmark.index` 只有 `Index` + `IndexContext`，没有抽象基类
  3. 官方指数实盘探测（本机应能读到沪深300；缺文件时跳过不失败）
  4. 池等权：向量化实现 vs 旧逐日循环（真实面板 + 真实池），并核模拟 ETF 扣成本方向
  4b. `smallFreeCapLiqEtf` 的**持仓文件**口径（⊆ 指数成分 / 规模 = top_n / 与指数不是同一份文件）
  5. 模拟 ETF 口径（合成数据可手工验算）+ 边界用例
  6. 美股原语：成员表覆盖度 + 等权数值 + coverage 透传
"""
import inspect
import os
import sys
import time

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

import benchmark.index as core_mod  # noqa: E402
from data.store import paths as data_config  # noqa: E402
from benchmark.returns import (  # noqa: E402
    ETF_SIDE_COST, _equal_weight_reference, close_to_close, equal_weight_pool_etf_returns,
    equal_weight_pool_returns, week_last_flags,
)
from benchmark.custom.rules import (  # noqa: E402
    ETF_RULES, SMALLFREECAPLIQ_ETF_RULE, SMALLCAP500_ETF_RULE, SMALLCAP_ETF_RULE,
)
from benchmark.registry import (  # noqa: E402
    BENCH_INDEX_CANDIDATES, BENCHMARK_POOLS, INDEXES, PRIMARY_BENCHMARK_DEFAULTS,
    TIMING_BENCHES, TIMING_BENCH_DEFAULT, TIMING_OHLCV_ALL, TIMING_OHLCV_KEYS,
    benchmark_choices, benchmark_label, primary_benchmark_default,
    resolve_primary_benchmark, timing_bench_choices,
)

_LABELS = {
    # 2026-11-18 追加：自由流通小市值 500 / 1000 / 2000（流通市值排名型，2010 起；ETF 持仓 30 只）
    "smallFreeCap1k": "自由流通小市值1000指数",
    "smallFreeCap1kEtf": "自由流通小市值1000ETF（模拟）",
    "smallFreeCap2k": "自由流通小市值2000指数",
    "smallFreeCap2kEtf": "自由流通小市值2000ETF（模拟）",
    "smallFreeCap500": "自由流通小市值500指数",
    "smallFreeCap500Etf": "自由流通小市值500ETF（模拟）",
    "smallFreeCapLiq": "小市值低流动指数",
    "smallFreeCapLiqEtf": "小市值低流动ETF（模拟）",
    "smallCap": "小市值指数",
    "smallCapEtf": "小市值ETF（模拟）",
    "smallCap500": "小市值500指数",
    "smallCap500Etf": "小市值500ETF（模拟）",
    "hs300": "沪深300",
    "zz500": "中证500",
    "zz1000": "中证1000",
    "zz2000": "中证2000",
    "spx": "标普500指数",
    # 2026-11-18 追加：港 A 九档指数择时的载体
    "sz50": "上证50",
    "cyb": "创业板指",
    "kc50": "科创50",
    "hsi": "恒生指数",
    "hstech": "恒生科技",
}


def _find_ret_panel() -> str:
    """定位真实收益面板（自检用；不 import 因子层，直接在 FACTORS_DIR 下找）。"""
    import glob
    hits = sorted(glob.glob(os.path.join(data_config.FACTORS_DIR, "*", "ret_panel.parquet")))
    for p in hits:
        if f"{os.sep}_shared{os.sep}" in p:
            return p
    return hits[0] if hits else ""


def check_registry(errs: list) -> None:
    # 2026-11-13 起参与规则写死：对照列表 = config 指数清单（自建段 → 官方段），`pool` 已下线
    expect = ("smallCap", "smallCapEtf", "smallCap500", "smallCap500Etf",
              "smallFreeCap1k", "smallFreeCap1kEtf", "smallFreeCap2k", "smallFreeCap2kEtf",
              "smallFreeCap500", "smallFreeCap500Etf",
              "smallFreeCapLiq", "smallFreeCapLiqEtf",
              "hs300", "zz500", "zz1000", "zz2000", "spx",
              "sz50", "cyb", "kc50", "hsi", "hstech")
    if benchmark_choices() != expect:
        errs.append(f"benchmark_choices 顺序变了：{benchmark_choices()} != {expect}")
    got = {k: benchmark_label(k) for k in expect}
    if got != _LABELS:
        errs.append(f"benchmark_label 文案变了：{got} != {_LABELS}")
    if benchmark_label("unknown_x") != "unknown_x":
        errs.append("benchmark_label 未知 key 应原样返回")
    # 择时对象 = 官方段（yaml 列表序）+ 自建段（文件名序），**模拟 ETF 一律不出现**
    _timing_expect = ("hs300", "zz500", "zz1000", "zz2000", "spx", "sz50", "cyb", "kc50",
                      "hsi", "hstech", "smallCap", "smallCap500", "smallFreeCap1k",
                      "smallFreeCap2k", "smallFreeCap500", "smallFreeCapLiq")
    if TIMING_BENCH_DEFAULT != "hs300" or timing_bench_choices() != _timing_expect:
        errs.append(f"择时基准登记变了：{timing_bench_choices()} default={TIMING_BENCH_DEFAULT}")
    # A 股组合择时只认 cn 官方宽基（自建指数没有量价表；spx/hsi/hstech 属别市场，不进这条链路）
    if TIMING_OHLCV_KEYS != ("hs300", "zz500", "zz1000", "zz2000", "sz50", "cyb", "kc50"):
        errs.append(f"TIMING_OHLCV_KEYS 变了：{TIMING_OHLCV_KEYS}")
    if set(TIMING_BENCHES) != set(TIMING_OHLCV_KEYS):
        errs.append(f"TIMING_BENCHES 应只含官方宽基：{sorted(TIMING_BENCHES)}")
    # 带 OHLCV 的择时对象全集 = cn 官方宽基 + 非 cn 官方（spx / hsi / hstech）
    if TIMING_OHLCV_ALL != TIMING_OHLCV_KEYS + ("spx", "hsi", "hstech"):
        errs.append(f"TIMING_OHLCV_ALL 变了：{TIMING_OHLCV_ALL}")
    # 港股两条：official_parquet + HK_INDEX_DIR；且**不得**渗进 A 股 TIMING_OHLCV_KEYS
    for _hk_key in ("hsi", "hstech"):
        _idx = INDEXES.get(_hk_key)
        if _idx is None:
            errs.append(f"注册表缺 {_hk_key}（港股指数）")
            continue
        if _idx.market != "hk" or _idx.source.path_const != "HK_INDEX_DIR":
            errs.append(f"{_hk_key} 数据源不对：{_idx.market} / {_idx.source.path_const}")
        if _idx.source.kind != "official_parquet":
            errs.append(f"{_hk_key} kind 应为 official_parquet：{_idx.source.kind}")
        if _hk_key in TIMING_OHLCV_KEYS:
            errs.append(f"{_hk_key} 不应进 A 股 TIMING_OHLCV_KEYS（会把港股渗进 A 股组合择时）")
    if PRIMARY_BENCHMARK_DEFAULTS.get("hk") is not None:
        errs.append("港股不应有 primary_benchmark 缺省（必须显式写）")
    # 港股实验的可选值只看得到港股：市场过滤必须真的生效
    if benchmark_choices("hk") != ("hsi", "hstech"):
        errs.append(f"benchmark_choices('hk') 不对：{benchmark_choices('hk')}")
    if benchmark_choices("cn") != ("smallCap", "smallCapEtf", "smallCap500", "smallCap500Etf",
                                   "smallFreeCap1k", "smallFreeCap1kEtf",
                                   "smallFreeCap2k", "smallFreeCap2kEtf",
                                   "smallFreeCap500", "smallFreeCap500Etf",
                                   "smallFreeCapLiq", "smallFreeCapLiqEtf",
                                   "hs300", "zz500",
                                   "zz1000", "zz2000", "sz50", "cyb", "kc50"):
        errs.append(f"benchmark_choices('cn') 渗进了别的市场：{benchmark_choices('cn')}")
    # spx：真实指数日线，复用 official_parquet 读取链路（→ frames() 直接给 OHLCV）
    _spx = INDEXES.get("spx")
    if _spx is None:
        errs.append("注册表缺 spx（美股指数）")
    else:
        if _spx.source.kind != "official_parquet" or _spx.source.path_const != "US_INDEX_DIR":
            errs.append(f"spx 数据源不对：{_spx.source.kind} / {_spx.source.path_const}")
        if _spx.source.candidates != ("spx",):
            errs.append(f"spx 候选键不对：{_spx.source.candidates}")
        if _spx.market != "us" or _spx.label != "标普500指数":
            errs.append(f"spx 市场/文案不对：{_spx.market} / {_spx.label}")
        if PRIMARY_BENCHMARK_DEFAULTS.get("us") != "spx":
            errs.append("美股主基准缺省必须是 spx（真实标普500 指数；原语代理已于 2026-11-12 删除）")
    if BENCH_INDEX_CANDIDATES != ("000300.SH", "399300.SZ"):
        errs.append(f"BENCH_INDEX_CANDIDATES 变了：{BENCH_INDEX_CANDIDATES}")
    if INDEXES["hs300"].source.candidates != ("399300.SZ", "000300.SH"):
        errs.append(f"hs300 候选顺序变了：{INDEXES['hs300'].source.candidates}")
    if set(BENCHMARK_POOLS) != {"smallFreeCap1k", "smallFreeCap2k", "smallFreeCap500",
                                "smallFreeCapLiq", "smallCap", "smallCap500"}:
        errs.append(f"BENCHMARK_POOLS 键变了：{sorted(BENCHMARK_POOLS)}")
    # ETF 持仓是基础池的派生件：登记自己的 path_const，不能与指数共用同一个文件
    for base, etf_key, const in (("smallFreeCap1k", "smallFreeCap1kEtf", "SMALLFREECAP1K_ETF_POOLS"),
                                 ("smallFreeCap2k", "smallFreeCap2kEtf", "SMALLFREECAP2K_ETF_POOLS"),
                                 ("smallFreeCap500", "smallFreeCap500Etf", "SMALLFREECAP500_ETF_POOLS"),
                                 ("smallFreeCapLiq", "smallFreeCapLiqEtf", "SMALLFREECAPLIQ_ETF_POOLS"),
                                 ("smallCap", "smallCapEtf", "SMALLCAP_ETF_POOLS"),
                                 ("smallCap500", "smallCap500Etf", "SMALLCAP500_ETF_POOLS")):
        if INDEXES[etf_key].source.path_const != const:
            errs.append(f"{etf_key} 的持仓路径常量不是 {const}："
                        f"{INDEXES[etf_key].source.path_const}")
        if os.path.normpath(INDEXES[etf_key].path()) == os.path.normpath(INDEXES[base].path()):
            errs.append(f"{etf_key} 与 {base} 指向同一个池文件（ETF 必须用自己的持仓口径建）")
    for k, meta in BENCHMARK_POOLS.items():
        idx = INDEXES[k]
        if os.path.normpath(meta["path"]) != os.path.normpath(idx.path()):
            errs.append(f"{k} 池文件路径不一致：{meta['path']} != {idx.path()}")
        if meta["label"] != idx.label:
            errs.append(f"{k} label 不一致：{meta['label']} != {idx.label}")
    # 单类合规：全包只有 Index 一个类，且没有 abc 基类
    classes = [n for n, o in vars(core_mod).items()
               if inspect.isclass(o) and o.__module__ == core_mod.__name__]
    if sorted(classes) != ["Index", "IndexContext"]:
        errs.append(f"benchmark.index 的类集合变了：{classes}")
    if any(getattr(v, "__abstractmethods__", None) for v in (INDEXES["pool"].__class__,)):
        errs.append("Index 不应是抽象基类")

    # ---- 2026-11-13 官方指数配置精简：yaml 只剩 key/label/market/codes ----------------
    from benchmark.official.index_spec import MARKET_DATA, NOTES, _spec_of
    # ① 旧键写回必须报「未知键」（candidates 已改名 codes；其余由 market 派生）
    for bad_key in ("candidates", "path_const", "path_template", "interface",
                    "note", "fetch_cmd"):
        payload = {"key": "hs300", "label": "x", "market": "cn",
                   "codes": ["399300.SZ"], bad_key: "bogus"}
        try:
            _spec_of(payload, 0)
        except SystemExit as e:
            if "未知键" not in str(e):
                errs.append(f"官方 yaml 旧键 {bad_key} 的报错文案未说明「未知键」：{e}")
        else:
            errs.append(f"官方 yaml 旧键 {bad_key} 应报「未知键」，但被接受了")
    # ② codes 缺失 / 空 / market 未支持 → 快速失败
    for payload, why in (
        ({"key": "x", "label": "x", "market": "cn"}, "缺 codes"),
        ({"key": "x", "label": "x", "market": "cn", "codes": []}, "codes 为空"),
        ({"key": "x", "label": "x", "market": "jp", "codes": ["a"]}, "未知 market"),
    ):
        try:
            _spec_of(payload, 0)
        except SystemExit:
            continue
        errs.append(f"官方 yaml {why} 应报错退出")
    # ③ 数据契约必须与 MARKET_DATA 逐字一致（防「改常量忘改派生」两处漂移）
    for key, mkt in (("hs300", "cn"), ("spx", "us")):
        src, exp = INDEXES[key].source, MARKET_DATA[mkt]
        if (src.path_const, src.path_template) != (exp["path_const"], exp["path_template"]):
            errs.append(f"{key} 的路径派生与 MARKET_DATA[{mkt!r}] 不一致："
                        f"{src.path_const}/{src.path_template}")
        if src.interface != exp["interface"]:
            errs.append(f"{key} 的 interface 派生与 MARKET_DATA[{mkt!r}] 不一致")
        want_cmd = exp["fetch_cmd"].format(code=src.candidates[0])
        if src.fetch_cmd != want_cmd:
            errs.append(f"{key} 的 fetch_cmd 派生与 MARKET_DATA[{mkt!r}] 不一致：{src.fetch_cmd}")
        if not src.note:
            errs.append(f"{key} 的 note 为空（报告与报错文案依赖它）")
    if NOTES.get("hs300") != INDEXES["hs300"].source.note:
        errs.append("hs300 的 note 应取自 NOTES（原文搬自 yaml）")


def check_primary_benchmark(errs: list) -> None:
    """主要比较基准（超额收益分母）：按市场缺省 + 显式覆盖 + 报错路径。"""
    if PRIMARY_BENCHMARK_DEFAULTS != {"cn": "smallFreeCapLiqEtf", "us": "spx"}:
        errs.append(f"PRIMARY_BENCHMARK_DEFAULTS 变了：{PRIMARY_BENCHMARK_DEFAULTS}")
    for market, want in (("cn", "smallFreeCapLiqEtf"), ("us", "spx")):
        if primary_benchmark_default(market) != want:
            errs.append(f"{market} 的主基准缺省不是 {want}：{primary_benchmark_default(market)}")
        if resolve_primary_benchmark(None, market) != want:
            errs.append(f"{market} 空配置未落到缺省 {want}")
        if resolve_primary_benchmark("", market) != want:
            errs.append(f"{market} 空串未落到缺省 {want}")
    if primary_benchmark_default("hk") is not None:
        errs.append(f"港股不应有主基准缺省：{primary_benchmark_default('hk')}")
    # 显式写值优先于市场缺省（含大小写归一）
    if resolve_primary_benchmark("hs300", "cn") != "hs300":
        errs.append("显式 primary_benchmark=hs300 未生效")
    if resolve_primary_benchmark("SPX", "us") != "spx":
        errs.append("primary_benchmark 大小写未归一到注册表 key（美股 spx）")
    # 快速失败路径：未知 key / 该市场无缺省 / 已下线的 `pool` / 跨市场指数（A 股实验选 spx）
    for args in (("zz9000", "cn"), (None, "hk"), ("pool", "cn"), ("spx", "cn")):
        try:
            resolve_primary_benchmark(*args)
        except SystemExit:
            continue
        errs.append(f"resolve_primary_benchmark{args} 应报错退出")


def check_official_data(errs: list) -> None:
    """官方指数：本机应能探测到沪深300 的深交所镜像（缺文件时不失败，只提示）。"""
    idx = INDEXES["hs300"]
    close, code = idx.close(allow_fetch=False, strict=False)
    if close is None:
        print(f"  · 跳过官方指数实测：{idx.path()} 不在盘（{idx.data_hint().splitlines()[0]}）")
        return
    if code not in idx.source.candidates:
        errs.append(f"hs300 探测到的代码不在候选里：{code}")
    if len(close) < 1000:
        errs.append(f"hs300 日线过短：{len(close)} 行")
    rets = idx.returns(list(close.index), str(close.index[0]), allow_fetch=False, strict=False)
    if len(rets) != len(close):
        errs.append(f"hs300 returns 长度 {len(rets)} != 交易日 {len(close)}")
    print(f"  · 官方指数 OK：{code} {len(close)} 行，"
          f"{close.index[0]}~{close.index[-1]}")


def check_equal_weight(errs: list) -> None:
    """池等权：向量化 vs 旧逐日循环（真实面板 + 真实池文件），逐日比对并计耗时。"""
    panel_path = _find_ret_panel()
    if not panel_path:
        print("  · 跳过等权实测：未找到 data/cache/factors/*/ret_panel.parquet")
        return
    ret_panel = pd.read_parquet(panel_path)
    days = [str(d) for d in ret_panel.index]
    start = days[0]
    for key in ("smallFreeCapLiq",):
        pools = INDEXES[key].members(allow_fetch=False, strict=False)
        if not pools:
            print(f"  · 跳过 {key}：池文件缺失（先跑 python scripts/fetch.py build --benchmark smallFreeCapLiq）")
            continue
        t0 = time.time()
        ref = _equal_weight_reference(pools, ret_panel, days, start)
        t1 = time.time()
        got = equal_weight_pool_returns(pools, ret_panel, days, start)
        t2 = time.time()
        if set(ref) != set(got):
            errs.append(f"{key} 日期集合不一致：{len(ref)} != {len(got)}")
            continue
        diff = max((abs(ref[t] - got[t]) for t in ref), default=0.0)
        if diff > 1e-12:
            errs.append(f"{key} 等权数值不一致：max|Δ|={diff:.3e}")
        print(f"  · 池等权 {key}：{len(ref)} 天，max|Δ|={diff:.1e}，"
              f"旧 {t1 - t0:.2f}s → 新 {t2 - t1:.3f}s")
        # 模拟 ETF 的**计算函数**（喂指数池，只验证「同名单 + 周频 + 成本」的方向）：
        # 成本后复利净值必须不高于零成本的日频指数。
        t3 = time.time()
        etf = equal_weight_pool_etf_returns(pools, ret_panel, days, start)
        t4 = time.time()
        if set(etf) != set(got):
            errs.append(f"{key}_etf 日期集合不一致：{len(etf)} != {len(got)}")
        else:
            nav_i = nav_e = 1.0
            for t in sorted(got):
                nav_i *= 1.0 + got[t]
                nav_e *= 1.0 + etf[t]
            if nav_e > nav_i * (1 + 1e-9):
                errs.append(f"{key}_etf 扣成本后净值反而更高：{nav_e:.6f} > {nav_i:.6f}")
            print(f"  · ETF 计算函数（喂指数池）：{len(etf)} 天，"
                  f"净值 {nav_e:.3f} vs 指数 {nav_i:.3f}，耗时 {t4 - t3:.2f}s")
    check_etf_members(errs)


def _check_one_etf(errs: list, base_key: str, etf_key: str) -> None:
    """单条模拟 ETF 的持仓文件口径（`smallFreeCapLiqEtf` / `smallCapEtf` 共用）。

    · 持仓只在**周最后交易日**换（其余交易日沿用上一次名单）；
    · 调仓日的持仓 ⊆ 当日指数成分（ETF 只能在指数成分内选股），且指数成分足够多时恰为 `top_n` 只；
    · 与指数 **不是**同一份池文件（旧口径 = 同成分只换调仓频率，必须已下线）。

    注意：**非调仓日不要求 ⊆ 当日指数成分**——持有个股可能在周内涨出池子（市值/成交额越界）或
    被 ST，ETF 合约口径是「持有到下次调仓」，这正是它与指数的差别来源之一。
    """
    try:
        base = INDEXES[base_key].members(allow_fetch=False, strict=False)
        etf = INDEXES[etf_key].members(allow_fetch=False, strict=False)
    except SystemExit as e:
        errs.append(f"读取 {etf_key} 持仓失败：{e}")
        return
    if not etf:
        print(f"  · 跳过 {etf_key} 持仓实测：{INDEXES[etf_key].path()} 不存在"
              f"（先跑 python scripts/fetch.py build --benchmark {base_key}）")
        return
    if os.path.normpath(INDEXES[etf_key].path()) == os.path.normpath(INDEXES[base_key].path()):
        errs.append(f"{etf_key} 与指数指向同一个池文件（旧口径：同成分只换调仓频率）")
    top_n = int((INDEXES[etf_key].compute.etf_params or {}).get("top_n") or 0)
    days = sorted(etf)
    flags = week_last_flags(days)
    flags[0] = True
    held_then, bad_hold, bad_sub, bad_size = None, [], [], []
    for d, f in zip(days, flags):
        if not f:
            if etf[d] != held_then:                  # 非调仓日必须沿用上一次名单
                bad_hold.append(d)
            continue
        base_names = set(base.get(d) or ())
        if base_names and not set(etf[d]) <= base_names:
            bad_sub.append(d)
        if len(base_names) >= top_n and len(etf[d]) != top_n:
            bad_size.append(d)
        held_then = etf[d]
    if bad_hold:
        errs.append(f"{etf_key} 在非调仓日换了名单：{len(bad_hold)} 天（例 {bad_hold[:2]}）")
    if bad_sub:
        errs.append(f"{etf_key} 调仓日持仓不在当日指数成分内：{len(bad_sub)} 天（例 {bad_sub[:2]}）")
    if bad_size:
        errs.append(f"{etf_key} 调仓日持仓只数 != top_n={top_n}：{len(bad_size)} 天（例 {bad_size[:2]}）")
    sizes = [len(v) for v in etf.values()]
    print(f"  · {etf_key} 持仓 OK：{len(etf)} 期 × {min(sizes)}~{max(sizes)} 只（top_n={top_n}），"
          f"仅在周最后交易日换名单")


def check_etf_members(errs: list) -> None:
    """六条模拟 ETF（3 条 smallFreeCap + smallFreeCapLiq / smallCap / smallCap500）的持仓文件口径。"""
    for base_key, etf_key in (("smallFreeCap1k", "smallFreeCap1kEtf"),
                              ("smallFreeCap2k", "smallFreeCap2kEtf"),
                              ("smallFreeCap500", "smallFreeCap500Etf"),
                              ("smallFreeCapLiq", "smallFreeCapLiqEtf"), ("smallCap", "smallCapEtf"),
                              ("smallCap500", "smallCap500Etf")):
        _check_one_etf(errs, base_key, etf_key)
    # 边界用例：缺列 / 全 NaN / 空池 / 面板缺行（回退参考实现）
    panel = pd.DataFrame({"A": [0.1, 0.2, float("nan")], "B": [0.05, -0.01, 0.03]},
                         index=["1", "2", "3"])
    cases = [
        ({"1": ["A", "B"], "2": ["A"], "3": []}, "1"),
        ({"1": ["A", "ZZZ"], "2": ["A", "B"], "3": ["B"]}, "2"),
        ({"3": ["A"]}, "1"),
    ]
    for pools, start_c in cases:
        r = _equal_weight_reference(pools, panel, list(panel.index), start_c)
        g = equal_weight_pool_returns(pools, panel, list(panel.index), start_c)
        if r != g:
            errs.append(f"边界用例不一致 pools={pools} start={start_c}：{r} != {g}")


def check_etf_rules(errs: list) -> None:
    """模拟 ETF 的口径自检（合成数据，可手工验算）：周调仓日 / 首日不计成本 / 成本方向。

    数据：A 每日 +10%、B 每日 0%，池恒为 {A, B}（等权 50/50）。
      · 第 1 天建仓：收益 0、**不计成本**；
      · 第 2 天：权重仍 50/50 → 收益 = 0.5×10% + 0.5×0% = 5%；
      · 第 5 天（ISO 周最后交易日）调仓：权重已漂向 A，重置 50/50 → 有换手 → 扣成本；
      · 第 6 天（下周一）：重置后的 50/50 → 又是 5%，且与零成本版完全相同。
    """
    days = ["20240101", "20240102", "20240103", "20240104", "20240105", "20240108"]
    flags = week_last_flags(days)
    if flags != [False, False, False, False, True, False]:
        errs.append(f"周调仓日识别错误：{flags}（期望只有 20240105 是周最后交易日）")
    panel = pd.DataFrame({"A": [0.10] * len(days), "B": [0.0] * len(days)}, index=days)
    pools = {d: ["A", "B"] for d in days}
    free = equal_weight_pool_etf_returns(pools, panel, days, days[0], cost=0.0)
    paid = equal_weight_pool_etf_returns(pools, panel, days, days[0], cost=ETF_SIDE_COST)
    if abs(free[days[0]]) > 1e-12:
        errs.append(f"ETF 首日建仓不应产生收益：{free[days[0]]}")
    if paid[days[0]] != free[days[0]]:
        errs.append(f"ETF 首日建仓不应计成本：{paid[days[0]]} != {free[days[0]]}")
    if abs(free[days[1]] - 0.05) > 1e-12:
        errs.append(f"ETF 零成本日收益错误（应 5%）：{free[days[1]]}")
    if not paid[days[4]] < free[days[4]]:
        errs.append(f"ETF 调仓日未扣成本：paid={paid[days[4]]:.6f} free={free[days[4]]:.6f}")
    if abs(paid[days[5]] - free[days[5]]) > 1e-12:
        errs.append(f"ETF 调仓后次日收益应与零成本版一致：{paid[days[5]]} != {free[days[5]]}")
    # 口径透传：`describe()` 必须能说明这条线怎么选股、扣了多少成本
    for base_key, etf_key, rule in (("smallFreeCapLiq", "smallFreeCapLiqEtf", SMALLFREECAPLIQ_ETF_RULE),
                                    ("smallCap", "smallCapEtf", SMALLCAP_ETF_RULE),
                                    ("smallCap500", "smallCap500Etf", SMALLCAP500_ETF_RULE),
                                    ("smallFreeCap500", "smallFreeCap500Etf", ETF_RULES["smallFreeCap500Etf"]),
                                    ("smallFreeCap1k", "smallFreeCap1kEtf", ETF_RULES["smallFreeCap1kEtf"]),
                                    ("smallFreeCap2k", "smallFreeCap2kEtf", ETF_RULES["smallFreeCap2kEtf"])):
        info = INDEXES[etf_key].describe()
        etf = info.get("etf") or {}
        if etf.get("rebalance") != "weekly" or abs(float(etf.get("cost", -1)) - ETF_SIDE_COST) > 1e-12:
            errs.append(f"{etf_key}.describe() 未透出 ETF 参数：{info.get('etf')}")
        if int(etf.get("top_n") or 0) != int(rule["top_n"]) or etf.get("base_pool") != base_key:
            errs.append(f"{etf_key}.describe() 未透出选股口径（top_n / base_pool）：{info.get('etf')}")
        if (INDEXES[base_key].describe().get("etf")):
            errs.append(f"{base_key}（纯指数）不应带 etf 参数")
    print(f"  · 模拟 ETF 口径 OK：周调仓 {days[4]}，零成本 5%/日，"
          f"调仓日成本 {free[days[4]] - paid[days[4]]:.4%}")


def check_official_reference(errs: list) -> None:
    """官方指数收益：与 s6 择时侧同一口径（c/prev-1，首日 0，缺数据走平）。"""
    close = pd.Series({"1": 100.0, "2": 110.0, "4": 121.0})
    got = close_to_close(["1", "2", "3", "4"], "1", close)
    want = {"1": 0.0, "2": 0.1, "3": 0.0, "4": 0.1}
    if any(abs(got[k] - want[k]) > 1e-12 for k in want):
        errs.append(f"close_to_close 口径错误：{got} != {want}")



def check_config_consistency(errs: list) -> None:
    """6) 配置 ↔ 注册表一致性（2026-11-12 新增；2026-11-13 改为写死规则对账）。

    防的是「配置里加了指数但注册表没排进去」「模拟 ETF 混进择时列表」「市场过滤失效」
    「旧开关字段被静默忽略」「官方指数被误当作有成分」这类静默漂移。
    """
    import benchmark as B
    from benchmark.custom.index_spec import load_specs as load_custom
    from benchmark.official.index_spec import load_specs as load_official

    cust = load_custom()
    off = load_official()

    # 对照列表 = 自建段（文件名序，指数→其 ETF）+ 官方段（yaml 列表序）
    want_bench = []
    for s in cust:
        want_bench.append(s.key)
        if s.etf is not None:
            want_bench.append(s.etf.key)
    want_bench += [s.key for s in off]
    if list(B.BENCHMARK_KEYS) != want_bench:
        errs.append(f"BENCHMARK_KEYS 与配置指数清单不一致：{list(B.BENCHMARK_KEYS)} != {want_bench}")
    if "pool" in B.BENCHMARK_KEYS:
        errs.append("`pool` 已于 2026-11-13 从对照基准下线，不应出现在 BENCHMARK_KEYS 里")

    # 择时列表 = 官方段 + 自建基础指数（模拟 ETF 一律不出现）
    want_timing = [s.key for s in off] + [s.key for s in cust]
    if list(B.TIMING_KEYS) != want_timing:
        errs.append(f"TIMING_KEYS 应为「官方段 + 自建基础指数」：{list(B.TIMING_KEYS)} != {want_timing}")
    etf_keys = {s.etf.key for s in cust if s.etf is not None}
    if etf_keys & set(B.TIMING_KEYS):
        errs.append(f"模拟 ETF 不得作择时对象：{sorted(etf_keys & set(B.TIMING_KEYS))}")

    # `pool` 实例仍在（报告口径卡 / 标签查询用），只是不进可选值
    if set(B.INDEXES) != set(want_bench) | {"pool"}:
        errs.append(f"INDEXES 与配置集合不一致：{sorted(B.INDEXES)}")

    # 市场过滤：可选值必须与该条配置的 market 一致
    for mkt in ("cn", "us"):
        want_b = tuple(k for k in want_bench if getattr(B.get(k), "market", "") == mkt)
        if B.benchmark_choices(mkt) != want_b:
            errs.append(f"benchmark_choices({mkt!r}) 与配置 market 不一致："
                        f"{B.benchmark_choices(mkt)} != {want_b}")
        want_t = tuple(k for k in want_timing if getattr(B.get(k), "market", "") == mkt)
        if B.timing_bench_choices(mkt) != want_t:
            errs.append(f"timing_bench_choices({mkt!r}) 与配置 market 不一致："
                        f"{B.timing_bench_choices(mkt)} != {want_t}")
    if "spx" in B.benchmark_choices("cn") or "smallFreeCapLiq" in B.benchmark_choices("us"):
        errs.append("市场过滤失效：A 股可选值混入美股指数，或反之")

    # 旧开关字段写回必须报「未知键」（不能静默忽略），覆盖官方 / 自建两条读取路径
    from benchmark.custom.rules import _index_rule
    from benchmark.official.index_spec import _spec_of
    for label, func, payload in (
        ("自建指数 yaml 的 benchmark_pool", _index_rule,
         {"key": "smallFreeCapLiq", "benchmark_pool": True}),
        ("自建指数 yaml 的 timing_order", _index_rule,
         {"key": "smallFreeCapLiq", "timing_order": 110}),
        ("官方指数 yaml 的 benchmark_pool", lambda raw: _spec_of(raw, 0),
         {"key": "x", "benchmark_pool": True}),
        ("官方指数 yaml 的 timing_order", lambda raw: _spec_of(raw, 0),
         {"key": "x", "timing_order": 10}),
    ):
        try:
            func(payload)
        except SystemExit as e:
            if "未知键" not in str(e):
                errs.append(f"{label} 写回时应报「未知键」，实际文案：{e}")
        else:
            errs.append(f"{label} 写回时应报「未知键」，但被接受了")

    for s in cust:
        idx = B.get(s.key)
        if idx is None or idx.label != s.label:
            errs.append(f"{s.key} label 与配置不一致：{None if idx is None else idx.label} != {s.label}")
        if idx is not None and idx.family != "custom":
            errs.append(f"{s.key} family 应为 custom：{None if idx is None else idx.family}")
        if s.etf is not None:
            e = B.get(s.etf.key)
            if e is None or e.label != s.etf.label:
                errs.append(f"{s.etf.key} label 与配置不一致")
            if e is not None and e.family != "custom_etf":
                errs.append(f"{s.etf.key} family 应为 custom_etf")
    for s in off:
        idx = B.get(s.key)
        if idx is None or idx.label != s.label:
            errs.append(f"{s.key} label 与配置不一致：{None if idx is None else idx.label} != {s.label}")
        if idx is not None and idx.family != "official":
            errs.append(f"{s.key} family 应为 official")
        if idx is not None and idx.capabilities().get("members"):
            errs.append(f"{s.key} 是官方指数，capabilities()['members'] 必须为 False（本层不提供成分）")

    # 统一 members() 语义：官方 → {} + strict 报错说明；自建 → 读本地池（不联网）
    for s in off:
        idx = B.get(s.key)
        if idx is None:
            continue
        if idx.members(strict=False, allow_fetch=False) != {}:
            errs.append(f"{s.key}.members() 应返回空（官方指数不落成分）")
        try:
            idx.members(strict=True, allow_fetch=False)
            errs.append(f"{s.key}.members(strict=True) 应报错并说明「本层不提供成分」")
        except SystemExit as e:
            if "不提供成分" not in str(e):
                errs.append(f"{s.key}.members(strict=True) 报错文案没说清成分来源：{e}")
    for s in cust:
        idx = B.get(s.key)
        if idx is None:
            continue
        got = idx.members(strict=False, allow_fetch=False)
        if got and not all(isinstance(v, list) for v in got.values()):
            errs.append(f"{s.key}.members() 形状不对（应为 {{日期: [代码]}}）")
    print(f"  · 配置一致性 OK：自建 {len(cust)} 条（含 ETF）/ 官方 {len(off)} 条，"
          f"benchmark_pool {len(B.BENCHMARK_KEYS)} 项、timing {len(B.TIMING_KEYS)} 项")


def main() -> int:
    errs: list = []
    print("[index] 自检开始 ...", flush=True)
    check_registry(errs)
    check_primary_benchmark(errs)
    check_official_reference(errs)
    check_official_data(errs)
    check_equal_weight(errs)
    check_etf_rules(errs)
    check_config_consistency(errs)
    if errs:
        print("\n[index] ❌ 自检失败：", flush=True)
        for e in errs:
            print(f"  - {e}", flush=True)
        return 1
    print("[index] ✅ 自检通过（key 顺序 / 文案 / 等权数值 / ETF 口径 / 配置一致性 / 单类合规）",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
