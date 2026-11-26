# -*- coding: utf-8 -*-
"""benchmark.official.index_spec：官方指数的**规格读取与工厂**（配置驱动，2026-11-12）。

`config/benchmark/official_index.yaml::indices` 是唯一真身，每条只有四个键：
`key` / `label` / `market` / `codes`。本模块做「读 → 校验 → 按市场补数据契约 → 造 `Index`」。

**`codes` = 指数日线文件的代码，不是成分股**（本层 2026-11-12 起不落盘成分，
`idx.members()` 恒返回 `{}`）：如 `hs300 → 399300.SZ`（本机 tushare 只给深交所镜像）、
`spx → spx`；文件落在 `data/kline/{ashare,us}_daily_index/{code}.parquet`。

**路径 / 文件名模板 / 取数接口 / 补数命令由 `market` 查 `MARKET_DATA` 派生**（2026-11-13
从 yaml 移入这里）：配置里不再写 `path_const` / `path_template` / `interface` / `fetch_cmd` /
`note`，写回即「未知键」报错。

**参与规则写死（2026-11-13）**：本表每一条都自动进 `backtest.benchmark_pool` 与
`backtest.timing_bench` 的可选值（官方指数都有完整 OHLCV），顺序 = 本表列表序；
按 `market` 过滤到实验市场由 `benchmark/registry.py` 负责。

新增一条官方指数 = 在 yaml 的 `indices:` 里加一项（`key/label/market/codes`）；
**换一个没见过的市场**才需要改这里（`MARKET_DATA` 加一条）+ `src/data/store/paths.py` 加路径常量。
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from common.util import params
from benchmark.returns import compute_official
from benchmark.index import Index
from benchmark.data_source import (
    FAMILY_OFFICIAL, MEMBERS_NOT_STORED, IndexDataSource, load_official_close,
)
from benchmark.official.fetch import official_fetcher, us_index_fetcher

#: 官方指数清单（相对 `config/`）
CONFIG_REL = "benchmark/official_index.yaml"

#: 成员模式固定为「不落盘」：官方指数不提供成分（2026-11-12 用户决议）
MEMBERS_NOTE = ("官方指数（指数公司发布）：事实源只有指数日线，本项目**不落盘、不重建**成分；"
                "需要逐日成分请改用自建指数（config/benchmark/custom/*.yaml）")


@dataclass(frozen=True)
class OfficialIndexSpec:
    """一条官方指数的定义（来自 yaml，不含任何计算逻辑）。

    `codes` = **指数日线文件的代码**（`ts_code` 或美股 key），不是成分股；
    多个代码按序探测（`hs300` 的两个候选就是本机 tushare 的镜像问题）。
    """

    key: str
    label: str
    market: str
    codes: Tuple[str, ...]


#: 官方指数日线的**数据契约**：按市场派生（2026-11-13 从 yaml 移入，配置里不再写这四个键）。
#: `fetch_cmd` 里的 `{code}` 在工厂里用 `codes[0]` 填；`note` 是缺省口径备注（逐指数备注见 `NOTES`）。
MARKET_DATA: Dict[str, Dict[str, str]] = {
    "cn": {
        "path_const": "INDEX_DAILY_DIR",
        "path_template": "{code}.parquet",
        "interface": "tushare.index_daily（经 data/sources/tushare/index_daily.py 落盘）",
        "fetch_cmd": "python scripts/fetch.py index --task daily --codes {code}",
        "note": "指数日线（tushare index_daily）",
    },
    "us": {
        "path_const": "US_INDEX_DIR",
        "path_template": "{code}.parquet",
        "interface": "新浪 US_MinKService.getDailyK（经 data/sources/sina/us_index.py 落盘）",
        "fetch_cmd": "python scripts/fetch.py us-index --codes {code}",
        "note": "指数日线（新浪 US_MinKService）；amount 只到 2021（源 2022 起恒给 0）",
    },
    "hk": {
        "path_const": "HK_INDEX_DIR",
        "path_template": "{code}.parquet",
        "interface": "akshare.stock_hk_index_daily_em（经 data/sources/akshare/hk_index.py 落盘）",
        "fetch_cmd": "python scripts/fetch.py hk-index --codes {code}",
        "note": ("港股指数日线（东财）：无成交量列，`amount` = 港元成交额；"
                 "PE 不在本条（走 `hk_index_valuation`，见 timings 的 valuation 通道）"),
    },
}

#: 逐指数的口径备注（原 yaml `note` 原文搬入；缺键时用 `MARKET_DATA[market]["note"]`）。
#: 报告与报错文案直接引用（`IndexDataSource.note`），所以措辞要能独立看懂。
NOTES: Dict[str, str] = {
    "hs300": "本机 tushare 抓的是深交所镜像（399300.SZ），按 codes 顺序探测，勿硬写死一个",
    "spx": "真实指数日线（OHLCV）；amount 只到 2021（源 2022 起恒给 0）",
    "sz50": ("上证50（000016.SH）：该代码同时是 IH 股指期货基差的现货（`data/sources/tushare/futures_basis.py`），"
             "本处只作指数日线；PE-TTM 走 `ashare_daily_index_basic`"),
    "cyb": "创业板指（399006.SZ）：日线与 PE-TTM 均来自 tushare（index_daily / index_dailybasic）",
    "kc50": ("科创50（000688.SH）：2020-07 才发布，5 年分位窗满额后只剩 3 年样本 → 任何择时结论都标注「残样本」"),
    "hsi": ("恒生指数（HSI）：日线东财（1990-05 起）；PE-TTM 用蛋卷周频（2016-11-16 起），"
            "超长样本用乐咕月度静态 PE（1973-05 起）——**两种口径不可混说、不可拼接**"),
    "hstech": ("恒生科技（HSTECH）：日线东财（2014-12-31 起）；PE-TTM 只有蛋卷周频（2020-07-27 指数发布日起）；"
               "恒生官方无 hstech 月度静态 PE（404）、乐咕 `indexCode=HSTECH` 返回空 → 没有第二源可交叉验证"),
}


def _spec_of(raw: dict, spec_index: int) -> OfficialIndexSpec:
    """一条 yaml 记录 → `OfficialIndexSpec`（键集硬校验，缺/多都报错）。

    路径 / 接口 / 补数命令由 `market` 在 `MARKET_DATA` 派生，不写进 yaml。
    """
    allowed = {"key", "label", "market", "codes"}
    bad = sorted(set(raw) - allowed)
    if bad:
        raise SystemExit(
            f"[benchmark.official] {CONFIG_REL} 第 {spec_index + 1} 项含未知键 {bad}；"
            f"允许 {sorted(allowed)}")
    for req in ("key", "label", "market", "codes"):
        if not raw.get(req):
            raise SystemExit(f"[benchmark.official] {CONFIG_REL} 第 {spec_index + 1} 项缺 {req}")
    codes = raw["codes"]
    if isinstance(codes, str):
        codes = [codes]
    codes = tuple(str(code_text).strip() for code_text in codes or () if str(code_text).strip())
    if not codes:
        raise SystemExit(f"[benchmark.official] {CONFIG_REL} 第 {spec_index + 1} 项 codes 为空"
                         f"（写指数日线代码，如 399300.SZ / spx）")
    market = str(raw["market"]).strip().lower()
    if market not in MARKET_DATA:
        raise SystemExit(
            f"[benchmark.official] {CONFIG_REL} 第 {spec_index + 1} 项 market={market!r} 未支持"
            f"（可选 {sorted(MARKET_DATA)}；新市场需在 "
            f"src/benchmark/official/index_spec.py::MARKET_DATA 加数据契约 + "
            f"src/data/store/paths.py 加路径常量）")
    return OfficialIndexSpec(
        key=str(raw["key"]).strip(),
        label=str(raw["label"]),
        market=market,
        codes=codes,
    )


@functools.lru_cache(maxsize=1)
def load_specs() -> Tuple[OfficialIndexSpec, ...]:
    """读 yaml → 规格元组（列表顺序 = 官方段顺序 = 对照/择时列表里的顺序；key 必须唯一）。"""
    index_cfg = params.load(CONFIG_REL) or {}
    rows = index_cfg.get("indices")
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"[benchmark.official] {CONFIG_REL} 的 indices 必须是非空列表")
    specs = tuple(_spec_of(dict(raw_item or {}), i) for i, raw_item in enumerate(rows))
    seen_key = set()
    for spec_item in specs:
        if spec_item.key in seen_key:
            raise SystemExit(f"[benchmark.official] key 重复：{spec_item.key}")
        seen_key.add(spec_item.key)
    return specs


def spec_of(key: str) -> Optional[OfficialIndexSpec]:
    """按 key 取规格（未知 key 返回 None）。"""
    for spec_item in load_specs():
        if spec_item.key == key:
            return spec_item
    return None


def make_index(spec: OfficialIndexSpec) -> Index:
    """规格 → `Index` 实例（数据契约按 `market` 派生 + 收盘到收盘算子，**唯一工厂**）。"""
    payload = MARKET_DATA[spec.market]
    code = spec.codes[0]
    is_us = spec.market == "us"
    source = IndexDataSource(
        kind="official_parquet",
        interface=payload["interface"],
        family=FAMILY_OFFICIAL,
        members_mode=MEMBERS_NOT_STORED,
        members_note=MEMBERS_NOTE,
        member_fetch_cmd="",
        path_const=payload["path_const"],
        path_template=payload["path_template"],
        candidates=spec.codes,
        # `close()` 走这个 loader；`frames()` 由 `Index.frames()` 直接调 `load_official_frame`
        loader=load_official_close,
        fetcher=(us_index_fetcher(code) if is_us else official_fetcher(spec.codes)),
        fetch_cmd=payload["fetch_cmd"].format(code=code),
        note=NOTES.get(spec.key, payload["note"]),
    )
    return Index(key=spec.key, label=spec.label, market=spec.market,
                 source=source, compute=compute_official)


def indexes() -> Dict[str, Index]:
    """全部官方指数实例 `{key: Index}`（保持 yaml 列表顺序）。"""
    return {spec_item.key: make_index(spec_item) for spec_item in load_specs()}


__all__ = ["CONFIG_REL", "MARKET_DATA", "MEMBERS_NOTE", "NOTES", "OfficialIndexSpec",
           "indexes", "load_specs", "make_index", "spec_of"]
