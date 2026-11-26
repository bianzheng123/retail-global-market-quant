# -*- coding: utf-8 -*-
"""`data.sources.dataset_registry`：**数据集注册表**（「哪个数据集由哪个源的哪个函数抓」的唯一答案）。

为什么要它（2026-11-12 重构）：改造前「数据集 → 实现」的知识散在三处——
`data/refresh.py` 的 `F_*` 字符串常量、`scripts/fetch.py` 各 handler 的 import、
以及每个模块 docstring 里的锚点。于是出现两种典型故障：
  · 模块改名/搬家后，`F_*` 指向一个不存在的路径 → 直到线上跑那一步才炸；
  · 新增一个源时没人知道「还有哪几处要一起改」，漏改的锚点靠 `smoke.py` 事后抓。

现在这张表是唯一真身：`refresh.py` 的步骤表、`scripts/fetch.py` 的模块解析、
`scripts/smoke.py` 的机械校验**都从这里读**。新增一个数据集/源 = 加一条 `SourceEntry`，
其余三处自动跟上（漏登记会被 `validate()` 与 smoke 第 ⑪ 项拦下）。

⚠️ 本模块**只存字符串**，不 import 任何源模块（`refresh` 一 import 就拉起 pandas/futu
是老问题）。`validate()` 里的 import 只在校验时跑。

## 字段约定

| 字段 | 含义 |
|---|---|
| `key` | 全局唯一短名（`源.数据集`，如 `tushare.kline`）；`spec()` 认它 |
| `dataset` | 数据集 id（台账口径，如 `kline/cn_daily`）；同一数据集可有多个源 |
| `source` | `futu` / `sina` / `sec` / `akshare` / `cross` / `store` |
| `module` | 绝对模块路径（`data.sources.tushare.kline`） |
| `entry` | 入口函数名；`None` = 该模块只提供被门面调用的细粒度函数，无独立落盘入口 |
| `market` | `cn` / `hk` / `us`（跨市场写多市场的记为 `cn` 并注明） |
| `params` | 入口接受的**规范参数**（`api.CANONICAL_PARAMS` 的子集） |
| `extra` | 入口接受的专有参数（必须显式登记，禁止隐式透传） |
| `anchor` | 脚本文档锚点（相对 `src/`，与台账 `DOC-ANCHOR` 逐字一致） |
| `primary` | 该数据集**默认**入口（`spec(dataset)` 取它）；每个数据集恰好一个 |
| `note` | 一句话职责（打印清单与排障用） |
| `mode` | 取数模式（`incremental` 缺省 / `snapshot` 覆盖写 / `lazy` 懒抓），词表 `api.MODES` |
| `lazy_step` | 懒抓步名（`freshness.lazy.STEP_CONFIG` 的键）；仅 `mode=lazy` 必填 |

## 用法

```python
from data.sources import dataset_registry as registry

registry.spec("kline/us_daily")        # -> "data.sources.us_kline_router:fetch_kline"
registry.spec("futu.us_kline")         # -> "data.sources.futu.us_kline:fetch_us_kline"
registry.module("meta/us_stock_list")  # -> 已 import 的模块对象（CLI 用）
registry.datasets()                    # -> 数据集 id 列表（打印/自检用）
```
"""
from __future__ import annotations

import importlib
import inspect
import os
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = ["CANONICAL_PARAMS", "ENTRIES", "MODES", "MODE_OVERRIDES", "PRIMARY",
           "SourceEntry", "datasets", "describe", "entry", "module", "spec", "validate"]

from data.sources.fetch_contract import CANONICAL_PARAMS, MODES, FetchResult


@dataclass(frozen=True)
class SourceEntry:
    """一个「数据集 × 源」的取数入口（字段含义见模块 docstring 的表）。"""

    key: str
    dataset: str
    source: str
    module: str
    entry: Optional[str]
    market: str
    params: frozenset = frozenset()
    extra: Tuple[str, ...] = ()
    anchor: str = ""
    primary: bool = False
    note: str = ""
    #: 取数模式（词表见 `data.sources.fetch_contract.MODES`）。**缺省 `incremental`**：
    #: 按本地缺口补那一段。快照覆盖写类标 `snapshot`，低频懒抓类标 `lazy`。
    mode: str = "incremental"
    #: 懒抓步名（真身 `data.freshness.lazy.STEP_CONFIG` 的键）；**仅 `mode == "lazy"` 时必填**。
    #: 它与数据集 id 不同名（`capital/cn_flow` → `capital_flow`），所以不能靠推导。
    lazy_step: str = ""

    @property
    def func(self) -> Optional[str]:
        """`包.模块:函数` 形式（未登记入口时返回 `None`）。"""
        return f"{self.module}:{self.entry}" if self.entry else None


# --------------------------------------------------------------------------- #
# 注册表真身
#
# 排序即打印顺序：按源分组（futu → sec → sina → akshare → cross/store）。
# `params` 只列「该入口真正支持」的规范参数；`extra` 列该数据集的专有开关。
# `mode` **缺省 incremental**，非缺省的条目登记在下面的 `MODE_OVERRIDES`。
# --------------------------------------------------------------------------- #
_F = "data.sources.futu."
_S = "data.sources.sina."
_A = "data.sources.akshare."
_SEC = "data.sources.sec."

#: 取数模式覆盖表：**缺省 `incremental`**（按本地缺口补段），只有非缺省的条目才列在这里。
#:
#: 值 = `(mode, lazy_step)`。新增数据集时：
#:   · 快照覆盖写 / 全量重建 → 登记 `snapshot`；
#:   · 低频懒抓（财务 / 两融 / 期货基差这类一年只有几个窗口的）→ 登记 `lazy`，
#:     且 `lazy_step` **必须**是 `data.freshness.lazy.STEP_CONFIG` 的键（`validate()` 校验）。
#:
#: 为什么用覆盖表而不是逐条加关键字：11 个位置参数已经写满，再给 13 条构造补 `mode=`
#: 会把「哪些数据集不是增量」这个事实埋进 30 条字面量里；集中一处才能一眼看完。
MODE_OVERRIDES: Dict[str, Tuple[str, str]] = {
    # ---- 快照覆盖写 / 全量重建 ----
    "futu.hk_stock_list": ("snapshot", ""),        # 港股清单快照
    "futu.us_stock_list": ("snapshot", ""),        # 美股清单快照
    "futu.us_pool": ("snapshot", ""),              # 美股抓数名单（市值前 N）
}

_RAW_ENTRIES: Tuple[SourceEntry, ...] = (
    # ---------------- futu（富途 OpenD：港美日线 / 清单 / 财报）----------------
    SourceEntry("futu.hk_kline", "kline/hk_daily", "futu", _F + "hk_kline", "fetch_hk_kline",
                "hk", frozenset({"codes", "limit", "dry_run", "refresh"}),
                ("adjust", "refresh", "skip_quota_check"),
                "data/sources/futu/hk_kline.py", True,
                "港股日线（raw / hfq / adj_factor，存在即跳过 + 额度感知）"),
    SourceEntry("futu.hk_stock_list", "meta/hk_stock_list", "futu", _F + "hk_stock_list",
                "fetch_hk_stock_list", "hk", frozenset({"limit", "dry_run"}), ("no_cap",),
                "data/sources/futu/hk_stock_list.py", True,
                "港股全市场正股清单（主板 / GEM 快照）"),
    SourceEntry("futu.us_kline", "kline/us_daily", "futu", _F + "us_kline", "fetch_us_kline",
                "us", frozenset({"codes", "limit", "dry_run", "refresh"}),
                ("adjust", "refresh", "skip_quota_check"),
                "data/sources/futu/us_kline.py", False,
                "美股日线（富途直连 raw/hfq，默认只抓复权因子）"),
    SourceEntry("futu.us_stock_list", "meta/us_stock_list", "futu", _F + "us_stock_list",
                "fetch_us_stock_list", "us", frozenset({"limit", "dry_run"}),
                ("no_cap",),
                "data/sources/futu/us_stock_list.py", True,
                "美股全市场正股清单（us_all 成员真身）"),
    SourceEntry("futu.us_earnings", "fundamental/us_earnings", "futu", _F + "us_earnings",
                "fetch_earnings", "us", frozenset({"codes", "start", "end", "refresh"}),
                ("calendar_only", "by_code_only"),
                "data/sources/futu/us_earnings.py", True,
                "美股财报公布日（日历 + 精确时刻 + 事件表）"),
    SourceEntry("futu.us_pool", "meta/us_pool_codes", "futu", _F + "us_pool",
                "build_pool_codes", "us", frozenset({"dry_run"}),
                ("top_n",),
                "data/sources/futu/us_pool.py", True,
                "美股抓数名单（市值前 N；日线与财报事件的默认范围）"),

    # ---------------- sec（美股历史股本 / 退市清单）----------------
    SourceEntry("sec.shares", "meta/us_shares", "sec", _SEC + "shares",
                "build_shares", "us", frozenset({"codes", "start", "refresh", "limit", "dry_run"}),
                ("all_codes", "workers"),
                "data/sources/sec/shares.py", True,
                "美股历史股本（SEC XBRL，按公告日 filed_date 生效）"),

    # ---------------- sina（美股日线主源 / 美股指数）----------------
    SourceEntry("sina.us_kline", "kline/us_daily", "sina", _S + "us_kline", "fetch_kline",
                "us", frozenset({"codes", "limit", "dry_run", "refresh"}),
                ("what", "refresh", "rows_fetcher", "source", "pause"),
                "data/sources/sina/us_kline.py", False,
                "美股日线落盘器唯一实现（raw + 本地 hfq；东财备源复用它）"),
    SourceEntry("sina.us_index", "kline/us_daily_index", "sina", _S + "us_index",
                "fetch_index", "us", frozenset({"codes", "refresh", "dry_run"}), (),
                "data/sources/sina/us_index.py", True,
                "美股指数日线（spx 标普500，择时训练对象）"),

    # ---------------- akshare（港股指数与估值 / 美股备源）----------------
    SourceEntry("akshare.us_kline", "kline/us_daily", "akshare", _A + "us_kline",
                None, "us", frozenset(), (),
                "data/sources/akshare/us_kline.py", False,
                "东财备源实现（只提供按票取行，落盘由 sina.us_kline 完成）"),
    SourceEntry("akshare.hk_index", "kline/hk_index_daily", "akshare", _A + "hk_index",
                "fetch_hk_index_daily", "hk", frozenset({"codes", "refresh"}), (),
                "data/sources/akshare/hk_index.py", True,
                "港股指数日线（HSI / HSTECH，东财；amount = 港元成交额，无量列）"),
    SourceEntry("akshare.danjuan_pe", "valuation/hk_index_pe_ttm", "akshare", _A + "danjuan_pe",
                "fetch_danjuan_pe", "hk", frozenset({"codes", "refresh"}), (),
                "data/sources/akshare/danjuan_pe.py", True,
                "港股指数 PE-TTM 周频（蛋卷 HKHSI/HKHSTECH；trade_date = 观测日）"),
    SourceEntry("akshare.legulegu_pe", "valuation/hk_index_pe_monthly", "akshare",
                _A + "legulegu_pe", "fetch_legulegu_pe", "hk", frozenset({"refresh"}), (),
                "data/sources/akshare/legulegu_pe.py", True,
                "恒指月度静态 PE + 月度股息率（乐咕，1973-05 起；与 TTM 不可混说）"),

    # ---------------- 跨源门面 / 存储派生（不属于任何单一源）----------------
    SourceEntry("cross.us_kline_router", "kline/us_daily", "cross",
                "data.sources.us_kline_router", "fetch_kline", "us",
                frozenset({"codes", "limit", "dry_run", "refresh"}),
                ("what", "refresh", "source", "wait_ready_flag"),
                "data/sources/us_kline_router.py", True,
                "美股日线统一入口（探针选源 → 等发布 → 委派落盘器）"),
    SourceEntry("cross.us_mv", "meta/us_mv_panel", "sec", "data.sources.us_mv",
                "build_us_mv", "us", frozenset({"start", "end", "dry_run"}),
                (),
                "data/sources/us_mv.py", True,
                "美股逐日总市值宽表（股本按公告日 × 不复权收盘）"),
    SourceEntry("store.us_shard", "kline/us_daily", "store", "data.sources.us_shard",
                "sync_us_shards", "us", frozenset({"dry_run"}),
                ("days", "lookback", "market", "verbose"),
                "data/sources/us_shard.py", False,
                "按票目录 → us_daily 分片归并（抓数写按票、读侧读分片之间的那条链）"),
)


#: 生效条目：把 `MODE_OVERRIDES` 的标注合并进来（`SourceEntry` 是 frozen，只能 `replace`）。
ENTRIES: Tuple[SourceEntry, ...] = tuple(
    replace(e, mode=MODE_OVERRIDES[e.key][0], lazy_step=MODE_OVERRIDES[e.key][1])
    if e.key in MODE_OVERRIDES else e
    for e in _RAW_ENTRIES
)

#: `{key: entry}`（key 全局唯一，便于 grep 与排障）
SOURCES: Dict[str, SourceEntry] = {e.key: e for e in ENTRIES}
#: `{dataset: 默认入口}`（每个数据集恰好一条 primary，`validate()` 强制）
PRIMARY: Dict[str, SourceEntry] = {}

for _e in ENTRIES:
    if _e.primary:
        if _e.dataset in PRIMARY:                      # 重复 primary 在 import 期就炸
            raise RuntimeError(f"[sources.registry] 数据集 {_e.dataset} 有多条 primary："
                               f"{PRIMARY[_e.dataset].key} / {_e.key}")
        PRIMARY[_e.dataset] = _e


# --------------------------------------------------------------------------- #
# 查询
# --------------------------------------------------------------------------- #
def _resolve(key: str) -> SourceEntry:
    """`key` 或 数据集 id → 条目（先按 key 精确匹配，再按数据集取 primary）。"""
    key_text = str(key or "").strip()
    if key_text in SOURCES:
        return SOURCES[key_text]
    if key_text in PRIMARY:
        return PRIMARY[key_text]
    raise KeyError(f"[sources.registry] 未登记：{key!r}（可用 key={sorted(SOURCES)[:6]}… "
                   f"或 dataset={sorted(PRIMARY)}）")


def spec(key: str) -> str:
    """→ `"包.模块:函数"`（`data/refresh.py` 的步骤表用它）。"""
    e = _resolve(key)
    if not e.func:
        raise KeyError(f"[sources.registry] {e.key} 没有落盘入口（只是被门面调用的细粒度函数）")
    return e.func


def entry(key: str) -> SourceEntry:
    """→ 条目本身（CLI 打印 / 校验用）。"""
    return _resolve(key)


def module(key: str) -> Any:
    """→ 已 import 的模块对象（`scripts/fetch.py` 用；执行时才 import）。"""
    return importlib.import_module(_resolve(key).module)


def datasets() -> List[str]:
    """已登记的数据集 id（去重保序）。"""
    out: List[str] = []
    for e in ENTRIES:
        if e.dataset not in out:
            out.append(e.dataset)
    return out


def describe() -> List[Dict[str, object]]:
    """渲染成可打印的清单（`scripts/fetch.py` / 自检共用）。"""
    return [{"key": e.key, "dataset": e.dataset, "source": e.source, "market": e.market,
             "func": e.func, "primary": e.primary, "params": sorted(e.params),
             "extra": list(e.extra), "mode": e.mode, "lazy_step": e.lazy_step,
             "note": e.note} for e in ENTRIES]


# --------------------------------------------------------------------------- #
# 机械校验（`scripts/smoke.py` 调用；纯静态，不联网、不写盘）
# --------------------------------------------------------------------------- #
#: 不是「取数入口」的库件（不参与「每个 .py 都要登记」的反向校验），按 basename 匹配
#: `guard.py` / `modes.py` 是横切层与门面（被所有入口调用，本身不落数据集）
LIB_FILES = {"__init__.py", "fetch_contract.py", "dataset_registry.py", "guard.py", "modes.py",
             "client.py", "fields.py",
             # 源对象层（2026-11-15）：抽象 / 统一入口 / 注册表 / 守卫各一件，不落数据集
             "source_base.py", "sources.py", "source_registry.py", "fetch_guard.py",
             # 六个源类：一个源一个对象（方法即数据集），本身不落盘
             "source.py",
             # `sec/delisted.py`：只产缺口**报告**（`log/reports/us_delisted_gap.json`），
             # 不落任何 `data/` 数据集，故登记为库件而非数据集条目（2026-11-12）
             "delisted.py"}

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SOURCES_DIR = os.path.join(_WS, "src", "data", "sources")
_ANCHOR_RE = re.compile(r"DOC-ANCHOR:\s*([^\s>]+)")


def _signature_errors(e: SourceEntry, fn: Any) -> List[str]:
    errs: List[str] = []
    sig = inspect.signature(fn)
    names = [n for n, path_text in sig.parameters.items()
             if path_text.kind in (path_text.POSITIONAL_OR_KEYWORD, path_text.KEYWORD_ONLY)]
    positional = [n for n, path_text in sig.parameters.items()
                  if path_text.kind in (path_text.POSITIONAL_ONLY, path_text.POSITIONAL_OR_KEYWORD)]
    # 契约要求 keyword-only：位置参数会让调用方「按顺序传错也不报错」
    if positional:
        errs.append(f"{e.key}: 入口存在位置参数 {positional}（契约要求 keyword-only）")
    missing = [path_text for path_text in e.params if path_text not in names]
    if missing:
        errs.append(f"{e.key}: 登记的规范参数 {missing} 不在签名里（实际 {names}）")
    undeclared = [n for n in names if n not in CANONICAL_PARAMS and n not in e.extra]
    if undeclared:
        errs.append(f"{e.key}: 参数 {undeclared} 未登记（规范参数或 extra 二选一）")
    canon = [n for n in names if n in CANONICAL_PARAMS]
    if set(canon) != set(e.params):
        errs.append(f"{e.key}: params 与签名不一致（登记 {sorted(e.params)} / 实际 {sorted(canon)}）")
    ann = sig.return_annotation
    if ann is not FetchResult and ann != "FetchResult":
        errs.append(f"{e.key}: 返回注解应为 FetchResult，实际 {ann!r}")
    return errs


def validate(*, check_anchors: bool = True) -> List[str]:
    """注册表 ⇄ 代码的双向一致性校验；返回错误清单（空 = 通过）。

    判据（全部静态可判）：
      1. `module:entry` 可 import、可调用；
      2. 入口 keyword-only；登记的参数与签名一致；返回注解是 `FetchResult`；
      3. 每个数据集恰好一条 primary；
      4. `src/data/sources/**` 下每个非库件 `.py` 至少被一条登记引用（防「新加了源没人登记」）；
      5. 登记的 `anchor` 与该模块 docstring 里的 `📌 文档同步点` 逐字一致；
      6. 取数模式合法：`mode ∈ api.MODES`；`mode=lazy` 必须带能判定的 `lazy_step`
         （在 `freshness.lazy.STEP_CONFIG` 里），非 lazy 不许挂 `lazy_step`；
         `MODE_OVERRIDES` 里不许有已改名的死 key（改了 key 名会静默失效）。
    """
    errs: List[str] = []

    # 1~3 + 5：逐条
    for e in ENTRIES:
        try:
            mod = importlib.import_module(e.module)
        except Exception as exc:                    # noqa: BLE001  给排障信息而不是堆栈
            errs.append(f"{e.key}: 模块 {e.module} 无法 import（{type(exc).__name__}: {exc}）")
            continue
        if e.entry:
            fn = getattr(mod, e.entry, None)
            if fn is None:
                errs.append(f"{e.key}: {e.module} 里没有 {e.entry}")
            elif not callable(fn):
                errs.append(f"{e.key}: {e.module}.{e.entry} 不可调用")
            else:
                errs.extend(_signature_errors(e, fn))
        if not e.primary and e.func and e.entry is None:
            pass                                     # 只读库件：不要求落盘入口
        if check_anchors:
            errs.extend(_anchor_errors(e, mod))

    for ds, e in PRIMARY.items():
        if not e.primary:                            # 理论上不可达（构造期已拦）
            errs.append(f"{ds}: primary 标记不一致")

    # 3b：取数模式（`modes.py` 的三个门面靠它选参数、`lazy()` 靠它找水位键）
    from data.freshness import lazy as lazy_mod

    for e in ENTRIES:
        if e.mode not in MODES:
            errs.append(f"{e.key}: mode={e.mode!r} 不在 {list(MODES)}")
            continue
        if e.mode == "lazy":
            if not e.lazy_step:
                errs.append(f"{e.key}: mode=lazy 但缺 lazy_step"
                            f"（真身 freshness.lazy.STEP_CONFIG {sorted(lazy_mod.STEP_CONFIG)}）")
            elif e.lazy_step not in lazy_mod.STEP_CONFIG:
                errs.append(f"{e.key}: lazy_step={e.lazy_step!r} 不在 freshness.lazy."
                            f"STEP_CONFIG {sorted(lazy_mod.STEP_CONFIG)}")
        elif e.lazy_step:
            errs.append(f"{e.key}: mode={e.mode} 不该有 lazy_step（{e.lazy_step}）")

    dead = sorted(set(MODE_OVERRIDES) - {e.key for e in _RAW_ENTRIES})
    if dead:
        errs.append(f"MODE_OVERRIDES 有未登记/已改名的 key：{dead}（这些标注不会生效）")

    # 4：反向覆盖（每文件都要有归属）
    registered = {e.module.replace(".", "/") + ".py" for e in ENTRIES}
    for mod_rel in _iter_source_files():
        if os.path.basename(mod_rel) in LIB_FILES:
            continue
        if mod_rel not in registered:
            errs.append(f"src/{mod_rel} 未在注册表登记（新增取数模块必须登记，"
                        f"否则 refresh/CLI/文档锚点三处都会漏）")
    return errs


def _anchor_errors(e: SourceEntry, mod: Any) -> List[str]:
    """登记的 anchor 必须等于模块 docstring 里的第一个 `DOC-ANCHOR`。"""
    if not e.anchor:
        return [f"{e.key}: anchor 为空"]
    doc = inspect.getdoc(mod) or ""
    market_name = _ANCHOR_RE.search(doc)
    if not market_name:
        return [f"{e.key}: {e.module} 的 docstring 缺少「📌 文档同步点 … DOC-ANCHOR」"]
    if market_name.group(1).strip() != e.anchor:
        return [f"{e.key}: anchor 不一致（注册表 {e.anchor} / docstring {market_name.group(1).strip()}）"]
    return []


def _iter_source_files() -> Iterable[str]:
    """`src/data/sources` 下所有 .py 的相对路径（相对 `src/`，正斜杠）。"""
    base = _SOURCES_DIR
    for dp, dns, fns in os.walk(base):
        dns[:] = [dataset_name for dataset_name in dns if dataset_name != "__pycache__"]
        for fn in sorted(fns):
            if fn.endswith(".py"):
                path_text = os.path.join(dp, fn)
                yield os.path.relpath(path_text, os.path.join(_WS, "src")).replace(os.sep, "/")
