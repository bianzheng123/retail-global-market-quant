# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/sources/modes.py

data.sources.modes：**三个取数模式的门面**（`incremental` / `full` / `lazy`）。

## 为什么有它（2026-11-12）

同一个「抓一次」，不同数据集需要的开关完全不同，而这些开关的名字改造前是散的：

| 数据集 | 增量怎么表达 | 存量怎么表达 |
|---|---|---|
| `kline/cn_daily` | **无开关**（入口内部按缺口补段） | **无开关**（只能删文件后重抓） |
| `fundamental/cn_finance` | `force=False`（入口缺省就只补无文件的票） | `force=True` |
| `capital/cn_flow` | `refresh=False` | `refresh=True` |
| `futu.hk_kline` | `refresh=False` | `refresh=True` |

于是每个调用方（`scripts/fetch.py`、`data/refresh.py`、补数脚本）都要记住「这个数据集用哪个
开关」，写错不会报错、只会静默抓错范围（例如全量重抓退化成「存在即跳过」）。门面把这层
知识收敛成 `MODE_PARAMS` 一张表：**调用方只说「我要增量 / 存量 / 懒抓」，参数由本模块挑**。

⚠️ **`full()` 不等于「一定有全量重抓」**：A 股日线（`kline/cn_daily`）的入口签名里没有
`refresh`，`full()` 只会返回空参数并在 `detail["mode_note"]` 里写明「该数据集没有存量开关」。
这是现状（要全量只能先删对应分片），不是门面的缺陷——**如实标注优于假装支持**。

## 三个接口

```python
from data.sources import modes

modes.incremental("kline/cn_daily", {"codes": codes})   # 只补缺口那一段
modes.full("kline/cn_daily", {"codes": codes})          # 整段重抓（口径调整后重建）
modes.lazy("fundamental/cn_finance")                    # 低频：先过四道闸，通过才抓并写水位
```

三者**入参族与返回形状完全一致**（`FetchResult`），所以调用方可以按配置里的 `mode`
字符串直接分派，不需要 `if dataset == ...` 的分支。

## 模式 → 参数（唯一映射表）

| 模式 | 候选参数（按顺序取第一个该入口登记过的） |
|---|---|
| `incremental` | `refresh=False` → `force=False` → `only_missing=True` |
| `snapshot`（门面名 `full`） | `refresh=True` → `force=True` → `only_missing=False` |
| `lazy` | 不改参数（懒抓只决定「今天抓不抓」，不改变抓的范围） |

「按入口登记过的参数挑」这一条是关键：`fundamental` 没有 `refresh`，`kline` 没有
`only_missing`，如果无脑传 `refresh=True`，入口会以 `TypeError` 崩掉或（更糟）被
`**kwargs` 吃掉。实际支持的参数表由 `registry.SourceEntry.params/extra` 给出，本模块只查表。

## 懒抓（`lazy`）的四道闸与水位

判定实现全部在 `data.freshness.lazy.due()`（本模块只做编排，不复制判据）：

1. **每日额度**：`budget_left`（缺省 1，「今天最多放行一个懒步」）；
2. **是否已最新**：`max(frontier, last_data_day) >= expected` → 跳过；
3. **最小间隔**：`STEP_CONFIG[step]` 的天数（日频 1 天 / 季报 7 天）；
4. **源上探测**：`freshness.probe.has_new()` 问源「有没有比本地更新的东西」，
   失败/关闭一律放行（宁多抓不漏数）。

跳过的返回是 `FetchResult(ok=True, skipped=1, detail={"lazy": "skip", "reason": why})`——
**不是失败**：没到期不等于出错，编排层不应把它记进 `failures`。

通过并成功后**由本模块写水位**（`data/meta/watermark_lazy.json`），
`data/refresh.py` 不再自己写（否则两处都写会让 `last_fetch_day` 提前推进、次日不再重试）。

## 边界

- 不判断「该抓哪些票」：`codes` 等范围由调用方给，入口自己算增量清单。
- 不实现 `guard` 的横切检查：锁 / 收盘守卫 / 退市与冷却过滤全部走 `guard.run_entry()`
  （本模块的三个门面最终都调它）。
- 不读 `train.yaml` / 不认策略：门面的入参就是数据集 + 参数。
- 依赖方向：`modes → {api, registry, guard, freshness.lazy, freshness.session}`；
  `api` / `registry` 不反向 import 本模块。
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional, Tuple

from data.sources import dataset_registry as registry, guard
from data.sources.fetch_contract import MODES, FetchResult

__all__ = [
    "MODES",
    "MODE_PARAMS",
    "fetch",
    "full",
    "incremental",
    "lazy",
    "params_for",
]

#: 模式 → 入口参数候选（**按顺序取第一个该入口登记过的**）。
#:
#: 这是「增量 / 存量到底怎么表达」的**唯一真身**：`refresh.py`、`scripts/fetch.py`
#: 与补数脚本都不许再写第二份 `refresh=True` 之类的判断。
MODE_PARAMS: Dict[str, Tuple[Tuple[str, Any], ...]] = {
    "incremental": (("refresh", False), ("force", False), ("only_missing", True)),
    "snapshot": (("refresh", True), ("force", True), ("only_missing", False)),
    "lazy": (),
}


# --------------------------------------------------------------------------- #
# 一、模式 → 参数
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _cfg() -> Dict[str, Any]:
    """读 `config/data/fetch.yaml::modes`（进程内缓存一次：配置运行期不变）。"""
    try:
        from common.util import params as params_mod

        block = (params_mod.load("data/fetch.yaml") or {}).get("modes")
        return dict(block) if isinstance(block, dict) else {}
    except Exception:                                   # noqa: BLE001
        return {}


def daily_budget() -> int:
    """每日最多放行几个懒步（真身 `config/data/fetch.yaml::modes.lazy_daily_budget`，缺省 1）。

    取 1 的理由：三步全跑要 6~7 分钟，摊到每天 2~3 分钟更好排障（与 `refresh` 层
    `lazy.pick()` 的「每天最多一个」一致）。
    """
    raw = _cfg().get("lazy_daily_budget", 1)
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 1


def params_for(dataset: str, mode: str, params: Optional[Mapping[str, Any]] = None
               ) -> Dict[str, Any]:
    """该数据集在该模式下要补的参数。

    两条规则：
      · **只取第一个命中**（`MODE_PARAMS` 的顺序即优先级）——同时给 `force=True` 与
        `only_missing=False` 会让入口的两种「全量」语义打架，宁可只给一个；
      · 调用方显式给的同名参数**优先**（不覆盖）。
    """
    mode_name = str(mode or "").strip().lower()
    if mode_name not in MODES:
        raise SystemExit(f"[modes] 未知模式 {mode!r}（可选 {list(MODES)}）")
    e = registry.entry(dataset)
    allowed = set(e.params) | set(e.extra)
    out = dict(params or {})
    for key, value in MODE_PARAMS.get(mode_name, ()):
        if key in allowed:
            out.setdefault(key, value)
            break
    return out


# --------------------------------------------------------------------------- #
# 二、统一执行
# --------------------------------------------------------------------------- #
def fetch(dataset: str, mode: str = "incremental",
        params: Optional[Mapping[str, Any]] = None, *,
        market: Optional[str] = None,
        lock: bool = True,
        market_guard: bool = True,
        fail_filter: bool = True,
        fail_path: Optional[str] = None,
        cmd: str = "") -> FetchResult:
    """按模式抓一次（三个门面的公共实现）。"""
    return guard.run_entry(
        dataset, params_for(dataset, mode, params),
        market=market, lock=lock, market_guard=market_guard,
        fail_filter=fail_filter, fail_path=fail_path,
        cmd=cmd or f"{mode}:{registry.entry(dataset).key}")


def incremental(dataset: str, params: Optional[Mapping[str, Any]] = None,
                **kwargs: Any) -> FetchResult:
    """**增量**：只补本地缺口那一段（缺省模式，等价于改造前各入口的默认行为）。"""
    return fetch(dataset, "incremental", params, **kwargs)


def full(dataset: str, params: Optional[Mapping[str, Any]] = None,
         **kwargs: Any) -> FetchResult:
    """**存量**：整段重抓 / 覆盖写（`refresh=True` / `force=True` / `only_missing=False` 择一）。

    名字用 `full` 而不是 `snapshot`：调用方关心的是「这次要全量」，而不是存储形态。
    没有登记任何存量开关的数据集（如 `store.us_shard` 的归并）只会收到空参数，
    此时 `detail["mode_note"]` 会说明「该数据集没有存量开关，按原样全量」——
    不静默假装做了全量重建。
    """
    ds = str(dataset)
    given = dict(params or {})
    kw = params_for(ds, "snapshot", given)
    rep = fetch(ds, "snapshot", kw, **kwargs)
    if not (set(kw) - set(given)):
        rep.detail.setdefault("mode_note", "该数据集没有存量开关，按原样全量")
    return rep


def lazy(dataset: str, params: Optional[Mapping[str, Any]] = None, *,
         market: Optional[str] = None,
         expected: str = "",
         frontier: str = "",
         today: str = "",
         budget_left: Optional[int] = None,
         probe: bool = True,
         force: bool = False,
         watermark_path: Optional[str] = None,
         lock: Optional[bool] = None,
         market_guard: Optional[bool] = None,
         fail_filter: Optional[bool] = None,
         fail_path: Optional[str] = None,
         cmd: str = "") -> FetchResult:
    """**懒抓**：先过 `freshness.lazy.due()` 四道闸，未到期直接返回 skipped；成功后写水位。

    `expected`（应有末日）缺省 = `session.latest_closed_day(market)`；
    `frontier`（行情已到货末日）缺省 = 宽表 `raw_vol` 的 `last_day`。
    这两个缺省与 `data/refresh.py` 改造前传给 `lazy.pick()` 的值逐位一致。

    `force=True` 跳过 `due()` 判定（手工强制补数：`scripts/fetch.py refresh --weekly`
    的语义就是「不管到没到期，现在跑」），成功后**仍然写水位**（与改造前
    `_mark_lazy_done` 在 `--weekly` 路径下也写的口径一致）。
    """
    e = registry.entry(dataset)
    step = str(e.lazy_step or "")
    if not step:
        raise SystemExit(
            f"[modes] {e.key} 不是懒抓数据集（registry 未登记 lazy_step）；"
            f"可选 {sorted({entry_item.lazy_step for entry_item in registry.ENTRIES if entry_item.mode == 'lazy'})}")

    from data.freshness import lazy as lazy_mod

    mkt = str(market or e.market or "")
    exp = str(expected or "") or _latest_closed(mkt)
    front = str(frontier or "") or _frontier(mkt)

    if budget_left is None:
        budget_left = daily_budget()
    if force:
        due, why = True, "手工强制（跳过到期判定）"
    else:
        due, why = lazy_mod.due(step, expected=exp, frontier=front, today=today,
                                budget_left=budget_left, path=watermark_path, probe=probe)
    if not due:
        print(f"[modes] {dataset} 懒抓跳过（{why}）", flush=True)
        return FetchResult(dataset=e.dataset, skipped=1,
                           detail={"lazy": "skip", "step": step, "reason": why})

    rep = fetch(dataset, "lazy", params, market=mkt, lock=lock,
              market_guard=market_guard, fail_filter=fail_filter,
              fail_path=fail_path, cmd=cmd or f"lazy:{e.key}")
    if rep.ok:
        lazy_mod.write_watermark(step, last_fetch_day=_today(),
                                 last_data_day=_last_data_day(mkt),
                                 path=watermark_path)
        rep.detail.setdefault("lazy", "run")
        rep.detail.setdefault("lazy_step", step)
    else:
        # 失败不写水位 → 次日自动重试（与「失败路径不写」的既有语义一致）
        rep.detail.setdefault("lazy", "fail")
    return rep


# --------------------------------------------------------------------------- #
# 三、缺省输入（与 refresh.py 改造前的取值同源）
# --------------------------------------------------------------------------- #
def _today() -> str:
    return time.strftime("%Y%m%d")


def _latest_closed(market: str) -> str:
    if not market:
        return ""
    try:
        from data.freshness import session as session_mod

        return str(session_mod.latest_closed_day(market) or "")
    except Exception:                                   # noqa: BLE001  守卫不可用不硬失败
        return ""


def _frontier(market: str) -> str:
    """行情已到货末日（`raw_vol.last_day`）；读不到返回空串（= 不据此判「已最新」）。"""
    mkt = str(market or "cn")
    try:
        from data.store import wide_meta

        return str(wide_meta.read_field_index(mkt, "raw_vol").get("last_day") or "")
    except Exception:                                   # noqa: BLE001
        return ""


def _last_data_day(market: str) -> str:
    """写水位用的 `last_data_day`（`raw_close.last_day`，与改造前 `_mark_lazy_done` 一致）。"""
    mkt = str(market or "cn")
    try:
        from data.store import wide_meta

        return str(wide_meta.read_field_index(mkt, "raw_close").get("last_day") or "")
    except Exception:                                   # noqa: BLE001
        return ""
