# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/sources/guard.py

data.sources.guard：**取数入口的横切检查层**（锁 / 交易时段 / 退市过滤 / 失败冷却 / 自愈记账）。

## 为什么有它（2026-11-12）

「防重复」与「自愈」本来适用于**所有**数据集，但改造前只有日线系 3~4 个入口各写一份：

| 横切职责 | 改造前散在哪 | 问题 |
|---|---|---|
| 并发互斥 | `sources/api.py::acquire_lock`（只有改造过的入口调）、`tushare/index_daily.py`、`akshare/credit.py` 自己调 | 手工脚本绕过锁 → 并发写坏文件 |
| 交易时段拦截 | 编排层 `refresh.run_steps` + `index_quote` / `scripts/fetch.py` / 美股财报线各自调 | 直接调入口（不经编排层）时无人拦，盘中能写半根 bar |
| 退市过滤 | 仅 `tushare/kline.py`、`futu/us_kline.py`、`futu/hk_kline.py` | 财务 / 资金流 / 财报事件这些票级入口照样请求退市票 |
| 失败冷却 | 同上三个日线入口 | 坏票（退市 / 源脏数据）在其余入口每轮都重试 |

统一后，任何数据集只要用本层包一次，就自动获得上述四项；**入口内部不再各写一份**。

## 用法（入口内部，3 行）

```python
from data.sources import guard

def fetch_xxx(*, codes=None, ...) -> FetchResult:
    todo = ...                                   # 该数据集自己算「待抓清单」
    with guard.scope("kline/us_daily", market="us", targets=todo) as g:
        todo = g.targets                         # 已剔除「已退市 + 冷却中」
        for code in todo:
            try:
                ...写盘...
                g.done(code)                     # 成功 → 解除冷却
            except Exception as e:
                g.fail(code, str(e))             # 失败 → 累加次数、进冷却
```

## 语义（逐条与改造前对齐，不得改）

- **锁**：进入 `acquire_lock`、退出 `release_lock`，`finally` 保证成对；`_data_lock` 是
  进程级可重入（引用计数），所以「编排层持有 + 每个入口再进一层」不会互相解锁。
- **交易时段**：`session.guard(market)`，盘中 `SystemExit`（硬失败，不静默跳过）。
  未给 `market`（跨市场数据集）时跳过。
- **退市过滤**：`security.skip_codes(market, targets, day)`；状态表读不到 → 全部不跳。
- **失败冷却**：`fail_state.filter_codes` 剔除冷却中的票；`fail_state.skip_after=2` /
  `cooldown_days=30`（真身 `config/data/fetch.yaml::fetch_fail`）。
- **自愈**：`g.fail(code, reason)` 累加次数；`g.done(code)` 立刻从失败清单移除（复牌能自愈）。
  **只有正常退出才写回**：入口中途抛异常时保持旧清单不动（与改造前 `_fs.save` 在
  `try` 内、异常路径不落盘的行为一致），避免异常重试把次数重复累加。
- **失败不静默**：单标的失败只影响该票（进冷却），整体未达成仍由入口返回 `ok=False`
  或抛异常，交给编排层决定停链路还是继续。

## 边界

- **不判断「该抓哪些票」**：`targets` 由入口算好传入（各数据集的增量口径差异很大）。
- **不写水位**：懒抓水位属 `sources/modes.py::lazy`（批次 3），本层只管失败清单。
- **不碰阈值**：`skip_after` / `cooldown_days` / `security.enabled` 全部读配置。
- **依赖方向**：`sources/guard.py → {api, registry, store, freshness.session}`。
  `freshness` 的 import 是**延迟**的，且理由与 `futu/index_quote.py` 相同——收盘守卫是
  抓数前的必要条件，不是新鲜度分析；`store` 侧的 `fail_state` / `security` 是既有依赖。

## 性能

每次进入 = 一次进程内锁计数（微秒）+ 一次 `config/data/session.yaml` 读取（`util.params`
自带解析，毫秒级）+ 一次失败清单 parquet 读（只有登记了 fail 路径的数据集才读）。
相对单步抓取的秒~分钟级耗时（日线补 20 日约 8 分钟）可忽略，且**不引入任何逐票循环**。
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from data.sources.fetch_contract import FetchResult, acquire_lock, release_lock

__all__ = [
    "GuardCtx",
    "fail_path_of",
    "run_entry",
    "scope",
]


# --------------------------------------------------------------------------- #
# 一、失败清单路径（数据集 × 市场 → 落盘文件）
#
# 2026-11-12 仍是本模块内的映射表：`SourceEntry` 尚无 `state` 字段（批次 3 给它加 `mode`
# 时会一并把这个路径迁到注册表，届时本表删除）。在此之前**不新增路径**——新数据集要么
# 复用已有文件，要么显式传 `fail_path=`。
# --------------------------------------------------------------------------- #
def _default_fail_paths() -> Dict[Tuple[str, str], str]:
    from data.store import paths as config

    pairs = (
        ("kline/cn_daily", "cn", getattr(config, "KLINE_FAIL", "")),
        ("kline/us_daily", "us", getattr(config, "US_KLINE_FAIL", "")),
        ("kline/hk_daily", "hk", os.path.join(config.LOG_REPORTS, "hk_kline_fail.parquet")),
        ("fundamental/us_earnings", "us", getattr(config, "US_EARN_FAIL", "")),
    )
    return {(ds, mkt): path for ds, mkt, path in pairs if path}


_FAIL_PATHS: Dict[Tuple[str, str], str] = _default_fail_paths()


# --------------------------------------------------------------------------- #
# 一·五、开关（真身 `config/data/fetch.yaml::guard`）
# --------------------------------------------------------------------------- #
#: 缺省值（配置文件读不到时兜底；正常路径不会用到）
_DEFAULTS: Dict[str, int] = {"lock": 1, "session_guard": 1,
                             "fail_cooling": 1, "security_filter": 1}


@lru_cache(maxsize=1)
def _cfg() -> Dict[str, Any]:
    """读 `config/data/fetch.yaml::guard`（进程内缓存一次：配置运行期不变）。"""
    try:
        from common.util import params as params_mod

        block = (params_mod.load("data/fetch.yaml") or {}).get("guard")
        return dict(block) if isinstance(block, dict) else {}
    except Exception:                                   # noqa: BLE001
        return {}


def switch(name: str, default: bool = True) -> bool:
    """该开关是否开启（配置缺项/损坏 → `default`）。"""
    raw = _cfg().get(name)
    if raw is None:
        raw = _DEFAULTS.get(name, 1 if default else 0)
    try:
        return bool(int(raw))
    except (TypeError, ValueError):
        return default


def fail_path_of(dataset: str, market: str = "") -> str:
    """该数据集（+ 市场）的失败清单路径；未登记返回空串（= 不做冷却记账）。

    `dataset` 既接受数据集 id（`kline/cn_daily`）也接受 registry key（`tushare.kline`）：
    前者是本表的键，后者是 `refresh` / `modes` 传进来的东西。**两种都要认**——
    只认 id 时 `run_entry("tushare.kline")` 会静默拿到空路径，表现为「退市过滤和冷却
    看起来接上了、实际全关」，是最危险的一类回归。
    """
    ds = str(dataset or "")
    mkt = str(market or "").strip().lower()
    if (ds, mkt) in _FAIL_PATHS:
        return _FAIL_PATHS[(ds, mkt)]
    hits = {fail_path for (day_key, _m), fail_path in _FAIL_PATHS.items() if day_key == ds}
    if len(hits) == 1:
        return hits.pop()
    if ds not in {day_key for day_key, _m in _FAIL_PATHS}:
        try:                                   # registry key → 数据集 id（延迟 import，避免环）
            from data.sources import dataset_registry as registry

            return fail_path_of(registry.entry(ds).dataset, mkt)
        except Exception:                      # noqa: BLE001  未登记 key 就当没路径
            return ""
    return ""


# --------------------------------------------------------------------------- #
# 二、上下文
# --------------------------------------------------------------------------- #
@dataclass
class GuardCtx:
    """一次取数的横切状态（入口只读 `targets`、写 `fail()` / `done()`）。"""

    dataset: str
    market: str = ""
    targets: List[str] = field(default_factory=list)     # 过滤后**该抓**的
    cooling: List[str] = field(default_factory=list)     # 因连续失败被冷却
    delisted: List[str] = field(default_factory=list)    # 已退市
    fail_path: str = ""
    day: str = ""                                        # 退市判定的目标日
    fail_day: str = ""                                   # 冷却判定/记账日（缺省 = day）
    state: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    failed: Dict[str, str] = field(default_factory=dict)
    succeeded: List[str] = field(default_factory=list)

    @property
    def skipped(self) -> int:
        """本次被跳过的标的数（退市 + 冷却）。"""
        return len(self.delisted) + len(self.cooling)

    def fail(self, code: str, reason: str) -> None:
        """记一次单标的失败（下一次 `flush()` 时累加进冷却清单）。"""
        self.failed[str(code)] = str(reason or "")

    def done(self, code: str) -> None:
        """记一次成功（下一次 `flush()` 时从失败清单移除 → 立刻恢复重试资格）。"""
        code_text = str(code)
        if code_text not in self.succeeded:
            self.succeeded.append(code_text)

    def flush(self) -> None:
        """把已记的失败/成功写回失败清单，**并清空待写队列**（可反复调用）。

        入口必须在中途按自己的节奏调它（A 股每 100 只、港美每 10 只）：
        否则一次 8 分钟的补数被杀掉时，本轮失败次数全丢 → 坏票下轮还会重试，
        正是这套冷却要消掉的病。清空队列是为了「退出时再 flush 一次」不重复累加。
        """
        if not self.fail_path or not (self.failed or self.succeeded):
            return
        from data.store import fail_state

        day = self.fail_day or self.day
        for code, reason in self.failed.items():
            fail_state.record(self.state, code, reason, day)
        for code in self.succeeded:
            fail_state.clear(self.state, code)
        fail_state.save(self.fail_path, self.state)
        self.failed.clear()
        self.succeeded.clear()


# --------------------------------------------------------------------------- #
# 三、进入 / 退出
# --------------------------------------------------------------------------- #
def _guard_session(market: str, dataset: str) -> None:
    """交易时段守卫（盘中硬失败）。延迟 import：见模块 docstring「依赖方向」。"""
    if not market:
        return
    from data.freshness import session as session_guard

    session_guard.guard((market,), reason=f"{dataset} 取数")


@contextmanager
def scope(dataset: str, *, market: Optional[str] = None,
        targets: Sequence[str] = (),
        target_day: str = "",
        fail_day: str = "",
        market_guard: Optional[bool] = None,
        lock: Optional[bool] = None,
        fail_filter: Optional[bool] = None,
        fail_path: Optional[str] = None,
        cmd: str = "") -> Iterator[GuardCtx]:
    """包住一次取数：锁 → 交易时段 → 退市/冷却过滤 → yield → 写回失败清单。

    参数
    ----
    `dataset`     数据集 id（`kline/cn_daily`）或 registry key（`tushare.kline`），两者都认。
    `market`      `cn` / `hk` / `us`；空 = 跨市场数据集，跳过交易时段守卫。
    `targets`     入口算好的待抓清单（票级数据集才有意义；非票级传空）。
    `target_day`  退市判定的目标日（缺省今天 `YYYYMMDD`）。A 股入口应传「最近已收盘
                  交易日」（它自己做收盘校准），否则 `delist_date == target` 的边界会偏一天。
    `fail_day`    冷却判定与记账日（缺省 = `target_day`）。A 股入口改造前用「今天」判冷却、
                  用 `target` 判退市，两者不同 → 这里分开传，保证口径不变。
    `market_guard` / `lock` / `fail_filter`
                  三个开关缺省 `None` = **读 `config/data/fetch.yaml::guard`**
                  （`session_guard` / `lock` / `fail_cooling`+`security_filter`）；
                  显式传布尔时以参数为准（测试与排查用）。
    `fail_path`   失败清单落盘路径（缺省按 `fail_path_of()` 推导）。
    `cmd`         锁文件里记录的「谁在取数」（缺省 `fetch:<dataset>`）。

    退出语义：正常退出 → `flush()` 一次；异常退出 → **不写回**（与改造前
    「`_fs.save` 在 try 内、异常路径不落盘」等价），避免把失败次数重复累加。
    入口需要中途 checkpoint 时自己调 `ctx.flush()`（写完会清空待写队列，可反复调）。
    """
    mkt = str(market or "").strip().lower()
    day = str(target_day or "") or time.strftime("%Y%m%d")
    fday = str(fail_day or "") or day
    label = cmd or f"fetch:{dataset}"

    do_lock = switch("lock") if lock is None else bool(lock)
    do_guard = switch("session_guard") if market_guard is None else bool(market_guard)
    explicit_filter = fail_filter is not None
    do_filter = True if not explicit_filter else bool(fail_filter)
    do_cooling = do_filter and (True if explicit_filter else switch("fail_cooling"))
    do_security = do_filter and (True if explicit_filter else switch("security_filter"))

    if do_lock:
        acquire_lock(label)
    try:
        if do_guard:
            _guard_session(mkt, dataset)

        path = fail_path if fail_path is not None else fail_path_of(dataset, mkt)
        ctx = GuardCtx(dataset=str(dataset), market=mkt,
                       targets=[str(code_text) for code_text in (targets or ())],
                       fail_path=str(path or ""), day=day, fail_day=fday)

        if path:
            from data.store import fail_state

            # 即使不做过滤也要加载：`flush()` 必须在**已有记录**上累加，不能从空表重写
            ctx.state = fail_state.load(path)
            if (do_security or do_cooling) and ctx.targets:
                cand = ctx.targets
                if do_security:
                    from data.store import securities as security

                    cand, ctx.delisted = security.skip_codes(mkt, cand, day)
                if do_cooling:
                    cand, ctx.cooling = fail_state.filter_codes(ctx.state, cand, fday)
                ctx.targets = cand
                if ctx.delisted or ctx.cooling:
                    print(f"[guard] {dataset} 跳过 已退市 {len(ctx.delisted)} 只"
                          f"{list(ctx.delisted[:5])}、冷却中 {len(ctx.cooling)} 只"
                          f"{list(ctx.cooling[:5])}", flush=True)

        ok_exit = False
        try:
            yield ctx
            ok_exit = True
        finally:
            # 异常路径不写回：与改造前「`_fs.save` 在 try 内」等价，
            # 避免入口中途崩掉时把失败次数重复累加（冷却会因此提前触发）。
            if ok_exit:
                ctx.flush()
    finally:
        if do_lock:
            release_lock()


# --------------------------------------------------------------------------- #
# 四、统一执行器（调用方不再直接调入口函数）
# --------------------------------------------------------------------------- #
def run_entry(dataset: str, params: Optional[Mapping[str, Any]] = None, *,
              market: Optional[str] = None,
              lock: Optional[bool] = None,
              market_guard: Optional[bool] = None,
              fail_filter: Optional[bool] = None,
              fail_path: Optional[str] = None,
              cmd: str = "") -> FetchResult:
    """查注册表 → 包 `scope()` → 调入口 → 归一为 `FetchResult`。

    与「直接 import 入口函数」的区别只有一处：**横切检查由本函数负责**，
    入口内部可以假设「已经在收盘后、已经持锁」。

    参数校验是机械的：`params` 里的键必须是该条目登记的规范参数或专有参数
    （`data.sources.dataset_registry`），拼错会**报错**而不是被入口的 `**kwargs` 悄悄吃掉。
    """
    from data.sources import dataset_registry as registry

    e = registry.entry(dataset)
    if not e.func:
        raise SystemExit(
            f"[guard] {e.key} 没有落盘入口（只是被门面调用的细粒度函数），不能走 run_entry")
    kw = dict(params or {})
    allowed = set(e.params) | set(e.extra)
    unknown = sorted(set(kw) - allowed)
    if unknown:
        raise SystemExit(
            f"[guard] {e.key} 不认识参数 {unknown}"
            f"（规范 {sorted(e.params)} / 专有 {list(e.extra)}）；"
            f"新参数要先在 data.sources.dataset_registry 登记")

    mkt = str(market or e.market or "")
    fn = getattr(registry.module(dataset), e.entry)
    # 传 `e.dataset`（不是入参）：入参可能是 registry key，路径表按数据集 id 建，
    # 混着传会让 `fail_path_of` 回退到「按 key 反解」——能work但多一跳，且日志里的
    # 数据集名不统一。统一成 id，`fail_path_of` 仍保留 key 兼容（手工调用方会用）。
    with scope(e.dataset, market=mkt, lock=lock, market_guard=market_guard,
             fail_filter=fail_filter, fail_path=fail_path,
             cmd=cmd or f"fetch:{e.key}"):
        raw = fn(**kw)
    return FetchResult.require(e.dataset, raw)
