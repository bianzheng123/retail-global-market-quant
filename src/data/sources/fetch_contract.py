# -*- coding: utf-8 -*-
"""`data.sources.fetch_contract`：**取数入口的统一契约**（输入参数族 + 返回形状）。

为什么要这一层（2026-11-12 重构）：改造前 `src/data/sources/` 里 30 多个取数入口的
输入输出各写一套——返回值有 `None` / `int` / `dict` / `tuple` / 裸 `DataFrame` 五种，
参数有的要求调用方先构造 `(pro, limiter)` 再塞进来，代码归一的 `_split` / `_as_code_list`
各模块各写一份。结果是：编排层 `data/refresh.py` 无法判断「这一步到底算不算成功」，
只能把非 `int` 的返回值一律当成功（`rc = 0 if not isinstance(rc, int) else rc`），
新增一个源就得再猜一次这套约定。

本模块只做三件事，**不 import 任何源模块、不 import `data.store`**（依赖方向：源 → 本模块）：

1. `FetchResult`：所有取数入口的唯一返回形状。`detail` 里放该数据集专有的旧式返回值
   （路径、子表状态、耗时…），保证「统一形状」不是「丢掉信息」。
2. `CANONICAL_PARAMS`：规范参数族。每个入口**只声明自己真正支持的子集**，
   专有参数（`tasks` / `force` / `adjust` / `boards` / `no_cap` …）必须在
   `data.sources.dataset_registry` 的 `extra` 里登记——不允许隐式透传。
3. `norm_codes()` / `norm_window()`：代码与区间归一的**唯一实现**。

约定（由 `scripts/smoke.py` 的注册表一致性项机械校验，不靠人记）：

```
def fetch_xxx(*, codes=None, start=None, end=None, refresh=False, limit=None,
              dry_run=False) -> FetchResult: ...
```

· 入口函数一律 **keyword-only**（禁止位置参数：`fetch_index_daily(pro, limiter, start)` 这种
  「先给我一套限流器」的调用面已废除，入口内部自建）；
· 返回注解必须是 `FetchResult`；失败要么抛异常（硬失败，编排层停链路），
  要么把「单标的失败清单」放进 `failures`（软失败，链路继续、结果标不 ok）。

编排层（`data/sources/guard.py::run_entry`、`data/refresh.py`）只认 `FetchResult`：
入口返回别的类型即硬失败，不做形状归一。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

__all__ = [
    "CANONICAL_PARAMS",
    "FetchResult",
    "acquire_lock",
    "norm_codes",
    "norm_window",
    "release_lock",
]

#: 规范参数族（顺序即文档/注册表里的展示顺序）。
#: 入口只声明自己支持的子集；语义统一：
#:   codes   —— 按票采集的抓数名单（逗号串或可迭代；`None` = 该数据集按自身上界/清单兜底）
#:   start   —— 区间起点 `YYYYMMDD`（`None` = 沿用该数据集的增量口径）
#:   end     —— 区间终点 `YYYYMMDD`（`None` = 最新已收盘交易日）
#:   refresh —— 忽略「存在即跳过」，按区间全量重抓
#:   limit   —— 只处理前 N 个目标（交易日或标的，数据集自己解释；小样本试跑用）
#:   dry_run —— 只算待抓清单 / 只统计，不联网写盘
CANONICAL_PARAMS: Tuple[str, ...] = ("codes", "start", "end", "refresh", "limit", "dry_run")

#: 取数模式词表（`data.sources.modes` 的三个门面 = 这里的三项）。
#:
#: | 模式 | 含义 | 谁用 |
#: |---|---|---|
#: | `incremental` | 按本地缺口补那一段（日线/估值这类逐日推进的数据集） | 每日链路 |
#: | `snapshot` | 整段重抓 / 覆盖写（清单、快照、全量重建类） | 口径调整后重建 |
#: | `lazy` | 低频数据集：先过「额度→已最新→最小间隔→源上有没有新数据」四道闸 | 财务/两融/期货基差 |
#:
#: 放在契约层（而非 `modes.py`）是因为 `registry.validate()` 要用它做静态校验，
#: 而 `registry → modes` 会成环（`modes` 必须 import `registry`）。
MODES: Tuple[str, str, str] = ("incremental", "snapshot", "lazy")

_DIGITS_RE = re.compile(r"\D+")


def norm_codes(codes: Optional[Any]) -> Tuple[str, ...]:
    """代码入参归一：`"600519.SH, aapl"` 或任意可迭代 → 去空白大写的去重元组。

    去重保序（日志里看得到调用方给的顺序）；空值返回空元组，让调用方自己决定
    「空 = 兜底」还是「空 = 报错」，本函数不替它做决定。
    """
    if codes is None:
        return ()
    if isinstance(codes, str):
        items: Iterable[Any] = codes.split(",")
    else:
        items = codes
    out = []
    for item_code in items:
        text_value = str(item_code).strip().upper()
        if text_value and text_value not in out:
            out.append(text_value)
    return tuple(out)


def norm_window(start: Optional[Any], end: Optional[Any]) -> Tuple[Optional[str], Optional[str]]:
    """区间归一成 `(YYYYMMDD, YYYYMMDD)`；`None` 原样保留（= 该数据集的缺省口径）。

    接受 `20260101` / `2026-01-01` / `datetime`/`date`（取前 8 位数字），
    非空但无法解析 → `SystemExit`（口径不符就该快速失败，不允许静默当成 None）。
    """
    return _one_day(start, "start"), _one_day(end, "end")


def _one_day(value: Optional[Any], label: str) -> Optional[str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    text = value.strftime("%Y%m%d") if hasattr(value, "strftime") else str(value)
    digits = _DIGITS_RE.sub("", text)
    if len(digits) < 8:
        raise SystemExit(f"[sources.api] {label} 非法：{value!r}（需 YYYYMMDD 或 YYYY-MM-DD）")
    return digits[:8]


def acquire_lock(cmd: str) -> None:
    """取数并发锁（同一时刻只允许一个进程写 `data/`）。

    为什么要一个统一入口：改造前「哪个入口持锁」是各模块自己决定的事，
    出现过「手工脚本绕过锁」的事故。口径仍只有一份实现（`data.store._data_lock`），
    这里只是把「入口第一步先拿锁」这一横切关注点收敛到契约层，`cmd` 换成新模块名便于排障
    （锁文件里记的是 `cmd`，`python scripts/fetch.py lock-status` 直接看到谁在跑）。

    **成对使用**：正常调用方不直接调本函数，而是用 `data.sources.guard.run()`
    （它保证 `finally` 里 `release_lock`）。直接调时必须自己配对，否则锁会留到进程退出。
    """
    from data.store import _data_lock

    _data_lock.acquire(cmd)


def release_lock() -> None:
    """释放一层取数锁（与 `acquire_lock` 成对；引用计数归零才真正解锁）。

    `_data_lock` 是进程级可重入的（引用计数），因此「编排层持锁 + 每个入口再进一层」
    是安全的：任一层释放只减计数，不会把整把锁放给别人。
    """
    from data.store import _data_lock

    _data_lock.release()


@dataclass
class FetchResult:
    """一次取数入口调用的统一结果。

    `ok` 与 `failures` 是**两个维度**：`ok=False` 表示「本次目标整体没达成」
    （例如行情源未发布、名单为空、一只都没成功），`failures` 表示「个别标的失败」——
    后者不阻断链路（沿用各采集模块既有的「失败清单 + 冷却重试」口径）。

    ⚠️ 2026-11-13 修：`exit_code` **只看 `ok`**，不再把 `failures` 折算成退出码。
    旧实现 `0 if (ok and not failures) else 1` 与本 docstring 自相矛盾，后果是
    「池内一只 REITs 抓不到 → 整个 us 日线步骤 exit=1 → 编排层停链路 →
    宽表再也推不到最新 → 全策略 stale」，比个别标的缺失严重得多。
    要停链路必须显式 `FetchResult.failed(...)`（或 `ok=False`）。
    """

    dataset: str                                              # 数据集 id（见 `data.sources.dataset_registry`）
    ok: bool = True
    rows: int = 0                                             # 本次落盘/更新行数（-1 = 该数据集不适用）
    written: Dict[str, int] = field(default_factory=dict)      # 按子产物细分（表名/年份 → 行数）
    skipped: int = 0                                          # 「存在即跳过」的目标数
    failures: Dict[str, str] = field(default_factory=dict)     # {标的: 原因}（软失败）
    detail: Dict[str, Any] = field(default_factory=dict)       # 该数据集专有信息（路径/耗时/子表状态）

    # ---- 结果派生 ----
    @property
    def exit_code(self) -> int:
        """进程退出码：0 = 本次目标达成（含「个别标的失败」），1 = 整体未达成。"""
        return 0 if self.ok else 1

    def describe(self) -> str:
        """一行摘要（日志用；不含 dataset 前缀，调用方自己拼）。"""
        bits = []
        if self.rows:
            bits.append(f"{self.rows} 行")
        if self.written:
            bits.append("写 " + "/".join(f"{k}={value}" for k, value in self.written.items()))
        if self.skipped:
            bits.append(f"跳过 {self.skipped}")
        if self.failures:
            bits.append(f"失败 {len(self.failures)}")
        return "，".join(bits) or "完成"

    # ---- 构造器 ----
    @classmethod
    def done(cls, dataset: str, **kwargs: Any) -> "FetchResult":
        """成功结果（`**kwargs` 同字段名，便于一行构造）。"""
        return cls(dataset=dataset, **kwargs)

    @classmethod
    def failed(cls, dataset: str, reason: str, **kwargs: Any) -> "FetchResult":
        """整体未达成（不抛异常时用；`reason` 落 `detail["reason"]`）。"""
        detail = dict(kwargs.pop("detail", {}) or {})
        detail.setdefault("reason", reason)
        return cls(dataset=dataset, ok=False, detail=detail, **kwargs)

    @classmethod
    def require(cls, dataset: str, value: Any) -> "FetchResult":
        """断言入口返回值就是 `FetchResult`（形状不符即硬失败，不做归一）。"""
        if not isinstance(value, FetchResult):
            raise SystemExit(
                f"[fetch-contract] {dataset} 的入口返回 {type(value).__name__}，"
                f"必须是 FetchResult（见 data/sources/fetch_contract.py 的约定）")
        return value
