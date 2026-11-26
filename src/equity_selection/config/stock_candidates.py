# -*- coding: utf-8 -*-
"""equity_selection.config.stock_candidates：`stock_candidates` 的**类型分型与四条硬校验**（唯一实现）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: equity_selection/config/stock_candidates.py

## 为什么要分型（2026-11-18 用户口径）

`stock_candidates` 以前是「可以为空、只写时间轴」——于是「买一条指数」和「选一篮子股票」
在配置层长得一样，`method: index` 还得在 `para.index.key` 里把指数再写一遍（同一事实两处写）。
现在改成**强制声明类型**：

```yaml
# 指数线：买**一条标的**（官方指数 或 自建指数净值）
stock_candidates: {kind: index, collection: hsi,  start: "20160101", end: "now"}

# 选股线：候选**集合**
stock_candidates: {kind: pool,  collection: smallFreeCapLiq, start: "20170103", end: "now"}
```

`kind` 与 `collection` **不能互相串通**：`kind: index` 只认「能解析成一条可买净值」的名字
（`official_index.yaml` 10 条 + `config/benchmark/custom/*` 自建指数）；`kind: pool` 只认
`config/equity_candidates/*.yaml` 的池名。写错类型、漏写、写空一律在**装载期**报错，
不做「有 market 就猜 pool」这类静默推断（那又会回到「跑起来但其实是另一种东西」）。

## 四条校验

| 校验 | 规则 |
|---|---|
| ① `kind` 必填 | 只能 `index` / `pool`（大小写不敏感，落盘归一为小写） |
| ② `kind` ↔ `method` | `index`↔`index`；`pool`↔`multifactor`/`earnings_trend`。交叉报错——**`index` 线不能拿多只股票的候选池** |
| ③ `kind: index` 的 `collection` | `benchmark.registry.get()` 可解析（官方/自建指数），且**不能**只是池名；返回值归一成注册表**规范键**（`canonical_timing_key`，大小写不敏感） |
| ④ `kind: pool` 的 `collection` | 必须在 `POOL_RULES`；若是官方指数 → 「官方指数没有成分股，不能当候选池」 |
| ⑤ `start`/`end` | `window="train"` 两个都必填（`end` 允许 `now`）；`window="predict"` 只要求 kind+collection（不写 end） |

调用方（三处，禁止各写一套 `if kind == ...`）：
`config/train_loader.py`（训练装载）、`index/delivery.py`（交付物写回）、
`scripts/check_train_template.py`（模板字段校验）。
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

__all__ = ["KINDS", "KEY_FIELDS", "index_key_of", "is_index", "resolve"]

#: 允许的类型
KINDS: Tuple[str, ...] = ("index", "pool")

#: `stock_candidates` 的全部合法键（只写「口径」，不含内联池字段——那些由指数 yaml 提供）
KEY_FIELDS: Tuple[str, ...] = ("kind", "collection", "start", "end")

#: 允许 `kind: index` 的 method（其余 method 只能 pool）
_INDEX_METHODS = ("index",)
_POOL_METHODS = ("multifactor", "earnings_trend")


def _fail(where: str, reason: str) -> None:
    raise SystemExit(f"[stock_candidates] {where}：{reason}")


def _kind_of(block: Mapping[str, Any], where: str) -> str:
    raw = block.get("kind")
    if raw in (None, ""):
        _fail(where, "缺 `kind`（必填）：这是一次**买一条标的**还是**选一个集合**？\n"
                     "  指数线写 `kind: index` + `collection: <指数名>`（如 hsi / smallFreeCapLiq）；\n"
                     "  选股线写 `kind: pool`  + `collection: <池名>`（如 smallFreeCapLiq）。")
    kind = str(raw).strip().lower()
    if kind not in KINDS:
        _fail(where, f"`kind={raw!r}` 非法；只能是 {list(KINDS)}"
                     "（index = 买一条标的；pool = 选一个集合）")
    return kind


def _collection_of(block: Mapping[str, Any], where: str, *, allow_empty: bool = False) -> str:
    raw = block.get("collection")
    key = str(raw or "").strip()
    if not key:
        if allow_empty:
            return ""
        _fail(where, "缺 `collection`（必填）：`kind: index` 填指数名、`kind: pool` 填池名；"
                     "不再允许「只写 start/end 不填集合」的写法。")
    return key


def _check_method(kind: str, method: Any, where: str) -> None:
    mth = str(method or "").strip()
    if not mth:
        return                                   # method 的必填性由 strategy_method 校验
    if kind == "index" and mth not in _INDEX_METHODS:
        _fail(where, f"`kind: index` 只用于 `method: index`（当前 {mth!r}）。\n"
                     "  指数线只能买**一条**标的：`method: index` 不能拿多只股票的候选池选股。")
    if kind == "pool" and mth not in _POOL_METHODS:
        _fail(where, f"`kind: pool` 只用于选股线（multifactor / earnings_trend，当前 {mth!r}）。\n"
                     "  要买一条指数请改用 `method: index` + `kind: index`。")


def _check_index_key(key: str, where: str) -> str:
    """`kind: index`：必须能解析成一条可买净值（官方指数或自建指数）；返回注册表**规范键**。

    注册表键是 camelCase（`smallFreeCap2k` / `smallFreeCapLiq`），用户写全小写也必须能解析——
    统一交给 `benchmark.canonical_timing_key()` 归一，**不能**自己 `.lower()` 后比键
    （2026-11-25「smallfreecap2k 未知」即此因：官方指数 hs300/cyb 全小写，只有自建指数会撞上）。
    """
    from benchmark import canonical_timing_key                  # noqa: PLC0415 破环
    from benchmark import registry as bench_registry            # noqa: PLC0415 破环

    canonical = canonical_timing_key(key)
    try:
        index_obj = bench_registry.get(canonical)
    except Exception as exc:                                    # noqa: BLE001
        _fail(where, f"`collection={key!r}` 解析失败：{exc}")
    if index_obj is None:
        from benchmark.custom.pool_rules import POOL_RULES       # noqa: PLC0415
        hint = ("（这是**候选池名**，不是可买指数；要买这条池合成的指数请写对应的自建指数名，"
                "如 `smallFreeCapLiq` / `smallFreeCapLiqEtf`）" if canonical in POOL_RULES else "")
        _fail(where, f"`kind: index` 的 `collection={key!r}` 不在基准注册表里{hint}。\n"
                     f"  可选（部分）：{sorted(bench_registry.benchmark_choices())[:12]} …")
    return canonical


def _check_pool_key(key: str, where: str) -> None:
    """`kind: pool`：必须是候选池名；官方指数没有成分股，不能当池。"""
    from benchmark.custom.pool_rules import POOL_RULES          # noqa: PLC0415 破环

    if key in POOL_RULES:
        return
    from benchmark import registry as bench_registry            # noqa: PLC0415
    if bench_registry.get(key) is not None:
        _fail(where, f"`kind: pool` 的 `collection={key!r}` 是一条**官方/自建指数**，"
                     "官方指数没有成分股，不能当候选池。\n"
                     "  要买这条指数请改写 `kind: index` + `method: index`。")
    _fail(where, f"`kind: pool` 的 `collection={key!r}` 不存在；"
                 f"可用池：{sorted(POOL_RULES)}（目录 config/equity_candidates/）")


def _check_window(block: Mapping[str, Any], where: str, window: str) -> Tuple[str, str]:
    if str(window) == "predict":
        start = str(block.get("start") or "").strip()
        if str(block.get("end") or "").strip() not in ("", "null", "None"):
            _fail(where, "`predict.yaml`（交付物）**不写 `end`**：区间末端跟着训练期冻结，"
                         "显式写死会让交付物与训练读数脱钩。")
        return start, ""
    start = str(block.get("start") or "").strip()
    end = str(block.get("end") or "").strip()
    if not start:
        _fail(where, "缺 `start`（必填）：折几何由轴起点派生，不写会让折月退回 201001、白算十几年。")
    if not end:
        _fail(where, "缺 `end`（必填）：写 `now` 表示跑到数据末端（最晚今天），或写 YYYYMMDD 提前截止。")
    return start, end


def resolve(block: Any, *, method: Any = "", where: str = "stock_candidates",
            window: str = "train") -> Dict[str, str]:
    """校验并归一 `stock_candidates` → `{kind, collection, start, end}`（不展开池）。

    `window="train"`（训练配置）要求 start/end 都写；`window="predict"`（交付物）不要求、
    且显式写 `end` 视为违规。返回的 dict 可直接回写进 `blocks["stock_candidates"]`。
    """
    raw = dict(block or {})
    kind = _kind_of(raw, where)
    _check_method(kind, method, where)
    # 非 A 股（us/hk）没有 `config/equity_candidates/*.yaml` 的具名池，候选集合是内联 `boards`：
    # 这类池允许不写 `collection`（A 股仍然必填，避免「只写 start/end 不填集合」）。
    market = str(raw.get("market") or "").strip().lower()
    inline_pool = kind == "pool" and market not in ("", "cn") and bool(raw.get("boards"))
    collection = _collection_of(raw, where, allow_empty=inline_pool)
    if kind == "index":
        collection = _check_index_key(collection, where)        # 归一成注册表规范键
    elif collection:
        _check_pool_key(collection, where)
    start, end = _check_window(raw, where, window)
    # 非 A 股内联池（`boards` 直接给）：保留原块（`market` / `boards` … 是它唯一的范围真身），
    # 且**不写空的 collection**（`pool_ref.expand` 靠「缺键 + 非 cn」识别内联池）。
    if inline_pool:
        out = {str(k): v for k, v in raw.items()}
        out["kind"] = kind
    else:
        out = {"kind": kind}
        if collection:
            out["collection"] = collection
    if start:
        out["start"] = start
    if end:
        out["end"] = end
    return out


def index_key_of(block: Any, *, where: str = "stock_candidates") -> str:
    """`kind: index` 的 collection（= 要买的那条指数，规范键）；非 index 直接报错。"""
    raw = dict(block or {})
    if _kind_of(raw, where) != "index":
        _fail(where, f"`kind={raw.get('kind')!r}` 没有「要买的指数」：本函数只对 `kind: index` 有意义")
    return _check_index_key(_collection_of(raw, where), where)


def is_index(block: Any) -> bool:
    """`kind: index`？（不做校验，只读已归一的块；给分发点用）"""
    return str(dict(block or {}).get("kind") or "").strip().lower() == "index"
