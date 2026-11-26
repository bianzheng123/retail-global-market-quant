# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/securities.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:meta/security_status

统一证券状态（上市 / 退市）—— **一个市场一张表，抓数入口只调一个过滤函数**（2026-11-10）。

## 为什么要有它

抓数前必须回答一个问题：**这只票现在还该不该请求**。三个市场原本各答各的：

| 市场 | 原判据 | 问题 |
|---|---|---|
| A 股 | `fetch_data._delisted_codes()` 读 `data/meta/stock_list.delist_date` | 判据只存在于一个脚本里，别的入口（财务/资金流）不共享 |
| 美股 | **没有** | 退市票留在成分池里，每轮都请求、每轮都失败（实测 `INDV` 三个月都在试） |
| 港股 | **没有** | 同上 |

统一后：`skip_codes(market, codes, target)` 一个函数回答「哪些该跳过」，三市场行为一致；
退市事实落在 `data/meta/security_status/<market>.parquet`，可被任何入口读，也可被人查。

## 存储契约

`data/meta/security_status/<market>.parquet`，列式 dict（与项目其它 metadata 同构）：

| 列 | 含义 |
|---|---|
| `ts_code` | 代码（cn `600000.SH` / us `AAPL` / hk `00700.HK`） |
| `list_date` | 上市日 `YYYYMMDD`；源不给则为空串 |
| `delist_date` | 退市日 `YYYYMMDD`；**源给了才填**（美股富途只给 `delisting` 布尔，不给日期 → 留空串，靠 `status` 判定） |
| `status` | `0`=在市 / `1`=已退市 / `9`=未知（表里没有该票时的语义） |
| `source` | 事实来源（`tushare:stock_basic` / `futu:stock_basicinfo` …），用于追溯 |
| `updated_at` | 该行写入日期 |

## 判据（`skip_codes`）

```
status == 1                                    → 跳过（已知退市，**不再请求**）
delist_date 非空 且 delist_date < target       → 跳过（日期判据，A 股历史口径）
delist_date == target                          → **不跳**（当日可能还有行情，与旧 `_delisted_codes` 一致）
status 未知（表里没有这只票）                    → **不跳**（保守：宁多抓一次，不漏数）
状态表本身读不到 / 损坏                          → **全部不跳**（新增依赖不得阻断抓数）
```

最后两条是刻意的：这张表是**优化件**，不是正确性前提。它挂了最多多抓几次，绝不能让抓数停摆。
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

#: 支持的市场（与 `data.contract.board` 的市场词表一致）
MARKETS: Tuple[str, ...] = ("cn", "us", "hk")

#: 状态枚举：写进 parquet 的 `status` 列
STATUS_LISTED = 0
STATUS_DELISTED = 1
STATUS_UNKNOWN = 9

#: 列（顺序固定，schema 稳定；新增列要同步文档）
COLS: Tuple[str, ...] = ("ts_code", "list_date", "delist_date", "status", "source", "updated_at")


def _meta_dir() -> str:
    from data.store import paths as _cfg

    return os.path.join(_cfg.META, "security_status")


def path_of(market: str) -> str:
    """状态表路径（不保证存在）。"""
    return os.path.join(_meta_dir(), "%s.parquet" % str(market).strip().lower())


# --------------------------------------------------------------------------- #
# 一、读写
# --------------------------------------------------------------------------- #
def load(market: str) -> Dict[str, Dict[str, Any]]:
    """读状态表 → `{ts_code: {list_date, delist_date, status, source, updated_at}}`。

    **读不到返回空字典**（调用方按「全部未知」处理 = 不跳过任何票）。
    """
    from common.util.io import load_json

    fp = path_of(market)
    if not os.path.exists(fp):
        return {}
    try:
        rec = load_json(fp, None) or {}
    except Exception:                                   # noqa: BLE001  损坏不阻断抓数
        return {}
    codes = rec.get("ts_code") or []
    out: Dict[str, Dict[str, Any]] = {}
    for i, code in enumerate(codes):
        def _at(col: Any) -> Any:
            value = rec.get(col) or []
            return value[i] if i < len(value) else None

        out[str(code)] = {
            "list_date": str(_at("list_date") or ""),
            "delist_date": str(_at("delist_date") or ""),
            "status": int(_at("status") if _at("status") is not None else STATUS_UNKNOWN),
            "source": str(_at("source") or ""),
            "updated_at": str(_at("updated_at") or ""),
        }
    return out


def save(market: str, state: Dict[str, Dict[str, Any]], *, source: str = "") -> str:
    """写状态表（覆盖写）。返回路径；`state` 为空时不落盘（避免把表写成空）。"""
    from common.util.io import ensure_dir, save_json

    if not state:
        raise ValueError("[security] 状态为空，拒绝落盘（检查上游是否真的抓到了清单）")
    today = time.strftime("%Y%m%d")
    rec: Dict[str, List[Any]] = {column_name: [] for column_name in COLS}
    for code in sorted(state):
        info = state[code] or {}
        rec["ts_code"].append(str(code))
        rec["list_date"].append(str(info.get("list_date") or ""))
        rec["delist_date"].append(str(info.get("delist_date") or ""))
        rec["status"].append(int(info.get("status", STATUS_UNKNOWN)))
        rec["source"].append(str(info.get("source") or source or ""))
        rec["updated_at"].append(str(info.get("updated_at") or today))
    ensure_dir(_meta_dir())
    fp = path_of(market)
    save_json(rec, fp, meta={"ts_code": "SECURITY_STATUS_%s" % str(market).upper(),
                             "source": source or "mixed",
                             "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return fp


# --------------------------------------------------------------------------- #
# 二、从各市场原始清单生成
# --------------------------------------------------------------------------- #
def build_cn(*, stock_list: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """A 股状态 ← `data/meta/stock_list`（tushare `stock_basic`：`list_date`/`delist_date`/`list_status`）。

    `list_status`：`L` 上市 / `D` 退市 / `P` 暂停上市。暂停上市按**在市**处理（还可能复牌），
    只有 `delist_date` 非空才算退市——与旧 `_delisted_codes` 口径一致。
    """
    from common.util.io import load_json

    if stock_list is None:
        from data.store import paths as _cfg

        stock_list = load_json(_cfg.STOCK_LIST, {}) or {}
    out: Dict[str, Dict[str, Any]] = {}
    for code, info in (stock_list or {}).items():
        info = info or {}
        dd = str(info.get("delist_date") or "")
        out[str(code)] = {
            "list_date": str(info.get("list_date") or ""),
            "delist_date": dd,
            "status": STATUS_DELISTED if dd else STATUS_LISTED,
            "source": "tushare:stock_basic",
        }
    return out


def _date8(value: Any) -> str:
    """`2024-03-20` / `20240320` / `''` → `YYYYMMDD`（空 = 空串）。"""
    text_value = str(value or "").strip()
    if not text_value:
        return ""
    return text_value.replace("-", "").replace("/", "")[:8]


def build_from_basicinfo(rows: Iterable[Any], *, market: str,
                         source: str = "futu:stock_basicinfo") -> Dict[str, Dict[str, Any]]:
    """美股 / 港股状态 ← 富途 `get_stock_basicinfo` 的行（DataFrame 或 list[dict]）。

    源字段：`code`（`US.AAPL` / `HK.00700`）、`listing_date`（`YYYY-MM-DD`）、`delisting`（布尔）。
    **富途不给退市日期**，只给「当前是否已退市」→ `delist_date` 留空、靠 `status` 判定；
    因此一旦标成 `DELISTED` 就不会再请求（除非重新刷新状态且源改口）。

    实测（2026-11-10）：`US.INDV` → `delisting=True`、`listing_date=''`、`lot_size=0`（真退市）；
    `US.MMED` → `delisting=False`（在市，它的抓数失败是源脏数据，不该被当成退市跳过）。
    """
    if hasattr(rows, "to_dict"):                        # DataFrame
        rows = rows.to_dict("records")
    pfx = {"us": "US.", "hk": "HK."}.get(str(market).lower(), "")
    out: Dict[str, Dict[str, Any]] = {}
    for record in rows or ():
        code = str(record.get("code") or "")
        if not code:
            continue
        if pfx and code.upper().startswith(pfx):
            code = code[len(pfx):]
        delisted = bool(record.get("delisting"))
        out[code.strip().upper()] = {
            "list_date": _date8(record.get("listing_date")),
            "delist_date": "",                          # 源不提供日期，只给布尔
            "status": STATUS_DELISTED if delisted else STATUS_LISTED,
            "source": source,
        }
    return out


# --------------------------------------------------------------------------- #
# 三、抓数过滤（三市场唯一入口）
# --------------------------------------------------------------------------- #
def enabled() -> bool:
    """退市过滤总开关（真身 `config/data/fetch.yaml::security.enabled`，缺省开）。

    关掉只会多抓、不会漏数，用于排查「某只票明明该抓却被跳过」。
    """
    try:
        from common.util import params as params_mod

        config_dict = params_mod.load("data/fetch.yaml") or {}
        return bool(int((config_dict.get("security") or {}).get("enabled", 1)))
    except Exception:                                   # noqa: BLE001
        return True


def is_delisted(info: Dict[str, Any], target: str) -> bool:
    """单票判据：该票在 `target` 日是否已退市（决定「不抓」）。"""
    if not info:
        return False
    if int(info.get("status", STATUS_UNKNOWN)) == STATUS_DELISTED:
        return True
    dd = str(info.get("delist_date") or "")
    # `delist_date == target` 不算退市：当日可能还有行情（与旧 `_delisted_codes` 一致）
    return bool(dd) and dd < str(target)


def delisted_codes(market: str, target: str) -> set:
    """该市场在 `target` 日之前已退市的代码集合。

    **A 股在状态表不存在时回退到现算 `stock_list`**（2026-11-10）：新表上线前 A 股已有
    成熟判据，不能因为「表还没生成」就丢掉退市过滤。us/hk 没有历史判据，读不到就是空集。
    """
    state = load(market)
    if not state and str(market).lower() == "cn":
        try:
            state = build_cn()
        except Exception:                               # noqa: BLE001
            return set()
    return {column_name for column_name, info in state.items() if is_delisted(info, target)}


def skip_codes(market: str, codes: Sequence[str], target: str
               ) -> Tuple[List[str], List[str]]:
    """把 `codes` 拆成 `(该抓的, 跳过的)`。

    **任何异常都退化为「全部该抓」**：这张表是优化件，不是正确性前提——
    它挂了最多多抓几次，绝不能让抓数停摆。
    """
    todo = [str(column_name) for column_name in codes]
    if not enabled():
        return todo, []
    try:
        state = load(market)
    except Exception:                                   # noqa: BLE001
        return todo, []
    if not state:
        return todo, []
    keep, skip = [], []
    for column_name in todo:
        (skip if is_delisted(state.get(column_name) or {}, target) else keep).append(column_name)
    return keep, skip


def describe(market: str) -> str:
    """人读摘要（日志/自检用）。"""
    state = load(market)
    if not state:
        return "%s: 状态表不存在（抓数不做退市过滤）" % market
    n_del = sum(1 for value in state.values() if int(value.get("status", STATUS_UNKNOWN)) == STATUS_DELISTED)
    n_date = sum(1 for value in state.values() if str(value.get("delist_date") or ""))
    return "%s: %d 只（已退市 %d，含退市日期 %d）" % (market, len(state), n_del, n_date)


__all__ = [
    "COLS",
    "MARKETS",
    "STATUS_DELISTED",
    "STATUS_LISTED",
    "STATUS_UNKNOWN",
    "build_cn",
    "build_from_basicinfo",
    "delisted_codes",
    "describe",
    "enabled",
    "is_delisted",
    "load",
    "path_of",
    "save",
    "skip_codes",
]
