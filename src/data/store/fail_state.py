# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/fail_state.py

抓数失败的**统一冷却**（2026-11-10 从 `sources/data/sources/fetch_contract.py` 上提，三市场共用）。

## 为什么上提

A 股日线早就有这套机制（`FAIL_SKIP_AFTER=2` + `FAIL_COOLDOWN_DAYS=30`）：
连续失败 2 次进冷却，30 天后自动重试一次，复牌/补录可自愈。
但美股、港股**完全没有**——坏票（退市、源脏数据）每轮都请求、每轮都失败：

```
实测 2026-11-10 美股：池 1500 只，其中 2 只永久失败（INDV 退市 / MMED 源脏数据），
每轮多 2 次请求；补因子那轮 1070 只坏票每轮都重试，白烧 12.5 分钟。
```

三市场逻辑统一后，这类票的代价从「每轮都付」降到「每 30 天付一次」。

## 存储契约

沿用各市场已有的 fail 报告文件（不改路径，避免下游与运维脚本失效）：

```
data/kline/ashare_daily/kline_fail.parquet   （A 股）
data/kline/us_daily/us_kline_fail.parquet    （美股）
data/kline/hk_daily/hk_kline_fail.parquet    （港股）
```

值是 `{reason, fail_count, last_try_day}`（`normalize` 只认这个形状）。

## 判据

```
fail_count >= skip_after(2) 且 (today - last_try_day) < cooldown_days(30)  → 跳过
其余（含「没有尝试日期」）                                                  → 允许再试一次
成功后 pop 掉该票 → 立刻恢复
```
"""
from __future__ import annotations

import os
from datetime import date
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: 缺省阈值（真身 `config/data/fetch.yaml::fetch_fail`）
_DEFAULTS: Dict[str, Any] = {"skip_after": 2, "cooldown_days": 30}


def cfg(values: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """生效阈值（配置 ⊕ 缺省）。"""
    out = dict(_DEFAULTS)
    block: Optional[Mapping[str, Any]] = values
    if block is None:
        try:
            from common.util import params as params_mod

            loaded = params_mod.load("data/fetch.yaml") or {}
            raw = loaded.get("fetch_fail")
            block = raw if isinstance(raw, dict) else None
        except Exception:                               # noqa: BLE001
            block = None
    if block:
        out.update({k: state_value for k, state_value in block.items() if state_value is not None})
    return out


def normalize(raw: Optional[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """失败清单归一：`{code: {reason, fail_count, last_try_day}}`（值不是映射直接报错）。"""
    out: Dict[str, Dict[str, Any]] = {}
    for code, state_value in (raw or {}).items():
        if not isinstance(state_value, Mapping):
            raise SystemExit(
                f"[fail-state] {code} 的记录不是映射：{state_value!r}"
                f"（应为 {{reason, fail_count, last_try_day}}）")
        out[str(code)] = {"reason": str(state_value.get("reason") or ""),
                          "fail_count": int(state_value.get("fail_count") or 1),
                          "last_try_day": str(state_value.get("last_try_day") or "")}
    return out


def skip(state: Mapping[str, Any], code: str, today: str) -> bool:
    """该票是否处于冷却期（连续失败 ≥ 阈值，且距上次尝试 < 冷却天数）。"""
    rec = (state or {}).get(str(code)) or {}
    try:
        n = int(rec.get("fail_count") or 0)
    except (TypeError, ValueError):
        n = 0
    limit = int(cfg().get("skip_after") or 2)
    if n < limit:
        return False
    last = str(rec.get("last_try_day") or "")
    if not last:
        return False                      # 旧记录没有日期 → 允许再试一次（随后写入日期）
    try:
        d1 = date(int(last[:4]), int(last[4:6]), int(last[6:8]))
        d2 = date(int(today[:4]), int(today[4:6]), int(today[6:8]))
    except ValueError:
        return False
    return (d2 - d1).days < int(cfg().get("cooldown_days") or 30)


#: 「重试也没用」的原因特征（退市 / 源无此票 / 源返回脏数据）。
#: 命中即**一次到阈值**——这些票再抓 30 天也不会有数据，不该每天白跑一次请求。
_PERMANENT_HINTS: Tuple[str, ...] = (
    "无数据", "未知股票", "control characters", "退市", "not found", "no data",
)


def is_permanent(reason: str) -> bool:
    """该失败原因是否属于「永久失败」（重试无意义）。"""
    text = str(reason or "").strip().lower()
    return any(h.lower() in text for h in _PERMANENT_HINTS)


def record(state: Dict[str, Any], code: str, reason: str, today: str) -> None:
    """记录一次失败（次数累加 + 写入尝试日期）。"""
    rec = (state or {}).get(str(code)) or {}
    try:
        n = int(rec.get("fail_count") or 0)
    except (TypeError, ValueError):
        n = 0
    # 永久失败（退市 / 源无此票 / 脏数据）**一次就到达阈值**：不是「再试两次」，
    # 而是「本来就不该再试」。阈值仍从配置读（`fetch_fail.skip_after`），这里不写死 2。
    step = int(cfg().get("skip_after") or 2) if is_permanent(reason) else 1
    state[str(code)] = {"reason": str(reason), "fail_count": n + step, "last_try_day": str(today)}


def clear(state: Dict[str, Any], code: str) -> None:
    """成功一次 → 从失败清单移除（立刻恢复重试资格）。"""
    (state or {}).pop(str(code), None)


def filter_codes(state: Mapping[str, Any], codes: Sequence[str], today: str
                 ) -> Tuple[List[str], List[str]]:
    """把 `codes` 拆成 `(该抓的, 冷却中的)`。"""
    keep, cooling = [], []
    for stock_code in codes:
        (cooling if skip(state, stock_code, today) else keep).append(str(stock_code))
    return keep, cooling


# --------------------------------------------------------------------------- #
# 读写封装（路径由各市场自己给，不在这里硬编码）
# --------------------------------------------------------------------------- #
def load(path: str) -> Dict[str, Dict[str, Any]]:
    """读 fail 报告并归一；**文件不存在/损坏返回空字典**（不阻断抓数）。"""
    from common.util.io import load_json

    if not path or not os.path.exists(path):
        return {}
    try:
        raw = load_json(path, None) or {}
    except Exception:                                   # noqa: BLE001
        return {}
    return normalize(raw)


def save(path: str, state: Mapping[str, Any]) -> None:
    """写 fail 报告（`{code: {reason, fail_count, last_try_day}}`）。"""
    from common.util.io import ensure_dir, save_json

    try:
        ensure_dir(os.path.dirname(path))
        save_json(dict(state or {}), path)
    except Exception:                                   # noqa: BLE001  写失败不影响抓数结果
        pass


def summary(state: Mapping[str, Any]) -> str:
    """人读摘要（日志用）。"""
    if not state:
        return "失败 0"
    cooling = sum(1 for state_value in state.values() if int((state_value or {}).get("fail_count") or 0) >= 2)
    return "失败 %d（其中 %d 只看似永久）" % (len(state), cooling)


def prune(state: Dict[str, Any], keep_codes: Iterable[str]) -> Dict[str, Any]:
    """只保留 `keep_codes` 里的失败记录（票已退出池时顺手清理，避免文件无限增长）。"""
    keep = {str(stock_code) for stock_code in keep_codes}
    for code in [stock_code for stock_code in state if stock_code not in keep]:
        state.pop(code, None)
    return state


__all__ = [
    "cfg",
    "clear",
    "filter_codes",
    "load",
    "normalize",
    "prune",
    "record",
    "save",
    "skip",
    "summary",
]
