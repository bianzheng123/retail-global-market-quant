# -*- coding: utf-8 -*-
"""data.freshness.lazy：**懒数据抓取**的到期判定（水位文件 + 最小间隔 + 每日额度）。

📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/freshness/lazy.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR: meta/watermark_lazy

## 为什么有它（2026-11-09）

原来「财务 / 资金流 / 基差」三步靠一个独立的周频 timer（周日 09:00）驱动：到点就**无脑全跑**
6~7 分钟，不管有没有新数据。用户要求「只保留两个策略服务 + 有新数据才抓」，于是把
「什么时候抓」从**定时器**移进**执行器**：

- timer 只表达「一天跑一次」（A 股 18:35、美股 05:01）；
- 每一步自己读水位，判断今天该不该动手；不该就毫秒级跳过（读一个小 JSON，不碰数据本体）。

## 判定规则（固定短语，便于日志判读）

| 场景 | 返回 | 原因短语 |
|---|---|---|
| 该步没有水位记录 | 跑 | `无水位，建立基线` |
| 今日额度已用完（本节点已跑过一步） | 跳过 | `今日额度已用，推迟到明天` |
| 已有数据的末日 ≥ 应有末日 | 跳过 | `已最新 20261107` |
| 距上次抓取 ≥ 最小间隔 | 跑 | `距上次 8 天到期` |
| 距上次抓取 < 最小间隔 | 跳过 | `距上次 2 天 < 7` |

**为什么要最小间隔**：数据源本身没有新数据时（例如季报期之间），如果只看「数据是否落后」，
会产生「每天都判定落后 → 每天都重抓一遍」的抖动。间隔是兜底闸门，不是主判据。

## 水位文件

`data/meta/watermark_lazy.json`（原子写，几十字节）：

```json
{"fundamental": {"last_fetch_day": "20261109", "last_data_day": "20260930"},
 "capital_flow": {"last_fetch_day": "20261109", "last_data_day": "20261107"},
 "futures":      {"last_fetch_day": "20261109", "last_data_day": "20261107"}}
```

**删掉即退化为「下次必跑一次」**（`无水位，建立基线`），所以它是安全的可丢弃状态。
"""
import os
from typing import Any, Sequence, Dict, Optional, Tuple

from data.store import paths as config
import json

#: 懒步配置：`step -> (最小间隔天数, 优先级)`。数字越小优先级越高（同时到期时先跑谁）。
#:
#: - `futures`（期货基差）与 `capital_flow`（两融/资金流/股东户数）是**日频**数据，
#:   最小间隔 1 天 = 「每天最多一次」，避免同一天重复跑两轮；
#: - `fundamental`（财务四表）是**季报**数据，7 天兜底一次足够（季报期外本来就没新数据）。
STEP_CONFIG: Dict[str, Tuple[int, int]] = {
    "futures": (1, 1),
    "capital_flow": (1, 2),
    "fundamental": (7, 3),
}

#: 水位文件位置（放在 `data/meta/` 下，与其它小 JSON 元数据同处）。
WATERMARK_NAME = "watermark_lazy.json"


def watermark_path(path: Optional[str] = None) -> str:
    return path or os.path.join(config.META, WATERMARK_NAME)


def read_watermark(path: Optional[str] = None) -> dict:
    """读全部水位；文件缺失/损坏返回 `{}`（＝全部视为「无水位」→ 下次必跑一次）。"""
    fp = watermark_path(path)
    try:
        with open(fp, encoding="utf-8") as file_handle:
            watermark_data = json.load(file_handle)
    except Exception:                       # noqa: BLE001  不存在/坏 JSON/权限 → 视为无水位
        return {}
    return watermark_data if isinstance(watermark_data, dict) else {}


def write_watermark(step: str, *, last_fetch_day: str, last_data_day: str = "",
                    path: Optional[str] = None) -> dict:
    """写某步水位（读-改-写，`save_json` 内部原子替换）。返回更新后的全量水位。"""
    watermark_data = read_watermark(path)
    rec = watermark_data.get(step) if isinstance(watermark_data.get(step), dict) else {}
    rec["last_fetch_day"] = str(last_fetch_day or "")
    if last_data_day:
        rec["last_data_day"] = str(last_data_day)
    watermark_data[step] = rec
    fp = watermark_path(path)
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    temp_path = fp + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file_handle:
        json.dump(watermark_data, file_handle, ensure_ascii=False, indent=1)
    os.replace(temp_path, fp)
    return watermark_data


def _days_between(a: str, b: str) -> int:
    """两个 `YYYYMMDD` 相差的自然日数（`a` 早于 `b` 为正）。解析失败返回大数（视为已到期）。"""
    try:
        from datetime import date

        d1 = date(int(a[:4]), int(a[4:6]), int(a[6:8]))
        d2 = date(int(b[:4]), int(b[4:6]), int(b[6:8]))
    except (TypeError, ValueError):
        return 10 ** 6
    return (d2 - d1).days


def due(step: str, *, expected: str, frontier: str = "", today: str = "",
        budget_left: int = 1, path: Optional[str] = None,
        probe: bool = True) -> Tuple[bool, str]:
    """该步今天是否该跑：`(是否执行, 原因短语)`。

    参数
    ----
    `expected`    「最近已收盘交易日」（`session.latest_closed_day`），即数据**应有**的末日；
    `frontier`    「行情已到货末日」（宽表 `raw_vol.last_day`）——比 `expected` 更保守，
                  用它做「已最新」判定可避免数据源还没发布时天天误判落后；
    `today`       今天的 `YYYYMMDD`（缺省用系统日期）；
    `budget_left` 本节点还能跑几个懒步（默认 1）；为 0 时一律推迟；
    `probe`       时间闸门通过后**再问一次数据源**「有没有新数据」（`data/freshness/probe.py`，2026-11-10）。
                  默认开启；探测失败/关闭一律放行（宁多抓，不漏数）。测试里传 `False` 免联网。
    """
    min_days, _prio = STEP_CONFIG.get(step, (1, 99))
    if budget_left <= 0:
        return False, "今日额度已用，推迟到明天"

    wm = read_watermark(path).get(step) or {}
    last_fetch = str(wm.get("last_fetch_day") or "")
    last_data = str(wm.get("last_data_day") or "")
    if not last_fetch:
        return True, "无水位，建立基线"

    if not today:
        from datetime import date

        today = date.today().strftime("%Y%m%d")

    # ① 数据本身已追平（用 frontier 而不是 expected：数据源当天未发布时不该判落后）
    bar = max(str(frontier or ""), str(last_data or ""))
    if bar and expected and bar >= expected:
        return False, f"已最新 {bar}"

    # ② 距上次抓取不足最小间隔 → 等（避免"没有新数据也天天重抓"的抖动）
    gap = _days_between(last_fetch, today)
    if gap < min_days:
        return False, f"距上次 {gap} 天 < {min_days}"

    # ③ 探测闸门：时间到期 ≠ 源上有新数据（季报期之间本来就没有）。
    #    探测成本 ≤2 次接口调用；失败/关闭一律放行 → 只会多抓一次，不会漏数。
    if probe:
        try:
            from data.freshness import probe as probe_mod

            maybe_new, why = probe_mod.has_new(step, expected)
            if not maybe_new:
                return False, f"探测：{why}"
        except Exception:                               # noqa: BLE001  探测不可用不阻断
            pass

    return True, f"距上次 {gap} 天到期"


def pick(steps: Sequence[Any], *, expected: str, frontier: str = "",
         today: str = "",
         path: Optional[str] = None, probe: bool = True) -> Tuple[list, list]:
    """从多个候选步里挑出**今天要跑的**（按优先级，最多一个）。

    返回 `(要跑的步, [(步, 原因), ...])`：后者是「今天跳过」的清单，供日志与邮件逐条打印。
    为什么最多一个：三步全跑要 6~7 分钟，摊到每天 2~3 分钟比"某天突然变长"更好排障。
    `probe` 语义同 `due()`（探测闸门开关）。
    """
    ordered = sorted([step_name for step_name in steps if step_name in STEP_CONFIG],
                     key=lambda step_name: STEP_CONFIG[step_name][1])
    run, skip = [], []
    budget = 1
    for step in ordered:
        ok, why = due(step, expected=expected, frontier=frontier, today=today,
                      budget_left=budget, path=path, probe=probe)
        if ok and budget > 0:
            run.append(step)
            budget -= 1
        elif ok:
            skip.append((step, "今日额度已用，推迟到明天"))
        else:
            skip.append((step, why))
    return run, skip


__all__ = ["STEP_CONFIG", "WATERMARK_NAME", "watermark_path", "read_watermark",
           "write_watermark", "due", "pick"]
