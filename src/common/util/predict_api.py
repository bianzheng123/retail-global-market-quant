# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（`config/strategy_schema.py` 小节「推理 API 的共用小件」）

predict_api：**推理 API 的共用小件**（三条策略线 `strategy.py` 的线上入口都调它）。

> `src/common/` 不在 `scripts/smoke.py` 的锚点扫描域内（基础设施层），因此本文档点用
> **小节名**而不是 `DOC-ANCHOR:` 注释登记——写了 `DOC-ANCHOR` 反而会让手册那边报
> 「锚点无对应脚本」。

## 为什么放在 `common/util/` 而不是 `src/inference/`

`src/inference/s3_strategy.py` 的契约要求策略侧**不 import `inference`**（否则
`inference → 策略 → inference` 成环）。所以「怎么拼相对路径」「怎么组装持仓返回」这类
两侧都要用的件只能放在基础层。

## 这里只有两件事

| 函数 | 干什么 |
|---|---|
| `rel_to_workspace(path)` | 打印/落盘用的相对路径（失败原样返回），根 = 仓库根 |
| `holdings_payload(...)` | 组装契约里的「目标持仓 + 总仓位」返回体（含键顺序与 `cash_weight` 换算） |

**不在这里做的事**：信号怎么算、仓位要不要乘择时系数、市场校验、数据可用性判断——
那是各线自己的语义（多因子上游是持仓内相对权重、财报线已是占总资产，方向相反，不能合并）。

## 键顺序为什么写死

`predict` 的返回值会落归档 JSON，三条线的键顺序此前各自固定；本函数按
`asof / holdings / stock_weight / cash_weight / is_rebalance / rebalance [/ 额外块] / notes /
provenance [/ 额外块]` 组装，**与改造前的输出逐字节一致**。新增键请用
`before_notes` / `after_provenance` 显式指定位置，不要直接 `update` 到末尾。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional

from common.util.params import REPO_ROOT


def rel_to_workspace(path: str, *, root: str = "") -> str:
    """绝对路径 → 相对仓库根（不同盘符等无法相对化时原样返回）。

    `root` 只给测试用；线上恒取 `common.util.params.REPO_ROOT`（与
    `data.store.paths.WORKSPACE` 同一个目录，避免两处各算一次上溯层数）。
    """
    base = str(root or REPO_ROOT)
    try:
        return os.path.relpath(str(path), base)
    except ValueError:
        return str(path)


def holdings_payload(*, asof: Any, holdings: Any, stock_weight: float,
                     notes: Optional[List[str]] = None,
                     provenance: Optional[Mapping[str, Any]] = None,
                     is_rebalance: Optional[bool] = None,
                     rebalance: Optional[Mapping[str, Any]] = None,
                     before_notes: Optional[Mapping[str, Any]] = None,
                     after_provenance: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """组装 `predict()` 的返回体（契约见 `src/inference/s3_strategy.py`）。

    参数：
      · `stock_weight`：**占总资产**的股票仓位（1.0 = 满仓，>1 = 杠杆）；`cash_weight` 由它推出
        （`1 − stock_weight`，可为负 = 融资买入），**不要**在调用方再算一遍；
      · `is_rebalance`：多因子线是 bool（有换仓日历），财报线是 `None`（每日都可能动）；
      · `before_notes` / `after_provenance`：各线独有的额外块（如 `scores_head` / `artifacts`），
        位置固定，保证落盘键序不变。
    """
    sw = float(stock_weight)
    out: Dict[str, Any] = {
        "asof": str(asof or ""),
        "holdings": list(holdings or []),
        "stock_weight": sw,
        "cash_weight": 1.0 - sw,
        "is_rebalance": is_rebalance,
        "rebalance": None if rebalance is None else dict(rebalance),
    }
    if before_notes:
        out.update(dict(before_notes))
    out["notes"] = list(notes or [])
    out["provenance"] = dict(provenance or {})
    if after_provenance:
        out.update(dict(after_provenance))
    return out


__all__ = ["rel_to_workspace", "holdings_payload"]
