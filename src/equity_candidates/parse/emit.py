# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/parse/emit.py

parse.emit：`stock_candidates` 块的**唯一投影实现**（规范化 spec → 可写回 YAML 的块，零 IO）。

## 为什么在这里

`filters.py::filters_for_yaml` 是「规范化树 → YAML 形态」的实现，本模块是它的**同层逆运算**：
把已经归一过的池 spec（`PoolSpec` / `CandidatesSpec` 的 dict 视图）投影回 `train.yaml` 里那种
写法，好让训练定稿写出的 `predict.yaml` 能被同一条解析链原样读回。

以前三条策略线各写一份（多因子 `s7_report/strategy_delivery.py::_stock_candidates_block`、财报
`earnings_event/delivery.py::_stock_candidates_block`）：板块短名回写、`filters_for_yaml`、
`end` 恒 `now` 三步逐行相同，只有「要不要带 `topk`」和 `market` 缺省不同。

## 铁律：`end` 恒 `now`

**不要把训练截止日写进交付物**：线上读到过期 `end` 会解析出空池（2026-11-08 实测事故）。
时间轴只冻结 `start`，末端一律 `now`。

## 本模块的边界

只做 dict 投影：不读盘、不认识策略、不校验业务语义（校验在各自的 `parse` / `delivery`）。
`market` 缺省由调用方给（多因子走 `pools.spec_dict` 已保证有值，财报走 `CandidatesSpec`）。
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from data.contract.board import normalize_board_in, short_boards_of

from .filters import filters_for_yaml


def candidates_block(spec: Mapping[str, Any], *, with_topk: bool = False,
                     default_market: str = "") -> Dict[str, Any]:
    """规范化池 spec → `stock_candidates` 块（键顺序与 `train.yaml` 同构，落盘逐字节可比）。

    入参是**已归一**的 dict 视图（`equity_candidates.resolve.spec_dict` 或把
    `CandidatesSpec` 的字段摊平）；本函数只做三件投影：

      ① `boards` 写**短名**（`cn_main` → `main`），人读 YAML 时看到的是 `boards: [all]`；
      ② `filters` 走 `filters_for_yaml`（纯 `all` 树 → 扁平列表，含 `any`/`not` → 原树）；
      ③ `end` 恒 `"now"`，`start` / `label` 原样转字符串。

    `with_topk=True` 时在 `filters` 之后插入 `topk` 键（值可能是 `None`）：财报线的池支持截断，
    多因子这条线的历史交付物从不写 `topk`，因此缺省不写，保持与旧文件逐字节一致。
    `default_market` 只在 spec 里 `market` 为空时生效（多因子传 `"cn"`，财报传 `""`）。
    """
    # A 股（2026-11-13 用户定稿）：只写指数引用，不展开池字段、不写 end。
    # 交付物因此只有一个真身来源：`config/benchmark/custom/<名>.yaml`。
    # `kind: pool` 必须一起写回（2026-11-18 起 `stock_candidates` 强制声明类型，缺即装载失败）；
    # 本函数只服务 `method: pool` 的两条选股线，指数线不走这里（它的块只有 start/end）。
    collection = str(spec.get("collection") or "").strip()
    if collection:
        out_ref: Dict[str, Any] = {"kind": "pool", "collection": collection}
        # 时间轴**只冻结 start**（末端一律 now，见模块 docstring 的「铁律」）：
        # 交付物校验要求 start 必填（折几何由轴起点派生），缺了会直接 `SystemExit`。
        start = str(spec.get("start") or "").strip()
        if start:
            out_ref["start"] = start
        return out_ref
    market = str(spec.get("market") or default_market)
    short = {normalize_board_in(market, board_name): board_name for board_name in short_boards_of(market)}
    out: Dict[str, Any] = {
        "market": market,
        "boards": [short.get(str(b), str(b)) for b in spec.get("boards") or ()],
        "exclude_st": bool(spec.get("exclude_st")),
        "exclude_new_days": spec.get("exclude_new_days"),
        "filters": filters_for_yaml(spec.get("filters")),
    }
    if with_topk:
        topk = spec.get("topk")
        out["topk"] = dict(topk) if topk else None
    out.update({
        "start": str(spec.get("start")),
        # 末端不冻结：写训练截止日会让线上过期后解析出空池（2026-11-08 实测事故）
        "end": "now",
        "label": str(spec.get("label") or ""),
    })
    return out


__all__ = ["candidates_block"]
