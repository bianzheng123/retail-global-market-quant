# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: equity_selection/index/delivery.py

delivery：**指数择时线（`method: index`）的交付物内容组装 + 方法级校验**。

## 分工（2026-11-12 起三条线统一）

| 谁 | 干什么 |
|---|---|
| `common.util.predict_file` | **唯一**读写 / 通用外壳校验 / 方法分派 |
| 本模块 | `build_predict()` 把研究视图投影成参数子集；`validate_method()` 判够不够线上用 |

训练收尾（`study.py::run_index_strategy`）调 `save_predict_file()` 落 `<实验>/predict.yaml`；
**不自动拷贝**到 `predict/`，上线由人跑 `python scripts/publish.py <实验目录>`。

## 交付物写哪些块

```yaml
name: <策略名>
stock_candidates: {kind: index, collection: <注册表规范键>, start}
                                     # 择时对象（唯一真身，线上按它取日线）；**不写 end**
strategy_equity_selection:            # method: index
  method: index
  para: {}                            # index 线无方法专属字段
  select: {rank_by, tie_break}        # 保留：读回时能复现「这一档是怎么被挑中的」
strategy_timings: {items: [...]}      # 定稿档（多档 = 训练期网格，打印告警）
```

**不带 `backtest.cost` / `validation` / `report`**：成本与折几何只决定「怎么评估」，
线上只关心「择时对象 + 定稿档 + 因子/权重参数」；审计口径在实验 `doc/*.html` 与 `result/`。
"""
from __future__ import annotations

from typing import Any, Dict

from benchmark import canonical_timing_key, timing_bench_choices
from common.util import predict_file as pf


def _canonical_collection(collection: Any) -> str:
    """交付物里的指数名一律写注册表**规范键**（大小写不敏感输入；空值保持空串）。

    下游 `IndexStrategy` 按注册表 key 精确取指数，写用户原样（如全小写）会在线上失配——
    `canonical_timing_key` 是归一真身，不能自己 `.lower()`。
    """
    raw = str(collection or "").strip()
    return canonical_timing_key(raw) if raw else ""


def build_predict(study: Any, train_spec: Any = None) -> Dict[str, Any]:
    """`IndexStudySpec`（+ 可选 `TrainSpec`）→ 交付物 dict（只投影，不读盘、不校验）。"""
    name = pf.require_name(getattr(study, "name", ""), tag="index-delivery", what="研究视图")

    # 2026-11-18：`stock_candidates` 承载「买哪条指数」（kind: index + collection），
    # 交付物**不写 end**（区间末端跟训练期冻结，写死会让交付物与训练读数脱钩）。
    cand = {"kind": "index", "collection": _canonical_collection(study.index)}
    if train_spec is not None:
        raw = dict(getattr(train_spec, "stock_candidates", {}) or {})
        if raw.get("collection"):
            cand["collection"] = _canonical_collection(raw["collection"])
        if raw.get("start"):
            cand["start"] = str(raw["start"])
    if study.start:
        cand.setdefault("start", str(study.start))

    return {
        "name": name,
        "stock_candidates": cand,
        "strategy_equity_selection": {
            "method": "index",
            "para": {},
            "select": dict(study.select or {}),
        },
        "strategy_timings": {"items": list(study.timings or [])},
    }


def validate_method(doc: Dict[str, Any], where: str = "") -> bool:
    """**index 方法级**校验（`predict_file.validate_predict` 按 method 分派到这里）。

    四层：
      ⓪ `stock_candidates` 必须是 `{kind: index, collection: <指数名>, start}`（**买一条标的**；
         `predict.yaml` 不写 `end`）——校验真身 `config/stock_candidates.py::resolve`；
      ① 指数标识只来自 `stock_candidates.collection`（`para.index.key` 已于 2026-11-18 删除）；
      ② `strategy_timings.items` 非空（不择时写 - {enabled: false}）；
      ③ 启用档 >1 时**告警**（训练期网格的中间产物，线上需定稿成一档）。
    """
    from equity_selection.config.stock_candidates import resolve as resolve_candidates

    path = where or "<predict>"
    se = dict(doc.get("strategy_equity_selection") or {})
    if str(se.get("method") or "") != "index":
        raise SystemExit(f"[index-delivery] {path} 的 method={se.get('method')!r}：本校验器只判 index")
    cand = resolve_candidates(doc.get("stock_candidates"), method="index", where=path,
                              window="predict")
    raw_key = str(cand["collection"]).strip()
    # 注册表键是 camelCase（smallFreeCap2k / smallFreeCapLiq）：走 `canonical_timing_key` 归一，
    # 不能 `.lower()` 后比白名单（会把 smallFreeCap2k 打成 smallfreecap2k，永远失配）
    key = canonical_timing_key(raw_key)
    if key not in timing_bench_choices():
        raise SystemExit(
            f"[index-delivery] {path} 的 stock_candidates.collection={raw_key!r} 未知"
            f"（可选 {list(timing_bench_choices())}）")

    items = list((doc.get("strategy_timings") or {}).get("items") or [])
    pf.timings_items_check(items, tag="index-delivery", where=path)
    return True


def save_predict_file(study: Any, train_spec: Any = None, exp_dir: str = "") -> str:
    """把交付物落到 `<实验>/predict.yaml`（训练收尾调用；返回绝对路径）。"""
    exp_dir = exp_dir or str(getattr(study, "exp_dir", "") or "")
    path = pf.predict_path_of(exp_dir)
    return pf.save_predict(build_predict(study, train_spec), path)


__all__ = ["build_predict", "validate_method", "save_predict_file"]
