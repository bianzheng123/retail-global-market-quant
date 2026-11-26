# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: equity_selection/earnings_event/delivery.py

delivery：**财报事件线的交付物内容组装 + 方法级校验**（`method: earnings_trend`）。

## 分工（2026-11-12 起三条线统一）

| 谁 | 干什么 |
|---|---|
| `common.util.predict_file` | **唯一**读写/外壳校验/方法分派（三条线共用） |
| 本模块 | 只做两件事：`build_predict()` 把归一后的训练配置投影成参数子集；`validate_method()` 判这份子集够不够线上用 |

训练收尾（`run.py::backtest` / `run_strategy_config` 的 WFO 分支）调用
`save_predict_file()` 落 `<实验>/predict.yaml`；**不自动拷贝**到 `predict/`，
上线由人跑 `cp <实验>/predict.yaml predict/<策略名>/predict.yaml`。

## 交付物写哪些块（`train.yaml` 的参数子集）

```yaml
name: <策略名>
stock_candidates: {...}        # 池定义冻结（板块短名 + 落盘单位；end 恒 now）
strategy_equity_selection:     # method: earnings_trend
  method / rebalance_frequency / n_holdings / holding_weight / stop_loss
  para: {events, rank, confirm, cash, pyramid, vol_target}
strategy_timings: {items: [...]}   # 定稿择时档（0/1 档；多档 = 网格，打印告警）
backtest: {fill_at, stop_fill, us_cost, account_size}                # 只留**执行口径**
```

> `margin_rate` 不在交付物里（2026-11-13 起是固定常量，真身
> `config/validation/backtest/engine.yaml::leverage.margin_rate`，按市场分档）。

**为什么不带 `validation` / `report` / `out`**：它们只决定「怎么评估」，推理一步都不用；
`backtest` 只留执行口径（成交时刻决定 T+1 还是盘中、成本假设决定建议里的换手约束），
`benchmark_pool` / `split` 等评估口径不写。

## 为什么 `select` 不写进交付物

`strategy_equity_selection.select`（rank_by / tie_break）是**滚动样本外挑档规则**，
只在训练期用；线上拿到的必须是「已经挑好的那一档」，把规则写进去等于让线上重新挑一遍。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from common.util import predict_file as pf
from equity_candidates.parse.emit import candidates_block

from equity_selection.earnings_event import config_view as et_spec

#: 交付物保留的 `backtest` 执行口径键（评估口径不写；`margin_rate` 是固定常量，不写）
EXECUTION_KEYS = ("fill_at", "stop_fill", "us_cost", "account_size")


def _stock_candidates_block(cand: Any) -> Dict[str, Any]:
    """`CandidatesSpec` → `stock_candidates` 块（板块**短名** + 落盘单位；`end` 恒 now）。

    投影实现在 `equity_candidates.parse.emit::candidates_block`（三条线唯一一份，2026-11-12 起）；
    本函数只把 `CandidatesSpec` 摊平成该函数的入参 dict。财报线的池支持 `topk` 截断，
    因此这里传 `with_topk=True`（多因子线历史交付物从不写 `topk`，故那条线不传）。
    """
    raw = {
        "market": cand.market,
        "boards": cand.boards,
        "exclude_st": cand.exclude_st,
        "exclude_new_days": cand.exclude_new_days,
        "filters": cand.filters,
        "topk": cand.topk,
        "start": cand.start,
        "label": cand.label,
    }
    return candidates_block(raw, with_topk=True)


def build_predict(spec: Dict[str, Any]) -> Dict[str, Any]:
    """归一后的训练配置 → 交付物 dict（**只投影，不读盘、不校验**，校验在 `save`）。"""
    name = pf.require_name(spec.get("name"), tag="et-delivery", what="训练配置")

    se = {key_name: value for key_name, value in dict(spec.get("strategy_equity_selection") or {}).items()
          if key_name != "select"}          # 挑档规则只属训练期（见模块 docstring）
    items = list((spec.get("strategy_timings") or {}).get("items") or [])
    backtest_cfg = {key_name: spec["backtest"][key_name] for key_name in EXECUTION_KEYS
          if isinstance(spec.get("backtest"), dict) and spec["backtest"].get(key_name) is not None}

    return {
        "name": name,
        "stock_candidates": _stock_candidates_block(spec["candidates"]),
        "strategy_equity_selection": se,
        "strategy_timings": {"items": items},
        "backtest": bt,
    }


def validate_method(doc: Dict[str, Any], where: str = "") -> bool:
    """**earnings_trend 方法级**校验（`predict_file.validate_predict` 按 method 分派到这里）。

    四层（外壳已由 `predict_file` 判过）：
      ⓪ `stock_candidates` 必须**显式**声明（market + boards + filters）——`normalize()` 会用
         `DEFAULTS` 把缺块补成 us/all，若不先拦，缺候选域的旧交付物会被静默放行；
      ① `normalize()` 走一遍训练配置的同一份归一键（旧键/未知键/块内形状立即报错）；
      ② `validate()` 判块间一致性（事件源 × 市场、确认口径、基准 key…）；
      ③ 交付物专属：`strategy_timings.items` 非空；启用档 >1 时**告警**（线上需定稿成一档）。
    """
    from equity_candidates import EquityCandidates

    path = where or "<predict>"
    EquityCandidates().parser.parse((doc or {}).get("stock_candidates"),
                                   method="earnings_trend", where=path)
    spec = et_spec.normalize(dict(doc), path)
    et_spec.validate(spec)

    items = list((spec.get("strategy_timings") or {}).get("items") or [])
    pf.timings_items_check(items, tag="et-delivery", where=path,
                           grid_note="WFO 网格的中间产物",
                           fix="把选中档写死成 **一档** 再重跑本入口即可")
    return True


def save_predict_file(spec: Dict[str, Any], exp_dir: Optional[str] = None) -> str:
    """把交付物落到 `<实验>/predict.yaml`（训练收尾调用；返回绝对路径）。"""
    path = pf.predict_path_of(exp_dir)
    return pf.save_predict(build_predict(spec), path)


__all__ = ["EXECUTION_KEYS", "build_predict", "validate_method", "save_predict_file"]
