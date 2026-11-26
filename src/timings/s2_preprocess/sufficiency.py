# -*- coding: utf-8 -*-
"""timings.s2_preprocess.sufficiency：**样本充足性预检**（纯函数：无 IO、无副作用）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:timings/s2_preprocess/sufficiency.py

回答一个问题：**给定可用的交易日跨度，每个预测期档还能产出多少个独立观测？够不够 `min_n`？**

## 口径（与 `s3_single_filter.ic::ic_gate` 严格同源）

日频滚动 IC 序列长度 = `span − ic_window + 1`（前 `ic_window−1` 天没有完整窗口），
判定前再按因子自己的 `predict_days`（= 因子声明属性）抽稀成独立观测：

    n_cap(span, h, w) = max(0, ceil((span − (w − 1)) / h))

（用 `ceil` 而不是 `floor`：`independent()` 是 `iloc[::h]`，1156 个日频 IC 取 5 个一抽
得到 232 个而不是 231 个；上界必须 ≥ 实际值，否则 `n_cap` 会低于 `n_eff`。）

要满足 `n ≥ min_n`（`min_n` 按 **h 档**取，真身 `config/timings/gates.yaml::step1_ic.by_predict_days`）：

    needed_span(h) = warmup + (w − 1) + min_n × h
    warmup         = norm_window(滚动分位预热) + 因子自身最大数值参数(ma/momentum 等窗口)

`warmup` 是粗上界：分位矩阵在全样本轴上算一次，预热只吃掉最前面一段；把它算进去是
为了让「需要补到多早」偏保守（宁可多补几天，也不要补完仍差几个观测）。

## 为什么单独一个模块

判定逻辑要同时被三处复用：`asset.py::_step2_preprocess`（装配前预检 → 决定是否补数）、
`s3_single_filter.ic`（`n_cap` / `sample_short` 归因列）、`s7_report`（口径回显）。
放进任一处都会让另外两处反向依赖；而且它必须是**纯函数**才能单测（`test/timings/test_sufficiency.py`）。

## 不改判定

本模块只做「够不够」的投影，**不改任何门槛**：`min_n` 仍由 `ic_gate` 判，
`sample_short` 只是归因（「样本不够」≠「因子弱」）。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping

from timings.config.params import ic_criteria

#: 因子参数里「算作预热天数」的取值上界（防止某个参数写成 10**6 让预检失真）
_MAX_LOOKBACK = 2000


def factor_lookback(params: Mapping) -> int:
    """因子自身数值参数的最大值（预热上界的粗估计；非数值参数忽略）。

    `vol(window=60)` → 60；`macd(fast=12, slow=26, signal=9)` → 26；`pre_holiday(gap_days=5,
    norm_days=10)` → 10。这不是精确的调用链长度（各因子实现自取），而是「至少这么长」的下界，
    用于把「需要补到多早」估得保守一点。
    """
    vals = []
    for param_value in dict(params or {}).values():
        if isinstance(param_value, bool):
            continue
        if isinstance(param_value, (int, float)) and float(param_value) >= 1:
            vals.append(int(param_value))
    return min(max(vals), _MAX_LOOKBACK) if vals else 0


def instance_warmup(inst: Any) -> int:
    """单个实例的预热交易日数 = 滚动分位窗口 + 因子自身数值参数的窗口。"""
    return int(getattr(inst, "norm_window", 0) or 0) + factor_lookback(
        getattr(inst, "params", {}) or {})


def n_cap(span_days: int, predict_days: int, ic_window: int) -> int:
    """给定可用交易日跨度，该预测期档能达到的**独立观测数上界**。

    与 `ic_gate` 的 `independent(...)` 同一口径：滚动窗吃掉 `ic_window−1` 行，再按
    `predict_days` 抽稀（`iloc[::h]` → 向上取整：1156 行抽 5 个一取得到 232 个）。
    """
    w = max(int(ic_window), 1)
    h = max(int(predict_days), 1)
    rows = int(span_days) - (w - 1)
    return max(0, -((-rows) // h))          # 整数 ceil，避免 float 边界


def required_span(instances: Iterable, gates: Mapping) -> Dict[int, int]:
    """`{predict_days: 所需最少交易日}`（同档多个实例取**最严**的那个）。

    `min_n` 走 `timings.config.params.ic_criteria()`（按档取门槛的唯一入口），
    不在本模块重复拼一套取档逻辑。
    """
    common = dict((gates or {}).get("common") or {})
    ic_window = max(int(common.get("ic_window", 1) or 1), 1)
    step1 = dict(((gates or {}).get("s3_single_filter") or {}).get("step1_ic") or {})
    out: Dict[int, int] = {}
    for inst in instances or ():
        h = max(int(getattr(inst, "predict_days", 1) or 1), 1)
        need_n = int(ic_criteria(step1, h)["min_n"])
        need = instance_warmup(inst) + (ic_window - 1) + need_n * h
        if h not in out or need > out[h]:
            out[h] = need
    return dict(sorted(out.items()))


def judge(span_days: int, instances: Iterable, gates: Mapping) -> dict:
    """预检结论：**够 / 不够，差多少天**。

    返回::

        {"ok": bool,                       # 所有档都够
         "span_days": int,                 # 当前可用交易日跨度
         "max_needed_days": int,           # 最严那档需要的跨度
         "short_days": int,                # 还需再往前补几个交易日（0 = 够）
         "per_h": {h: {"min_n": int, "warmup": int, "needed_days": int,
                       "have_obs": int, "short_days": int}}}

    `short_days` 是「交易日数」而不是日历日：调用方按交易日历往前推。
    """
    common = dict((gates or {}).get("common") or {})
    ic_window = max(int(common.get("ic_window", 1) or 1), 1)
    step1 = dict(((gates or {}).get("s3_single_filter") or {}).get("step1_ic") or {})
    span = max(int(span_days), 0)

    per_h: Dict[int, dict] = {}
    warmups: Dict[int, int] = {}
    for inst in instances or ():
        h = max(int(getattr(inst, "predict_days", 1) or 1), 1)
        warmups[h] = max(warmups.get(h, 0), instance_warmup(inst))
    for h in sorted(warmups):
        min_n = int(ic_criteria(step1, h)["min_n"])
        needed = warmups[h] + (ic_window - 1) + min_n * h
        per_h[h] = {
            "min_n": min_n,
            "warmup": warmups[h],
            "needed_days": needed,
            "have_obs": n_cap(span, h, ic_window),
            "short_days": max(0, needed - span),
        }
    need_days = max([param_value["needed_days"] for param_value in per_h.values()], default=0)
    short = max([param_value["short_days"] for param_value in per_h.values()], default=0)
    return {
        "ok": short <= 0,
        "span_days": span,
        "max_needed_days": need_days,
        "short_days": short,
        "per_h": per_h,
    }


def describe(result: Mapping) -> str:
    """一行日志：各档「现有观测 / 门槛 / 缺口天数」。"""
    per_h = dict((result or {}).get("per_h") or {})
    if not per_h:
        return "样本预检：无候选实例"
    parts = [f"h={h} {param_value['have_obs']}/{param_value['min_n']}"
             + (f"（差 {param_value['short_days']} 日）" if param_value["short_days"] else "")
             for h, param_value in per_h.items()]
    tail = "够" if (result or {}).get("ok") else f"不够，需再往前 {result.get('short_days')} 个交易日"
    return f"样本预检（跨度 {result.get('span_days')} 日）：" + "；".join(parts) + f" → {tail}"


__all__ = ["describe", "factor_lookback", "instance_warmup", "judge", "n_cap",
           "required_span"]
