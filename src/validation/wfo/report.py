# -*- coding: utf-8 -*-
"""validation.wfo.report：**样本外汇总**（拼接 OOS 曲线 / 逐折表 / 逐年收益 / 基准对照）。

只依赖 pandas 与 `validation.metrics.perf`，不含任何策略、市场或因子逻辑。

## 重叠口径

`test_months` 大于 `test_stride_months` 时，相邻折的测试窗会重叠。拼接规则固定为
**「按折月升序，每折只补尚未出现的交易日」**（先到的折赢），并返回重叠天数供告警——
不抛异常，也不会让同一交易日被重复计入净值。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from validation.metrics import perf


def _as_list(results: Any) -> List["object"]:
    if isinstance(results, dict):
        return [results[variant_id] for variant_id in sorted(results)]
    return sorted(list(results or []), key=lambda result_item: int(result_item.window.month))


def fold_metrics(result: Any) -> Dict[str, Dict[str, dict]]:
    """确保每折每个 vid 都有指标（缺失时现算）。"""
    result.ensure_metrics()
    return result.metrics


def concat_oos(results: Any, vid: str) -> Tuple[pd.Series, int]:
    """按折月升序拼接某条曲线的测试窗日收益，返回 `(series, 重叠天数)`。"""
    parts: List[pd.Series] = []
    seen: set = set()
    overlap = 0
    for result_item in _as_list(results):
        curve_series = result_item.curves.get(vid)
        if curve_series is None:
            continue
        curve_series = pd.Series(curve_series, dtype="float64").sort_index()
        curve_series.index = curve_series.index.astype(str)
        dup = curve_series.index.isin(list(seen))
        overlap += int(dup.sum())
        curve_series = curve_series[~dup]
        if len(curve_series):
            parts.append(curve_series)
            seen.update(curve_series.index)
    if not parts:
        return pd.Series(dtype="float64"), overlap
    return pd.concat(parts).sort_index(), overlap


def vids_of(results: Any) -> List[str]:
    """全部折出现过的曲线名（保序，按首次出现）。"""
    out: List[str] = []
    for result_item in _as_list(results):
        for vid in result_item.curves:
            if vid not in out:
                out.append(str(vid))
    return out


def summary_table(results: Any, min_annual: Optional[float] = None) -> pd.DataFrame:
    """样本外汇总表：每条曲线一行（拼接后指标 + 折数 + 达标折数）。"""
    rows = []
    for vid in vids_of(results):
        oos, overlap = concat_oos(results, vid)
        if oos.empty:
            continue
        perf_dict = perf({str(variant_id): float(perf_value) for variant_id, perf_value in oos.items()})
        folds = [result_item for result_item in _as_list(results) if vid in result_item.curves]
        row = {"variant": vid, "n_days": perf_dict["n_days"],
               "annual": perf_dict["annual_return"], "sharpe": perf_dict["sharpe"],
               "mdd": perf_dict["max_drawdown"], "total": perf_dict["total_return"],
               "annual_vol": perf_dict["annual_vol"],
               "n_folds": len(folds), "overlap_days": int(overlap)}
        if min_annual is not None:
            hit = 0
            for result_item in folds:
                metrics_map = (result_item.metrics or {}).get(vid) or {}
                ann = metrics_map.get("annual_return")
                if ann is not None and float(ann) >= float(min_annual):
                    hit += 1
            row["folds_hit"] = hit
        rows.append(row)
    return pd.DataFrame(rows)


def _json_default(json_obj: Any) -> Any:
    """numpy 标量 → 原生类型（`res.picks` 来自 pandas 行，含 np.int64 / np.float64）。"""
    if isinstance(json_obj, np.integer):
        return int(json_obj)
    if isinstance(json_obj, np.floating):
        float_value = float(json_obj)
        return None if not np.isfinite(float_value) else float_value
    if isinstance(json_obj, np.bool_):
        return bool(json_obj)
    return str(json_obj)


def window_strings(window: Any) -> Dict[str, str]:
    """折窗口 → 报表用的日期串 `"起~止"`（验证窗为空时给空串）。

    两条 WFO 报告（多因子 / 财报）共用这一份，避免「训练窗写 `a~b`、测试窗写 `a - b`」
    这种同一页两种写法的漂移。
    """
    def _span(rng: Any) -> str:
        rng = tuple(rng or ())
        return f"{rng[0]}~{rng[1]}" if len(rng) >= 2 else ""

    return {"train": _span(getattr(window, "train", ())),
            "eval": _span(getattr(window, "eval", ()))}


def fold_metric_row(perf_map: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """一段行情的 `perf` 字典 → 报表列（`{prefix}_annual/_mdd/_sharpe/_calmar/_days`）。

    保留 4 位小数、`calmar` 现算（年化 / |MDD|）、空 perf 时给 `None`/`0`。

    **只做映射，不重算 perf**：调用方必须传已经算好的指标字典（否则「8 折 × N 档」会
    变成重复计算）。列名由 `prefix` 决定，两条线各自的 CSV 列名（`train_*` / `test_*`）不变。
    """
    if not perf_map:
        return {f"{prefix}_annual": None, f"{prefix}_mdd": None,
                f"{prefix}_sharpe": None, f"{prefix}_calmar": None, f"{prefix}_days": 0}
    mdd = perf_map.get("max_drawdown")
    ann = perf_map.get("annual_return")
    sharpe = perf_map.get("sharpe")
    calmar = (float(ann) / abs(float(mdd))
              if (mdd is not None and ann is not None and abs(float(mdd)) > 1e-12) else None)
    return {f"{prefix}_annual": None if ann is None else round(float(ann), 4),
            f"{prefix}_mdd": None if mdd is None else round(float(mdd), 4),
            f"{prefix}_sharpe": None if sharpe is None else round(float(sharpe), 4),
            f"{prefix}_calmar": None if calmar is None else round(float(calmar), 4),
            f"{prefix}_days": int(perf_map.get("n_days") or 0)}


def per_fold_table(results: Any) -> pd.DataFrame:
    """逐折明细：`variant × fold`（含窗口与选中参数 JSON）。"""
    from validation.metrics import perf as _perf
    rows = []
    for result_item in _as_list(results):
        w = result_item.window
        win = window_strings(w)
        for vid, curve_series in result_item.curves.items():
            perf_dict = (result_item.metrics or {}).get(vid) or _perf(
                {str(variant_id): float(perf_value)
                 for variant_id, perf_value in curve_series.items()})
            rows.append({
                "variant": vid, "fold": w.label, "fold_month": int(w.month),
                "train": win["train"],
                "eval": win["eval"],
                "role": str(getattr(w, "role", "") or ""),
                "train_months": int(w.months[0]), "eval_months": int(w.months[1]),
                "n_days": perf_dict.get("n_days"), "annual": perf_dict.get("annual_return"),
                "sharpe": perf_dict.get("sharpe"), "mdd": perf_dict.get("max_drawdown"),
                "total": perf_dict.get("total_return"),
                "picks": (json.dumps(result_item.picks, ensure_ascii=False, default=_json_default)
                          if result_item.picks else ""),
            })
    return pd.DataFrame(rows)


def yearly_table(results: Any, vids: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """逐年收益（小数；行=年份，列=曲线名）。"""
    cols: Dict[str, Dict[str, float]] = {}
    for vid in (vids or vids_of(results)):
        oos, _ = concat_oos(results, vid)
        if oos.empty:
            continue
        cols[vid] = {str(year_text): float((1.0 + g).prod() - 1.0)
                     for year_text, g in oos.groupby(oos.index.str[:4])}
    return pd.DataFrame(cols).sort_index()


def bench_compare(series: pd.Series, bench: pd.Series) -> dict:
    """超额口径：年化超额（复合）/ 超额 MDD / IR / 超额胜率。"""
    result_item = pd.Series(series, dtype="float64").sort_index()
    b = pd.Series(bench, dtype="float64").reindex(result_item.index).fillna(0.0)
    exc = (1.0 + result_item.values) / (1.0 + b.values) - 1.0
    exc = pd.Series(exc, index=result_item.index)
    pe = perf({str(variant_id): float(perf_value) for variant_id, perf_value in exc.items()})
    p_r = perf({str(variant_id): float(perf_value) for variant_id, perf_value in result_item.items()})
    p_b = perf({str(variant_id): float(perf_value) for variant_id, perf_value in b.items()})
    sd = float(exc.std(ddof=0))
    return {"excess_annual": (1.0 + p_r["annual_return"]) / (1.0 + p_b["annual_return"]) - 1.0,
            "excess_annual_arith": float(exc.mean() * 252),
            "excess_mdd": pe["max_drawdown"],
            "IR": float(exc.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
            "excess_win_rate": float((exc > 0).mean()),
            "bench_annual": float(p_b["annual_return"]),
            "bench_mdd": float(p_b["max_drawdown"])}


def write_summary(results: Any, out_dir: str, vids: Optional[Sequence[str]] = None,
                  min_annual: Optional[float] = None,
                  bench: Optional[pd.Series] = None) -> dict:
    """落 `oos_nav_<vid>.csv` / `summary.csv` / `folds_all.csv` / `yearly.csv`。

    返回 `{"summary": DataFrame, "yearly": DataFrame, "overlaps": {vid: 天数}}`。
    """
    os.makedirs(out_dir, exist_ok=True)
    use = list(vids or vids_of(results))
    overlaps: Dict[str, int] = {}
    for vid in use:
        oos, overlap = concat_oos(results, vid)
        overlaps[vid] = int(overlap)
        if oos.empty:
            continue
        oos.to_frame("ret").to_csv(os.path.join(out_dir, f"oos_nav_{vid}.csv"),
                                   encoding="utf-8-sig")
    sm = summary_table(results, min_annual=min_annual)
    sm.to_csv(os.path.join(out_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    pf = per_fold_table(results)
    pf.to_csv(os.path.join(out_dir, "folds_all.csv"), index=False, encoding="utf-8-sig")
    yr = yearly_table(results, vids=use)
    yr.to_csv(os.path.join(out_dir, "yearly.csv"), encoding="utf-8-sig")
    out = {"summary": sm, "yearly": yr, "overlaps": overlaps}
    if bench is not None and len(sm):
        cmp_rows = []
        for _, row in sm.iterrows():
            oos, _ = concat_oos(results, str(row["variant"]))
            if oos.empty:
                continue
            cmp_rows.append({"variant": str(row["variant"]),
                             **bench_compare(oos, bench)})
        if cmp_rows:
            pd.DataFrame(cmp_rows).to_csv(os.path.join(out_dir, "bench_compare.csv"),
                                          index=False, encoding="utf-8-sig")
            out["bench"] = pd.DataFrame(cmp_rows)
    return out


__all__ = ["concat_oos", "vids_of", "summary_table", "per_fold_table", "yearly_table",
           "bench_compare", "write_summary", "fold_metrics", "fold_metric_row",
           "window_strings"]
