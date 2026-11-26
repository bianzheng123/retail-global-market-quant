# -*- coding: utf-8 -*-
"""timings.s3_single_filter.stability：**第 2 步稳定性**（调 `common.factor_operator.s3_single_filter.stability`）。

调用中立层 `screen_stability` 拿「行情段 / 年度 / 滚动 IC 连续翻向」三类统计，
**判定阈值换成择时口径**：选股的 hard 规则是「任一段/任一年 IC 反向即淘汰」，
那是为「5000 只股票 + 短 IC 面板」设计的；单指数 13 年里牛熊必然交替，
用硬规则会把所有因子一起误杀（实测 4/4 全灭）。择时改用
**「与全样本同向的行情段占比 ≥ `min_same_sign_ratio`」**，段统计仍由中立层算子算出。

行情段来自**指数自身**净值的滞后分段（`build_regimes_hysteresis`），与选股用市场净值
分段的语义一致；自然年一致性不参与判定（`years=[]`，样本太少）。

**段长门槛的周期口径**：`rebalance_days`（执行周期）由调用方从
`gates["common"]["rebalance_days"]` 传入，作为「因子未声明 predict_days」时的兜底；
注入 criteria 后再交给 `screen_stability`——它内部用 `seg_min_rows(criteria)` 按
`ceil(min_seg_days / predict_days)` 折算期数。不传会按缺省 h=1 把「120 个交易日」
当成「120 期」，段长门槛凭空严 5 倍（h=5 时正确值是 24 期）。
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from common.factor_operator.s3_single_filter.stability import build_regimes_hysteresis, evaluate_stability
from timings.s3_single_filter.ic import ic_panel


def stability_gate(matrix: pd.DataFrame, fwd_of: Mapping[str, pd.Series], labels: Sequence[str],
                   days: Sequence[str], *, window: int, criteria: dict,
                   rebalance_days: int = 1,
                   predict_days: Mapping[str, int] = None,
                   nav: Optional[pd.Series] = None) -> pd.DataFrame:
    """逐实例的稳定性判定（返回 `实例 / stability_pass / stability_reason / same_sign_ratio`）。

    `fwd_of` = `{实例 label: 未来收益}`（各因子自己的 predict_days）。
    `rebalance_days` = 执行周期兜底（因子未在 `predict_days` 映射里登记时使用）。
    **段长折算按因子各自的 predict_days 分组做**：`min_seg_days / h` 若统一用执行口径，
    月频因子会被要求「120/5=24 期」，实际只有 6 期，等于凭空严 4 倍。
    """
    labels = [str(label_item) for label_item in labels]
    panel = ic_panel(matrix[[label_item for label_item in labels if label_item in matrix.columns]], fwd_of, window)
    _crit = dict(criteria or {})
    _reg = _crit.get("regime") or {}
    _roll = _crit.get("roll") or {}
    need = float(_reg.get("min_same_sign_ratio", 0.5))
    if panel.empty:
        return pd.DataFrame([{"实例": label_item, "stability_pass": False,
                              "stability_reason": "IC 序列为空", "same_sign_ratio": None}
                             for label_item in labels])
    tds = [str(day_text) for day_text in days]
    if nav is not None and len(nav):
        nav_s = pd.Series(dict(nav), dtype="float64")
        nav_s.index = nav_s.index.astype(str)
        regimes = build_regimes_hysteresis(nav_s.sort_index(), tds)
    else:
        regimes = [("全区间", tds[0], tds[-1])] if tds else []
    pd_map = {str(k): max(int(value), 1) for k, value in dict(predict_days or {}).items()}
    groups: dict = {}
    for label_item in labels:
        if label_item in panel.columns:
            groups.setdefault(pd_map.get(label_item, max(int(rebalance_days), 1)), []).append(label_item)
    out_rows, regime_rows = [], []
    for h, cols in sorted(groups.items()):
        # 三种切法统一走中立层编排器；择时侧传 `years=[]`（自然年不参与判定），
        # 算子侧 hard 由 `reverse_ratio_max: 1.0` 关闭（本文件用 min_same_sign_ratio 判）。
        result_map = evaluate_stability(panel, cols, regimes=regimes, years=[], params={
            "min_seg_days": _reg.get("min_seg_days", 120),
            "min_seg_periods": _reg.get("min_seg_periods", 1),
            "predict_days": h,
            "nw_t": _crit.get("stability_nw_t", 1.65),
            "regime_reverse_ratio_max": _reg.get("reverse_ratio_max", 1.0),
            "year_reverse_ratio_max": 1.0,
            "insignificant_ratio_max": _crit.get("insignificant_ratio_max", 0.34),
            "min_rows": (_crit.get("yearly") or {}).get("min_rows"),
            "min_year_pos_ratio": (_crit.get("yearly") or {}).get("min_year_pos_ratio"),
            "roll_window": _roll.get("roll_window", 120),
            "roll_min_periods": _roll.get("roll_min_periods", 150),
            "fail_streak": _roll.get("fail_streak", 3),
        })
        out_rows.extend(result_map["out"])
        regime_rows.extend(result_map["regime"])
    got = {str(row_item.get("factor_id")): row_item for row_item in out_rows}
    seg = {}
    for row_item in regime_rows:
        seg.setdefault(str(row_item.get("factor_id")), []).append(row_item)
    rows = []
    for label_item in labels:
        info = got.get(label_item) or {}
        # 全样本方向直接用伪 IC 面板的均值（算子返回字段名不稳定，不依赖它）
        _s = panel[label_item].dropna() if label_item in panel.columns else pd.Series(dtype="float64")
        sign = 1.0 if (len(_s) and float(_s.mean()) >= 0) else -1.0
        tested = seg.get(label_item, [])
        same = [1.0 if float(row_item.get("ic_mean") or 0.0) * sign > 0 else 0.0 for row_item in tested]
        ratio = round(float(np.mean(same)), 4) if same else None
        ok = ratio is None or ratio >= need
        rows.append({
            "实例": label_item,
            "stability_pass": bool(ok),
            "same_sign_ratio": ratio,
            "stability_reason": ("" if ok else
                                 f"同向行情段占比 {ratio} < {need}；选股算子判语：{info.get('reason', '')}"),
        })
    return pd.DataFrame(rows)


__all__ = ["stability_gate"]
