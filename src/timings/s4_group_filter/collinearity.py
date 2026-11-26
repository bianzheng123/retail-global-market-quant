# -*- coding: utf-8 -*-
"""timings.s4_group_filter.collinearity：**第 1 步共线**（调 `common.factor_operator.s4_group_filter.collinearity`）。

择时把**因子实例当「股票」**：相关阵用实例间的时序分位序列算，再去重 + VIF。
判定的相关部分直接调中立层 `factor_corr_filter`（基底首锚 + |ICIR| 降序贪心，2026-11-07
由「基底相关 + 两两冗余」合并）与 `apply_vif`，与选股**同一份实现**。

**行为与合并前逐位一致**：择时自己的 `seed_corr_threshold` 仍与 `corr_threshold` 分开
（前者只作用于「与 seed 比」，后者作用于「与已入选实例比」），通过 `pinned_threshold`
传入；无 seed 时走纯贪心分支。
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from common.factor_operator.s4_group_filter.collinearity import (
    apply_vif, factor_corr_filter, vif_from_corr,
)


def _vif_from_corr(corr: pd.DataFrame) -> pd.Series:
    """相关阵的 VIF（`pinv(corr)` 对角，`1/(1-R²)`）。

    实现已上提到 `common.factor_operator.s4_group_filter.collinearity.vif_from_corr`
    （与选股逐日截面 `xsec_vif` 并列、不合并：那边是「逐日截面」，这边是「整段时序相关阵」）。
    本函数只保留原名供域内调用。
    """
    return vif_from_corr(corr)


def collinearity_gate(matrix: pd.DataFrame, labels: Sequence[str], icir: dict,
                      *, criteria: dict) -> pd.DataFrame:
    """因子间的相关去重 + VIF（`corr` 用实例分位序列算，**因子当"股票"**）。"""
    crit = dict(criteria or {})
    labels = [str(label_text) for label_text in labels if str(label_text) in matrix.columns]
    if len(labels) < 2:
        return pd.DataFrame([{"实例": label_text, "corr_pass": True, "dropped_by": "", "vif": None}
                             for label_text in labels])
    corr = matrix[labels].corr()
    seed = str(crit.get("seed_factor") or "")
    thr = crit.get("corr_threshold")
    cands = [label_text for label_text in labels if not seed or label_text != seed]
    keep, rows = factor_corr_filter(
        corr, cands, dict(icir), pinned=seed or None,
        threshold=float(thr) if thr is not None else 1.0,
        pinned_threshold=crit.get("seed_corr_threshold"))
    if seed:
        # 与合并前一致：VIF 基准 = 相关去冗余保留集 + 基底
        sub = [column_name for column_name in corr.columns if column_name in set(keep) | {seed}]
    else:
        # 与合并前一致：无基底时 VIF 基准 = 全部实例（含被相关层淘汰者）
        sub = list(corr.columns)
    vif = _vif_from_corr(corr.loc[sub, sub])

    def _recompute_vif(ids: Any) -> Any:
        """递归重算：基准 = 当前保留集 + 基底。

        与首轮 `sub` 的唯一差别：首轮在「无 seed」时用**全部实例**（含相关层已淘汰者）当基准，
        目的是避免完全共线对把整矩阵顶到奇异上限；递归轮次只算**仍存活**的实例——已淘汰者不再
        参与判定，留在基准里只会抬高 VIF、导致多剔，与外部同口径实现（剔除后重算剩余变量）不符。
        """
        _sub = [column_name for column_name in corr.columns if column_name in set(ids)]
        return (_vif_from_corr(corr.loc[_sub, _sub]).to_dict()
                if len(_sub) >= 2 else {})

    keep3, rows3, _vif_meta = apply_vif(
        list(keep), list(rows), vif=vif.to_dict(),
        vif_threshold=crit.get("vif_threshold"),
        recompute=_recompute_vif,
        pinned=seed or None)
    final_vif = dict(_vif_meta.get("final_vif") or {})
    dropped, row_vif = {}, {}
    for row_item in list(rows3):
        _fid = str(row_item.get("factor_id"))
        if not row_item.get("keep"):
            dropped[_fid] = str(row_item.get("dropped_by") or row_item.get("staged_drop") or "corr")
        # rows 的 vif 列：保留者 = 最终一轮值，被剔者 = 「被剔当轮」值（比首轮更有信息量）
        _rv = row_item.get("vif")
        if _rv not in ("", None):
            try:
                row_vif[_fid] = float(_rv)
            except (TypeError, ValueError):
                pass
    out = []
    for label_text in labels:
        _v = float(final_vif.get(label_text, row_vif.get(label_text, float("nan"))))
        out.append({"实例": label_text, "corr_pass": label_text in set(keep3),
                    "dropped_by": dropped.get(label_text, ""),
                    "vif": round(_v, 3) if np.isfinite(_v) else None})
    return pd.DataFrame(out)


__all__ = ["collinearity_gate"]
