# -*- coding: utf-8 -*-
"""timings.s3_single_filter.stats：**单因子基础统计**（只产数字，**不判 pass**）。

与选股 `s3_single_filter` 的分工一致：统计与判定分离——本模块产出
`ic / rank_ic / t_overlap / n / cover / sign / predict_days`，判定在 `ic.py` /
`stability.py` / `stratify.py` / `turnover.py`（选股侧由 `stage.py` 汇总）。

**两个硬契约**（2026-11-05 起）：

1. **预测期按因子自己的 `predict_days`**：宏观月度指标用未来 20 日、季频 60 日、
   日频量价 5 日；全部因子共用一个 5 日窗口会把低频因子判死（口径错配，不是因子无效）。
2. **防前视**：每个实例的训练窗先**截掉尾部 `predict_days` 个交易日**再算相关，
   否则「未来 N 日收益」会跨进测试窗（`_usable_days`）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from timings.s3_single_filter import evaluate as _ev

#: 未声明 predict_days 时的缺省预测期（交易日）= 日频 / 周频口径
DEFAULT_PREDICT_DAYS = 5


def _usable_days(train_days: Any, predict_days: int) -> List[str]:
    """训练窗**去掉尾部 predict_days 天**（否则未来收益跨进测试窗 → 前视）。"""
    days = [str(day_text) for day_text in train_days]
    h = int(predict_days)
    return days[:-h] if h > 0 else days


def fwd_by_label(instances: Any, fwd_by_h: Mapping[int, pd.Series]) -> Dict[str, pd.Series]:
    """`{实例 label: 该实例预测期对应的未来收益序列}`（筛选链路的唯一入口）。

    `fwd_by_h` 由 `scan` / `runner` 用 `evaluate.forward_return(close, h)` 预生成，
    只含 {1, 5, 20, 60} 这几档；某因子声明的 predict_days 不在其中就**当场报错**
    （不静默退回 5 日——那正是 2026-11-05 之前「宏观被 5 日尺子判死」的原因）。
    """
    out: Dict[str, pd.Series] = {}
    for inst in instances or []:
        h = int(getattr(inst, "predict_days", DEFAULT_PREDICT_DAYS))
        fwd_series = fwd_by_h.get(h)
        if fwd_series is None:
            raise SystemExit(
                f"[timings] 因子实例 {getattr(inst, 'label', inst)} 声明 predict_days={h}，"
                f"但未来收益表只有 {sorted(fwd_by_h)}；"
                "请在 `index/study.py` 的 `fwd_by_h` 里补这一档"
                "（见 factors.FACTOR_PREDICT_DAYS）")
        out[str(inst.label)] = fwd_series
    return out


def evaluate(matrix: pd.DataFrame, fwd_of: Mapping[str, pd.Series], train_days: Any, *,
             instances: Optional[Sequence] = None) -> pd.DataFrame:
    """逐实例的**基础统计**（只产数字，**不判 pass**）。

    返回列：`因子 / 参数 / 分位窗口 / 实例 / predict_days / ic / rank_ic / t_overlap /
    n / cover / sign`。
    `ic` = 全窗 Pearson、`rank_ic` = 全窗 Spearman（**仅展示**，不参与入选判定）；
    `sign` = `sign(rank_ic)`（IC 加权定向用；`None` = IC 为 0 或样本不足）。

    `fwd_of` 是 `{实例 label: 未来收益}`（由 `fwd_by_label` 构造）：每个实例用**自己的**
    predict_days 截尾与算相关，因此不同因子的 `n`（样本数）会不同。
    """
    meta = {inst.label: inst for inst in (instances or [])}
    rows = []
    for label in matrix.columns:
        inst = meta.get(label)
        h = (int(getattr(inst, "predict_days", DEFAULT_PREDICT_DAYS))
             if inst is not None else DEFAULT_PREDICT_DAYS)
        fwd = fwd_of.get(str(label))
        if fwd is None:
            raise SystemExit(
                f"[timings] 实例 {label} 缺 predict_days={h} 的未来收益序列"
                "（`fwd_of` 必须覆盖 matrix 的每一列；用 `fwd_by_label` 构造）")
        days = [day_text for day_text in _usable_days(train_days, h) if day_text in matrix.index]
        col = matrix[label].reindex(pd.Index(days))
        st = _ev.ic_stats(col, fwd.reindex(pd.Index(days)), forward_days=h)
        n = int(st.get("n") or 0)
        cover = float(col.notna().mean()) if len(days) else 0.0
        ric = st.get("rank_ic")
        rows.append({
            "因子": inst.factor if inst else str(label).split("(")[0],
            "参数": str(dict(inst.params)) if inst else "",
            "分位窗口": inst.norm_window if inst else None,
            "实例": label,
            "predict_days": h,
            "ic": st.get("ic"), "rank_ic": ric,
            "t_overlap": st.get("t_overlap"), "n": n, "cover": cover,
            "sign": (1 if (ric or 0) >= 0 else -1) if ric is not None else None,
        })
    return pd.DataFrame(rows)


__all__ = ["DEFAULT_PREDICT_DAYS", "evaluate", "fwd_by_label"]
