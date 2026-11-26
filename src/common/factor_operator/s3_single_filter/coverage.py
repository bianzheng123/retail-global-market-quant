# -*- coding: utf-8 -*-
"""common.factor_operator.s3_single_filter.coverage：**因子评价覆盖率拆账 + 缺口定位**。

## 解决什么问题

IC 引擎的 `min_n` 只挡「单期有效样本不足」，不挡「整体覆盖率系统性偏低」。一个因子
若只在少数日期/少数股票上有值，其 IC 是稀疏样本算出来的——`min_n` 每期都够、`min_periods`
也够，但整段池内覆盖率可能已经掉了 30%，IC 依然「漂亮」。因此要把损失拆成
`factor_loss`（因子缺失）与 `fwdret_loss`（前视收益缺失）两段分别记账，
并进一步定位到「哪些股票 × 哪段日期」，供上层判可补性与补抓。

## 两段式语义（2026-11-20 起）

覆盖率**不是**「算完立刻判死」的闸门：

1. 先由 `gap_positions()` 把损失落到「日期段 × 代码集」，上层据此补抓原始数据、重算该因子；
2. 只有补抓失败或补后**残余**损失仍超 `coverage_loss_max`，才由 `apply_coverage_gate()`
   判死（`pass=False` + `fail_on=coverage`）并告警。

本模块只做统计与定位，**不联网、不读配置、不决定补不补**。

## 本模块的口径

* **借契约不借实现**：内部仍走 `(T, N)` 张量，O(T·N)，无 MultiIndex 长表转换、无额外 GPU 内核；
* **配对口径与 `ic_engine.run_ic_vectorized` 完全一致**：`IC_t = Spearman(F[t], R[t+1])`，
  因此分母取 `mask[:-1]`（配对后的池内单元格）、因子取 `F[:-1]`、收益取 `R[1:]`。
  本模块**不做任何 shift / 不产生新前视**——只读已经对齐的 `(T, N)` 面板；
* **阈值不落此处**：`coverage_loss()` / `gap_positions()` 只统计、不比较；阈值比较由调用方读
  `config/equity_selection/multifactor/train.yaml` 后完成（阈值真身唯一）。
"""
from __future__ import annotations

from typing import Any
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CoverageLoss:
    """三段拆账的覆盖率损失（比例 0..1）。`pct = 1 - total`。"""

    total: float        # 总损失比例
    factor_loss: float  # 因子缺失损失（池内但因子非有限）
    fwdret_loss: float  # 前视收益缺失损失（池内且因子有限、但收益非有限）
    bin_loss: float     # 分位失败损失（分层整日跳过；未提供时为 0）
    pct: float          # 有效覆盖率 = 1 - total

    def as_dict(self) -> dict:
        """拍平成报告字段（`factor_id` 由调用方补）。"""
        return {
            "coverage_pct": round(self.pct, 4),
            "coverage_total_loss": round(self.total, 4),
            "coverage_factor_loss": round(self.factor_loss, 4),
            "coverage_fwdret_loss": round(self.fwdret_loss, 4),
            "coverage_bin_loss": round(self.bin_loss, 4),
        }


@dataclass(frozen=True)
class GapSpan:
    """一段「连续配对日 × 同列」的缺口（覆盖率拆账的定位结果，比例之外的可定位部分）。

    行号是本模块**配对后**的行下标（`0..T-2`，对应调用方的 `periods[:-1]`）；
    列号是因子面板的列下标。`n_cells` 是该段真实命中的缺口格数（= 行数 × 1 列），
    供上层核对「定位到的格数 == 损失比例 × 分母」。
    """

    kind: str            # "factor"（因子缺失） / "fwdret"（前视收益缺失）
    row_start: int       # 起始配对行（含）
    row_end: int         # 结束配对行（含）
    cols: tuple[int, ...]  # 该行段上出现缺口的列下标（升序去重）
    n_cells: int         # 命中格数


def _paired_masks(factor_vals: Any, ret_vals: Any, mask: Any) -> tuple[Any, Any, Any, float]:
    """配对后的 `(池内掩码, 因子有限, 收益有限)` + 分母（与 `coverage_loss` 同源）。

    返回 `(Mp, factor_ok, ret_ok, denom)`；`denom <= 0` 表示没有可统计的格。
    """
    F = np.asarray(factor_vals, dtype="float32")
    R = np.asarray(ret_vals, dtype="float32")
    M = np.asarray(mask, dtype=bool)
    if F.ndim != 2 or F.shape != R.shape or F.shape != M.shape:
        raise ValueError(
            f"[coverage] factor/ret/mask 形状必须一致且为二维："
            f"factor={F.shape} ret={R.shape} mask={M.shape}")
    if F.shape[0] < 2:
        empty = np.zeros((0, F.shape[1]), dtype=bool)
        return empty, empty, empty, 0.0
    return M[:-1], np.isfinite(F[:-1]), np.isfinite(R[1:]), float(M[:-1].sum())


def gap_positions(factor_vals: Any, ret_vals: Any, mask: Any) -> tuple[GapSpan, ...]:
    """覆盖率缺口的位置压缩：布尔格点 → **连续配对日段 × 同列**（O(T·N)，纯 numpy）。

    只做定位、不做归因（数据集映射与可补性在 `s3_single_filter/coverage_gap.py`）。
    压缩方式：按**列优先**展平后找「行号连续且同列」的连续段，再把行段相同的列合并。
    这样「某列尾部连续缺失 300 天」只产出一行，而不是 300 行，
    也不会把百万级格点落成长表。

    参数（与 `coverage_loss` 完全同口径）
    --------------------------------------
    factor_vals / ret_vals / mask
        `(T, N)` 面板；分母为 `mask[:-1]`，因子取 `F[:-1]`、收益取 `R[1:]`。

    返回
    ----
    `tuple[GapSpan, ...]`；无缺口返回空元组。行号相对配对后的 `periods[:-1]`。
    """
    Mp, factor_ok, ret_ok, denom = _paired_masks(factor_vals, ret_vals, mask)
    if denom <= 0 or Mp.size == 0:
        return ()
    out: list[GapSpan] = []
    out.extend(_compress_gap("factor", Mp & ~factor_ok))
    out.extend(_compress_gap("fwdret", Mp & factor_ok & ~ret_ok))
    return tuple(out)


def _compress_gap(kind: str, gaps: Any) -> list[GapSpan]:
    """布尔缺口矩阵 `(T', N)` → `GapSpan` 列表（列优先展平 + 同列段合并）。"""
    if gaps.size == 0 or not gaps.any():
        return []
    rows, n_cols = gaps.shape
    flat = np.asarray(gaps, dtype=bool).ravel(order="F")   # 列优先：同列的连续行在内存里连续
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return []
    col_of = idx // rows
    # 段边界 = 行号不连续（diff>1）或换了列（col 变化，含列尾→下一列首的回绕）
    brk = np.flatnonzero((np.diff(idx) > 1) | (np.diff(col_of) != 0))
    starts = np.concatenate(([0], brk + 1))
    ends = np.concatenate((brk, [idx.size - 1]))
    merged: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for s, e in zip(starts, ends):
        seg = idx[s:e + 1]
        col = int(seg[0]) // rows
        merged.setdefault((int(seg[0] - col * rows), int(seg[-1] - col * rows)),
                          []).append((col, int(seg.size)))
    return [
        GapSpan(kind=kind, row_start=row_start, row_end=row_end,
                cols=tuple(col for col, _ in cols),
                n_cells=sum(n for _, n in cols))
        for (row_start, row_end), cols in sorted(merged.items())
    ]


def coverage_loss(factor_vals: Any, ret_vals: Any, mask: Any, bin_fail_mask: Any=None) -> CoverageLoss:
    """三段拆账的覆盖率统计（纯 numpy，O(T·N)）。

    参数（与 `ic_engine.run_ic_vectorized` 同一配对口径）：
      factor_vals : (T, N) 因子面板（float32/float64）
      ret_vals    : (T, N) 收益面板（`ret[t]` = t 期收益，与 `run_ic_vectorized` 的 `ret` 同义）
      mask        : (T, N) bool 当期池内掩码（True = 参与截面）
      bin_fail_mask : (T, N) bool 分层失败位置（整日跳过；可选，None 时 `bin_loss=0`）

    返回 `CoverageLoss`（各段比例 0..1）。分母 = 配对后的池内单元格数 `mask[:-1].sum()`；
    空面板 / 零池内单元格时返回 `total=1.0`（视为全损失，不除零）。
    """
    F = np.asarray(factor_vals, dtype="float32")
    R = np.asarray(ret_vals, dtype="float32")
    M = np.asarray(mask, dtype=bool)
    if F.ndim != 2 or F.shape != R.shape or F.shape != M.shape:
        raise ValueError(
            f"[coverage] factor/ret/mask 形状必须一致且为二维："
            f"factor={F.shape} ret={R.shape} mask={M.shape}")
    if F.shape[0] < 2:
        return CoverageLoss(total=1.0, factor_loss=0.0, fwdret_loss=0.0,
                            bin_loss=0.0, pct=0.0)
    # 配对口径（与 run_ic_vectorized 一致）：IC_t = Spearman(F[t], R[t+1])
    Mp = M[:-1]
    Fp = F[:-1]
    Rn = R[1:]
    denom = float(Mp.sum())
    if denom <= 0:
        return CoverageLoss(total=1.0, factor_loss=0.0, fwdret_loss=0.0,
                            bin_loss=0.0, pct=0.0)
    factor_ok = np.isfinite(Fp)
    factor_loss = float((Mp & ~factor_ok).sum()) / denom
    fwdret_loss = float((Mp & factor_ok & ~np.isfinite(Rn)).sum()) / denom
    bin_loss = 0.0
    if bin_fail_mask is not None:
        B = np.asarray(bin_fail_mask, dtype=bool)
        if B.shape == M.shape and B.shape[0] >= 2:
            bin_loss = float((Mp & B[:-1]).sum()) / denom
    total = min(max(factor_loss + fwdret_loss + bin_loss, 0.0), 1.0)
    return CoverageLoss(total=total, factor_loss=factor_loss, fwdret_loss=fwdret_loss,
                        bin_loss=bin_loss, pct=1.0 - total)


def apply_coverage_gate(panel_df: pd.DataFrame, *, max_loss: Any, total_col: str = "coverage_total_loss") -> pd.DataFrame:
    """**残余**覆盖率判死的唯一施加入口（返回副本，不改其它列、不改行序）。

    ⚠️ 调用时机（2026-11-20 起）：必须在**补抓 + 重算之后**调用。它比的是
    `coverage_total_loss` 的**残余**值；补抓成功的因子该列已被新值覆盖，
    只有补抓失败或缺口不可补的行仍带着原始损失。

    · `total_col`（`coverage_total_loss`）> `max_loss` → `pass=False`，`fail_on` 追加 `coverage`；
    · `max_loss` 为 `None` 或 `>= 1.0` 时该门槛关闭（1.0 = 关闭，对齐可交易性门槛的语义）；
    · `total_col` 不存在 → 直接返回不判（数据没带覆盖率，不是淘汰理由）；
    · 指标为 `None` / 非有限的行**不判**（数据不足不是淘汰理由，避免误杀空面板因子——
      空面板由 `run_ic_vectorized` 的 `n=0` 与「缺面板即报错」另行处理）。
    """
    out = panel_df.copy()
    if not len(out) or "pass" not in out.columns or total_col not in out.columns:
        return out
    try:
        thr = None if max_loss is None else float(max_loss)
    except (TypeError, ValueError):
        thr = None
    if thr is None or thr >= 1.0:
        return out
    hit = out[total_col].apply(
        lambda value: value is not None and np.isfinite(float(value)) and float(value) > thr)
    if hit.any():
        out.loc[hit, "pass"] = False
        # 复用「`|` 连接、幂等追加」的 fail_on 约定（与 apply_tradability_gate 一致）
        old = out.loc[hit, "fail_on"].fillna("").astype(str)
        out.loc[hit, "fail_on"] = [
            (f"{o}|coverage" if o and "coverage" not in o.split("|") else ("coverage" if not o else o))
            for o in old
        ]
    return out


__all__ = ["CoverageLoss", "GapSpan", "coverage_loss", "gap_positions", "apply_coverage_gate"]
