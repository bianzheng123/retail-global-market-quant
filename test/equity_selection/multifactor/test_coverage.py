# -*- coding: utf-8 -*-
"""覆盖率自检（`common/factor_operator/coverage.py`）：三段拆账 + 配对口径 + 缺口定位 + 残余判死。

守五条口径：
  · 分母 = 配对后的池内单元格 `mask[:-1]`，配对与 `run_ic_vectorized` 一致
    （`IC_t = Spearman(F[t], R[t+1])`，即 F[:-1] 对 R[1:]）；
  · `factor_loss` = 池内但因子非有限；`fwdret_loss` = 池内且因子有限但收益非有限；
  · 空面板 / 零池内单元格 → `total=1.0`（不除零）；
  · `gap_positions`：定位到的格数 × 分母 == 对应损失比例（压缩不丢格、不重复计）；
  · `apply_coverage_gate`：**补抓之后**才调用；残余超阈值打回 pass + fail_on=coverage，
    None/非有限不判，1.0 关闭。

跑法：`python test/equity_selection/multifactor/test_coverage.py`
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd

from common.factor_operator.s3_single_filter.coverage import (
    CoverageLoss, apply_coverage_gate, coverage_loss, gap_positions,
)


def test_three_way_split():
    """三段拆账：因子缺失 / 前视收益缺失 各自独立计，且分母是 mask[:-1]。"""
    # T=4, N=3；配对后有效行 = T-1 = 3 行，每行 3 列 → denom = 9
    factor = np.array([
        [1.0, 1.0, 1.0],
        [1.0, np.nan, 1.0],   # t=1 col=1 因子缺失（配对 F[:-1] 里是这一行）
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ], dtype=np.float32)
    ret = np.array([
        [0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01],
        [0.01, 0.01, np.nan],  # t=2 col=2 收益缺失（配对 R[1:] 里是这一行）
        [0.01, 0.01, 0.01],
    ], dtype=np.float32)
    mask = np.ones((4, 3), dtype=bool)
    cov = coverage_loss(factor, ret, mask)
    # denom = 9；factor_loss = 1/9（t=1 col=1）；fwdret_loss = 1/9（t=2 col=2）
    assert abs(cov.factor_loss - 1 / 9) < 1e-9, cov.factor_loss
    assert abs(cov.fwdret_loss - 1 / 9) < 1e-9, cov.fwdret_loss
    assert cov.bin_loss == 0.0
    assert abs(cov.total - 2 / 9) < 1e-9, cov.total
    assert abs(cov.pct - 7 / 9) < 1e-9, cov.pct


def test_pairing_slice():
    """配对口径：只统计 F[:-1] 与 R[1:] 的交叉，末行因子 / 首行收益不参与。"""
    factor = np.array([
        [np.nan, np.nan, np.nan],   # 首行：不参与（F[:-1] 不含 t=3）
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [np.nan, np.nan, np.nan],   # 末行：因子非有限 → 应计 factor_loss
    ], dtype=np.float32)
    ret = np.ones((4, 3), dtype=np.float32)
    mask = np.ones((4, 3), dtype=bool)
    cov = coverage_loss(factor, ret, mask)
    # denom = 9（mask[:-1] 三行各 3 列）；末行（t=3）不在 F[:-1] 里，不计
    assert abs(cov.factor_loss - 3 / 9) < 1e-9, cov.factor_loss  # 首行 t=0 的 3 个 NaN
    assert cov.total < 1.0


def test_empty_and_zero_denom():
    """空面板 / 零池内单元格 → total=1.0，不除零。"""
    factor = np.ones((4, 3), dtype=np.float32)
    ret = np.ones((4, 3), dtype=np.float32)
    mask = np.zeros((4, 3), dtype=bool)
    cov = coverage_loss(factor, ret, mask)
    assert cov.total == 1.0 and cov.pct == 0.0
    # 单行（无法配对）
    cov2 = coverage_loss(np.ones((1, 3), dtype=np.float32),
                         np.ones((1, 3), dtype=np.float32),
                         np.ones((1, 3), dtype=bool))
    assert cov2.total == 1.0


def test_shape_guard():
    """形状不一致 → ValueError。"""
    try:
        coverage_loss(np.ones((4, 3), dtype=np.float32),
                      np.ones((4, 2), dtype=np.float32),
                      np.ones((4, 3), dtype=bool))
        raise AssertionError("应抛 ValueError")
    except ValueError:
        pass


def test_gap_positions_match_loss():
    """缺口定位：格数 / 分母 == 对应损失比例；连续行压成一段、跨列按同段合并。"""
    factor = np.array([
        [1.0, np.nan],      # 配对行 0：col1 因子缺失
        [1.0, 1.0],
        [np.nan, 1.0],      # 配对行 2：col0 因子缺失
        [1.0, 1.0],
    ], dtype=np.float32)
    ret = np.array([
        [0.01, np.nan],     # 配对行 0 的 R[1:] → col1 收益缺失
        [0.01, 0.01],
        [0.01, 0.01],
        [0.01, 0.01],
    ], dtype=np.float32)
    mask = np.ones((4, 2), dtype=bool)
    cov = coverage_loss(factor, ret, mask)
    spans = gap_positions(factor, ret, mask)
    denom = 3 * 2
    by_kind = {}
    for span in spans:
        by_kind.setdefault(span.kind, 0)
        by_kind[span.kind] += span.n_cells
    assert abs(by_kind.get("factor", 0) / denom - cov.factor_loss) < 1e-9, (by_kind, cov)
    # fwdret 只算「因子有限但收益非有限」：col1 在配对行 0 因子本身也缺 → 不计 fwdret
    assert abs(by_kind.get("fwdret", 0) / denom - cov.fwdret_loss) < 1e-9, (by_kind, cov)

    # 连续两行 × 两列全缺 → 一行段、cols=(0,1)、n_cells=4
    factor2 = np.array([[np.nan, np.nan], [np.nan, np.nan], [1.0, 1.0]], dtype=np.float32)
    ret2 = np.ones((3, 2), dtype=np.float32)
    mask2 = np.ones((3, 2), dtype=bool)
    spans2 = gap_positions(factor2, ret2, mask2)
    assert len(spans2) == 1, spans2
    assert spans2[0].row_start == 0 and spans2[0].row_end == 1
    assert spans2[0].cols == (0, 1) and spans2[0].n_cells == 4


def test_apply_gate():
    """残余判死：超阈值打回 pass + fail_on=coverage；None 不判；1.0 关闭。

    调用时机是「补抓 + 重算之后」（`screening.py`），本用例只验施加规则本身。
    """
    df = pd.DataFrame({
        "factor_id": ["a", "b", "c"],
        "pass": [True, True, True],
        "fail_on": ["", "", ""],
        "coverage_total_loss": [0.9, 0.1, None],
        "coverage_pct": [0.1, 0.9, None],
    })
    out = apply_coverage_gate(df, max_loss=0.5)
    assert bool(out.loc[0, "pass"]) is False and out.loc[0, "fail_on"] == "coverage"
    assert bool(out.loc[1, "pass"]) is True and out.loc[1, "fail_on"] == ""
    assert bool(out.loc[2, "pass"]) is True          # None 不判
    # 1.0 = 关闭
    out2 = apply_coverage_gate(df, max_loss=1.0)
    assert out2["pass"].all()
    # None = 关闭
    out3 = apply_coverage_gate(df, max_loss=None)
    assert out3["pass"].all()


def test_apply_gate_missing_col():
    """缺 total 列 → 直接返回不判（数据没带覆盖率，不是淘汰理由）。"""
    df = pd.DataFrame({
        "factor_id": ["a"],
        "pass": [True],
        "fail_on": [""],
        "coverage_pct": [0.1],   # 只有 pct，没有 total 列
    })
    out = apply_coverage_gate(df, max_loss=0.5)
    assert bool(out.loc[0, "pass"]) is True
    assert out.loc[0, "fail_on"] == ""


if __name__ == "__main__":
    test_three_way_split()
    test_pairing_slice()
    test_empty_and_zero_denom()
    test_shape_guard()
    test_gap_positions_match_loss()
    test_apply_gate()
    test_apply_gate_missing_col()
    print("test_coverage.py 全部通过")
