# -*- coding: utf-8 -*-
"""非连续训练集（CPCV「训练 = 测试组补集」）的纯函数守门用例。

被测对象：
  · `s3_single_filter.fwd_panels.{mask_ic_rows, mask_start_rows, mask_between_rows}` ——
    先在**连续轴**上算 forward，再把「标签窗口触到缺口（测试组 + purge + embargo）」的行置空；
  · `s5_composite.fit._train_axis_of` —— 训练日在连续轴上的包络（连续输入时逐位等于输入）。

为什么需要这组用例（`docs/03_策略研究/自动研究要求.md` §1.3.2 的「等价性对拍」第一层）：
CPCV 的训练集是**非连续**日期集合，`DataFrame.shift(-h)` 会跨过缺口去取测试段收益。
一旦掩码写错，读数看起来「正常」但已经泄漏，所以必须把三条口径各自的窗口定义钉成断言：

| 面板口径 | 行 `t` 的标签窗口（轴位） |
|---|---|
| `ic_ret_panels`（`R[t+1]=fwd_h[t]`） | `[p(t), p(t)+h−1]` |
| `build_fwd_panels` / `period_forward_returns`（起始日标注） | `[p(t)+1, p(t)+h]` |
| `freq_forward_returns`（结束日标注，稀疏采样） | 相邻两个采样日之间的全部轴位 |
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.s3_single_filter.fwd_panels import (  # noqa: E402
    mask_between_rows, mask_ic_rows, mask_start_rows,
)
from equity_selection.multifactor.s5_composite.fit import _train_axis_of  # noqa: E402

#: 连续轴 10 天；训练集挖掉轴位 4~5（相当于一个 2 天测试组）
AXIS = [f"202401{day:02d}" for day in range(1, 11)]
TRAIN = AXIS[:4] + AXIS[6:]


def _panel(days):
    """行 = `days`，值 = 行号（便于断言哪一行被置空）。"""
    return pd.DataFrame({"x": np.arange(len(days), dtype="float64")}, index=list(days))


def _null_rows(panel):
    return [str(label) for label in panel.index[panel["x"].isna()]]


def test_mask_ic_rows_nulls_window_touching_gap():
    """IC 口径窗口 = `[p, p+h−1]`：h=2 时轴位 2、3 的行（窗口 2~3 / 3~4）要置空。"""
    panel = _panel(TRAIN)
    out = mask_ic_rows(panel, TRAIN, AXIS, 2)
    # 轴位：0,1,2,3 | 4,5 缺口 | 6,7,8,9
    # 行 AXIS[2]（轴位 2）窗口 2~3 → 不触缺口；行 AXIS[3]（轴位 3）窗口 3~4 → 触缺口
    assert _null_rows(out) == [AXIS[3]], _null_rows(out)
    # 缺口之后的第一个训练日（轴位 6）窗口 6~7 全在训练集内 → 保留
    assert pd.notna(out.loc[AXIS[6], "x"])


def test_mask_start_rows_shifts_window_by_one():
    """起始日口径窗口 = `[p+1, p+h]`：轴位 2、3 的行都触缺口（比 IC 口径多一行）。"""
    panel = _panel(TRAIN)
    out = mask_start_rows(panel, TRAIN, AXIS, 2)
    assert _null_rows(out) == [AXIS[2], AXIS[3]], _null_rows(out)
    # 缺口之后的第一个训练日（轴位 6）窗口 7~8 全在训练集内 → 保留
    assert pd.notna(out.loc[AXIS[6], "x"])


def test_mask_between_rows_uses_dense_train_set():
    """结束日口径：窗口 = 相邻采样日之间的轴位，缺口判定必须用**逐日**训练集。"""
    axis = ["20240104", "20240105", "20240106", "20240107", "20240108", "20240109", "20240110"]
    train_days = ["20240106", "20240107", "20240109", "20240110"]      # 挖掉 0404/0405/0408
    sampled = ["20240106", "20240110"]                                 # 稀疏采样（如月频）
    panel = _panel(sampled)
    out = mask_between_rows(panel, sampled, axis, train_days)
    # 20240110 这一行的窗口 = 轴位 3~6（含被挖掉的 20240108）→ 触缺口 → 置空
    assert _null_rows(out) == ["20240110"], _null_rows(out)
    # 首行没有前序窗口 → 永远保留
    assert pd.notna(out.loc["20240106", "x"])


def test_mask_noop_returns_same_object():
    """没有行命中时必须原样返回（避免无谓复制，也保证连续路径逐位不变）。"""
    panel = _panel(AXIS)
    assert mask_ic_rows(panel, AXIS, AXIS, 1) is panel
    assert mask_start_rows(panel, AXIS, AXIS, 1) is panel


def test_train_axis_of_contiguous_is_identity():
    """连续训练集：包络 == 训练日（长度相等 ⇒ 调用方走原路径）。"""
    hull = _train_axis_of(AXIS, AXIS)
    assert hull == AXIS


def test_train_axis_of_gapped_returns_hull():
    """非连续训练集：包络 = 首末日之间的全部交易日（含被挖掉的缺口）。"""
    hull = _train_axis_of(TRAIN, AXIS)
    assert hull == AXIS


def test_train_axis_of_rejects_days_outside_axis():
    """训练日不在连续轴上时必须硬失败（否则 forward 无法保证不跨缺口）。"""
    with pytest.raises(SystemExit):
        _train_axis_of(["20231231"] + TRAIN, AXIS)
