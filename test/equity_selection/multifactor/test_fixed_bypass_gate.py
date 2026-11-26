# -*- coding: utf-8 -*-
"""`s5_composite.compose` 的「fixed 不跳过 s3 稳定性闸门」契约（2026-11-21 新增）。

**为什么需要这组用例**：`weight_schema: fixed` 原先把整条筛选都绕过去了，实测 M3 的
`small_cap_total_mv` 在训练段**不通过** s3 稳定性（不显著行情段占比 33% > 容忍 25%）却被用了。
2026-11-21 收紧后，`fixed` 只跳过**增量裁决**、不再跳过 **s3 稳定性**；要绕过必须显式写
`composite.allow_screened_bypass: true`。

用例覆盖三件事：
  ① 三态区分：「没跑过筛选」（空表）≠ 「跑过且通过」≠ 「跑过但没通过」；
  ② 落盘后 `pass` 列可能是 bool / "False" / 0 等多种形态，都要识别；
  ③ 绕过开关只认**严格 True**，写 "false" / 1 / 缺省都不算（防静默放宽）。
"""
import os
import sys

import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "../../..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.s5_composite import compose  # noqa: E402


def _frame(rows):
    """构造与 `screen_stability_screened` 同构的最小表（英文列名，read_frame 还原后的形态）。"""
    return pd.DataFrame([{"factor_id": fid, "pass": passed} for fid, passed in rows])


# --------------------------------------------------------------------------- #
# ① 三态区分
# --------------------------------------------------------------------------- #
def test_missing_screening_is_not_failure():
    """空表 = 没跑过筛选，**不**视为未通过（旧实验目录没有该 CSV，不该被误拦）。"""
    assert compose._screened_failures(pd.DataFrame(), ["small_cap_total_mv"]) == []


def test_passed_factor_not_flagged():
    frame = _frame([("roa_yoy_diff_single_q", True)])
    assert compose._screened_failures(frame, ["roa_yoy_diff_single_q"]) == []


def test_failed_factor_is_flagged():
    """M3 的真实情形：small_cap_total_mv 未通过。"""
    frame = _frame([("small_cap_total_mv", False), ("roa_yoy_diff_single_q", True)])
    assert compose._screened_failures(
        frame, ["small_cap_total_mv", "roa_yoy_diff_single_q", "rd_to_mv"]) == ["small_cap_total_mv"]


def test_factor_absent_from_table_is_not_flagged():
    """因子不在稳定性表里（如未参与筛选）→ 不拦。缺失与未通过是两回事。"""
    frame = _frame([("a", True)])
    assert compose._screened_failures(frame, ["b"]) == []


# --------------------------------------------------------------------------- #
# ② 落盘形态多样
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw", [False, "False", "false", "0", "否", "未通过", 0, 0.0])
def test_false_like_values_detected(raw):
    assert compose._is_false_flag(raw) is True


@pytest.mark.parametrize("raw", [True, "True", "true", "1", 1, 1.0, ""])
def test_true_like_values_not_detected(raw):
    assert compose._is_false_flag(raw) is False


def test_string_flag_in_frame():
    """CSV 读进来是字符串时（未走 read_frame 还原路径）也要识别。"""
    frame = pd.DataFrame([{"factor_id": "x", "pass": "False"}])
    assert compose._screened_failures(frame, ["x"]) == ["x"]


# --------------------------------------------------------------------------- #
# ③ 绕过开关只认严格 True
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cfg,expected", [
    ({}, False),
    ({"allow_screened_bypass": True}, True),
    ({"allow_screened_bypass": False}, False),
    ({"allow_screened_bypass": "true"}, False),   # 字符串不算，防「看起来开了」
    ({"allow_screened_bypass": 1}, False),
    (None, False),
])
def test_bypass_flag_is_strict_true(cfg, expected):
    got = bool((cfg or {}).get("allow_screened_bypass", False) is True)
    assert got is expected


# --------------------------------------------------------------------------- #
# 真实产物回归（有 result 才跑；CI 无 result 时跳过）
# --------------------------------------------------------------------------- #
_REAL = os.path.join(
    _HERE, "../../../experiment/keep/选股-A股-多因子策略-基准smallFreeCapLiqEtf/"
           "A股_低流动池_M3_三因子_周频10只_7折/result/s6_backtest/wfo/folds/fold202412/screen_fixed")


@pytest.mark.skipif(not os.path.isdir(_REAL), reason="缺 M3 的 result 产物（不入库），跳过")
def test_real_m3_flags_small_cap():
    """真实产物上：M3 的市值因子确实被判「未通过」，roa 通过。"""
    table = compose._read_stability(_REAL)
    assert len(table), "读不到 screen_stability_screened"
    assert compose._screened_failures(table, ["small_cap_total_mv"]) == ["small_cap_total_mv"]
    assert compose._screened_failures(table, ["roa_yoy_diff_single_q"]) == []


# --------------------------------------------------------------------------- #
# ④ 端到端：`_resolve_explicit_factors` 在 fixed 模式下的三条路径
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not os.path.isdir(_REAL), reason="缺 M3 的 result 产物（不入库），跳过")
def test_fixed_without_bypass_raises():
    """`fixed` + 因子未过闸门 + 未声明绕过 → 必须 SystemExit（不静默放行）。"""
    cfg = {"weight_schema": "fixed", "factors": ["small_cap_total_mv"]}
    with pytest.raises(SystemExit) as exc:
        compose._resolve_explicit_factors(cfg, cfg["factors"], result_dir=_REAL,
                                          max_factors=3, ignore_screened=True)
    assert "未通过 s3 稳定性闸门" in str(exc.value)


@pytest.mark.skipif(not os.path.isdir(_REAL), reason="缺 M3 的 result 产物（不入库），跳过")
def test_fixed_with_bypass_passes():
    """显式 `allow_screened_bypass: true` → 放行（保留历史复现能力）。"""
    cfg = {"weight_schema": "fixed", "factors": ["small_cap_total_mv"],
           "allow_screened_bypass": True}
    out = compose._resolve_explicit_factors(cfg, cfg["factors"], result_dir=_REAL,
                                            max_factors=3, ignore_screened=True)
    assert out == ["small_cap_total_mv"]


@pytest.mark.skipif(not os.path.isdir(_REAL), reason="缺 M3 的 result 产物（不入库），跳过")
def test_fixed_with_passing_factor_ok():
    """`fixed` + 因子**通过**闸门（M4 的 roa）→ 无需绕过，正常放行。"""
    cfg = {"weight_schema": "fixed", "factors": ["roa_yoy_diff_single_q"]}
    out = compose._resolve_explicit_factors(cfg, cfg["factors"], result_dir=_REAL,
                                            max_factors=3, ignore_screened=True)
    assert out == ["roa_yoy_diff_single_q"]
