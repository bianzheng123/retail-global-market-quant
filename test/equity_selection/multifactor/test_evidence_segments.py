# -*- coding: utf-8 -*-
"""分段 IC 证据（`s3_single_filter/evidence.py`）的**纯函数自检**。

跑法：`python test/equity_selection/multifactor/test_evidence_segments.py`
（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

只测不碰数据的两件事（要 GPU 的 `segment_ic` 由 `research/factor_selection/scripts/audit_truncate.py`
做截断重算反证，不在这里重复）：

1. `segments_of(plan)` 的分段契约：训练段整体 + 前后半段（对半且不重不漏）+ 评估段；
   训练段不足 4 个交易日时**不给半段**（宁可少给证据，也不造出误导性的同号结论）；
   切分里没有测试段时不造 `test` 键。
2. `_sign_of` 的符号语义：NaN / 非有限 / 0 一律返回 0（= 该段无有效观测），其余取 `±1`。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402

from equity_selection.multifactor.s3_single_filter.evidence import (  # noqa: E402
    _sign_of, segments_of,
)
from validation.tuning import split_plan as plan_mod  # noqa: E402


def _days(years: int) -> list[str]:
    """合成交易日（每年 12 个月 × 28 天，够 `by_ratio` 按自然年切段）。"""
    return [f"20{year}{month:02d}{day:02d}"
            for year in range(18, 18 + years) for month in range(1, 13) for day in range(1, 29)]


def _self_test() -> int:
    ok = True
    days = _days(6)
    plan = plan_mod.by_ratio(days, 0.7, 0, who="test-evidence")
    segments = segments_of(plan)

    # ---- ① 键齐全：train / train_first / train_second / test ----
    expect = {"train", "train_first", "train_second", "eval"}
    if not expect <= set(segments):
        print(f"[self-test] ✗ 分段键不全：{sorted(segments)}，应含 {sorted(expect)}")
        ok = False

    # ---- ② 半段对半、拼接等于整段、互不重叠 ----
    first, second, train = segments["train_first"], segments["train_second"], segments["train"]
    if first + second != train:
        print("[self-test] ✗ train_first + train_second ≠ train")
        ok = False
    if abs(len(first) - len(second)) > 1:
        print(f"[self-test] ✗ 半段长度差 > 1：{len(first)} vs {len(second)}")
        ok = False
    if set(first) & set(second):
        print("[self-test] ✗ 半段重叠")
        ok = False

    # ---- ③ 测试段在训练段之后（不重叠、不越界）----
    if segments.get("eval") and not (train[-1] < segments["eval"][0]):
        print(f"[self-test] ✗ 评估段起点 {segments['eval'][0]} 不晚于训练段末日 {train[-1]}")
        ok = False

    # ---- ④ 训练段不足 4 天：不给半段，只给整段 ----
    tiny = segments_of({"train_eff_days": ["20200102", "20200103"],
                        "eval_days": ["20210104", "20210105"]})
    if "train_first" in tiny or "train_second" in tiny:
        print(f"[self-test] ✗ 短训练段仍给了半段：{sorted(tiny)}")
        ok = False
    if "train" not in tiny:
        print(f"[self-test] ✗ 短训练段应保留整段 train：{sorted(tiny)}")
        ok = False

    # ---- ⑤ 没有测试段（不切分）：不造 test 键 ----
    full = segments_of({"train_eff_days": ["20200102", "20200103",
                                           "20200106", "20200107"]})
    if "eval" in full:
        print(f"[self-test] ✗ 无评估段时仍产出 eval：{sorted(full)}")
        ok = False

    # ---- ⑥ 符号语义 ----
    cases = {0.01: 1, -0.02: -1, 0.0: 0, float("nan"): 0, float("inf"): 0, None: 0, "x": 0}
    for value, expect_sign in cases.items():
        got = _sign_of(value)
        if got != expect_sign:
            print(f"[self-test] ✗ _sign_of({value!r}) = {got}，应为 {expect_sign}")
            ok = False
    if _sign_of(np.float32(-0.5)) != -1:
        print("[self-test] ✗ _sign_of 对 numpy 标量应返回 -1")
        ok = False

    print("[self-test] ✓ 分段 IC 证据的分段与符号契约通过" if ok else "[self-test] 失败")
    return 0 if ok else 1


def main() -> int:
    return int(_self_test())


if __name__ == "__main__":
    raise SystemExit(main())
