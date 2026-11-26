# -*- coding: utf-8 -*-
"""`para.seed` 旁路契约自检（不读真实数据、不跑筛选）。

跑法：`python test/equity_selection/multifactor/test_seed_bypass.py`

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md` 的 seed 旁路小节）：
  1. `seed` 是 `preprocess.candidates` 的子集 → 原样返回（顺序保持）；
  2. `seed` 里有候选集之外的 id → SystemExit；
  3. `seed` 与 `composite.factors` 同时写 → SystemExit（两套旁路互斥）；
  4. `seed` 有重复 id → SystemExit；
  5. `seed` 为空 → 返回 []（正常筛选）；
  6. `write_seed_selection` 写出的 `screen_stratify_screened.csv` 每行 `pass/selected=True`、
     `reason=seed`，报告 `select_mode=seed`（下游 s5 只认这两份产物）。
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))

import pandas as pd  # noqa: E402

from equity_selection.multifactor.config import artifacts as art  # noqa: E402
from equity_selection.multifactor.config.inputs import resolve_seed  # noqa: E402
from equity_selection.multifactor.s4_group_filter.group_filtering import (  # noqa: E402
    write_seed_selection,
)

_CANDIDATES = ["small_cap_total_mv", "amount_20d", "rd_to_mv"]


class _Para:
    """最小 `para` 替身（只带 seed / composite.factors 两个被读字段）。"""

    def __init__(self, seed=None, factors=None):
        self.seed = seed
        self.composite = type("_C", (), {"factors": factors})()


def check_subset_passes_through():
    out = resolve_seed(_Para(seed=["amount_20d", "small_cap_total_mv"]), _CANDIDATES)
    assert out == ["amount_20d", "small_cap_total_mv"], out


def check_outside_rejected():
    try:
        resolve_seed(_Para(seed=["not_in_candidates"]), _CANDIDATES)
    except SystemExit as exc:
        assert "不在" in str(exc), exc
        return
    raise AssertionError("候选集之外的 seed 未报错")


def check_mutex_with_composite_factors():
    try:
        resolve_seed(_Para(seed=["amount_20d"], factors=["small_cap_total_mv"]), _CANDIDATES)
    except SystemExit as exc:
        assert "互斥" in str(exc), exc
        return
    raise AssertionError("seed 与 composite.factors 同时写未报错")


def check_duplicate_rejected():
    try:
        resolve_seed(_Para(seed=["amount_20d", "amount_20d"]), _CANDIDATES)
    except SystemExit as exc:
        assert "重复" in str(exc), exc
        return
    raise AssertionError("重复 seed 未报错")


def check_empty_means_normal_screening():
    assert resolve_seed(_Para(seed=None), _CANDIDATES) == []
    assert resolve_seed(_Para(seed=[]), _CANDIDATES) == []


def check_write_seed_selection():
    from equity_selection.multifactor.config import result_tables as rt

    seed = ["small_cap_total_mv", "amount_20d"]
    with tempfile.TemporaryDirectory() as tmp:
        out = write_seed_selection(tmp, seed)
        assert out == seed, out
        frame = rt.read_frame(tmp, "screen_stratify_screened.csv")
        assert list(frame["factor_id"]) == seed, frame
        assert frame["pass"].all() and frame["selected"].all(), frame
        assert set(frame["reason"]) == {"seed"}, frame
        with open(art.path(tmp, "screen_stratify_report.json"), encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["select_mode"] == "seed" and report["n_selected"] == len(seed), report


def main():
    checks = [
        ("seed ⊆ candidates 原样返回", check_subset_passes_through),
        ("候选集之外报错", check_outside_rejected),
        ("与 composite.factors 互斥", check_mutex_with_composite_factors),
        ("重复 id 报错", check_duplicate_rejected),
        ("空 seed = 正常筛选", check_empty_means_normal_screening),
        ("直写 selected/reason/报告", check_write_seed_selection),
    ]
    for name, fn in checks:
        fn()
        print(f"  ✓ {name}")
    print(f"\n[seed] ✓ {len(checks)} 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
