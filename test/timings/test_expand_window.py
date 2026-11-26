# -*- coding: utf-8 -*-
"""WFO 扩窗语义自检（`timings.s6_backtest.scan.train_window`）。

跑法：`python test/timings/test_expand_window.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖四条硬约束（改 `runner.train_window` / `run_folds` 折几何前必跑）：

1. `extend_back=auto` → 训练窗起点 = **数据起点**（uniform expanding），终点**不变**；
2. `extend_back=off` → 原 `train_months` 等长折（旧行为，逐位不变）；
3. `extend_back=YYYYMMDD` → 只往前扩到该日，**不越过**数据起点、也不往后缩；
4. **无前视**：任何模式下 `train_end` 都严格早于测试窗起点，且 `train_start ≤ train_end`。

不依赖真实行情：交易日序列用工作日近似，折窗口走 `validation.wfo.windows` 的唯一实现。
"""
import os
import sys
from types import SimpleNamespace

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

from validation.wfo import windows as wfo_windows  # noqa: E402
from timings.s6_backtest import scan as runner  # noqa: E402

#: 2010-01 ~ 2026-06 的交易日近似（足够覆盖 2010–2025 的折）
DAYS = [d.strftime("%Y%m%d") for d in pd.bdate_range("2010-01-01", "2026-06-30")]


def _win(month: int = 202012, train_months: int = 60):
    return wfo_windows.window(month, DAYS, train_months=train_months,
                              eval_months=12)


def _spec(mode: str = "auto", start=None):
    return SimpleNamespace(extend_back=mode, extend_back_start=start)


def _test_auto_expands_to_data_start():
    win = _win(202012)
    start, end, expanded = runner.train_window(DAYS, win, _spec("auto"))
    assert start == DAYS[0], (start, DAYS[0])
    assert end == win["train"][1], "终点必须与折几何给的一致（扩窗只动起点）"
    assert expanded is True
    # 扩窗后训练交易日显著变长（2010 起 vs 原 60 个月）
    assert len(wfo_windows.days_between(DAYS, start, end)) > \
        len(wfo_windows.days_between(DAYS, *win["train"]))


def _test_off_keeps_original():
    win = _win(202012)
    start, end, expanded = runner.train_window(DAYS, win, _spec("off"))
    assert (start, end) == tuple(win["train"]), (start, end, win["train"])
    assert expanded is False


def _test_pin_date():
    win = _win(202012)
    original_start = win["train"][0]
    # 早于原起点 → 采用指定日
    early = DAYS[0]
    start, end, expanded = runner.train_window(DAYS, win, _spec("date", early))
    assert start == min(original_start, early) == early, (start, early)
    assert expanded is True
    # 晚于原起点 → 不往后缩（训练窗不能变小）
    late = DAYS[-1]
    start2, _, expanded2 = runner.train_window(DAYS, win, _spec("date", late))
    assert start2 == original_start and expanded2 is False, (start2, original_start)


def _test_no_lookahead():
    """任何模式下训练窗终点都不越过测试窗起点（闭区间：train_end < test_start）。"""
    for fold_month in (201612, 201912, 202212, 202512):
        win = _win(fold_month)
        for mode, pin in (("auto", None), ("off", None), ("date", DAYS[0])):
            start, end, _ = runner.train_window(DAYS, win, _spec(mode, pin))
            assert start <= end, (fold_month, mode, start, end)
            assert end < win["eval"][0], (fold_month, mode, end, win["eval"][0])
            # 训练窗必须是数据轴的连续切片
            seg = wfo_windows.days_between(DAYS, start, end)
            assert seg and seg[0] == start and seg[-1] == end, (fold_month, mode, seg[:2], seg[-2:])


def _test_expanding_is_monotone_across_folds():
    """越晚的折可扩越长（数据起点固定，训练窗终点后移）→ 训练交易日单调不减。"""
    lens = []
    for fold_month in (201612, 201912, 202212, 202512):
        win = _win(fold_month)
        start, end, _ = runner.train_window(DAYS, win, _spec("auto"))
        lens.append(len(wfo_windows.days_between(DAYS, start, end)))
    assert lens == sorted(lens), lens


def _self_test() -> None:
    _test_auto_expands_to_data_start()
    _test_off_keeps_original()
    _test_pin_date()
    _test_no_lookahead()
    _test_expanding_is_monotone_across_folds()
    print("[timings.expand_window] ✓ self-test 通过（扩窗只动起点 / 等长折不变 / 钉日 / 无前视）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
