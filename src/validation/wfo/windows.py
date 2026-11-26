# -*- coding: utf-8 -*-
"""validation.wfo.windows：**折划分的唯一实现**（跨市场通用，纯函数，不读盘）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR: validation/wfo/windows.py

## 口径（写死在这里，任何地方要算折窗口都必须调本模块）

折月 `m`（整数 `YYYYMM`）= **评估窗的最后一个月**（也是折 id / 产物目录 `fold<YYYYMM>`）。

    eval  = [m − (eval_months−1), m]
    train = 紧邻评估窗之前、长 train_months 个月

两段依次紧邻、闭区间自然月：

    train 2017-01–2019-12 | eval 2020-01–2020-12        折月 202012（role=valid）
    train 2022-01–2024-12 | eval 2025-01–2025-12        折月 202512（role=test）

**评估段的角色由 `FoldWindow.role` 承载**（`valid` / `test`），本模块只切两段、不管角色语义。

**月份算术只在本模块实现**（`ym_index` / `add_months` / `month_spans`）：其它模块一律调这里，
禁止对 `YYYYMM` 整数直接 `+1`（跨年会错）。

`cal`（交易日历）由调用方传入：本模块不 import 数据层，避免通用回测框架反向依赖取数侧。
"""
from __future__ import annotations

import calendar as _calendar
from typing import Dict, List, Sequence, Tuple

Span = Tuple[str, str]

#: 两段窗口的键序（训练 → 评估），全仓唯一。
WINDOW_KEYS = ("train", "eval")


# --------------------------------------------------------------------------- #
# 一、月份算术（全仓唯一实现）
# --------------------------------------------------------------------------- #
def ym_index(ym: int) -> int:
    """`YYYYMM` → 连续月序号（相邻月份相差 1；可比较、可做差）。"""
    value = int(ym)
    return (value // 100) * 12 + (value % 100) - 1


def add_months(ym: int, n: int) -> int:
    """`YYYYMM` 加 `n` 个月（`n` 可为负）；跨年/跨世纪都正确。"""
    month_index = ym_index(ym) + int(n)
    return (month_index // 12) * 100 + (month_index % 12) + 1


def ym_of_day(day: str) -> int:
    """交易日 `YYYYMMDD` → 所属月 `YYYYMM`。"""
    return int(str(day).replace("-", "")[:6])


def _month_last_day(ym: int) -> int:
    """该自然月的最后一天（闰年交给标准库，不自己判断）。"""
    year, month = int(ym) // 100, int(ym) % 100
    return int(_calendar.monthrange(year, month)[1])


# --------------------------------------------------------------------------- #
# 二、日历对齐
# --------------------------------------------------------------------------- #
def days_between(cal: Sequence[str], lo: str, hi: str) -> List[str]:
    """`cal` 里 `lo~hi` 的交易日（闭区间，升序）。"""
    return [str(trade_date) for trade_date in cal if lo <= str(trade_date) <= hi]


def month_spans(fold_month: int, train_months: int = 36, eval_months: int = 12
                ) -> Dict[str, Tuple[int, int]]:
    """月份层面的两段窗口（不需要日历；校验用/日志用）。

    返回 `{"train": (ym0, ym1), "eval": (ym0, ym1)}`；折月 = 评估窗最后一个月。
    """
    fold_month_value = int(fold_month)
    ty, ey = int(train_months), int(eval_months)
    if ty < 1 or ey < 1:
        raise SystemExit(f"[wfo] train_months / eval_months 必须 ≥1（得到 {ty}/{ey}）")
    eval_y1 = fold_month_value
    eval_y0 = add_months(eval_y1, -(ey - 1))
    train_y1 = add_months(eval_y0, -1)
    train_y0 = add_months(train_y1, -(ty - 1))
    if train_y0 < 190001:
        raise SystemExit(f"[wfo] 折 {fold_month_value} 训练窗起点 {train_y0} 不合理"
                         f"（train_months={ty} / eval_months={ey}）")
    return {"train": (train_y0, train_y1), "eval": (eval_y0, eval_y1)}


def align_spans(spans: Dict[str, Tuple[int, int]],
                cal: Sequence[str]) -> Dict[str, Span]:
    """月份窗口 → 交易日闭区间；任一段为空直接报错（折窗越出日历）。"""
    out: Dict[str, Span] = {}
    for key in WINDOW_KEYS:
        span = spans.get(key)
        if span is None:
            raise SystemExit(f"[wfo] 缺 {key} 段月窗口")
        ym0, ym1 = int(span[0]), int(span[1])
        seg = days_between(cal, f"{ym0}01", f"{ym1}{_month_last_day(ym1):02d}")
        if not seg:
            raise SystemExit(
                f"[wfo] {key} 窗口 {ym0}–{ym1} 在交易日历里没有数据"
                "（检查折月是否超出数据覆盖范围）")
        out[key] = (seg[0], seg[-1])
    return out


def check_no_overlap(win: Dict[str, Span], fold_month: int) -> None:
    """断言 train < eval（闭区间互不重叠，且紧邻）。"""
    train, eval_span = win.get("train"), win.get("eval")
    if not train or not eval_span:
        raise SystemExit(f"[wfo] 折 {fold_month} 缺训练段或评估段：{win}")
    if not train[1] < eval_span[0]:
        raise SystemExit(f"[wfo] 折 {fold_month} 的训练段 {train} 与评估段 {eval_span} 重叠/未相邻")


def window(fold_month: int, cal: Sequence[str], train_months: int = 36,
           eval_months: int = 12) -> Dict[str, Span]:
    """两段窗口（交易日对齐）：`{"train": (s,e), "eval": (s,e)}`。"""
    win = align_spans(month_spans(fold_month, train_months, eval_months), cal)
    check_no_overlap(win, fold_month)
    return win


def axis_of(windows: Sequence[Dict[str, Span]]) -> Span:
    """一批折需要的全轴区间：最早折训练起点 ~ 最晚折评估终点。"""
    if not windows:
        raise SystemExit("[wfo] 没有待跑的折（折月为空）")
    starts = [w["train"][0] for w in windows if w.get("train")]
    ends = [w["eval"][1] for w in windows if w.get("eval")]
    if not starts or not ends:
        raise SystemExit("[wfo] 折窗口不完整（缺训练段或评估段）")
    return min(starts), max(ends)


def fold_years_in(days: Sequence[str], train_years: int = 5, test_years: int = 1,
                  min_test_days: int = 120) -> List[dict]:
    """在**给定交易日序列**里派生按自然年的滚动折（**薄转发**，真身已下移到基础层）。

    2026-11-13：实现搬到 `common.factor_operator.s4_group_filter.folds.year_folds`——
    折几何是筛选算子（④折外确认）要用的纯计算，放在 `common` 才不会让基础层反向依赖
    验证域（`scripts/smoke.py` 第 19 项）。**签名与返回值不变**，外部调用方无需改。

    2026-11-23：`validation` 的样本外折已统一为两段（`month_spans`），但**本函数仍按自然年**——
    它服务的是因子筛选内部的「折外确认」(step3_confirm) 与训练段内滚动 CV 诊断，
    与 `validation.split` 的样本外折不是同一件事（那部分是训练段内部的诊断切分）。

    两份签名第三个位置参数不同（本函数是 `test_years`、`year_folds` 是 `min_test_days`），
    所以转发**一律用关键字**，避免位置参数错位。
    """
    from common.factor_operator.s4_group_filter.folds import year_folds
    return year_folds(days, train_years=train_years, test_years=test_years,
                      min_test_days=min_test_days)


__all__ = ["Span", "WINDOW_KEYS", "ym_index", "add_months", "ym_of_day", "days_between",
           "month_spans", "align_spans", "check_no_overlap", "window", "axis_of",
           "fold_years_in"]
