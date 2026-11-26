# -*- coding: utf-8 -*-
"""月份折几何自检（`validation/wfo/{windows,window_spec,protocol}.py`）。

跑法：`python test/validation/test_month_windows.py`（`test/` 下不放 `__init__.py`，按脚本直跑）。

## 钉住的口径（2026-11-16 单位由自然年改为自然月）

1. **月份算术唯一实现**：`ym_index` / `add_months` 跨年正确；禁止对 `YYYYMM` 直接 `+1`。
2. **三段紧邻**：`test = [m-(test-1), m]`、`valid` 紧邻 test 之前、`train` 紧邻 valid/test 之前。
3. **首折公式**：`start_month = 轴起点月 + train + val + test − 1`
   ⇒ 首折训练窗起点**恰好等于**轴起点（旧公式 `+train+val` 只在 test=1 年时成立）。
4. **末折规则**：测试窗**起点**不得晚于轴末月（末折测试窗被数据末端裁短，与旧按年口径同义）。
5. **折 id / 产物目录**：`fold<YYYYMM>`；旧 `fold<YYYY>` 目录既不解析也不复用（口径已改）。
6. **无前视**：train_end < valid_start < test_start；且把日历截断到折之后不影响该折窗口。
"""
import os
import sys
import tempfile

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_SRC, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

from validation.wfo import protocol, windows  # noqa: E402
from validation.wfo.window_spec import FoldSpec, fold_spec_of_axis  # noqa: E402


def _cal(start: str = "2010-01-01", end: str = "2026-12-31") -> list:
    """工作日近似交易日历（够切段，不依赖真实日历）。"""
    return [d.strftime("%Y%m%d") for d in pd.bdate_range(start, end)]


def _chk(name: str, cond: bool, extra: str = "") -> bool:
    print(f"  {'✅' if cond else '❌'} {name}{('：' + extra) if extra and not cond else ''}")
    return bool(cond)


def t_month_arithmetic() -> bool:
    ok = True
    ok &= _chk("add_months 跨年（201012 + 1 = 201101）", windows.add_months(201012, 1) == 201101)
    ok &= _chk("add_months 回退（201001 − 1 = 200912）", windows.add_months(201001, -1) == 200912)
    ok &= _chk("add_months 大步长（201001 + 47 = 201312）", windows.add_months(201001, 47) == 201312)
    ok &= _chk("ym_index 相邻月差 1",
               windows.ym_index(201101) - windows.ym_index(201012) == 1)
    ok &= _chk("ym_of_day 取前 6 位", windows.ym_of_day("20260715") == 202607)
    return ok


def t_month_spans() -> bool:
    ok = True
    spans = windows.month_spans(201312, train_months=36, eval_months=6)
    ok &= _chk("两段 = train 36 / eval 6（折月 201312）",
               spans == {"train": (201007, 201306), "eval": (201307, 201312)}, str(spans))
    two = windows.month_spans(201512, train_months=60, eval_months=12)
    ok &= _chk("两段：train 201001~201412 / eval 201501~201512",
               two == {"train": (201001, 201412), "eval": (201501, 201512)}, str(two))
    return ok


def t_day_alignment() -> bool:
    cal = _cal("2010-01-01", "2016-12-31")
    win = windows.window(201312, cal, train_months=36, eval_months=6)
    ok = _chk("月窗口按自然月首末交易日对齐",
              win["train"][0] == "20100701" and win["eval"][0] == "20130701"
              and win["eval"][1] == "20131231", str(win))
    ok &= _chk("两段严格递增（无重叠）", win["train"][1] < win["eval"][0])
    return ok


def t_first_fold_formula() -> bool:
    ok = True
    spec = fold_spec_of_axis(201001, 202611, train_months=36, eval_months=6,
                             eval_role="valid", stride_months=12)
    # 首折 = 2010-01 + 36 + 6 − 1 = 2013-11 → 训练窗起点 = 轴起点
    ok &= _chk("首折月 = 轴起点 + train + eval − 1", spec.start_month == 201306,
               str(spec.start_month))
    win = windows.month_spans(spec.start_month, 36, 6)
    ok &= _chk("首折训练窗起点 = 轴起点（不早于数据轴）",
               win["train"][0] == 201001, str(win["train"]))
    months = spec.resolve_months()
    ok &= _chk("折月按步长推进（2013-06 起每年同一月）",
               months[:3] == [201306, 201406, 201506] and months[-1] == 202606,
               str(months))
    ok &= _chk("末折评估窗起点不晚于轴末月",
               windows.add_months(months[-1], -(6 - 1)) <= 202611,
               f"{months[-1]} / 轴末 202611")
    return ok


def t_stride_and_overlap() -> bool:
    ok = True
    # 步长 6 个月、测试窗 12 个月 → 相邻折测试窗重叠（只告警，不报错）
    spec = FoldSpec(train_months=36, eval_months=12, eval_role="test",
                    start_month=201312, end_month=201612, stride_months=6)
    months = spec.resolve_months()
    ok &= _chk("stride=6 < eval=12 时照常派生（重叠交给拼接去重）",
               months[:3] == [201312, 201406, 201412], str(months[:3]))
    spec_big = FoldSpec(train_months=36, eval_months=6, eval_role="test",
                        start_month=201312, end_month=201612, stride_months=1200)
    ok &= _chk("步长远大于跨度 → 1 折", spec_big.resolve_months() == [201312])
    return ok


def t_schema_and_dirs() -> bool:
    from validation.split import DEFAULT_SCHEMA

    ok = _chk("切分口径 schema 已升版（split_m1）", DEFAULT_SCHEMA == "split_m1", DEFAULT_SCHEMA)
    fd = protocol.FoldWindow(month=201312, train=("20100104", "20121231"),
                            eval=("20130104", "20131231"), role="test", months=(36, 12))
    ok &= _chk("折 id = fold<YYYYMM>", fd.label == "fold201312", fd.label)
    with tempfile.TemporaryDirectory() as tmp:
        # 旧口径目录 `fold2013` 必须被忽略（哪怕里面放了合法 fold.json）
        legacy = os.path.join(tmp, "folds", "fold2013")
        os.makedirs(legacy)
        protocol.save_fold(protocol.FoldResult(window=fd), legacy, "split_m1")
        protocol.save_fold(protocol.FoldResult(window=fd),
                           protocol.fold_dir_of(tmp, fd), "split_m1")
        loaded = protocol.load_folds(tmp, "split_m1")
        ok &= _chk("load_folds 只认 fold<YYYYMM>（旧 fold<YYYY> 不复用）",
                   [r.window.label for r in loaded] == ["fold201312"],
                   str([r.window.label for r in loaded]))
        ok &= _chk("产物目录 = folds/fold201312",
                   os.path.basename(protocol.fold_dir_of(tmp, fd)) == "fold201312")
    return ok


def t_no_lookahead() -> bool:
    """截断重算反证：把日历截断到折之后，该折窗口逐位不变（不是「看着像没有」）。"""
    full = _cal("2010-01-01", "2026-12-31")
    spec = fold_spec_of_axis(201001, 202311, train_months=36, eval_months=6,
                             eval_role="valid", stride_months=12)
    fold_month = [m for m in spec.resolve_months() if m == 201806][0]
    win_full = windows.window(fold_month, full, 36, 6)
    cut = [d for d in full if d <= win_full["eval"][1]]
    win_cut = windows.window(fold_month, cut, 36, 6)
    ok = _chk("截断日历后该折窗口逐位一致（无未来信息）", win_full == win_cut,
              f"{win_full} vs {win_cut}")
    ok &= _chk("训练段终点严格早于评估段起点", win_full["train"][1] < win_full["eval"][0])
    return ok


def self_test() -> None:
    ok = True
    for fn in (t_month_arithmetic, t_month_spans, t_day_alignment, t_first_fold_formula,
               t_stride_and_overlap, t_schema_and_dirs, t_no_lookahead):
        ok = fn() and ok
    print(f"\n[validation.wfo.months] {'✓' if ok else '✗'} self-test "
          f"{'通过' if ok else '存在失败项'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    self_test()
