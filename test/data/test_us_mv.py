# -*- coding: utf-8 -*-
"""美股逐日市值面板的口径自检（`data/sources/us_mv.py`）— 不联网、不写业务数据。

为什么必须测：美股候选池从「单行市值快照」改成「逐日面板 + t-1」后，
**唯一会致命的地方就是股本的时间对齐**——用 `end_date`（报告期末）或整表最新股本，
都会让 t 日排名偷看未来。本测试把三条契约钉死：

  1. **公告日生效**：`filed_date == t` 当天即可用（`searchsorted` 取 `<=`），`t-1` 不可用；
  2. **不外推**：首次公告之前的日期为 NaN（不能拿第一份披露往回填）；
  3. **截断重算反证**：把股本表截断到 `filed_date <= t` 后重算 t 日股本，必须与全量算出的
     t 日股本**逐只一致**；同时证明「忽略公告日、直接用最新股本」会得到**不同**结果
     （否则这条约束等于没生效）。

跑法：`python test/data/test_us_mv.py`（`python test/run_all.py` 也会收）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.sources.us_mv import _shares_matrix  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


DAYS = ["20200102", "20200103", "20200106", "20200107", "20200108"]


def _shares_df() -> pd.DataFrame:
    """合成股本：三只票的不同披露节奏 + 一条「回头看才有」的增发。"""
    return pd.DataFrame([
        # A：两次披露，第二次是 5 拆 1 前的增发（filed 20200107，覆盖 20200106 之后）
        {"ts_code": "A", "filed_date": "20191202", "end_date": "20190930", "shares": 100.0},
        {"ts_code": "A", "filed_date": "20200107", "end_date": "20191231", "shares": 400.0},
        # B：首次披露在窗口中间 → 之前必须 NaN
        {"ts_code": "B", "filed_date": "20200106", "end_date": "20191231", "shares": 50.0},
        # C：窗口内无任何披露 → 全 NaN
        {"ts_code": "C", "filed_date": "20200220", "end_date": "20191231", "shares": 70.0},
    ])


def case_effective_on_filed_date():
    """公告日当天生效、前一天不生效。"""
    codes = ["A", "B", "C"]
    m = _shares_matrix(_shares_df(), codes, DAYS)
    _check("A 在 20200102~20200106 仍用旧股本 100",
           list(m["A"].iloc[:3]) == [100.0, 100.0, 100.0], f"实际 {list(m['A'].iloc[:3])}")
    _check("A 在 20200107（公告日当天）切到 400",
           m["A"].iloc[3] == 400.0 and m["A"].iloc[4] == 400.0, f"实际 {list(m['A'].iloc[3:])}")
    _check("B 在 20200106 之前为 NaN（首次披露前不外推）",
           bool(np.isnan(m["B"].iloc[0]) and np.isnan(m["B"].iloc[1])),
           f"实际 {list(m['B'])}")
    _check("B 在 20200106 当天 = 50", m["B"].iloc[2] == 50.0, f"实际 {list(m['B'])}")
    _check("C 窗口内全 NaN", bool(m["C"].isna().all()), f"实际 {list(m['C'])}")


def case_truncation_identity():
    """截断重算反证：t 日股本只由 `filed <= t` 决定。"""
    codes = ["A", "B", "C"]
    full = _shares_matrix(_shares_df(), codes, DAYS)
    sh = _shares_df()
    bad = []
    for t in DAYS:
        cut = sh[sh["filed_date"].astype(str) <= t]
        got = _shares_matrix(cut, codes, [t]).iloc[0]
        for c in codes:
            a, b = float(full.at[t, c]), float(got[c])
            if (np.isnan(a) and np.isnan(b)):
                continue
            if not (np.isnan(a) or np.isnan(b)) and abs(a - b) <= 1e-9:
                continue
            bad.append((t, c, a, b))
    _check(f"截断到 filed<={DAYS[-1]} 重算与全量逐只一致", not bad, f"不一致 {bad[:5]}")


def case_lookahead_would_differ():
    """反证的对照组：若忽略公告日（直接用每票最新股本），20200102 的结果必须不同。"""
    codes = ["A", "B", "C"]
    m = _shares_matrix(_shares_df(), codes, DAYS)
    latest = (_shares_df().sort_values("filed_date").groupby("ts_code")["shares"].last())
    diff = [c for c in codes
            if not (np.isnan(m.at[DAYS[0], c]) and np.isnan(float(latest[c])))
            and abs((0.0 if np.isnan(m.at[DAYS[0], c]) else m.at[DAYS[0], c]) - float(latest[c])) > 1e-9]
    _check("用最新股本回溯会得到不同结果（约束真实生效）", bool(diff), "三只票读数完全一样，测试数据没覆盖到泄漏点")
    print(f"    差异票：{diff}")


def case_missing_code():
    """股本表里没有的票 → 全 NaN（不报错，由 derived 兜底流程处理）。"""
    m = _shares_matrix(_shares_df(), ["A", "ZZZ"], DAYS)
    _check("未知票列为全 NaN", bool(m["ZZZ"].isna().all()))


def main():
    print("[test_us_mv] 美股逐日市值面板口径")
    case_effective_on_filed_date()
    case_truncation_identity()
    case_lookahead_would_differ()
    case_missing_code()
    print("[test_us_mv] 全部通过")


if __name__ == "__main__":
    main()
