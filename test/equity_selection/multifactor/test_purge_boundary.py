# -*- coding: utf-8 -*-
"""前视净化的边界守卫（`fwd_panels` 的三个净化函数 + 折几何）。

跑法：`python test/equity_selection/multifactor/test_purge_boundary.py`
（`test/` 下不放 `__init__.py`，按脚本直跑；`test/run_all.py` 自动收集 `test_*.py`）。

## 钉住的口径（2026-11-23 显式化）

WFO 折的训练段末尾，标签窗口 `t+1 … t+h` 会越过训练段末尾、落进评估段。
不处理就是「训练集偷看答案」。现有实现靠「先截断收益面板、再算 forward」让其自然为 NaN，
本文件把这条契约固化成断言：

1. `build_fwd_panels` 末尾 `h` 行必空；`ic_ret_panels`（右移一行）末尾 `h−1` 行必空。
2. 合法观测的边界精确：`ic_ret_panels` 的第 `n−h` 行**仍有值**（不过度作废）。
3. `purge_tail` 对已空尾部**幂等**（原本已空 ⇒ 数值零变化，这是「不改变读数」的前提）。
4. `assert_purged` 必须拦下「先全轴算 forward 再切行」的反序写法（`SystemExit`）。
5. 段外收益被污染后，截断到训练段的面板与 forward 面板**逐位不变**。
6. 折几何 `train_end < eval_start`；`period_forward_returns` 末尾 `horizon` 行为空。
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))            # test/equity_selection/multifactor
_WS = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))  # 仓库根（上溯 3 层）
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from equity_selection.multifactor.s3_single_filter import fwd_panels as fp  # noqa: E402
from validation.wfo import windows  # noqa: E402


def _chk(name: str, cond: bool, extra: str = "") -> bool:
    print(f"  {'✅' if cond else '❌'} {name}{('：' + extra) if extra and not cond else ''}")
    return bool(cond)


def _raises(exc: type, fn) -> bool:
    """`fn()` 是否抛出 `exc`。"""
    try:
        fn()
    except exc:
        return True
    except Exception as error:  # noqa: BLE001 抛别的类型也算没拦住
        print(f"    （抛出的是 {type(error).__name__}，不是 {exc.__name__}）")
        return False
    return False


def _days(n: int = 120, start: str = "2023-01-02") -> list:
    return [day.strftime("%Y%m%d") for day in pd.bdate_range(start, periods=n)]


def _ret(n: int = 120, k: int = 8, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0, 0.02, (n, k)), index=_days(n),
                        columns=[f"S{index:02d}" for index in range(k)])


# --------------------------------------------------------------------------- #
def t_purge_days() -> bool:
    ok = True
    ok &= _chk("purge_days_of([1,5,20]) == 20", fp.purge_days_of([1, 5, 20]) == 20)
    ok &= _chk("purge_days_of([1]) == 1", fp.purge_days_of([1]) == 1)
    ok &= _chk("purge_days_of([]) 报错", _raises(ValueError, lambda: fp.purge_days_of([])))
    ok &= _chk("ic_tail_rows(20) == 19（面板已右移一行）", fp.ic_tail_rows(20) == 19)
    ok &= _chk("ic_tail_rows(1) == 0（h=1 时无行可作废）", fp.ic_tail_rows(1) == 0)
    return ok


def t_forward_tail_empty() -> bool:
    ok = True
    ret = _ret()
    for h in (1, 5, 20):
        fwd = fp.build_fwd_panels(ret, [h])[h]
        ok &= _chk(f"build_fwd_panels h={h} 末尾 {h} 行全空",
                   bool(fwd.tail(h).isna().to_numpy().all()))
        ok &= _chk(f"h={h} 的第 n−1−h 行仍有值（不过度作废）",
                   bool(fwd.iloc[-(h + 1)].notna().any()))
    return ok


def t_ic_panel_tail() -> bool:
    ok = True
    ret = _ret()
    for h in (1, 5, 20):
        icp = fp.ic_ret_panels(ret, [h])[h]
        rows = fp.ic_tail_rows(h)
        if rows:
            ok &= _chk(f"ic_ret_panels h={h} 末尾 {rows} 行全空",
                       bool(icp.tail(rows).isna().to_numpy().all()))
            ok &= _chk(f"h={h} 的第 n−h 行仍有值（合法观测）",
                       bool(icp.iloc[-h].notna().any()))
        else:
            ok &= _chk("h=1 时 ic_ret_panels 原样返回收益面板", icp.equals(ret))
    ok &= _chk("h>1 时 ic_ret_panels == build_fwd_panels(h).shift(1)",
               fp.ic_ret_panels(ret, [5])[5].equals(fp.build_fwd_panels(ret, [5])[5].shift(1)))
    return ok


def t_purge_idempotent() -> bool:
    ok = True
    ret = _ret()
    icp = fp.ic_ret_panels(ret, [20])[20]
    ok &= _chk("purge_tail 对已空的尾部幂等（逐位不变）", fp.purge_tail(icp, 19).equals(icp))
    ok &= _chk("purge_tail 行数 0 时原样返回", fp.purge_tail(icp, 0).equals(icp))
    ok &= _chk("purge_tail 只动末尾、不改前面",
               fp.purge_tail(icp, 5).iloc[:-5].equals(icp.iloc[:-5]))
    return ok


def t_assert_catches_reverse() -> bool:
    """反序写法 = 先在全轴面板上算 forward、再 reindex 到训练段（末尾带着段外收益）。"""
    ok = True
    ret = _ret(n=120)
    periods = _days(n=80)
    h = 20
    wrong = fp.build_fwd_panels(ret, [h])[h].reindex(index=periods)
    right = fp.build_fwd_panels(ret.reindex(index=periods), [h])[h]
    ok &= _chk("反序面板末尾 h 行确实有值（构造有效）",
               bool(wrong.tail(h).notna().to_numpy().any()))
    ok &= _chk("正确面板末尾 h 行全空", bool(right.tail(h).isna().to_numpy().all()))
    ok &= _chk("assert_purged 拦下反序面板（SystemExit）",
               _raises(SystemExit, lambda: fp.assert_purged(wrong, h, name="reverse")))
    ok &= _chk("assert_purged 放过正确面板",
               not _raises(SystemExit, lambda: fp.assert_purged(right, h, name="right")))
    return ok


def t_truncation_isolates_future() -> bool:
    ok = True
    ret = _ret(n=120)
    periods = _days(n=80)
    poisoned = ret.copy()
    poisoned.loc[ret.index > periods[-1]] *= 3.0
    sub_clean = ret.reindex(index=periods)
    sub_poison = poisoned.reindex(index=periods)
    ok &= _chk("段外 ×3 污染后，截断到训练段的面板逐位相同", sub_clean.equals(sub_poison))
    h = 20
    ok &= _chk("截断后的 forward 面板逐位相同",
               fp.build_fwd_panels(sub_clean, [h])[h].equals(
                   fp.build_fwd_panels(sub_poison, [h])[h]))
    return ok


def t_period_panel_tail() -> bool:
    ok = True
    ret = _ret(n=160)
    for horizon in (1, 2):
        panel = fp.period_forward_returns(ret, "weekly", horizon)
        ok &= _chk(f"period_forward_returns weekly h={horizon} 末尾 {horizon} 行全空",
                   bool(panel.tail(horizon).isna().to_numpy().all()))
    return ok


def t_fold_boundary() -> bool:
    ok = True
    spans = windows.month_spans(202512, train_months=36, eval_months=12)
    ok &= _chk("折几何 train=202201~202412 / eval=202501~202512",
               spans == {"train": (202201, 202412), "eval": (202501, 202512)}, str(spans))
    cal = [day.strftime("%Y%m%d") for day in pd.bdate_range("2021-12-01", "2026-01-31")]
    win = windows.window(202512, cal, train_months=36, eval_months=12)
    ok &= _chk("交易日对齐后 train_end 严格早于 eval_start",
               bool(win["train"][1] < win["eval"][0]), str(win))
    ok &= _chk("check_no_overlap 对合法折不报错",
               not _raises(SystemExit, lambda: windows.check_no_overlap(win, 202512)))
    bad = {"train": ("20220104", "20241231"), "eval": ("20240102", "20241231")}
    ok &= _chk("check_no_overlap 拦下重叠折",
               _raises(SystemExit, lambda: windows.check_no_overlap(bad, 202512)))
    return ok


def self_test() -> None:
    ok = True
    for case in (t_purge_days, t_forward_tail_empty, t_ic_panel_tail, t_purge_idempotent,
                 t_assert_catches_reverse, t_truncation_isolates_future,
                 t_period_panel_tail, t_fold_boundary):
        print(f"[{case.__name__}]")
        ok = case() and ok
    print(f"\n[fwd_panels.purge] {'✓' if ok else '✗'} self-test "
          f"{'通过' if ok else '存在失败项'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    self_test()
