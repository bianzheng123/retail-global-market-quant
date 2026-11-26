# -*- coding: utf-8 -*-
"""最小持有期自检（`src/timings/s5_composite/levels.py::apply_min_hold` + 收尾层）。

跑法：`python test/timings/test_hold.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

背景：2026-11-07 首跑布尔择时，年均单边换手 **22.6 倍**（成本 ≈4.5%/年）把规则的 α 全吃掉。
最小持有期是那次归因后的刹车，本文件锁死它的语义，防止以后「顺手向量化」把语义改掉。

覆盖：
① `n <= 1` 原样返回（老路径 `composite` 的逐位不变就靠这条）；
② 变化后锁定 n 日：锁定期内规则给别的仓位也不动，到期后取当日值；
③ 连续变化只保留第一次生效；
④ NaN 既不算变化、也不解锁（缺数据日不猜）；
⑤ 首日 NaN：输出仍是 NaN（兜底交给收尾层）；
⑥ `positions_from_series(hold_days=1)` 与不传该参数逐位相等，且 `shift(1)` 语义不变。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.s5_composite.levels import apply_min_hold  # noqa: E402
from timings.s5_composite.signals import positions_from_series  # noqa: E402


def _s(vals) -> pd.Series:
    return pd.Series([float("nan") if v is None else float(v) for v in vals],
                     index=[f"d{i}" for i in range(len(vals))], dtype="float64")


def _f(s) -> list:
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
            for v in s]


def _self_test() -> None:
    # ① n<=1 原样（老路径逐位不变）
    v = _s([1.0, 0.0, 1.0, 0.5, None])
    assert _f(apply_min_hold(v, 1)) == _f(v), "hold=1 必须原样返回"
    assert _f(apply_min_hold(v, 0)) == _f(v), "hold=0 应视为关闭"

    # ② 变化后锁定 3 日：d0=1 → d1 想降到 0，允许（切换）+ 锁 d2、d3
    #    d2 的规则值仍是 0（与锁定值一致，无所谓）；d3 想回 1 → 被锁；d4 到期 → 取 1
    got = _f(apply_min_hold(_s([1, 0, 0, 1, 1, 0, 0, 0]), 3))
    assert got == [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], got

    # ③ 连续抖动：每 1 天都想换（0/1 交替），hold=2 → 变成每 2 日才换一次
    flip = _f(apply_min_hold(_s([1, 0, 1, 0, 1, 0, 1, 0]), 2))
    assert flip == [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], flip
    n_change = len(flip) - 1
    assert sum(1 for a, b in zip(flip, flip[1:]) if a != b) < n_change / 2, \
        f"抖动没有被压掉：{flip}"

    # ④ NaN 不解锁、不算变化：d1 切换后锁 3 日，d2 的 NaN 不该把锁清零
    nan_case = _f(apply_min_hold(_s([1, 0, None, 1, 1, 1]), 3))
    assert nan_case == [1.0, 0.0, 0.0, 0.0, 1.0, 1.0], nan_case

    # ⑤ 首日 NaN → 输出 NaN（不把 NaN 当成一次「切换」）
    assert _f(apply_min_hold(_s([None, None, 1, 0]), 2)) == [None, None, 1.0, 0.0]

    # ⑥ 收尾层：hold_days=1 与旧行为逐位相等；hold 生效后仍只有一处 shift(1)
    tds = ["d0", "d1", "d2", "d3", "d4"]
    vals = _s([0.0, 0.0, 1.0, 1.0, 0.0])
    old = positions_from_series(vals, 1.0, tds)
    same = positions_from_series(vals, 1.0, tds, hold_days=1)
    assert old == same, f"hold_days=1 必须与旧行为逐位相等：{old} vs {same}"
    # vals=[0,0,1,1,0]、hold=3 → d1 不动(与 d0 同值) → d2 切换到 1 并锁到 d4
    #   锁定后 [0,0,1,1,1]；再 shift(1) + 首日兜底 1.0 → pos = [1, 0, 0, 1, 1]
    held = positions_from_series(vals, 1.0, tds, hold_days=3)
    assert held == {"d0": 1.0, "d1": 0.0, "d2": 0.0, "d3": 1.0, "d4": 1.0}, held
    # 切换次数必须被压下来（原序列 3 次 → hold 后 2 次）
    seq = [held[t] for t in tds]
    assert sum(1 for a, b in zip(seq, seq[1:]) if a != b) <= 2, seq

    print("[timings.hold] ✓ self-test 通过（n<=1 原样 / 锁定与到期 / 抖动压缩 / "
          "NaN 不解锁 / 首日 NaN / 收尾层逐位不变）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
