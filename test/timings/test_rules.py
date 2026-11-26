# -*- coding: utf-8 -*-
"""分档规则自检（`src/timings/rules.py`）。

跑法：`python test/timings/test_rules.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖：首个匹配优先、兜底档、边界值（等于阈值）、NaN → default_pos、
`gt/ge` 反向族、以及八类非法配置的快速失败（末条不兜底 / 阈值不单调 / 多比较符 /
未知键 / pos 越界 / 非数值阈值 / 空列表 / 兜底档不在末尾）。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings import apply_buckets, describe_buckets, parse_buckets  # noqa: E402


def _expect_fail(fn, what: str):
    try:
        fn()
    except SystemExit:
        return
    raise AssertionError(f"应当 SystemExit：{what}")


def _pos(pct, buckets, default_pos=1.0):
    """pct 序列 → 仓位数组；`buckets` 既接受原始配置（可迭代）也接受 `parse_buckets` 的产物。"""
    bs = buckets if isinstance(buckets, tuple) else parse_buckets(buckets)
    return apply_buckets(pd.Series(pct, index=[f"d{i}" for i in range(len(pct))]),
                         bs, default_pos).to_numpy()


def _self_test() -> None:
    # ① 首个匹配优先 + 兜底（用户口径：分位 < 0.3 空仓 / < 0.7 半仓 / 其余满仓）
    b = parse_buckets([{"lt": 0.3, "pos": 0.0}, {"lt": 0.7, "pos": 0.5}, {"pos": 1.0}])
    got = _pos([0.0, 0.29, 0.3, 0.5, 0.69, 0.7, 1.0], b)
    assert list(np.round(got, 6)) == [0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0], f"分档结果不对: {got}"
    # 0.3 不满足 `< 0.3` → 落到第二档（半仓）；0.7 不满足 `< 0.7` → 兜底（满仓）

    # ① `le` 与 `<` 的边界差异
    b_le = parse_buckets([{"le": 0.3, "pos": 0.0}, {"pos": 1.0}])
    assert list(_pos([0.3], b_le)) == [0.0], "le 应包含等于阈值"

    # ② NaN → default_pos（不参与任何比较，也不落第一档）
    got = _pos([np.nan, 0.1], b, default_pos=0.4)
    assert got[0] == 0.4 and got[1] == 0.0, f"NaN 应取 default_pos，实际 {got}"

    # ③ gt/ge 反向族：分位 > 0.8 空仓（用于「因子越极端越危险」的写法）
    b_gt = parse_buckets([{"gt": 0.8, "pos": 0.0}, {"gt": 0.5, "pos": 0.5}, {"pos": 1.0}])
    got = _pos([0.95, 0.8, 0.6, 0.1], b_gt)
    assert list(got) == [0.0, 0.5, 0.5, 1.0], f"gt 分档不对: {got}"

    # ④ 描述文案（日志/报告统一入口）
    text = describe_buckets(b, 1.0)
    assert "0.3" in text and "其余" in text and "缺值" in text, f"描述缺要素: {text}"

    # ⑤ 八类非法配置
    _expect_fail(lambda: parse_buckets([]), "空列表")
    _expect_fail(lambda: parse_buckets([{"lt": 0.3, "pos": 0.0}]), "末条不是兜底档")
    _expect_fail(lambda: parse_buckets([{"pos": 1.0}, {"lt": 0.3, "pos": 0.0}]), "兜底档不在末尾")
    _expect_fail(lambda: parse_buckets([{"lt": 0.3, "pos": 0.0}, {"lt": 0.2, "pos": 0.5},
                                        {"pos": 1.0}]), "lt 阈值不递增")
    _expect_fail(lambda: parse_buckets([{"gt": 0.3, "pos": 0.0}, {"lt": 0.8, "pos": 0.5},
                                        {"pos": 1.0}]), "比较符族混用")
    _expect_fail(lambda: parse_buckets([{"lt": 0.3, "gt": 0.1, "pos": 0.0}, {"pos": 1.0}]),
                 "同一档写多个比较符")
    _expect_fail(lambda: parse_buckets([{"lt": 0.3, "pos": 1.5}, {"pos": 1.0}]), "pos 越界（>1）")
    _expect_fail(lambda: parse_buckets([{"lt": 0.3, "pos": -0.1}, {"pos": 1.0}]), "pos 越界（<0）")
    _expect_fail(lambda: parse_buckets([{"lt": "0.3", "pos": 0.0}, {"pos": 1.0}]), "阈值非数值")
    _expect_fail(lambda: parse_buckets([{"lt": 0.3, "pos": 0.0, "x": 1}, {"pos": 1.0}]), "未知键")
    _expect_fail(lambda: parse_buckets([{"lt": 0.3}, {"pos": 1.0}]), "缺 pos")
    _expect_fail(lambda: apply_buckets(pd.Series([0.1]), b, 1.2), "default_pos 越界（>1）")

    print("[timings.strategies.simple] ✓ self-test 通过（首个匹配 + 兜底 + NaN→default_pos + 11 类非法配置）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
