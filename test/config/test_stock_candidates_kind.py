# -*- coding: utf-8 -*-
"""`stock_candidates` 的类型分型自检（`kind: index` vs `kind: pool`）。

跑法：`python test/config/test_stock_candidates_kind.py`（本目录不放 `__init__.py`，按脚本直跑）。

覆盖 2026-11-18 用户口径的四条硬校验 + 两套窗口（train / predict）：

| # | 用例 | 期望 |
|---|---|---|
| N1 | 缺 `kind` | 报错（点明 index / pool 二选一） |
| N2 | `kind: index` + `method: multifactor` | 报错（指数线不能拿多只股票的候选池） |
| N3 | `kind: pool` + `collection: hsi` | 报错（官方指数没有成分股，不能当候选池） |
| N4 | `kind: index` 缺 `start` | 报错（折几何由轴起点派生） |
| N5 | `predict.yaml` 写 `end` | 报错（交付物区间跟训练期冻结） |
| N6 | `kind: weird` | 报错（枚举） |
| P1 | `kind: index` + 官方指数 hsi | 通过 |
| P2 | `kind: index` + 自建指数（smallFreeCapLiq） | 通过 |
| P3 | `kind: pool` + 池名（smallFreeCapLiq） | 通过 |
| P4 | `predict` 的 `{kind: index, collection: hsi, start}`（无 end） | 通过 |

为什么这些用例值得留：`kind` 是**破坏性**字段（旧配置一律装载失败），
一旦哪天有人为了「兼容」加回「没 kind 就猜 pool」，本文件的 N1/N2/N3 会立刻变红。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.config.stock_candidates import KINDS, resolve  # noqa: E402

ERRS = []


def _expect_error(block, method, window, what):
    try:
        resolve(block, method=method, where="test", window=window)
    except SystemExit as exc:
        first = str(exc).splitlines()[0]
        print(f"  ✓ 拒绝 {what}：{first[:72]}")
        return
    ERRS.append(f"{what}：应报错但通过了")


def _expect_ok(block, method, window, what):
    try:
        out = resolve(block, method=method, where="test", window=window)
    except SystemExit as exc:
        ERRS.append(f"{what}：应通过但报错 —— {str(exc).splitlines()[0][:90]}")
        return
    print(f"  ✓ 通过 {what} → {out}")
    if out.get("kind") not in KINDS:
        ERRS.append(f"{what}：返回的 kind 不在枚举里：{out!r}")


def main() -> int:
    # ---- 负向 ----
    _expect_error({"collection": "hsi", "start": "20160101", "end": "now"},
                  "index", "train", "N1 缺 kind")
    _expect_error({"kind": "index", "collection": "hsi", "start": "20160101", "end": "now"},
                  "multifactor", "train", "N2 index 配 multifactor")
    _expect_error({"kind": "pool", "collection": "hsi", "start": "20160101", "end": "now"},
                  "multifactor", "train", "N3 pool 拿官方指数")
    _expect_error({"kind": "index", "collection": "hsi", "end": "now"},
                  "index", "train", "N4 index 缺 start")
    _expect_error({"kind": "index", "collection": "hsi", "start": "20160101", "end": "now"},
                  "index", "predict", "N5 predict 写 end")
    _expect_error({"kind": "weird", "collection": "hsi", "start": "20160101", "end": "now"},
                  "index", "train", "N6 kind 枚举非法")

    # ---- 正向 ----
    _expect_ok({"kind": "index", "collection": "hsi", "start": "20160101", "end": "now"},
               "index", "train", "P1 官方指数（hsi）")
    _expect_ok({"kind": "index", "collection": "smallFreeCapLiq", "start": "20170103", "end": "now"},
               "index", "train", "P2 自建指数（smallFreeCapLiq）")
    _expect_ok({"kind": "pool", "collection": "smallFreeCapLiq", "start": "20170103", "end": "now"},
               "multifactor", "train", "P3 池名 + 多因子线")
    _expect_ok({"kind": "index", "collection": "hsi", "start": "20160101"},
               "index", "predict", "P4 predict 无 end")

    if ERRS:
        print(f"\n✗ {len(ERRS)} 项不通过：")
        for item in ERRS:
            print("  -", item)
        return 1
    print("\n✓ 自检通过（6 负向拒绝 + 4 正向通过）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
