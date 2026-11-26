# -*- coding: utf-8 -*-
"""抓数步骤裁剪（`data.refresh.plan(needs=…)`）自检 — **不联网、不写盘**。

## 为什么有它（2026-11-25）

`needs` 是「线上策略引用的步骤集合」（`data/requirements.py::required_steps` 推导）。
裁剪时两侧必须用**同一套归一**：步骤名先剥 `#1/5` / `:指数名` 后缀，再按
`_STEP_NEEDS_ALIAS` 把落盘口径的 `kline_raw_hfq` / `kline_adj` 归一成策略词表里的 `kline`。

修复前只归一了右侧（步骤名），左侧 `needs` 原样匹配，于是美股财报线按落盘口径声明的
`kline_raw_hfq` / `kline_adj` **永远匹配不上** → 每天被裁 → `us raw_close` 静默冻结在
20261113，推理每天报「行情落后 8 个工作日」（实测 2026-11-13~11-25 连续失败）。
本用例把这条口径钉住：needs 里出现 `kline_raw_hfq` 时，美股两步必须留在计划里。

跑法：`python test/data/test_fetch_prune.py`（`python test/run_all.py` 也会收）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data import refresh as R  # noqa: E402

_fails = []


def _check(label, ok):
    if not ok:
        _fails.append(label)
    print(f"  {'✓' if ok else '✗'} {label}")


def case_needs_alias():
    """`needs` 按落盘口径声明时，美股 kline 两步不能被裁。"""
    print("[1] needs 别名双向归一（美股财报线）")
    steps = R.plan(markets=("us",),
                   needs=("stock_list", "kline_raw_hfq", "kline_adj", "us_shard_sync"))
    bases = {R._base_step_name(step.name) for step in steps}
    _check("kline_raw_hfq 留在计划里", "kline_raw_hfq" in bases)
    _check("kline_adj 留在计划里", "kline_adj" in bases)
    _check("stock_list / us_shard_sync 仍在", {"stock_list", "us_shard_sync"} <= bases)
    _check("未被引用的美股步骤被裁掉（mv）", "mv" not in bases)


def case_a_share_unchanged():
    """A 股按策略词表声明 `kline` 时行为不变。"""
    print("[2] A 股 needs=kline 不回归")
    steps = R.plan(markets=("cn",), needs=("kline", "stock_list"))
    bases = {R._base_step_name(step.name) for step in steps}
    _check("A 股 kline 保留", "kline" in bases)
    _check("未引用的 fundamental 被裁", "fundamental" not in bases)


def case_unbounded():
    """`needs=None` = 不裁剪（手工补数入口口径）。"""
    print("[3] needs=None 不裁剪")
    all_steps = {R._base_step_name(step.name) for step in R.plan(markets=("us",))}
    cut_steps = {R._base_step_name(step.name) for step in R.plan(markets=("us",), needs=("kline",))}
    _check("全量步骤多于裁剪后", len(all_steps) > len(cut_steps))
    _check("全量含美股行情与清单步骤", {"stock_list", "kline_raw_hfq", "kline_adj"} <= all_steps)


def case_needs_key():
    """`_needs_key` 的归一规则（后缀剥离 + 别名）。"""
    print("[4] _needs_key 归一")
    _check("kline_raw_hfq#1/5 → kline", R._needs_key("kline_raw_hfq#1/5") == "kline")
    _check("kline_adj#5/5 → kline", R._needs_key("kline_adj#5/5") == "kline")
    _check("bench_pools:xx → bench_pools", R._needs_key("bench_pools:smallCap") == "bench_pools")
    _check("index 原样", R._needs_key("index") == "index")


def main():
    case_needs_alias()
    case_a_share_unchanged()
    case_unbounded()
    case_needs_key()
    if _fails:
        print(f"\n✗ {len(_fails)} 项失败：{_fails}")
        return 1
    print("\n全部通过（test/data/test_fetch_prune.py）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
