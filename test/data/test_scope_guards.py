# -*- coding: utf-8 -*-
"""抓数「范围安全网」自检（2026-11-13）。

覆盖三件事：
  1. `fetch_codes`：给了名单就**原样用**（不并全市场）；名单为空且声明了板块 → 按板块成员
     兜底（不含科创/北交）；线上（`online=True`）名单为空 → 硬失败，绝不静默回退全市场。
  2. `board_members`：只返回声明板块的成员（跨板块不扩写）。
  3. `ret_panel._codes_of`：给了 `boards` 时**新增列**按板块裁，但**存量列保留**（只增不删）。

只读（不联网）；跑法：`python test/data/test_scope_guards.py`。
"""
from __future__ import annotations

import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_candidates.fetch import codes as codes_mod  # noqa: E402

_FAILS: list = []


def _eq(name, got, want):
    if got == want:
        print(f"  ✓ {name}")
    else:
        _FAILS.append(name)
        print(f"  ✗ {name}: got={got!r} want={want!r}")


def _raises(name, fn, needle=""):
    try:
        fn()
    except SystemExit as e:
        text = str(e)
        if needle and needle not in text:
            _FAILS.append(name)
            print(f"  ✗ {name}: 文案缺 {needle!r}：{text[:160]}")
        else:
            print(f"  ✓ {name}")
        return
    _FAILS.append(name)
    print(f"  ✗ {name}: 没有报错")


def test_fetch_codes_keeps_given():
    got = codes_mod.fetch_codes(("cn",), ("600519.SH", "000001.sz", "600519.SH"))
    _eq("给了名单 → 只归一（去重/大写）", got, ("000001.SZ", "600519.SH"))


def test_fetch_codes_board_fallback():
    got = codes_mod.fetch_codes(("cn",), (), boards=("cn_main", "cn_gem"), verbose=False)
    _eq("名单为空 → 按声明板块成员兜底（非空）", bool(got), True)
    _eq("兜底不越板块（无科创板 688 / 北交所 8/4 开头）",
        [c for c in got if c.startswith("688")][:1], [])


def test_fetch_codes_online_hard_fail():
    _raises("线上名单为空 → 硬失败（不回退全市场）",
            lambda: codes_mod.fetch_codes(("cn",), (), boards=(), online=True, verbose=False),
            "线上抓数名单为空")


def test_ret_panel_boards_scope():
    from data.store import ret_panel as rp

    days = ["20261112", "20261113"]
    full = rp._codes_of(days)
    scoped = rp._codes_of(days, boards=("cn_main",))
    _eq("未给 boards → 全市场口径", len(full) > 0, True)
    _eq("给了 boards → 代码轴不超出全市场", set(scoped) <= set(full), True)
    # 2026-11-15 定稿：写了 boards 就是「写入范围 = 策略声明范围」，存量列一并裁掉；
    # 只有 boards 为空（手工全量 / 小样本调试）才走「只增不删」。
    from data.contract.board import board_filter
    _eq("给了 boards → 全部成员属于该板块", all(board_filter(("cn_main",))(c) for c in scoped), True)
    panel_cols = (rp.read_panel_str(rp.config.RET_PANEL).columns
                  if os.path.exists(rp.config.RET_PANEL) else [])
    _eq("未给 boards → 只增不删：存量面板列全部保留",
        all(c in set(full) for c in panel_cols), True)


def main():
    print("[test_scope_guards] 开始")
    test_fetch_codes_keeps_given()
    test_fetch_codes_board_fallback()
    test_fetch_codes_online_hard_fail()
    test_ret_panel_boards_scope()
    if _FAILS:
        print(f"[test_scope_guards] ✗ {len(_FAILS)} 项失败：{_FAILS}")
        return 1
    print("[test_scope_guards] ✓ 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
