# -*- coding: utf-8 -*-
"""`View` 契约：线上与回测两个构造器必须产出**同一种输入**。

这是「策略只写一份」的地基——两条驱动器给的 `View` 只要形状一致，策略代码就不用分叉。
测四件事：① `asof` 空 = 全量、非空 = 截断到该日（含）；② `days` 升序去重；
③ 线上构造器把 `DataContext` 塞进 `reader`（策略可选使用）；④ 两者是同一个类型。
"""
from __future__ import annotations

import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

DAYS = ["20260105", "20260106", "20260107"]


class _FakeCtx:
    """最小 `DataContext` 替身：只提供 view_of 用到的两个成员。"""

    markets = ("cn",)
    asof = "20260106"

    def trade_days(self, market, start=None, end=None):
        """真实 `DataContext` 会按自身 `asof` 截断，替身必须照做，否则测的不是线上语义。"""
        assert market == "cn"
        cut = end or self.asof
        return [day for day in DAYS if not cut or day <= cut]


def test_backtest_view_truncates():
    from validation.backtest.view import view_of

    full = view_of(DAYS, root="/data")
    assert full.asof == "" and list(full.days) == DAYS and full.last == DAYS[-1]

    cut = view_of(DAYS, asof="20260106")
    assert list(cut.days) == DAYS[:2] and cut.last == "20260106"


def test_online_view_wraps_context():
    from inference.view import view_of
    from structs.strategy.view import View

    ctx = _FakeCtx()
    v = view_of(ctx, root="/data")
    assert isinstance(v, View)
    assert v.asof == "20260106"            # 取 ctx.asof
    assert v.reader is ctx                  # 数据访问器原样透传
    assert list(v.days) == DAYS[:2]          # ctx 自带截断（asof=20260106）


def test_both_sides_same_type_and_semantics():
    from inference.view import view_of as online
    from validation.backtest.view import view_of as backtest

    a = backtest(DAYS, asof="20260106")
    b = online(_FakeCtx())
    assert type(a) is type(b)
    assert list(a.days) == list(b.days)     # 同一天截止 → 同一条轴


def test_view_is_stdlib_only():
    """契约层只许依赖标准库：本模块不得出现 pandas / numpy。"""
    import structs.strategy.view as mod

    import ast

    tree = ast.parse(open(mod.__file__, encoding="utf-8").read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "dataclasses", "typing"}, imported
