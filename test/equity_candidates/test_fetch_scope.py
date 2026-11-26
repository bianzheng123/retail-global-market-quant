# -*- coding: utf-8 -*-
"""抓数作用域自检：**名单 ≠ 数据范围**（2026-11-13 用户口径）。

跑法：`python test/equity_candidates/test_fetch_scope.py`（`test/` 下不放 `__init__.py`，一律直跑）。

守住四件事：

1. `ingest.fetch_codes()` **不再**把「基准池 ∪ 全市场名单」并进调用方给的名单——
   这是「为什么还抓北交所」的根因（此前无条件并上全市场名单 `universe_cn`）；
2. 名单为空时才兜底全市场（宁多抓不漏数），且兜底路径必须能跑通；
3. `board_universe()` 按板块取成员：`cn_main ∪ cn_gem` 不含科创板（688/689）与北交所（.BJ）；
4. `registry.pool_codes()` 是候选池并集（历史曾入池 ∪ 当日成员），且是板块成员的子集。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_candidates.fetch import codes as codes_mod  # noqa: E402

#: 生产 A 股策略的交付物（有它才跑「真实池」那两条断言）
_LIVE = os.path.join(_WS, "predict", "A股_低流动池_M3_三因子_周频10只", "predict.yaml")


def test_fetch_codes_keeps_caller_scope():
    """调用方给了名单 → 原样归一，**不并任何兜底集合**（科创/北交不会偷偷进来）。"""
    got = codes_mod.fetch_codes(markets=["cn"],
                                 codes=["600000.SH", " 000001.sz ", "688001.SH"],
                                 verbose=False)
    assert got == ("000001.SZ", "600000.SH", "688001.SH"), got


def test_fetch_codes_fallback_only_when_empty():
    """名单为空 → 兜底全市场上界（打印原因），保证手工路径「宁多抓不漏数」。"""
    got = codes_mod.fetch_codes(markets=["cn"], codes=None, verbose=False)
    assert len(got) > 1000, len(got)
    assert all(codes_mod.is_cn(c) for c in got), "兜底名单必须全是 A 股代码"


def test_board_universe_follows_boards():
    """`board_universe` 只取 boards 的成员：主板+创业板里没有科创（688）也没有北交所。"""
    from equity_candidates.universe import board_universe

    main_gem = board_universe("cn", ("cn_main", "cn_gem"))
    assert len(main_gem) > 3000, len(main_gem)
    assert not any(c.startswith(("688", "689")) for c in main_gem), "科创板不该进主板+创业板"
    assert not any(c.endswith(".BJ") for c in main_gem), "北交所不该进主板+创业板"
    assert any(c.startswith("600") for c in main_gem), "主板沪市样本缺失"
    assert any(c.startswith("300") for c in main_gem), "创业板样本缺失"

    main_only = board_universe("cn", ("cn_main",))
    assert set(main_only) < set(main_gem), "主板应是主板+创业板的真子集"
    assert max(len(main_only), 1) < len(main_gem), (len(main_only), len(main_gem))


def test_pool_codes_is_candidate_pool_union():
    """按票名单 = 候选池并集：是板块成员子集、且不含科创/北交。"""
    if not os.path.exists(_LIVE):
        print("[fetch-scope] 跳过 pool_codes（没有生产交付物）")
        return
    from equity_candidates.universe import board_universe
    from equity_selection.multifactor.predict import registry as live_registry

    got = set(live_registry.pool_codes([_LIVE], verbose=False))
    scope = set(board_universe("cn", ("cn_main", "cn_gem")))
    assert got, "候选池并集为空"
    assert got <= scope, f"候选池并集越出板块范围：{sorted(got - scope)[:5]}"
    assert not any(c.startswith(("688", "689")) or c.endswith(".BJ") for c in got)
    assert len(got) < len(scope), "候选池并集应严格小于板块全量（否则等于没按池收窄）"


if __name__ == "__main__":
    test_fetch_codes_keeps_caller_scope()
    test_fetch_codes_fallback_only_when_empty()
    test_board_universe_follows_boards()
    test_pool_codes_is_candidate_pool_union()
    print("[fetch-scope] self-test OK（名单不并全市场 / 板块成员 / 候选池并集）")
