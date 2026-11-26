# -*- coding: utf-8 -*-
"""统一信号契约自检（`src/inference/contract.py`）：序列化往返 + 仓位恒等式 + 结构校验。

跑法：`python test/inference/test_contract.py`（`python test/run_all.py` 自动收集）。

覆盖：
  1. `to_dict` / `from_dict` 往返一致（含 extras、None 字段、杠杆与负现金）
  2. 仓位三元组恒等式：`Σ holdings[*].position ≈ stock_weight`、`stock_weight + cash_weight ≈ 1`
  3. `validate_signal` 的规则：状态词表、kind 非空 / 已注册、failed 必须写 error、
     ok 必须给仓位、负 position 拒绝、杠杆上限（策略自报 + 兜底闸门）、空仓合法
  4. `status_counts` 两态计数（2026-11-13 起没有 `stale`）
  5. 产物必须 JSON 可序列化（下游是网页/HTTP，不能带 pandas 对象）
  6. `artifacts` 是旁路数据：不进 `to_dict()`，但可经 `from_dict` 装回

**仓位口径（2026-11-07 用户决议）**：个股 `position` = 占总资产比例；`stock_weight` = 个股之和；
`cash_weight = 1 − stock_weight`（负数 = 融资买入）。

**kind 不由本模块定义**（2026-11-11）：取值来自各策略模块的 `STRATEGY.kind`，
`validate_signal(known_kinds=...)` 由调用方传注册表结果。
"""
import json
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from inference.contract import (  # noqa: E402
    SCHEMA_VERSION,
    STATUS_FAILED,
    STATUS_OK,
    Holding,
    StrategySignal,
    failed_signal,
    status_counts,
    validate_signal,
)

_KIND_MF = "multi_factor"
_KIND_UE = "us_earnings"


def _ok_signal(**kw):
    base = dict(
        strategy="样例", kind=_KIND_MF, market="cn",
        status=STATUS_OK, asof="20261106", latest_trade_day="20261106",
        stock_weight=1.0, cash_weight=0.0, is_rebalance=True,
        holdings=[Holding(1, "600000.SH", "浦发银行", 0.6, 0.12),
                  Holding(2, "000001.SZ", "平安银行", 0.4, 0.05)],
        rebalance={"mode": "weekly", "is_rebalance": True},
    )
    base.update(kw)
    return StrategySignal(**base)


def test_roundtrip():
    head = [{"rank": 1, "code": "600000.SH", "name": "浦发银行", "score": 0.12}]
    sig = _ok_signal(scores_head=head, notes=["一条提示"], provenance={"entry": "x"})
    back = StrategySignal.from_dict(sig.to_dict())
    assert back.to_dict() == sig.to_dict()
    assert back.holdings[0].code == "600000.SH"
    assert back.holdings[0].position == 0.6
    assert back.holdings[0].score == 0.12
    assert back.scores_head[0] == head[0]
    # 机读榜只允许池内字段：2026-11-13 起不允许再出现「全市场名次」这类池外标签
    assert set(back.scores_head[0]) == {"rank", "code", "name", "score"}


def test_roundtrip_leverage_and_extras():
    """美股财报线：股票 125% / 现金 −25%（融资），加仓档进 extras。"""
    sig = _ok_signal(kind=_KIND_UE, market="us", is_rebalance=None,
                     stock_weight=1.25, cash_weight=-0.25,
                     holdings=[Holding(1, "PEP", "", 1.25, None, {"level": 2})])
    payload = sig.to_dict()
    assert payload["stock_weight"] == 1.25
    assert payload["cash_weight"] == -0.25
    assert payload["holdings"][0]["position"] == 1.25
    assert payload["holdings"][0]["extras"] == {"level": 2}
    assert "score" not in payload["holdings"][0]          # None 不落盘（下游少判一次）
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["positions_sum"] == 1.25
    assert StrategySignal.from_dict(payload).to_dict() == payload


def test_legacy_weight_key_is_not_read():
    """旧产物 `weight`（持仓内相对权重）刻意不兼容：不能被静默当成资金占比。"""
    raw = _ok_signal().to_dict()
    raw["holdings"] = [{"rank": 1, "code": "600000.SH", "weight": 1.0}]
    assert StrategySignal.from_dict(raw).holdings[0].position == 0.0


def test_validate_ok():
    assert validate_signal(_ok_signal()) == []


def test_validate_status_and_kind_vocabulary():
    assert any("status" in m for m in validate_signal(_ok_signal(status="degraded")))
    # kind 非空是硬要求；「是否已注册」由调用方传 known_kinds 决定（契约不认识具体策略）
    assert any("kind" in m for m in validate_signal(_ok_signal(kind="")))
    assert any("kind" in m for m in validate_signal(_ok_signal(kind="mystery"),
                                                    known_kinds=("multi_factor",)))


def test_validate_failed_requires_error():
    sig = failed_signal("样例", _KIND_MF, market="cn", error="")
    assert any("error" in m for m in validate_signal(sig))
    ok = failed_signal("样例", _KIND_MF, market="cn", error="契约过期：请重训")
    assert validate_signal(ok) == []


def test_failed_signal_has_no_position():
    """失败信号不编造仓位：stock_weight / cash_weight 都是 None，且不自检失败。"""
    sig = failed_signal("样例", _KIND_MF, market="cn", error="x")
    assert sig.stock_weight is None and sig.cash_weight is None
    assert sig.to_dict()["stock_weight"] is None
    assert validate_signal(sig) == []


def test_validate_requires_position_fields_when_ok():
    sig = _ok_signal(stock_weight=None, cash_weight=None)
    assert any("stock_weight" in m for m in validate_signal(sig))


def test_validate_positions_sum_equals_stock_weight():
    # 个股 0.5 + 0.3 = 0.8，但 stock_weight 写 1.0
    sig = _ok_signal(holdings=[Holding(1, "600000.SH", "", 0.5),
                               Holding(2, "000001.SZ", "", 0.3)])
    assert any("position 之和" in m for m in validate_signal(sig))


def test_validate_stock_plus_cash_is_one():
    sig = _ok_signal(stock_weight=1.0, cash_weight=0.3)
    assert any("stock_weight" in m and "cash_weight" in m for m in validate_signal(sig))


def test_validate_rank_must_be_contiguous():
    sig = _ok_signal(holdings=[Holding(2, "600000.SH", "", 0.5),
                               Holding(3, "000001.SZ", "", 0.5)])
    assert any("rank" in m for m in validate_signal(sig))


def test_validate_negative_position_rejected():
    sig = _ok_signal(holdings=[Holding(1, "600000.SH", "", 1.2),
                               Holding(2, "000001.SZ", "", -0.2)])
    assert any("负 position" in m for m in validate_signal(sig))


def test_validate_stock_weight_leverage_bounds():
    # 1.5x 杠杆合法（股票 150% / 现金 −50%）
    lev = _ok_signal(stock_weight=1.5, cash_weight=-0.5,
                     holdings=[Holding(1, "600000.SH", "", 1.5)])
    assert validate_signal(lev) == []
    # 写错量级（9.0）被兜底闸门拦下
    assert any("stock_weight" in m
               for m in validate_signal(_ok_signal(stock_weight=9.0, cash_weight=-8.0)))


def test_validate_empty_position_allowed():
    """择时 0 仓：holdings 为空、股票 0% / 现金 100% 是合法信号（不是「坏数据」）。"""
    sig = _ok_signal(holdings=[], stock_weight=0.0, cash_weight=1.0)
    assert validate_signal(sig) == []


def test_validate_zero_position_rows_allowed():
    """择时 0 仓但保留候选行（position=0，仅观察）也合法。"""
    sig = _ok_signal(stock_weight=0.0, cash_weight=1.0,
                     holdings=[Holding(1, "600000.SH", "", 0.0),
                               Holding(2, "000001.SZ", "", 0.0)])
    assert validate_signal(sig) == []


def test_helpers_financing_and_leverage():
    lev = _ok_signal(stock_weight=1.5, cash_weight=-0.5,
                     holdings=[Holding(1, "600000.SH", "", 1.5)])
    assert lev.leverage() == 1.5
    assert abs(lev.financing() - 0.5) < 1e-9
    plain = _ok_signal()
    assert plain.financing() == 0.0


def test_status_counts():
    sigs = [_ok_signal(), _ok_signal(strategy="第二条"),
            failed_signal("b", _KIND_MF, market="cn", error="x")]
    assert status_counts(sigs) == {STATUS_OK: 2, STATUS_FAILED: 1}


def test_artifacts_are_side_channel():
    """`artifacts` 是策略的额外落盘产物：不进机读契约，但可装回（供 output 写文件）。"""
    sig = _ok_signal(artifacts={"live_holdings": {"holdings": [{"weight": 1.0}]}})
    assert "artifacts" not in sig.to_dict()
    back = StrategySignal.from_dict({**sig.to_dict(),
                                     "artifacts": {"live_holdings": {"x": 1}}})
    assert back.artifacts == {"live_holdings": {"x": 1}}


def test_validate_respects_declared_leverage_cap():
    """杠杆上限来自策略自报：多因子 1.0 拒绝 1.5x，美股财报 1.5 放行。"""
    lev = _ok_signal(stock_weight=1.5, cash_weight=-0.5,
                     holdings=[Holding(1, "PEP", "", 1.5)])
    assert validate_signal(lev, max_stock_weight=1.5) == []
    assert any("stock_weight" in m
               for m in validate_signal(lev, max_stock_weight=1.0))


def test_payload_is_json_serializable():
    sig = _ok_signal()
    text = json.dumps(sig.to_dict(), ensure_ascii=False)
    assert "600000.SH" in text


def main() -> int:
    cases = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in cases:
        try:
            fn()
            print(f"  ✓ {name}")
        except AssertionError as e:
            failed.append(name)
            print(f"  ✗ {name}: {e}")
    print(f"[inference.contract] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
