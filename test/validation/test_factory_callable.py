# -*- coding: utf-8 -*-
"""回测工厂 callable 双通道自检（`validation/backtest/weighting` + `validation/backtest/cost`）。

守三条口径：
  · 工厂传**裸 callable** 时返回薄壳（`_CallableWeightScheme` / `_CallableCostModel`），
    核心方法委托给裸函数；原规范参数路径不变；
  · 签名不符由 Python 原生 `TypeError` 暴露（不做额外校验）；
  · 薄壳不影响既有 `equal` / 默认 A 股成本等路径。

跑法：`python test/validation/backtest/test_factory_callable.py`
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from validation.backtest.cost import CostModel
from validation.backtest.weighting import WeightScheme


def test_weight_callable():
    """WeightScheme.from_name(callable) → 薄壳，weights() 委托给裸函数。"""
    def my_weights(codes, mv=None, vol=None):
        return {c: 1.0 / len(codes) for c in codes}

    w = WeightScheme.from_name(my_weights)
    assert w.weights(["a", "b"]) == {"a": 0.5, "b": 0.5}
    # 空输入返回空 dict（与基类契约一致）
    assert w.weights([]) == {}
    # 原有路径不受影响
    w2 = WeightScheme.from_name("equal")
    assert w2.weights(["a", "b", "c", "d"]) == {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}


def test_weight_callable_mv_passthrough():
    """裸函数能收到 mv / vol 关键字参数（敏感性实验要据此算权重）。"""
    def my_weights(codes, mv=None, vol=None):
        assert mv == {"a": 1.0, "b": 2.0}
        assert vol is None
        return {c: 0.5 for c in codes}

    w = WeightScheme.from_name(my_weights)
    out = w.weights(["a", "b"], mv={"a": 1.0, "b": 2.0})
    assert out == {"a": 0.5, "b": 0.5}


def test_cost_callable():
    """CostModel.of(callable) → 薄壳，side_rate()/side_rates() 委托给裸函数。"""
    def my_cost():
        return 0.003

    c = CostModel.of(my_cost)
    assert abs(c.side_rate() - 0.003) < 1e-12
    assert c.side_rates() == (0.003, 0.003)      # 买卖同价
    assert c.plan() is None                       # callable 走标量费率，无逐项计划
    d = c.describe()
    assert d["model"] == "callable" and abs(d["single_side_bps"] - 30.0) < 1e-9


def test_cost_original_path():
    """原有路径不受影响：默认 A 股仍是 itemized。"""
    c = CostModel.of()
    assert c.kind == "ashare_itemized"


if __name__ == "__main__":
    test_weight_callable()
    test_weight_callable_mv_passthrough()
    test_cost_callable()
    test_cost_original_path()
    print("test_factory_callable.py 全部通过")
