# -*- coding: utf-8 -*-
"""multifactor「一份代码两个驱动器」的等价性回归。

`strategy.py::selection()` 是新的决策出口，`predict()` 是当前线上出口。两者必须给出
**同一批票、同一顺序、同一权重**——重写最容易犯的错不是崩溃，而是「票对、顺序对、权重差一点」，
不报错、也看不出来。

为什么不再拿归档信号当锚（2026-11-21）：`test/fixtures/inference/multifactor_signal_20261113.json`
是**旧口径**（预处理 `size_neutralize` 未生效）下的产物；跨 session 的口径修正之后它已不代表当前行为，
继续拿它当锚会把「正确的当前行为」判成失败。现在直接与 pipeline 对比，不依赖任何归档。

跑法：`python -m pytest test/inference/test_multifactor_strategy_parity.py -q`（约 60 秒）
"""
from __future__ import annotations

import os
import sys

import pytest

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

PREDICT = "predict/A股_低流动池_M3_三因子_周频10只/predict.yaml"
ASOF = "20261113"


def _params(**override):
    """从交付物拼 `strategy` 的 params（与线上同一来源，避免手抄字段）。"""
    from common.util.io import load_yaml
    from equity_selection.multifactor.config.strategy_schema import load_strategy

    raw = load_yaml(os.path.join(_WS, PREDICT))
    st = raw["strategy_equity_selection"]
    delivery = load_strategy(os.path.join(_WS, PREDICT))
    params = {
        "factors": delivery.factors,
        "factor_weights": {f["factor_id"]: f.get("weight") for f in delivery.factors},
        "top_n": int(st["n_holdings"]),
        "holding_weight": str(st["holding_weight"]),
        "pool_spec": delivery.pool_spec,
        "preprocess": ((st.get("para") or {}).get("preprocess") or {}),
        "hold_buffer": float(st.get("hold_buffer") or 1.0),
    }
    params.update(override)
    return params


@pytest.fixture(scope="module")
def strategy():
    from equity_selection.multifactor.strategy import MultifactorStrategy

    return MultifactorStrategy(os.path.join(_WS, PREDICT), _params())


@pytest.fixture(scope="module")
def selection(strategy):
    from structs.strategy.view import View

    return strategy.selection(None, View.of(days=[ASOF]))


@pytest.fixture(scope="module")
def payload():
    """跑一次线上 pipeline（`registry` → `predict()`），作为当前口径的唯一真身。"""
    from inference import registry

    ref = type("Ref", (), {
        "config": os.path.join(_WS, PREDICT),
        "name": "parity",
        "result_dir": os.path.join(_WS, os.path.dirname(PREDICT), "result"),
    })()
    module = registry.load(registry.impl_of("multifactor"))
    return module.predict(None, ref, asof=ASOF)


def test_codes_match_pipeline(selection, payload):
    want = [h["code"] for h in payload["holdings"]]
    got = [code for code, _ in selection.holdings[ASOF]]
    assert got == want, f"股票清单或顺序不一致\n got={got}\nwant={want}"


def test_positions_match_pipeline(selection, payload):
    """占总资产权重必须逐位相同（相对权重 × 总仓位 → 桥的唯一定义）。"""
    gross = selection.gross_of(ASOF)
    got = {code: round(weight * gross, 6) for code, weight in selection.holdings[ASOF]}
    want = {h["code"]: round(float(h["position"]), 6) for h in payload["holdings"]}
    assert got == want, f"占总资产权重不一致\n got={got}\nwant={want}"


def test_weights_are_relative_and_sum_to_one(selection):
    rows = selection.holdings[ASOF]
    total = sum(weight for _, weight in rows)
    assert abs(total - 1.0) < 1e-3, f"相对权重合计应≈1，实际 {total}"
    assert all(weight > 0 for _, weight in rows)


def test_hold_buffer_other_than_one_fails_loudly():
    """`hold_buffer != 1.0` 必须硬失败，不许静默按 1.0 跑（否则换手率与读数悄悄变）。"""
    from structs.strategy.view import View
    from equity_selection.multifactor.strategy import MultifactorStrategy

    strategy = MultifactorStrategy(os.path.join(_WS, PREDICT), _params(hold_buffer=0.8))
    with pytest.raises(SystemExit):
        strategy.selection(None, View.of(days=[ASOF]))
