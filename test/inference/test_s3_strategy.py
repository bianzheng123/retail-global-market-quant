# -*- coding: utf-8 -*-
"""第 3 步：「调策略」的契约与自检（`src/inference/s3_strategy.py` + `registry.py`）。

跑法：`python test/inference/test_s3_strategy.py`（`python test/run_all.py` 自动收集）。

**不 import 任何真实策略包**：策略实现用 `sys.modules` 里注册的假模块。

覆盖：
  1. `check_strategy_module`：缺 `STRATEGY` / `fetch_request` / `predict` 一次报全，
     签名不符单独报（不等运行时才 `AttributeError`）
  2. `meta_of`：缺省值（杠杆 1.0、replay True、priority 100）
  3. `WeightResult.from_dict`：`rank` 自动补、`cash_weight` 缺省补齐、空代码丢弃、
     `asof` 必填且归一（`2026-11-11` → `20261111`）
  4. `to_signal` 只装载不换算（position 原样进契约）
  6. `registry.load` 的缓存与报错信息（缺 impl / 模块不存在 / 接口不全）
"""
import os
import sys
import types

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import inference.registry as registry_mod  # noqa: E402
import inference.s3_strategy as s3  # noqa: E402

_IMPL = "test_fake_api_s3"


def _module(**over):
    m = types.ModuleType(_IMPL)
    m.STRATEGY = {"kind": "fake", "label": "假线", "market": "cn",
                  "max_stock_weight": 1.0, "replay": True, "priority": 10}
    m.fetch_request = lambda ref: {"markets": ["cn"], "steps": ["kline"]}
    m.predict = lambda data, ref, asof=None: {"asof": "20261111"}
    for k, v in over.items():
        setattr(m, k, v)
    sys.modules[_IMPL] = m
    registry_mod.clear_cache()
    return m


def _ref():
    return s3.StrategyRef(name="假策略", impl=_IMPL, market="cn",
                          config="/tmp/x.yaml", result_dir="/tmp/x")


# --------------------------------------------------------------------------- #
# 1-2. 自检与元数据
# --------------------------------------------------------------------------- #
def test_check_ok():
    assert s3.check_strategy_module(_module()) == []


def test_check_lists_every_missing_member():
    m = types.ModuleType(_IMPL)
    m.STRATEGY = {"kind": "x"}                     # 缺 label
    bad = s3.check_strategy_module(m)
    text = " ".join(bad)
    assert "label" in text and "fetch_request" in text and "predict" in text


def test_check_rejects_bad_signature():
    m = _module()
    m.predict = lambda ref: {"asof": "20261111"}   # 少一个位置参数
    assert any("签名不符" in x for x in s3.check_strategy_module(m))


def test_meta_defaults():
    m = types.ModuleType(_IMPL)
    m.STRATEGY = {"kind": "x", "label": "X"}
    meta = s3.meta_of(m)
    assert meta.max_stock_weight == 1.0 and meta.replay is True and meta.priority == 100


# --------------------------------------------------------------------------- #
# 3. WeightResult 归一
# --------------------------------------------------------------------------- #
def test_weight_result_normalises():
    r = s3.WeightResult.from_dict({
        "asof": "2026-11-11",
        "holdings": [{"code": "600519.SH", "position": 0.4},
                     {"code": "", "position": 0.9},          # 空代码丢弃
                     {"rank": 9, "code": "000001.SZ", "position": 0.6, "score": 1.5}],
        "stock_weight": 1.0,
    })
    assert r.asof == "20261111"
    assert [h["code"] for h in r.holdings] == ["600519.SH", "000001.SZ"]
    assert [h["rank"] for h in r.holdings] == [1, 9]        # 显式 rank 保留
    assert abs(r.cash_weight - 0.0) < 1e-9                  # 缺省 = 1 − stock_weight


def test_weight_result_requires_asof():
    try:
        s3.WeightResult.from_dict({"holdings": []})
    except SystemExit as e:
        assert "asof" in str(e)
        return
    raise AssertionError("缺 asof 应该报错")


def test_weight_result_rejects_non_mapping():
    try:
        s3.WeightResult.from_dict(["not", "a", "dict"])     # type: ignore[arg-type]
    except SystemExit as e:
        assert "dict" in str(e)
        return
    raise AssertionError("非 dict 返回值应该报错")


# --------------------------------------------------------------------------- #
# 4. 装载（不换算）
# --------------------------------------------------------------------------- #
def test_to_signal_copies_positions_verbatim():
    result = s3.WeightResult.from_dict({
        "asof": "20261111",
        "holdings": [{"code": "600519.SH", "position": 0.25}],
        "stock_weight": 0.25, "cash_weight": 0.75,
        "artifacts": {"live_holdings": {"x": 1}},
        "provenance": {"pool": "p"},
    })
    sig = s3.to_signal(result, _ref(), s3.StrategyMeta(kind="fake", label="假线"))
    assert sig.holdings[0].position == 0.25, "装载不得做任何换算"
    assert sig.stock_weight == 0.25 and sig.cash_weight == 0.75
    assert sig.artifacts == {"live_holdings": {"x": 1}}      # 旁路产物随信号带下去
    assert sig.kind == "fake" and sig.strategy == "假策略"
    assert "artifacts" not in sig.to_dict()


# --------------------------------------------------------------------------- #
# 6. registry 加载
# --------------------------------------------------------------------------- #
def test_registry_load_caches_module():
    m = _module()
    assert registry_mod.load(_IMPL) is m
    assert registry_mod.load(_IMPL) is m


def test_registry_reports_missing_impl():
    try:
        registry_mod.load("")
    except SystemExit as e:
        assert "impl" in str(e)
        return
    raise AssertionError("空 impl 应该报错")


def test_registry_reports_unknown_module():
    try:
        registry_mod.load("no_such_module_xyz")
    except SystemExit as e:
        assert "不存在" in str(e)
        return
    raise AssertionError("不存在的模块应该报错")


def test_predict_file_requires_scope():
    """交付物缺 `stock_candidates` → 外壳校验即报错（候选域是推理必需项，2026-11-13）。"""
    from common.util import predict_file as pf

    doc = {"name": "x",
           "strategy_equity_selection": {"method": "multifactor"},
           "strategy_timings": {"items": []}}
    try:
        pf.validate_predict(doc, "x/predict.yaml")
    except SystemExit as e:
        assert "stock_candidates" in str(e), str(e)
        return
    raise AssertionError("缺 stock_candidates 应当报错（否则推理无候选域）")


def test_registry_reports_incomplete_module():
    bad = types.ModuleType(_IMPL)
    sys.modules[_IMPL] = bad
    registry_mod.clear_cache()
    try:
        registry_mod.load(_IMPL)
    except SystemExit as e:
        assert "接口不完整" in str(e) and "STRATEGY" in str(e)
        return
    raise AssertionError("接口不全应该报错")


def main() -> int:
    cases = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    try:
        for name, fn in cases:
            try:
                fn()
                print(f"  ✓ {name}")
            except AssertionError as e:
                failed.append(name)
                print(f"  ✗ {name}: {e}")
    finally:
        sys.modules.pop(_IMPL, None)
        registry_mod.clear_cache()
    print(f"[inference.s3_strategy] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
