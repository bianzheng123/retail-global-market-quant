# -*- coding: utf-8 -*-
"""第 4 步：「收最终仓位」的三态链（`src/inference/s4_position.py`）。

跑法：`python test/inference/test_s4_position.py`（`python test/run_all.py` 自动收集）。

**不读 `data/`**：`_latest_closed_day` / `lag_days` 打桩成固定值，策略实现用 `sys.modules`
里的假模块。

覆盖（顺序即两态链，不许调换；2026-11-13 起没有 `stale`）：
  1. 全部合规 → `ok`，且 `asof` / 仓位 / 标签都被装载进契约
  2. 新鲜度落后 → `failed` + 「本次无可用信号」+ 该策略自己的补数命令
  3. 策略 `post_check` 返回非空 → `failed`（原因原样保留）
  4. 超出该策略声明的杠杆上限 → `failed`（多因子 1.0 / 美股财报 1.5）
  5. 契约恒等式不成立 → `failed`，错误里点出具体不符项
  6. 已判 `failed` 的信号不会互相覆盖（新鲜度判过之后不再被 `post_check` 改）
  7. 周频 + 非信号日（周二）缺当日收盘 → `ok` + 一条「非信号日不要求当日数据」note
     （2026-11-10 误判的真实场景）
  8. 周频 + 执行日当天缺信号日收盘 → 必须仍判 `failed`，错误里点名「最近必须有数据的交易日」
  9. 日频不受放松影响：落后 1 天仍 `failed`
"""
import os
import sys
import types

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import inference.registry as registry_mod  # noqa: E402
import inference.s4_position as s4  # noqa: E402
import inference.s3_strategy as s3  # noqa: E402
from inference.contract import STATUS_FAILED, STATUS_OK  # noqa: E402

_IMPL = "test_fake_api_s4"
_REF = s3.StrategyRef(name="假策略", impl=_IMPL, market="cn",
                      config="/tmp/x.yaml", result_dir="/tmp/x")
#: 推理层参数快照（2026-11-13 起没有判定项：新鲜度零容忍已是固定口径）
_PARAMS: dict = {}


def _install(*, max_stock_weight=1.0, post_check="", replay=True):
    m = types.ModuleType(_IMPL)
    m.STRATEGY = {"kind": "fake", "label": "假线", "market": "cn",
                  "max_stock_weight": max_stock_weight, "replay": replay}
    m.fetch_request = lambda ref: {"markets": ["cn"]}
    m.predict = lambda data, ref, asof=None: {"asof": "20261106"}
    if post_check:
        m.post_check = lambda ref, result: post_check
    if replay:
        m.stale_hint = lambda ref: "python scripts/fetch.py refresh --boards cn_main"
    sys.modules[_IMPL] = m
    registry_mod.clear_cache()
    return m


class _Fixed:
    """把第 4 步用到的时点函数替换成固定值（让用例不依赖交易日历与系统时钟）。"""

    def __init__(self, expected, lag):
        self.expected, self.lag = expected, lag

    def __enter__(self):
        # 尺子已收口到数据层（`data.freshness.freshness.Freshness`），桩打在类上
        from data.freshness.freshness import Freshness

        self._old = (Freshness._latest_closed, Freshness.lag, s4._latest_closed_day)
        Freshness._latest_closed = lambda *a, **k: self.expected
        Freshness.lag = lambda *a, **k: self.lag
        s4._latest_closed_day = lambda *a, **k: self.expected
        return self

    def __exit__(self, *exc):
        from data.freshness.freshness import Freshness

        Freshness._latest_closed, Freshness.lag, s4._latest_closed_day = self._old
        return False


def _result(*, asof="20261106", positions=(0.6, 0.4), stock=1.0, rebalance=None):
    return s3.WeightResult.from_dict({
        "asof": asof,
        "holdings": [{"code": "AAA%d" % i, "position": p} for i, p in enumerate(positions)],
        "stock_weight": stock,
        "cash_weight": 1.0 - stock,
        "is_rebalance": True,
        "rebalance": dict(rebalance or {}),
        "provenance": {"pool": "样例池"},
    })


def _meta(max_stock_weight=1.0):
    return s3.StrategyMeta(kind="fake", label="假线", market="cn",
                           max_stock_weight=max_stock_weight)


# --------------------------------------------------------------------------- #
def test_ok_path():
    _install()
    with _Fixed("20261106", 0):
        sig = s4.finalize(_result(), _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_OK
    assert sig.latest_trade_day == "20261106"
    assert sig.n_holdings() == 2 and abs(sig.positions_sum() - 1.0) < 1e-9
    assert sig.provenance["label"] == "假线"                # 报告靠它显示人读标签
    assert sig.provenance["pool"] == "样例池"               # 策略自带溯源原样保留


def test_failed_when_data_lags():
    _install()
    with _Fixed("20261106", 2):
        sig = s4.finalize(_result(asof="20261102"), _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_FAILED
    assert "本次无可用信号" in sig.error
    assert "python scripts/fetch.py refresh" in sig.error   # 补数命令来自策略自己


def test_post_check_fails():
    _install(post_check="宽表末交易日落后：raw_close=20261103")
    with _Fixed("20261106", 0):
        sig = s4.finalize(_result(), _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_FAILED
    assert "raw_close=20261103" in sig.error


def test_leverage_cap_from_strategy_meta():
    """同一份 1.5x 杠杆：多因子（上限 1.0）判 failed，美股财报（上限 1.5）判 ok。"""
    _install()
    lev = _result(positions=(1.5,), stock=1.5)
    with _Fixed("20261106", 0):
        strict = s4.finalize(lev, _REF, _meta(1.0), params=_PARAMS)
        loose = s4.finalize(lev, _REF, _meta(1.5), params=_PARAMS)
    assert strict.status == STATUS_FAILED and "stock_weight" in strict.error
    assert loose.status == STATUS_OK


def test_contract_violation_becomes_failed():
    _install()
    with _Fixed("20261106", 0):
        sig = s4.finalize(_result(positions=(0.3, 0.2)), _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_FAILED
    assert "契约自检失败" in sig.error and "position 之和" in sig.error


def test_lag_not_double_counted_after_failed():
    """已判 failed 的信号不再被 `post_check` 覆盖（两态链单向判定）。"""
    _install(post_check="后置检查不应该覆盖已失败的原因")
    with _Fixed("20261106", 3):
        sig = s4.finalize(_result(asof="20261101"), _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_FAILED
    assert "数据落后 3 个交易日" in sig.error
    assert "后置检查" not in sig.error


class _Clock:
    """只桩「今天已收盘到哪」与交易日历，`lag_days` 用真实实现（验 `required_day` 的放松）。"""

    def __init__(self, expected, days):
        self.expected, self.days = expected, list(days)

    def __enter__(self):
        # 尺子的输入在数据层（`Freshness._latest_closed` / `_trade_days`），两处都要桩
        from data.freshness.freshness import Freshness

        self._old = (s4._latest_closed_day, s4._cn_trade_days,
                     Freshness._latest_closed, Freshness._trade_days)
        s4._latest_closed_day = lambda *a, **k: self.expected
        s4._cn_trade_days = lambda: self.days
        Freshness._latest_closed = lambda *a, **k: self.expected
        Freshness._trade_days = lambda *a, **k: self.days
        return self

    def __exit__(self, *exc):
        from data.freshness.freshness import Freshness

        (s4._latest_closed_day, s4._cn_trade_days,
         Freshness._latest_closed, Freshness._trade_days) = self._old
        return False


#: 20261102(一)…20261106(五) / 20261109(一)…20261110(二)
_WEEK_DAYS = ["20261102", "20261103", "20261104", "20261105",
              "20261106", "20261109", "20261110"]


def test_weekly_non_signal_day_not_failed():
    """周频周二：数据只到周一，目标组合仍是上周五定的那套 → 不判失败（2026-11-10 误判）。"""
    _install()
    with _Clock("20261110", _WEEK_DAYS):
        sig = s4.finalize(_result(asof="20261109", rebalance={"mode": "weekly"}),
                          _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_OK, sig.error
    assert sig.latest_trade_day == "20261110"
    assert any("非信号日" in n for n in sig.notes), sig.notes


def test_weekly_missing_signal_day_still_failed():
    """执行日当天：缺上一交易日（信号日）收盘 → 必须仍判失败。"""
    _install()
    days = _WEEK_DAYS + ["20261111", "20261112", "20261113", "20261116"]
    with _Clock("20261116", days):
        sig = s4.finalize(_result(asof="20261109", rebalance={"mode": "weekly"}),
                          _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_FAILED
    assert "20261113" in sig.error, sig.error       # 报的是「最近必须有数据的交易日」
    assert "本次无可用信号" in sig.error


def test_daily_mode_keeps_old_semantics():
    """日频不受放松影响：落后 1 天仍判失败（与改造前逐位一致）。"""
    _install()
    with _Clock("20261110", _WEEK_DAYS):
        sig = s4.finalize(_result(asof="20261109", rebalance={"mode": "daily"}),
                          _REF, _meta(), params=_PARAMS)
    assert sig.status == STATUS_FAILED
    assert "数据落后 1 个交易日" in sig.error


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
    print(f"[inference.s4_position] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
