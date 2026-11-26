# -*- coding: utf-8 -*-
"""策略专属指标扩展点自检（`validation.backtest.metrics_api` + `BacktestResult.extras`）。

跑法：`python test/validation/test_metrics_api.py`（纯 pandas，不需要 GPU）

## 锁什么

1. **零开销**：不传 `metric_hooks` 时 `extras == {}`，`to_dict()["extras"]` 为空、`stats()` 列集合不变；
2. **合并语义**：多个 provider 的返回值按插入序合并；
3. **失败模式**（都必须是「当场报错」而不是静默少一列）：
   非 Callable / 返回非 Mapping / 空列名 / 值非数值 / 布尔值 / 两个 provider 撞键 /
   provider 内部抛异常（要带 provider 名）；
4. **NaN/None 归一**：`NaN`、`inf`、`None` 一律落成 `None`（保证 `backtest_microcap.json` 合法）；
5. **宽表**：`Result.extras()` 出策略 × 指标表；`Result.stats(include_extras=True)` 并列，
   与绩效列重名时报错。
"""
import os
import sys

import numpy as np
import pandas as pd

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.backtest.engine import (  # noqa: E402
    BacktestInput, BacktestEngine, BacktestResult, BacktestSpec)
from validation.backtest.facade import Result  # noqa: E402
from validation.backtest.metrics_api import (  # noqa: E402
    MetricsContext, format_extras, run_metric_hooks)


def _result(port_ret=None, extras=None):
    days = ["20200102", "20200103", "20200106"]
    ret = pd.Series(port_ret or [0.01, -0.005, 0.002], index=days, dtype="float64")
    nav = (1.0 + ret).cumprod()
    return BacktestResult(
        spec=BacktestSpec(), nav=nav, port_ret=ret,
        gross=pd.Series(1.0, index=days, dtype="float64"),
        turnover=[0.2], cash_turnover=[0.0], stats={}, trade_log=[],
        extras=dict(extras or {}))


def _ctx(result=None, **meta):
    return MetricsContext(result=result or _result(), inputs=None,
                          trade_days=["20200102", "20200103"], unit="week", meta=dict(meta))


def _expect_error(fn, needle):
    try:
        fn()
    except (SystemExit, RuntimeError) as exc:
        msg = str(exc)
        assert needle in msg, f"报错信息里缺 {needle!r}：{msg}"
        return
    raise AssertionError(f"应当报错（含 {needle!r}）但没有：")


def main():
    ok = 0

    # ① 零开销
    assert run_metric_hooks(None, _ctx()) == {}
    assert run_metric_hooks((), _ctx()) == {}
    r = _result()
    assert r.extras == {} and r.to_dict()["extras"] == {}
    ok += 1

    # ② 合并（按插入序）+ 浮点归一
    def ic(ctx):
        return {"test_ic_mean": 0.0312, "test_ic_n": 52}

    def decay(ctx):
        return {"test_ic_win_rate": float("nan"), "test_ic_t_nw": None}

    ex = run_metric_hooks((ic, decay), _ctx())
    assert list(ex) == ["test_ic_mean", "test_ic_n", "test_ic_win_rate", "test_ic_t_nw"]
    assert ex["test_ic_mean"] == 0.0312 and ex["test_ic_n"] == 52.0
    assert ex["test_ic_win_rate"] is None and ex["test_ic_t_nw"] is None
    assert format_extras(ex) == "test_ic_mean=0.0312 test_ic_n=52.0000 test_ic_win_rate=— test_ic_t_nw=—"
    ok += 1

    # ③ 失败模式
    _expect_error(lambda: run_metric_hooks(("not-callable",), _ctx()), "不是可调用对象")
    _expect_error(lambda: run_metric_hooks((lambda c: [1, 2],), _ctx()), "必须返回 Mapping")
    _expect_error(lambda: run_metric_hooks((lambda c: {"": 1.0},), _ctx()), "空列名")
    _expect_error(lambda: run_metric_hooks((lambda c: {"x": "abc"},), _ctx()), "不是数值")
    _expect_error(lambda: run_metric_hooks((lambda c: {"x": True},), _ctx()), "布尔值")
    _expect_error(lambda: run_metric_hooks((lambda c: {"x": 1.0}, lambda c: {"x": 2.0}), _ctx()),
                  "被两个 provider 同时产出")

    def boom(ctx):
        raise ValueError("面板缺列")

    _expect_error(lambda: run_metric_hooks((boom,), _ctx()), "boom")
    ok += 1

    # ④ provider 拿到的是本次结果与透传 meta
    seen = {}

    def capture(ctx):
        seen["unit"] = ctx.unit
        seen["meta"] = ctx.meta
        seen["n_days"] = len(ctx.trade_days)
        return {"ok": 1.0}

    run_metric_hooks((capture,), _ctx(scheme="ic_weighted", top_n=10))
    assert seen == {"unit": "week", "meta": {"scheme": "ic_weighted", "top_n": 10}, "n_days": 2}
    ok += 1

    # ⑤ Result 宽表
    class _BT:
        def __init__(self, name):
            self.name = name

    r1 = _result(extras={"test_ic_mean": 0.03})
    r2 = _result(port_ret=[0.0, 0.0, 0.0], extras={"test_ic_mean": float("nan")})
    res = Result([_BT("a"), _BT("b")], [r1, r2])
    ex_frame = res.extras()
    assert list(ex_frame.columns) == ["test_ic_mean"] and len(ex_frame) == 2
    assert abs(float(ex_frame.loc["a", "test_ic_mean"]) - 0.03) < 1e-12
    plain = res.stats()
    assert "test_ic_mean" not in plain.columns, "include_extras=False 时列集合不许变"
    merged = res.stats(include_extras=True)
    assert "test_ic_mean" in merged.columns and "annual_return" in merged.columns
    ok += 1

    # ⑥ 与绩效列重名 → 报错（不允许静默覆盖）
    r3 = _result(extras={"annual_return": 0.99})
    res3 = Result([_BT("c")], [r3])
    _expect_error(lambda: res3.stats(include_extras=True), "重名")
    ok += 1

    # ⑦ 引擎接线：extras 不回写数值、不做记账；不传 hooks 时零开销
    days = [f"202001{d:02d}" for d in range(1, 11)]
    codes = ["000001.SZ", "000002.SZ"]
    rng = np.random.default_rng(11)
    close = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, (len(days), len(codes))), axis=0)
    prev = np.vstack([close[:1], close[:-1]])
    gap = pd.DataFrame(close / prev - 1.0, index=days, columns=codes)
    intra = pd.DataFrame(np.zeros_like(close), index=days, columns=codes)
    ret = pd.DataFrame(close / prev - 1.0, index=days, columns=codes)
    pipe = BacktestEngine.from_frames(BacktestSpec(verbose=False), days,
                                        gap=gap, intra=intra, returns=ret,
                                        unit="event", cache=False)
    inp = BacktestInput(universe={}, weights={days[1]: {"000001.SZ": 0.6, "000002.SZ": 0.4}})
    base = pipe.run(inp)
    assert base.extras == {}
    hooked = pipe.run(inp, metric_hooks=(lambda c: {"test_n_days": len(c.result.port_ret),
                                                    "test_unit": float(len(c.unit))},),
                      metric_meta={"tag": "grid"})
    assert hooked.port_ret.equals(base.port_ret), "策略指标不得改动记账结果"
    assert hooked.nav.equals(base.nav)
    assert hooked.extras == {"test_n_days": float(len(hooked.port_ret)), "test_unit": 5.0}
    assert hooked.to_dict()["extras"] == hooked.extras
    ok += 1

    print(f"[backtest.metrics_api] ✓ {ok} 组断言全部通过")


if __name__ == "__main__":
    main()
