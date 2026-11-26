# -*- coding: utf-8 -*-
"""择时因子池（`params.screen`）的契约自检（`timings.s5_composite.pool_screen`）。

跑法：`python test/timings/test_screen_freeze.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖六条硬契约（改 pool_screen / CompositeTiming / variants 前必跑）：

1. **训练窗尾部截断**：`fold_fit_days` 截 `max(执行周期, 各因子 predict_days)` 天；
2. **必须绑定训练窗**：`learn_span=None` 时 `freeze_composite` 直接失败（绝不退回全区间筛）；
3. **参数校验**：`screen` 与手写 `factors` 互斥、`screen.norm_window` 必须与 `params.norm_window`
   一致、`params.screen` 未知键报错、空 candidates 报错；
4. **权重只允许等权**：`screen` + `max_icir` 在构造期与冻结期都报错；
5. **未冻结不可求值**：`CompositeTiming(screen=…)` 能构造（配置校验要能过），
   但 `score_series` 直接报错（线上没有训练窗）；
6. **变体名可辨认**：`variant_label` 带 `-screen`，且 `screen` 不参与网格展开。

不依赖真实行情：全部用空 `bench_frames` 走**失败路径**（正常路径已在 `research/` 探针里
用 smallFreeCapLiq 真实数据跑过「截断重算反证」）。
"""
import os
import sys

_W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_W, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

from timings.s5_composite import pool_screen as PS  # noqa: E402
from timings.s5_composite import variants as V  # noqa: E402
from timings.s5_composite.signals import CompositeTiming  # noqa: E402
from types import SimpleNamespace  # noqa: E402

_PARAMS = {
    "screen": {"candidates": ["set:all"]},
    "norm_window": 252,
    "weight_scheme": "equal",
    "combine": "weighted_mean",
    "buckets": [{"lt": 0.30, "pos": 0.70}, {"pos": 1.0}],
    "default_pos": 1.0,
}


def _expect_exit(fn, *, contains: str) -> str:
    """执行 `fn`，要求抛 `SystemExit` 且消息含 `contains`；返回消息（便于断言更多关键词）。"""
    try:
        fn()
    except SystemExit as exc:
        msg = str(exc)
        assert contains in msg, f"报错文案缺 {contains!r}：{msg[:300]}"
        return msg
    raise AssertionError(f"应当报错（含 {contains!r}）但正常返回")


def _test_fold_fit_days():
    """截断长度 = max(执行周期, 各因子 predict_days)，且永远至少留 1 天。"""
    days = [f"2020{i:04d}" for i in range(1, 101)]
    insts = [SimpleNamespace(predict_days=5), SimpleNamespace(predict_days=60)]
    keep, h = PS.fold_fit_days(days, insts, 20)
    assert h == 60, h
    assert len(keep) == 40 and keep[-1] == days[39], (len(keep), keep[-1])
    # 只有执行周期时按执行周期截
    keep2, h2 = PS.fold_fit_days(days, [], 20)
    assert h2 == 20 and len(keep2) == 80, (h2, len(keep2))
    # 训练窗比截断长度还短 → 至少保 1 天（不返回空序列）
    keep3, _ = PS.fold_fit_days(days[:3], insts, 20)
    assert len(keep3) == 1, keep3


def _test_must_bind_train_window():
    """`learn_span=None` 必须失败（全区间筛 = 前视，没有兜底开关）。"""
    frames = pd.DataFrame({"close": [1.0, 1.1, 1.2]}, index=["20200101", "20200102", "20200103"])
    msg = _expect_exit(
        lambda: PS.freeze_composite(_PARAMS, list(frames.index), frames, {}, "smallFreeCapLiq", None),
        contains="必须绑定**训练窗**")
    assert "前视" in msg


def _test_param_validation():
    """screen 的键集 / 窗口一致性 / 互斥关系都要当场报错。"""
    frames = pd.DataFrame({"close": [1.0] * 5},
                          index=[f"2020010{i}" for i in range(1, 6)])
    days = list(frames.index)

    _expect_exit(lambda: PS.freeze_composite({**_PARAMS, "screen": {"candidates": ["set:all"],
                                                                   "threshold": 0.05}},
                                             days, frames, {}, "smallFreeCapLiq", ("20200101", "20200105")),
                 contains="未知键")

    _expect_exit(lambda: PS.freeze_composite({**_PARAMS, "screen": {"candidates": []}},
                                             days, frames, {}, "smallFreeCapLiq", ("20200101", "20200105")),
                 contains="candidates 必须是非空列表")

    _expect_exit(lambda: PS.freeze_composite({**_PARAMS, "screen": {"candidates": ["set:all"],
                                                                   "norm_window": 120}},
                                             days, frames, {}, "smallFreeCapLiq", ("20200101", "20200105")),
                 contains="必须用同一个分位窗口")

    _expect_exit(lambda: PS.freeze_composite({**_PARAMS, "factors": [{"factor": "vol"}]},
                                             days, frames, {}, "smallFreeCapLiq", ("20200101", "20200105")),
                 contains="互斥")

    _expect_exit(lambda: PS.freeze_composite({**_PARAMS, "weight_scheme": "max_icir"},
                                             days, frames, {}, "smallFreeCapLiq", ("20200101", "20200105")),
                 contains="只能是 equal / fixed")


def _test_composite_signal_contract():
    """构造期放行（配置校验要能过）、求值期报错（未冻结不可执行）、权重只允许等权。"""
    sig = CompositeTiming(factors=None, norm_window=252,
                          buckets=[{"lt": 0.30, "pos": 0.70}, {"pos": 1.0}],
                          default_pos=1.0, weight_scheme="equal",
                          screen={"candidates": ["set:all"], "norm_window": 252})
    assert "因子池未冻结" in sig.describe()
    assert sig.factors == []
    ctx = SimpleNamespace(trade_days=["20200101"])
    _expect_exit(lambda: sig.score_series(ctx), contains="未冻结")

    # screen + max_icir：构造期就拒（用户口径 = 只等权）
    _expect_exit(lambda: CompositeTiming(factors=None, norm_window=252,
                                         buckets=[{"pos": 1.0}], default_pos=1.0,
                                         weight_scheme="max_icir",
                                         screen={"candidates": ["set:all"]}),
                 contains="只能是 equal")

    # screen + factors：互斥
    _expect_exit(lambda: CompositeTiming(factors=[{"factor": "vol",
                                                   "factor_params": {"window": 20}}],
                                         norm_window=252, buckets=[{"pos": 1.0}],
                                         default_pos=1.0, weight_scheme="equal",
                                         screen={"candidates": ["set:all"]}),
                 contains="互斥")


def _test_variant_contract():
    """变体名必须能区分「池筛出来的」与「手写清单」；screen 不参与网格展开。"""
    assert V.variant_label("composite", _PARAMS) == "composite:equal-screen"
    assert "screen" in V.NO_GRID_KEYS
    variants = V.expand_timings([{"enabled": True, "signal": "composite",
                                  "params": dict(_PARAMS)}])
    assert len(variants) == 1, variants
    assert variants[0]["label"] == "composite:equal-screen"
    assert variants[0]["params"]["screen"]["candidates"] == ["set:all"]


def _self_test() -> None:
    _test_fold_fit_days()
    _test_must_bind_train_window()
    _test_param_validation()
    _test_composite_signal_contract()
    _test_variant_contract()
    print("[timings.screen_freeze] ✓ self-test 通过"
          "（截断 / 必须绑训练窗 / 参数校验 / 只等权 / 未冻结不可求值 / 变体名）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
