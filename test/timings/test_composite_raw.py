# -*- coding: utf-8 -*-
"""`CompositeTiming` 的 `norm` 通道自检 —— pct（缺省）逐位不变 / raw 跳过分位。

跑法：`python test/timings/test_composite_raw.py`（合成数据：不读盘、不需要 GPU）

## 为什么有这个文件

2026-11-06 给 `composite` 的因子清单加了 `norm` 子键：`pct`（缺省，滚动分位）与
`raw`（因子原值）。它是「绝对阈值择时」能生效的唯一通道——`ma_abs` / `vol_abs` 这类
0/1 规则因子如果还被 `rolling_pct` 换成分位，就又变回相对尺度，2015 那种 25 天 −50%
的急跌照样躲不开。四条契约必须锁死：

1. **`pct` 路径逐位不变**（存量配置的数值不许漂）；
2. **`raw` 真的跳过分位**（合成值直接是 0/0.5/1，不是分位）；
3. **`raw` + 负权重直接报错**（`combine_scores` 对负权重做 `1−pct`，0/1 会被翻反）；
4. **`raw` 取值必须落在 [0,1]**（连续因子误用 raw 会静默扭曲 buckets 阈值）。
"""
import os
import sys

import numpy as np
import pandas as pd

# 本文件在 test/timings/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import timings.s5_composite.signals as S  # noqa: E402
import timings.factors as F  # noqa: E402
from timings import TimingContext  # noqa: E402
from timings.config import sets as _sets  # noqa: E402
from timings.s2_preprocess import normalize  # noqa: E402
from timings.s5_composite.signals import build_signal, combine_scores  # noqa: E402

N_DAYS = 420
_rng = np.random.default_rng(20261106)
_days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2018-01-01", periods=N_DAYS)]
_close = pd.Series(100.0 * np.exp(np.cumsum(_rng.normal(0.0, 0.013, N_DAYS))), index=_days)
CTX = TimingContext(_days, bench_frames=pd.DataFrame({"close": _close}))

_BUCKETS_BIN = [{"lt": 0.75, "pos": 0.0}, {"pos": 1.0}]
_BUCKETS_TRI = [{"lt": 0.5, "pos": 0.0}, {"lt": 0.99, "pos": 0.5}, {"pos": 1.0}]


def _base(**kw) -> dict:
    p = dict(combine="weighted_mean", weight_scheme="equal", norm_window=126,
             default_pos=1.0, buckets=_BUCKETS_BIN,
             factors=[{"factor": "ma_abs", "factor_params": {"window": 60, "band": 0.0},
                       "weight": 1.0, "norm": "raw"},
                      {"factor": "vol_abs", "factor_params": {"window": 20, "cap": 0.40},
                       "weight": 1.0, "norm": "raw"}])
    p.update(kw)
    return p


def check_pct_unchanged(errs: list) -> None:
    """不带 `norm` 的配置必须与「手工 rolling_pct + combine_scores」逐位相同。"""
    factors = [{"factor": "vol_ts", "factor_params": {"window": 20}, "weight": -1.0},
               {"factor": "momentum_ts", "factor_params": {"window": 20}, "weight": 1.0}]
    sig = build_signal("composite", _base(factors=factors))
    got = sig.score_series(CTX)

    cols, weights = {}, {}
    for i, item in enumerate(factors):
        spec = F.get_factor(item["factor"])
        raw = F.compute(item["factor"], CTX, F.check_params(spec, item["factor_params"]))
        # 分位口径的真身已下沉到因子声明（`timing.preprocess.norm`），不再读全局 norm_window
        cols[f"f{i}"] = normalize.apply_preprocess(raw, _sets.preprocess_of(spec.name))
        weights[f"f{i}"] = item["weight"]
    want = combine_scores(pd.DataFrame(cols, index=pd.Index(_days)), weights)
    want = want.reindex(got.index)
    if not np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True):
        errs.append("pct 路径与手工分位合成不一致（存量配置数值漂移）")


def check_raw_skips_pct(errs: list, tri: bool = False) -> pd.Series:
    """`raw` 因子的合成值只能是 0 / 0.5 / 1，且等于「两个 0/1 因子的均值」。"""
    buckets = _BUCKETS_TRI if tri else _BUCKETS_BIN
    sig = build_signal("composite", _base(buckets=buckets))
    score = sig.score_series(CTX)
    vals = set(np.round(score.dropna().unique(), 6))
    if not vals <= {0.0, 0.5, 1.0}:
        errs.append(f"raw 通道没跳过分位：合成值出现 {sorted(vals)[:6]}")

    a = F.compute("ma_abs", CTX, F.check_params(F.get_factor("ma_abs"),
                                                {"window": 60, "band": 0.0}))
    b = F.compute("vol_abs", CTX, F.check_params(F.get_factor("vol_abs"),
                                                 {"window": 20, "cap": 0.40}))
    # `combine_scores` 的既有口径：**当日缺数据的因子不参与加权**（按可用权重归一），
    # 所以预热期只有一个因子有效时，合成值 = 该因子原值（不是 NaN、也不是 (a+b)/2）。
    mat = pd.DataFrame({"a": pd.Series(a, dtype="float64").reindex(_days),
                        "b": pd.Series(b, dtype="float64").reindex(_days)})
    want = mat.mean(axis=1, skipna=True)
    if not np.allclose(score.to_numpy(), want.to_numpy(), equal_nan=True):
        errs.append("raw 合成值 ≠ 两个 0/1 因子按可用样本的等权均值")

    pos = pd.Series(sig.position_series(CTX))
    if tri:
        allowed = {0.0, 0.5, 1.0}
    else:
        allowed = {0.0, 1.0}
    extra = set(np.round(pos.dropna().unique(), 6)) - allowed
    if extra:
        errs.append(f"分档后出现意外仓位 {sorted(extra)}（buckets={'三档' if tri else '二值'}）")
    return pos


def check_and_semantics(errs: list) -> None:
    """二值档 `<0.75→0` 等价于「两条规则同时满足才满仓」（AND）。"""
    pos = check_raw_skips_pct(errs)
    a = pd.Series(F.compute("ma_abs", CTX, F.check_params(F.get_factor("ma_abs"),
                                                          {"window": 60, "band": 0.0})),
                  dtype="float64")
    b = pd.Series(F.compute("vol_abs", CTX, F.check_params(F.get_factor("vol_abs"),
                                                           {"window": 20, "cap": 0.40})),
                  dtype="float64")
    # 只在**两个因子同时有值**的日子比较（其余日子按既有口径只有一个因子参与加权）
    both = a.notna() & b.notna()
    # 口径同 `positions_from_value`：**先**把缺值填 default_pos，**再** shift(1)
    raw_and = ((a == 1.0) & (b == 1.0)).astype("float64").where(both, 1.0)
    and_pos = raw_and.shift(1).fillna(1.0)
    px = pos.reindex(and_pos.index)[both]
    bad = int((px != and_pos[both]).sum())
    if bad:
        errs.append(f"二值档 AND 语义不对：{bad} 天仓位与「两规则同时满足」不一致"
                    f"（样本 {int(both.sum())} 天）")


def check_raw_negative_weight(errs: list) -> None:
    """`raw` + 负权重必须当场报错（否则 0/1 被 1−pct 翻反）。"""
    bad = _base(factors=[{"factor": "ma_abs", "factor_params": {"window": 60, "band": 0.0},
                          "weight": -1.0, "norm": "raw"}])
    try:
        build_signal("composite", bad)
    except SystemExit:
        return
    errs.append("raw + 负权重没有报错")


def check_raw_value_range(errs: list) -> None:
    """`raw` 因子取值超出 [0,1] 必须报错（连续因子误用 raw）。"""
    orig = S._factors.compute
    try:
        S._factors.compute = lambda name, ctx, params: pd.Series(1.5, index=pd.Index(_days))
        sig = build_signal("composite", _base(factors=[
            {"factor": "ma_abs", "factor_params": {"window": 60, "band": 0.0},
             "weight": 1.0, "norm": "raw"}]))
        sig.score_series(CTX)
    except SystemExit:
        return
    finally:
        S._factors.compute = orig
    errs.append("raw 因子越界没有报错")


def check_invalid_norm(errs: list) -> None:
    """未知 `norm` 取值必须报错。"""
    try:
        build_signal("composite", _base(factors=[
            {"factor": "ma_abs", "factor_params": {"window": 60, "band": 0.0},
             "weight": 1.0, "norm": "zscore"}]))
    except SystemExit:
        return
    errs.append("未知 norm 没有报错")


def main() -> int:
    errs: list = []
    check_pct_unchanged(errs)
    check_and_semantics(errs)
    check_raw_skips_pct(errs, tri=True)
    check_raw_negative_weight(errs)
    check_raw_value_range(errs)
    check_invalid_norm(errs)
    if errs:
        for e in errs:
            print(f"  ✗ {e}")
        print(f"[timings.composite.raw] ✗ {len(errs)} 项失败")
        return 1
    print("[timings.composite.raw] ✓ 6 项全部通过"
          "（pct 逐位不变 / raw 跳过分位 / AND 语义 / 负权重报错 / 越界报错 / 非法 norm 报错）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
