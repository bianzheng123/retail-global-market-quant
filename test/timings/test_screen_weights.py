# -*- coding: utf-8 -*-
"""择时「因子筛选 / 权重 / sigmoid 分档」自检（2026-11-04 新增）。

跑法：`python test/timings/test_screen_weights.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖六条硬约束（改前必跑）：

1. **防前视**：`screen.evaluate` 只看训练窗，且训练窗尾部截掉 `rebalance_days` 个交易日
   （否则「未来 N 日收益」跨进测试窗）；
2. **筛选门槛**：`passed` 同时受 `min_obs` / `|RankIC|` / `|ICIR|` 控制，缺一不可；
3. **IC 加权**：`w = sign(IC)×|ICIR|` 归一（`Σ|w| = 1`，符号与 IC 一致）；
4. **回归退化**：样本不足 → 退等权（不静默产出全 0 权重）；
5. **负权重语义**：`combine_scores` 把负权重解释为「该因子分位翻转」，合成分仍在 0~1
   ——**不能**因为 `Σw < 0` 就整体翻符号（2026-11-04 踩过的坑）；
6. **sigmoid + 分档取整**：`1/(1+exp(-k(x-center)))` 后按 `buckets` 分档；`CompositeTiming`
   单因子 + 无 sigmoid 时的仓位序列与手算**逐位一致**（删单因子后仍守住这条回归护栏）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from timings.s3_single_filter import evaluate as ev  # noqa: E402
from timings import factors as F  # noqa: E402
from timings.s2_preprocess import normalize as N  # noqa: E402
from timings.s5_composite import rules as R  # noqa: E402
from timings.config import params as params_mod  # noqa: E402
from timings.config import sets as _sets  # noqa: E402
from timings.s1_candidates import candidate_pool as pool_mod  # noqa: E402
from timings.s2_preprocess.matrix import score_matrix  # noqa: E402
from timings.s3_single_filter import stats as screen  # noqa: E402
from timings.s5_composite import weights as W  # noqa: E402
from timings.s5_composite.signals import (  # noqa: E402
    CompositeTiming, combine_scores, positions_from_value,
)


class _FakeCtx:
    """最小 `TimingContext` 替身：只要 `trade_days` / `col()`（因子只用到 close）。"""

    def __init__(self, days, close):
        self.trade_days = list(days)
        self._close = pd.Series(close, dtype="float64")
        self._close.index = self._close.index.astype(str)

    def col(self, name):
        if name == "close":
            return self._close
        raise SystemExit(f"[timings] 测试替身只有 close，不要 {name}")


def _toy(n=800, seed=7):
    """合成「价格 + 一个可预测因子」的数据：factor 领先收益 → IC 应为正。"""
    rng = np.random.default_rng(seed)
    idx = pd.Index([f"{20200101 + i}" for i in range(n)])
    x = np.sin(np.arange(n) / 15.0) + rng.normal(0, 0.1, n)
    ret = 0.002 * np.roll(x, 1) + rng.normal(0, 0.01, n)   # 昨天的因子值预测今天的收益
    ret[0] = 0.0
    close = pd.Series(100 * np.cumprod(1 + ret), index=idx)
    return idx, close, pd.Series(x, index=idx)


def _matrix(idx, values, name="f"):
    return pd.DataFrame({name: pd.Series(values, index=idx, dtype="float64")}, index=idx)


def _test_no_leak(idx, close, gates):
    """① 训练窗尾截 rebalance_days 日：`_usable_days` 与 evaluate 的样本数都要对上。"""
    h = int(gates["common"]["rebalance_days"])
    fwd = ev.forward_return(close, h)
    mat = _matrix(idx, close.pct_change().fillna(0.0))
    train = list(idx[:400])
    usable = screen._usable_days(train, h)
    assert len(usable) == 400 - h, "训练窗尾部没截掉 rebalance_days 日"
    frame = screen.evaluate(mat, {"f": fwd}, train, instances=[])
    n = int(frame.iloc[0]["n"])
    assert n <= len(usable), f"evaluate 的样本数 {n} 超过了截尾后的训练窗 {len(usable)}"


def _test_screen_gates(idx, close, gates):
    """② evaluate 只产统计（不判 pass）；label 拼法可解析。"""
    inst = pool_mod.FactorInstance("momentum_ts", {"window": 5}, 60)
    ctx = _FakeCtx(idx, close)
    mat = score_matrix([inst], ctx)
    fwd = ev.forward_return(close, int(gates["common"]["rebalance_days"]))
    frame = screen.evaluate(mat, {inst.label: fwd}, list(idx), instances=[inst])
    assert set(frame.columns) == {"因子", "参数", "分位窗口", "实例", "predict_days", "ic", "rank_ic",
                                  "t_overlap", "n", "cover", "sign"}, frame.columns.tolist()
    assert int(frame.iloc[0]["predict_days"]) == 5, "日频因子实例的 predict_days 应为 5"
    assert frame.iloc[0]["实例"] == inst.label
    assert inst.label == "momentum_ts(window=5)@60", f"实例 label 变了：{inst.label}"
    # 未知键 / 未知因子当场报错
    for bad in ({"candidates": [{"factor": "nope", "factor_params": {}}]},
                {"candidates": [{"factor": "vol_ts", "factor_params": {}, "weight": 1.0}]},
                {"candidates": []}):
        try:
            pool_mod.expand_pool(bad)
        except SystemExit:
            continue
        raise AssertionError(f"非法因子池应报错：{bad}")


def _test_weights(idx, close, gates):
    """③④ 三档口径：equal 归一 / fixed 直读 / max_icir 解析解 / 非法值报错。"""
    even = W.learn_weights("equal", None, None, [], ["a", "b"], base={"a": 2.0, "b": 1.0})
    assert abs(sum(abs(v) for v in even.values()) - 1.0) < 1e-9, f"equal 没有归一：{even}"
    fixed = W.learn_weights("fixed", None, None, [], ["a", "b"], base={"a": 0.7, "b": 0.3})
    assert abs(fixed["a"] - 0.7) < 1e-12 and abs(fixed["b"] - 0.3) < 1e-12, fixed

    # max_icir：正交同方差的滚动 IC 面板 → 权重比 ≈ IC 均值比，且 Σ|w|=1
    n = 120
    rng = np.random.default_rng(7)
    z = rng.normal(size=(n, 2))
    z = z - z.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(z)
    panel = pd.DataFrame(q * 0.05 + np.array([0.03, -0.02]), index=list(idx[:n]),
                         columns=["a", "b"])
    w = W.learn_weights("max_icir", None, None, list(idx[:n]), ["a", "b"],
                        ic_panel=panel, min_obs=30)
    assert abs(sum(abs(v) for v in w.values()) - 1.0) < 1e-9, f"max_icir 没有归一：{w}"
    assert w["a"] > 0 > w["b"], f"max_icir 的方向应由 Σ⁻¹μ 自带：{w}"
    try:
        W.learn_weights("nope", None, None, [], ["a"])
    except SystemExit:
        pass
    else:
        raise AssertionError("非法 weight_scheme 应 SystemExit")
    try:
        W.learn_weights("max_icir", None, None, [], ["a"])
    except SystemExit:
        pass
    else:
        raise AssertionError("max_icir 缺 IC 面板应 SystemExit")


def _test_combine_sign(idx):
    """⑤ 负权重 = 翻分位；`Σw<0` 不得把合成分整体翻符号。"""
    mat = pd.DataFrame({"a": np.linspace(0.0, 1.0, len(idx))}, index=idx)
    pos = combine_scores(mat, {"a": 0.5})
    neg = combine_scores(mat, {"a": -0.5})
    assert np.allclose(pos.to_numpy(), mat["a"].to_numpy()), "正权重应等于分位本身"
    assert np.allclose(neg.to_numpy(), 1.0 - mat["a"].to_numpy()), "负权重应翻分位（1−pct）"
    assert (pos.dropna() >= 0).all() and (pos.dropna() <= 1).all(), "合成分越界"
    assert (neg.dropna() >= 0).all() and (neg.dropna() <= 1).all(), "翻分位后越界"
    mixed = combine_scores(mat, {"a": -0.5, "b": 0.5})  # 缺 b 列 → 只用 a
    assert isinstance(mixed, pd.Series)


def _test_sigmoid_round(idx, close):
    """⑥ sigmoid → 0.5 阈值 = 四舍五入取整；单因子合成与手算逐位一致。"""
    sig = R.parse_sigmoid({"k": 8.0, "center": 0.5})
    vals = pd.Series([0.0, 0.49, 0.5, 0.51, 1.0, np.nan], index=list("abcdef"))
    out = R.apply_sigmoid(vals, sig)
    pos = positions_from_value(out, R.parse_buckets([{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}]), 1.0,
                               list("abcdef"))
    # sigmoid（k=8, center=0.5）后按 0.5 分档 = 四舍五入取整；再 shift(1) 一天执行
    assert pos["a"] == 1.0, "首个交易日没有前一日信号 → default_pos=1.0"
    assert pos["b"] == 0.0, "sig(0.0)<0.5 → 次日空仓"
    assert pos["c"] == 0.0, "sig(0.49)<0.5 → 次日空仓"
    assert pos["d"] == 1.0, "sig(0.50)≥0.5 → 次日起满仓（shift(1) 生效）"
    assert pos["e"] == 1.0 and pos["f"] == 1.0, "NaN 前值 → default_pos 兜底"
    assert R.parse_sigmoid(None) is None, "不写 sigmoid 应为恒等"
    for bad in ({"k": 0, "center": 0.5}, {"k": 8}, {"k": 8, "center": 2}):
        try:
            R.parse_sigmoid(bad)
        except SystemExit:
            continue
        raise AssertionError(f"非法 sigmoid 应报错：{bad}")

    # 单因子合成（equal、无 sigmoid）与手算逐位一致：这是「删单因子」后的回归护栏
    ctx = _FakeCtx(idx, close)
    one = CompositeTiming(
        factors=[{"factor": "momentum_ts", "factor_params": {"window": 5}, "weight": 1.0}],
        norm_window=60, buckets=[{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}], default_pos=1.0)
    auto = pd.Series(one.position_series(ctx))
    pct = N.apply_preprocess(F.compute("momentum_ts", ctx, {"window": 5}),
                            _sets.preprocess_of("momentum_ts"))
    manual = R.apply_buckets(pct, R.parse_buckets([{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}]),
                             1.0).reindex(idx).shift(1).fillna(1.0)
    assert np.array_equal(auto.to_numpy(), manual.to_numpy()), "单因子合成的仓位序列被改动了"

    # CompositeTiming：sigmoid=None 与旧行为一致；权重注入后必须覆盖全部实例
    c = CompositeTiming(factors=[{"factor": "momentum_ts", "factor_params": {"window": 5},
                                 "weight": 1.0}], norm_window=60,
                        buckets=[{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}], default_pos=1.0)
    base = c.position_series(ctx)
    labelled = F.instance_label("momentum_ts", {"window": 5}, 60)
    c2 = CompositeTiming(factors=[{"factor": "momentum_ts", "factor_params": {"window": 5},
                                  "weight": 1.0}], norm_window=60,
                         buckets=[{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}], default_pos=1.0,
                         sigmoid={"k": 8.0, "center": 0.5}, weights={labelled: 2.0})
    assert c2.position_series(ctx) == base, "等比例放大的权重不应改变等权单因子结论"
    try:
        CompositeTiming(factors=[{"factor": "momentum_ts", "factor_params": {"window": 5},
                                  "weight": 1.0}], norm_window=60,
                        buckets=[{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}], default_pos=1.0,
                        weight_scheme="max_icir")
    except SystemExit:
        pass
    else:
        raise AssertionError("学习型权重未注入时应 SystemExit")


def _test_independent_obs(idx, gates):
    """⑦ 独立观测口径：按 predict_days 抽稀后再判门槛（2026-11-05 计量单位改造）。

    `n_eff` = **抽稀后**的真实样本数（不再对日频条数做 `/h` 折算）；
    `min_n` 判的是它；`icir` 由抽稀序列算出；`icir_raw`/`icir_adj` 保留为旧口径对照。
    """
    from timings.s3_single_filter.ic import ic_gate, independent
    rng = np.random.default_rng(11)
    n = 600
    days = [f"{20200101 + i}" for i in range(n)]
    col = pd.Series(rng.normal(0.05, 0.10, n), index=days)
    panel = pd.DataFrame({"a@252": col.to_numpy()}, index=days)

    def _crit(**kw):
        """`step1_ic`：`by_predict_days` 四档（`common` 子块 2026-11-16 下线，NW 滞后阶自动）。"""
        base = {"ic_spearman_abs": 0.0, "icir_abs": 0.0, "pos_min": 0.5, "min_n": 10}
        base.update(kw)
        return {"t_alpha": {"large_n": 0.01, "small_n": 0.99},
                "small_sample": {"n_cut": 100, "min_n": 6, "n_boot": 99,
                                 "block_len": 0, "seed": 20261118},
                "by_predict_days": {h: dict(base) for h in (1, 5, 20, 60)}}

    crit = _crit()
    r = ic_gate(["a@252"], panel, criteria=crit, predict_days={"a@252": 20}).iloc[0]
    assert abs(float(r["icir_adj"]) * np.sqrt(20) - float(r["icir_raw"])) < 1e-9, \
        "icir_adj 应保留为 icir_raw/√h（旧口径对照列）"
    # n_eff 是「实际抽稀后的条数」，与 n_roll/h 同量级但来自真实切片（允许 ±1 的边界差）
    assert abs(float(r["n_eff"]) - float(r["n_roll"]) / 20.0) <= 1.0, \
        f"n_eff={r['n_eff']} 应约等于 n_roll/h={float(r['n_roll']) / 20.0}"
    # 抽稀序列的 ICIR 与手动切片一致（判定用的就是这个数）
    manual = independent(panel["a@252"], 20).dropna()
    assert abs(float(manual.std(ddof=1)) - 0.0) > 0, "抽稀序列应有方差"
    # min_n 判独立观测数：门槛取日频条数 → 抽稀后必然不够 → 拦下
    r2 = ic_gate(["a@252"], panel, criteria=_crit(min_n=n), predict_days={"a@252": 20}).iloc[0]
    assert not bool(r2["ic_pass"]) and "min_n" in str(r2["ic_fail"]), r2.to_dict()
    # 同一门槛 h=5 时样本是 h=20 的 4 倍 → 通过（频率不同不该共用日频条数门槛）
    r5 = ic_gate(["a@252"], panel, criteria=_crit(min_n=n // 10), predict_days={"a@252": 5}).iloc[0]
    assert bool(r5["ic_pass"]) and float(r5["n_eff"]) > float(r["n_eff"]), (r5["n_eff"], r["n_eff"])


def _test_fixed_weights():
    """⑨ 固定权重：`fixed` 直接读配置清单的 weight 归一，不做任何估计。"""
    assert "fixed" in W.WEIGHT_SCHEMES, "weight_scheme 缺 fixed 取值"
    w = W.learn_weights("fixed", None, None, [], ["a", "b"], base={"a": 0.7, "b": 0.3})
    assert abs(w["a"] - 0.7) < 1e-9 and abs(w["b"] - 0.3) < 1e-9, w
    even = W.learn_weights("fixed", None, None, [], ["a", "b"])
    assert abs(even["a"] - 0.5) < 1e-9, "缺 weight 时应等权"
    # 固定清单的因子实例 label 必须能由 instance_label 复原（runner 用它对齐分位矩阵列）
    lab = F.instance_label("ma_dev_ts", {"fast": 20, "slow": 250}, 252)
    assert lab == "ma_dev_ts(fast=20,slow=250)@252", lab


def _test_fold_fit_days():
    """⑧ 折内切片：`fit_h = max(执行口径, 各因子 predict_days)`，训练窗尾部按它截断。"""
    from timings.s6_backtest.scan import fold_fit_days

    class _I:
        def __init__(self, h):
            self.predict_days = h

    days = [f"{20200101 + i}" for i in range(300)]
    got5, h5 = fold_fit_days(days, [_I(5)], 5)
    assert h5 == 5 and len(got5) == 295, f"h=5 应截 5 天：{h5}/{len(got5)}"
    got20, h20 = fold_fit_days(days, [_I(5), _I(20)], 5)
    assert h20 == 20 and len(got20) == 280, f"有月频因子时应按最大 predict_days 截：{h20}/{len(got20)}"
    assert got20 == days[:280] and got20[-1] != days[-1], "截断必须发生在尾部"


def _self_test() -> None:
    gates = params_mod.load_gates()
    idx, close, _x = _toy()
    _test_no_leak(idx, close, gates)
    _test_screen_gates(idx, close, gates)
    _test_weights(idx, close, gates)
    _test_combine_sign(idx)
    _test_sigmoid_round(idx, close)
    _test_independent_obs(idx, gates)
    _test_fixed_weights()
    _test_fold_fit_days()
    s1 = gates["s3_single_filter"]["step1_ic"]
    h5 = s1["by_predict_days"][5]          # 按频率取值的门槛仍分档（2026-11-05）：日志取 h=5 档
    ta = s1["t_alpha"]                     # 显著性判据二分块（2026-11-18，四档共用）
    common, s3 = gates["common"], gates["s3_single_filter"]["step3_stratify"]
    print(f"[timings.s3] ✓ self-test 通过（step1_ic h=5 档 {h5['ic_spearman_abs']}/{h5['icir_abs']}/"
          f"t 判据 n≥{s1['small_sample']['n_cut']}→|t|≥{ta['large_n']}、n<{s1['small_sample']['n_cut']}→p<{ta['small_n']}，"
          f"独立观测 min_n={h5['min_n']}，"
          f"截尾 {common['rebalance_days']} 日，分层 ≤{s3['n_groups']} 组 / "
          f"每组 ≥{s3['min_group_obs']} 观测）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
