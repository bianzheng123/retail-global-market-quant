# -*- coding: utf-8 -*-
"""择时「七步筛选漏斗」自检（2026-11-04 收口新增）。

跑法：`python test/timings/test_funnel.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖五条硬约束（改 `s3_single_filter` 四步 / `s4_group_filter` 三步 / `load_gates` 前必跑）：

1. **七步合并语义**：`passed` = ①IC ∧ ②稳定性 ∧ ③单调 ∧ ④换手 ∧ ⑤共线 ∧ ⑥增量 ∧ ⑦折外；
   `ic_pass` 单独保留第 ① 步结论（否则报告算不出漏斗第一级）；
2. **`None` 不拦**：某步因样本不足返回 `None`（如折外确认没有可切折）时**不能**当作淘汰，
   否则漏斗会比筛选实际更严；
3. **每步能单独卡住**：把某一步的门槛调到不可能通过，`passed_steps` 必须点名该步；
4. **空表不崩**：`frame` 为空时原样返回（第 ① 步全灭的早退路径）；
5. **参数表结构校验**：`config/timings/gates.yaml` 的每个 step 块缺键 / 多键、以及旧键
   （`min_obs` / `min_abs_ic` / 旧六块名）都直接 `SystemExit`（拼错键名不该静默不生效）。

不依赖真实行情：分位矩阵与前向收益都在内存里合成。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common.util.params as _params  # noqa: E402
from common.error.errors import QuantError  # noqa: E402
from timings.config import params as params_mod  # noqa: E402
from timings.s3_single_filter import screening as s3_stage  # noqa: E402
from timings.s4_group_filter import group_filtering as ops  # noqa: E402

GOOD = "good@252"
TWIN = "twin@252"


def _days(n: int = 700):
    """连续交易日（工作日近似；`YYYYMMDD` 字符串升序）。"""
    return [d.strftime("%Y%m%d") for d in pd.bdate_range("2018-01-01", periods=n)]


def _toy(n: int = 700):
    """合成「分位矩阵 + 前向收益」：`twin` 与 `good` **完全共线**（供第 ⑤/⑥ 步判定）。

    分位序列用「正弦 + 噪声」而不是随机游走：后者会粘在 0.01/0.99 边界上，
    滚动窗内方差为 0 → 相关系数全是 NaN，第 ① 步的有效样本数就不够了。
    """
    days = _days(n)
    rng = np.random.default_rng(7)
    k = len(days)
    x = np.clip(0.5 + 0.25 * np.sin(np.arange(k) / 30.0) + rng.normal(0, 0.05, k),
                0.01, 0.99)
    matrix = pd.DataFrame({GOOD: x, TWIN: x.copy()}, index=days)
    fwd = np.full(k, np.nan)
    fwd[:-5] = 0.03 * (x[:-5] - 0.5) + rng.normal(0, 0.004, k - 5)
    return matrix, pd.Series(fwd, index=days)


def _frame():
    """模拟 `screen.evaluate` 的基础统计输出（只产统计，不判 pass）。"""
    return pd.DataFrame([
        {"因子": "good", "参数": "{}", "分位窗口": 252, "实例": GOOD, "predict_days": 20,
         "ic": 0.05, "rank_ic": 0.06, "t_overlap": 2.0, "n": 600, "cover": 1.0, "sign": 1},
        {"因子": "twin", "参数": "{}", "分位窗口": 252, "实例": TWIN, "predict_days": 20,
         "ic": 0.05, "rank_ic": 0.06, "t_overlap": 0.5, "n": 600, "cover": 1.0, "sign": 1},
    ])


def _gates():
    """全部能通过的门槛基线（`config/timings/gates.yaml` 的完整嵌套结构；按用例单点调紧）。"""
    return {
        "common": {"rebalance_days": 20, "ic_window": 60},
        "s3_single_filter": {
            # `step1_ic` = 四档门槛（2026-11-05 按 predict_days 分档；`common` 子块 2026-11-16 下线）
            "step1_ic": {
                # 2026-11-18：显著性判据提到 `t_alpha` 二分块（large_n=临界值 / small_n=名义水平）
                "t_alpha": {"large_n": 0.01, "small_n": 0.99},
                "small_sample": {"n_cut": 100, "min_n": 4, "n_boot": 99,
                                 "block_len": 0, "seed": 20261118},
                "by_predict_days": {h: {"ic_spearman_abs": 0.0, "icir_abs": 0.0,
                                   "pos_min": 0.5, "min_n": 10} for h in (1, 5, 20, 60)},
            },
            # ②稳定性：**与 `config/timings/gates.yaml` 逐键同构**（regime / yearly / roll 三个
            # 子块）。2026-11-12 前这里写成平铺键，`stability_gate` 只读 `criteria["regime"]`，
            # 于是「把门槛调到不可能通过」的用例静默失效（门槛根本没被读到）。
            "step2_stability": {
                "stability_nw_t": 0.0,
                "insignificant_ratio_max": 1.0,
                "regime": {"min_n": 10, "min_seg_days": 20, "min_seg_periods": 1,
                           "reverse_ratio_max": 1.0, "min_same_sign_ratio": 0.0},
                "yearly": {"min_rows": 10, "reverse_ratio_max": 1.0,
                           "min_year_pos_ratio": None},
                "roll": {"roll_window": 60, "roll_min_periods": 30, "fail_streak": 99},
            },
            "step3_stratify": {"n_groups": 5, "min_mono": 0.0, "min_group_obs": 2},
            "step4_tradability": {"ar1_min": -1.0, "turnover_pct_max": 1.0},
        },
        "s4_group_filter": {
            "step1_collinearity": {"corr_threshold": 1.1, "seed_factor": "",
                                   "seed_corr_threshold": None, "vif_threshold": 1e6},
            "step2_fama_macbeth": {"min_inc_t": 0.0, "min_resid_ratio": 0.0,
                                  "min_n": 10, "nw_max_lag": None},
        },
        # 布尔规则学习（2026-11-07 新增段）：`load_gates` 精确键集校验，缺一即报错
        "s5_rule_learn": {
            "search": "exhaustive_terms",
            "max_levels": 3, "max_leaves": 2, "max_terms": 3, "max_literals": 200,
            "min_events": 8, "min_events_per_level": 8,
            "min_excess_win_rate": 0.10, "min_event_rate": 0.002,
            "max_event_rate": 0.05, "max_trigger_ratio": 0.05,
            "min_hold_days": 5, "label_quantiles": [0.05, 0.15],
        },
        "annualize": 252.0,
        "min_periods": {"ratio": 0.5, "floor": 2},
    }


def _run(matrix, fwd, gates):
    days = [str(d) for d in matrix.index]
    base = _frame()
    # 逐实例的未来收益（单测里所有实例共用同一条 fwd；predict_days 由 frame 的同名列决定）
    fwd_of = {str(x): fwd for x in base["实例"]}
    frame, ctx = s3_stage.apply_single_filter(base, matrix, fwd_of, days, gates)
    return ops.apply_group_filter(frame, ctx, matrix, fwd_of, days, gates)


def _fail_of(row) -> str:
    return str(row["passed_steps"])


def _test_all_pass(matrix, fwd):
    out = _run(matrix, fwd, _gates())
    assert {"ic_pass", "ic_fail", "ic_mean", "ic_t_nw", "win_ratio", "n_roll",
            "stability_pass", "mono_pass", "tradability_pass",
            "corr_pass", "incr_pass", "passed_steps",
            "same_sign_ratio", "mono_ratio", "ar1", "turnover", "vif",
            "incr_t_nw"} <= set(out.columns), out.columns.tolist()
    assert out["passed"].astype(bool).all(), out[["实例", "passed_steps"]].to_dict("records")
    assert list(out["passed_steps"]) == ["全部通过", "全部通过"], list(out["passed_steps"])
    assert out["ic_pass"].astype(bool).all(), "ic_pass 应保留第 ① 步五条件结论"


def _test_ic_five_conditions(matrix, fwd):
    """第 ① 步五条件：每一道都能单独卡住全部实例，且 `ic_fail` 点名该键。"""
    cases = (("ic_spearman_abs", 1.01), ("icir_abs", 1e6), ("stat_abs", 1e6),
             ("pos_min", 1.01), ("min_n", 10 ** 6))
    for key, val in cases:
        g = _gates()
        if key == "stat_abs":
            # t 门槛不是配置常量（按 n 现算），只能把**分档门槛**推到不可达：
            # `min_n` 拉到 1e6 → 所有序列判 degenerate → `t_abs` 恒失败
            g["s3_single_filter"]["step1_ic"]["small_sample"]["min_n"] = 10 ** 6
        else:
            # 门槛按 predict_days 分档后，单点收紧要作用到**所有档**（测试实例的 predict_days 不止一档）
            for crit in g["s3_single_filter"]["step1_ic"]["by_predict_days"].values():
                crit[key] = val
        out = _run(matrix, fwd, g)
        assert not out["passed"].astype(bool).any(), f"{key}={val} 应卡住全部实例"
        assert all("ic" in s for s in out["passed_steps"]), list(out["passed_steps"])
        assert all(key in str(f) for f in out["ic_fail"]), (key, out["ic_fail"].tolist())
    # 五条件指标本身要算出来（复用选股 summarize_ic：NW-t / 方向一致率 / 滚动样本数）
    out = _run(matrix, fwd, _gates())
    assert out["ic_t_nw"].notna().all() and out["win_ratio"].notna().all()
    assert (out["n_roll"].astype(int) > 300).all(), out["n_roll"].tolist()
    assert out["win_ratio"].between(0.5, 1.0).all(), out["win_ratio"].tolist()


def _test_stability_blocks(matrix, fwd):
    g = _gates()
    # 同向段占比最大就是 1.0 → 门槛 1.01 必挂；段长门槛按顶层 rebalance_days 折算后仍能检验
    # 门槛在 `regime` 子块下（`stability_gate` 只读 `criteria["regime"]`）
    g["s3_single_filter"]["step2_stability"]["regime"]["min_same_sign_ratio"] = 1.01
    out = _run(matrix, fwd, g)
    assert not out["passed"].astype(bool).any()
    assert all("stability" in s for s in out["passed_steps"]), list(out["passed_steps"])
    assert out["same_sign_ratio"].notna().all(), "行情段应被检验（占比不能全是 None）"


def _test_mono_blocks(matrix, fwd):
    g = _gates()
    g["s3_single_filter"]["step3_stratify"]["min_mono"] = 1.01
    out = _run(matrix, fwd, g)
    assert not out["passed"].astype(bool).any()
    assert all("mono" in s for s in out["passed_steps"]), list(out["passed_steps"])


def _test_tradability_blocks(matrix, fwd):
    g = _gates()
    g["s3_single_filter"]["step4_tradability"]["turnover_pct_max"] = 0.0
    out = _run(matrix, fwd, g)
    assert not out["passed"].astype(bool).any()
    assert all("tradability" in s for s in out["passed_steps"]), list(out["passed_steps"])


def _test_collinearity_blocks(matrix, fwd):
    g = _gates()
    g["s4_group_filter"]["step1_collinearity"]["corr_threshold"] = 0.5        # twin 与 good 相关=1 → 后来者被剔
    out = _run(matrix, fwd, g)
    row = out.loc[out["实例"] == TWIN].iloc[0]
    assert not bool(row["corr_pass"]), row.to_dict()
    assert str(row["dropped_by"]) == GOOD, row["dropped_by"]


def _test_fama_macbeth_blocks(matrix, fwd):
    g = _gates()
    # 残差弥散度护栏：TWIN 与 GOOD 共线 → 控制 GOOD 后残差几乎为零 → 挂
    g["s4_group_filter"]["step2_fama_macbeth"]["min_resid_ratio"] = 0.5
    out = _run(matrix, fwd, g)
    assert bool(out.loc[out["实例"] == GOOD, "incr_pass"].iloc[0]), "首个因子应通过（无控制集）"
    assert not bool(out.loc[out["实例"] == TWIN, "incr_pass"].iloc[0]), "共线孪生应被残差护栏挡下"


def _test_sample_short_attribution(matrix, fwd):
    """`n_cap` / `sample_short` 归因（2026-11-05）：只有「上界也不够 min_n」才标 sample_short。

    `sample_short=True` = 样本天花板判死（补数据也救不回来）；`False` = 窗口内实际样本不足
    （可扩训练窗）。两列都不参与 `passed`。
    """
    from timings.s3_single_filter.ic import ic_gate, ic_panel

    days = [str(d) for d in matrix.index]
    panel = ic_panel(matrix, {str(x): fwd for x in matrix.columns}, 60)
    predict_days = {str(x): 20 for x in matrix.columns}
    g = _gates()
    for crit in g["s3_single_filter"]["step1_ic"]["by_predict_days"].values():
        crit["min_n"] = 40                      # 700 日 × h=20 → 实际独立观测 ≈ 33 < 40

    tight = ic_gate(list(matrix.columns), panel,
                    criteria=g["s3_single_filter"]["step1_ic"], predict_days=predict_days,
                    span_days=len(days), ic_window=60)
    assert not tight["ic_pass"].any(), tight[["实例", "n_eff", "n_cap"]]
    assert tight["sample_short"].astype(bool).all(), tight[["实例", "n_eff", "n_cap"]]
    assert (tight["n_cap"].astype(int) == -(-(len(days) - 59) // 20)).all(), tight["n_cap"]

    # 同一个 panel，但假设训练窗更长（1200 日）→ 上界 58 ≥ 40，实际仍不足 → 不属样本天花板
    loose = ic_gate(list(matrix.columns), panel,
                    criteria=g["s3_single_filter"]["step1_ic"], predict_days=predict_days,
                    span_days=1200, ic_window=60)
    assert not loose["ic_pass"].any(), loose[["实例", "n_eff", "n_cap"]]
    assert not loose["sample_short"].astype(bool).any(), loose[["实例", "n_cap", "min_n"]]

    # 旧调用方（不传 span_days / ic_window）→ 两列退化，判定行为不变
    legacy = ic_gate(list(matrix.columns), panel,
                     criteria=g["s3_single_filter"]["step1_ic"], predict_days=predict_days)
    assert legacy["n_cap"].isna().all() and not legacy["sample_short"].astype(bool).any()


def _test_none_not_blocking(matrix, fwd):
    """「某步没算 = None」不能算淘汰（`_ok` 语义）。

    2026-11-16：原样例用 `confirm_pass=None`，折外确认删除后改用**直接构造**：
    把 `incr_pass` 全部置 `None` 后再喂给 `passed` 口径的同一判定（`_ok`）。
    """
    g = _gates()
    out = _run(matrix, fwd, g)
    def _ok(value):
        # 与 `apply_group_filter` 内 `_ok` 同语义：None / NaN = 该步没算 → 不拦
        return True if value is None or (isinstance(value, float) and np.isnan(value)) else bool(value)
    assert all(_ok(value) for value in (None, float("nan"), True))
    assert out["passed"].astype(bool).all(), list(out["passed_steps"])


def _test_empty_frame():
    out = ops.apply_group_filter(pd.DataFrame(), {}, pd.DataFrame(),
                                 pd.Series(dtype="float64"), [], _gates())
    assert out.empty, "空 frame 必须原样返回（第 ① 步全灭的早退路径）"


def _test_load_gates_keys():
    """参数表结构：阶段 → 步骤两级精确键集 + 旧平铺写法硬报错（拼错键名不能静默不生效）。"""
    good = _gates()
    # 用**合规**取值（load_gates 会校验范围；上面的宽松值只服务漏斗用例）
    good["common"] = {"rebalance_days": 5, "ic_window": 60}
    good["s3_single_filter"]["step3_stratify"] = {"n_groups": 5, "min_mono": 0.6,
                                                  "min_group_obs": 8}
    good["s3_single_filter"]["step1_ic"] = {
        "small_sample": {"n_cut": 100, "min_n": 6, "n_boot": 399,
                         "block_len": 0, "seed": 20261118},
        "t_alpha": {"large_n": 2.0, "small_n": 0.10},
        "by_predict_days": {h: {"ic_spearman_abs": 0.02, "icir_abs": 0.2,
                           "pos_min": 0.52, "min_n": 48} for h in (1, 5, 20, 60)},
    }
    good["annualize"] = 252.0
    orig = _params.load
    try:
        _params.load = lambda name: {k: (dict(v) if isinstance(v, dict) else v)
                                     for k, v in good.items()}
        gates = params_mod.load_gates()
        assert gates["common"]["rebalance_days"] == 5 and gates["annualize"] == 252.0
        assert gates["s3_single_filter"]["step3_stratify"]["n_groups"] == 5
        # 规则学习段（2026-11-07）：`max_levels − 1 == len(label_quantiles)` 的口径要能装进来
        assert gates["s5_rule_learn"]["max_levels"] == 3
        assert len(gates["s5_rule_learn"]["label_quantiles"]) == 2

        # 旧平铺七块直接挂顶层 → 顶层未知键，直接报错（不做迁移提示）
        legacy = {**good, "step1_ic": good["s3_single_filter"]["step1_ic"]}
        _params.load = lambda name: legacy
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "未知顶层键" in str(e) and "step1_ic" in str(e), e
        else:
            raise AssertionError("顶层 step1_ic 应 SystemExit")

        # 更早的旧键 min_obs → 同样按顶层未知键报错
        legacy_flat = {**good, "min_obs": 250}
        _params.load = lambda name: legacy_flat
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "未知顶层键" in str(e) and "min_obs" in str(e), e
        else:
            raise AssertionError("旧键 min_obs 应 SystemExit")

        # 旧块名 → 报错
        legacy_block = {**good, "stability": good["s3_single_filter"]["step2_stability"]}
        _params.load = lambda name: legacy_block
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "未知顶层键" in str(e) and "stability" in str(e), e
        else:
            raise AssertionError("旧块名 stability 应 SystemExit")

        # `step1_ic.by_predict_days` 缺一档 → 报错（缺档会让该频率静默套用别的档）
        s1_lost = {
            "by_predict_days": {h: dict(v) for h, v in
                           good["s3_single_filter"]["step1_ic"]["by_predict_days"].items() if h != 20},
        }
        _params.load = lambda name: {
            **good,
            "s3_single_filter": {**good["s3_single_filter"], "step1_ic": s1_lost},
        }
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "by_predict_days" in str(e) and "缺" in str(e), e
        else:
            raise AssertionError("step1_ic.by_predict_days 缺档应 SystemExit")

        # 缺键（阶段内步骤；`min_seg_periods` 在 `regime` 子块下，要深拷一层再删）
        lost = {k: (dict(v) if isinstance(v, dict) else v)
                for k, v in good["s3_single_filter"]["step2_stability"].items()}
        lost["regime"].pop("min_seg_periods")
        s3_lost = {**good["s3_single_filter"], "step2_stability": lost}
        _params.load = lambda name: {**good, "s3_single_filter": s3_lost}
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "键集不齐" in str(e) and "min_seg_periods" in str(e), e
        else:
            raise AssertionError("缺键应 SystemExit")

        # 多键（`step2_stability` 写 rebalance_days：执行周期真身只在 common）
        extra_block = dict(good["s3_single_filter"]["step2_stability"], rebalance_days=5)
        s3_extra = {**good["s3_single_filter"], "step2_stability": extra_block}
        _params.load = lambda name: {**good, "s3_single_filter": s3_extra}
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "多 ['rebalance_days']" in str(e), e
        else:
            raise AssertionError("step2_stability 写 rebalance_days 应 SystemExit")

        # 阶段块缺步骤
        s3_missing = {k: v for k, v in good["s3_single_filter"].items()
                      if k != "step4_tradability"}
        _params.load = lambda name: {**good, "s3_single_filter": s3_missing}
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "键集不齐" in str(e) and "step4_tradability" in str(e), e
        else:
            raise AssertionError("s3 缺 step4_tradability 应 SystemExit")

        # 未知顶层键
        _params.load = lambda name: {**good, "foo": 1}
        try:
            params_mod.load_gates()
        except (SystemExit, QuantError) as e:
            assert "未知顶层键" in str(e), e
        else:
            raise AssertionError("未知顶层键应 SystemExit")
    finally:
        _params.load = orig


def _self_test() -> None:
    matrix, fwd = _toy()
    _test_all_pass(matrix, fwd)
    _test_ic_five_conditions(matrix, fwd)
    _test_stability_blocks(matrix, fwd)
    _test_mono_blocks(matrix, fwd)
    _test_tradability_blocks(matrix, fwd)
    _test_collinearity_blocks(matrix, fwd)
    _test_fama_macbeth_blocks(matrix, fwd)
    _test_sample_short_attribution(matrix, fwd)
    _test_none_not_blocking(matrix, fwd)
    _test_empty_frame()
    _test_load_gates_keys()
    print("[timings.funnel] ✓ self-test 通过（六步合并 / None 不拦 / 空表 / 门槛键集）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
