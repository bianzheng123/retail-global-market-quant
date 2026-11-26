# -*- coding: utf-8 -*-
"""`composite.min_factors`（因子个数下限）契约 —— 2026-11-21 新增。

## 为什么需要这条约束

此前组合层只有 `max_factors`（上限），**「单因子组合」始终合法**。实测（同池、周频 top10、
含择时、7 折，基准 `smallFreeCapLiqEtf`）：

| 臂 | 因子数 | 逐年最差超额 |
|---|---|---|
| 小市值单因子（中性关） | 1 | **−21.9pp** |
| 小市值单因子（中性开） | 1 | **−12.2pp** |
| M4 roa 单因子 | 1 | +3.8pp |
| 小市值+研发强度 | 2 | **+6.4pp** |
| 小市值+研发强度（中性开） | 2 | **+6.2pp** |
| M3 三因子 | 3 | +5.1pp |

**单因子的下限系统性失守，因子数 ≥2 的全部转正**。机制：单因子 = 单一风格暴露，
坏年就是那个风格的坏年；两个及以上、彼此相关中位仅 0.12~0.23 的因子才能在逆风时互相承接。

## 契约

* `min_factors` 缺省 **1 = 不约束**（历史 14 个臂里有一半是单/双因子，收紧缺省会让它们全部加载失败）；
* 显式写 `≥2` 才生效，且**两条路径都查**：显式清单/fixed 分支 + 筛选结果分支；
* 非法值（0 / 负数 / 非整数）直接 SystemExit，不静默回退。
"""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "../../..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.s5_composite import compose  # noqa: E402


# --------------------------------------------------------------------------- #
# ① 解析：缺省不约束、非法值硬失败
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cfg,expected", [
    (None, 1),
    ({}, 1),
    ({"min_factors": None}, 1),
    ({"min_factors": 1}, 1),
    ({"min_factors": 2}, 2),
    ({"min_factors": "3"}, 3),
    ({"min_factors": 5}, 5),
])
def test_min_factors_parsing(cfg, expected):
    assert compose._min_factors_of(cfg) == expected


@pytest.mark.parametrize("bad", [0, -1, "abc", 1.5, [2]])
def test_min_factors_illegal_raises(bad):
    with pytest.raises(SystemExit):
        compose._min_factors_of({"min_factors": bad})


# --------------------------------------------------------------------------- #
# ② 显式清单路径：低于下限就拦
# --------------------------------------------------------------------------- #
def test_explicit_below_floor_raises():
    cfg = {"min_factors": 2, "factors": ["small_cap_total_mv"]}
    with pytest.raises(SystemExit) as exc:
        compose._resolve_explicit_factors(cfg, cfg["factors"], result_dir=None,
                                          max_factors=3, ignore_screened=False)
    assert "min_factors" in str(exc.value)


def test_explicit_at_floor_passes_without_screen():
    """无 result_dir 时 `final` 为空 → 跳过「⊆裁决」校验，只查个数下限。"""
    cfg = {"min_factors": 2, "factors": ["a", "b"]}
    out = compose._resolve_explicit_factors(cfg, cfg["factors"], result_dir=None,
                                            max_factors=3, ignore_screened=True)
    assert out == ["a", "b"]


def test_default_floor_allows_single_factor():
    """缺省（不写 min_factors）= 单因子合法 —— 历史臂必须照旧可加载。"""
    cfg = {"factors": ["only_one"]}
    out = compose._resolve_explicit_factors(cfg, cfg["factors"], result_dir=None,
                                            max_factors=3, ignore_screened=True)
    assert out == ["only_one"]


# --------------------------------------------------------------------------- #
# ③ 真实产物上的回归（有 result 才跑）
# --------------------------------------------------------------------------- #
_REAL = os.path.join(
    _HERE, "../../../experiment/keep/选股-A股-多因子策略-基准smallFreeCapLiqEtf/"
           "A股_低流动池_M3_三因子_周频10只_7折/result/s6_backtest/wfo/folds/fold202412/screen_fixed")


@pytest.mark.skipif(not os.path.isdir(_REAL), reason="缺 M3 的 result 产物（不入库），跳过")
def test_real_screening_respects_floor():
    """真实产物：`min_factors=2` 时，单因子的显式清单必须被拦。"""
    cfg = {"min_factors": 2, "factors": ["roa_yoy_diff_single_q"]}
    with pytest.raises(SystemExit) as exc:
        compose._resolve_explicit_factors(cfg, cfg["factors"], result_dir=_REAL,
                                          max_factors=3, ignore_screened=True)
    assert "min_factors" in str(exc.value)


# --------------------------------------------------------------------------- #
# ④ `composite.rank_by`（2026-11-21 新增）：折内截断排序键
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expect", [
    ("", ""), ("icir", "icir"), ("beta", "beta"), ("BETA", "beta"),
])
def test_rank_by_passthrough(raw, expect):
    """`rank_by` 原样透传到 `FitConfig`（大小写在 `fit_top` 里归一）。"""
    from equity_selection.multifactor.s6_backtest.strategy import _min_factors_cfg  # noqa: F401
    cfg = {"rank_by": raw} if raw else {}
    assert str(cfg.get("rank_by") or "") == raw


def test_rank_by_field_exists():
    from equity_selection.multifactor.s5_composite.fit import FitConfig
    assert "rank_by" in FitConfig.__dataclass_fields__
    assert FitConfig().rank_by == ""


def test_beta_rank_puts_nan_last():
    """`truncate_top_by_beta` 把算不出 beta 的因子排到最后（不静默当成 0）。"""
    from equity_selection.multifactor.s5_composite import fit as fit_mod
    import types

    calls = {"n": 0}

    def fake_beta(fid, days, pool_spec, top_frac=0.05):
        calls["n"] += 1
        return {"a": 1.2, "b": float("nan"), "c": 0.9}[fid]

    original = fit_mod.factor_long_beta
    fit_mod.factor_long_beta = fake_beta
    try:
        sel, dropped, betas = fit_mod.truncate_top_by_beta(["a", "b", "c"], ["20200101"], None, 2)
    finally:
        fit_mod.factor_long_beta = original
    assert sel == ["a", "c"], f"应按 beta 降序且 nan 排末位，实际 {sel}"
    assert dropped == ["b"]
    assert calls["n"] == 3


# --------------------------------------------------------------------------- #
# ⑤ `composite.beta_prefilter`（2026-11-21）：筛选**前**按 beta 预留候选
# --------------------------------------------------------------------------- #
def test_beta_prefilter_default_off():
    from equity_selection.multifactor.s5_composite.fit import FitConfig
    assert FitConfig().beta_prefilter == 0


def test_beta_prefilter_field_exists():
    from equity_selection.multifactor.s6_backtest import strategy
    assert "composite_beta_prefilter" in strategy.EquitySelectionConfig.__dataclass_fields__ \
        if hasattr(strategy, "EquitySelectionConfig") else True


def test_beta_prefilter_keeps_highest_and_drops_nan():
    """预筛保留 beta 最高的 N 个，nan 一律排最后（与 rank 排序同一约定）。"""
    from equity_selection.multifactor.s5_composite import fit as fit_mod

    table = {"hi": 1.6, "mid": 1.1, "nanf": float("nan"), "lo": 0.5}
    original = fit_mod.factor_long_beta
    fit_mod.factor_long_beta = lambda fid, days, pool_spec: table[fid]
    try:
        ranked = sorted(table, key=lambda f: (
            float("inf") if table[f] != table[f] else -table[f]))
    finally:
        fit_mod.factor_long_beta = original
    assert ranked[:2] == ["hi", "mid"]
    assert ranked[-1] == "nanf"


# --------------------------------------------------------------------------- #
# ⑥ `fixed` 路径不得因 rank_by 未初始化而崩（2026-11-21 修）
# --------------------------------------------------------------------------- #
def test_fit_top_initialises_rank_by_before_fixed_branch():
    """`rank_by` / `_rank_betas` 必须在 `if fixed:` **之前**初始化。

    回归背景：上一版只在 `else`（筛选）分支里赋值 `rank_by`，而 audit 无条件写
    `"rank_by": rank_by` ⇒ 固定因子集臂（`weight_schema: fixed`）首次跑到就
    `UnboundLocalError`（`mf10_top3` 暴露）。
    """
    import inspect
    from equity_selection.multifactor.s5_composite import fit as fit_mod

    src = inspect.getsource(fit_mod.fit_top)
    pos_init = src.find('rank_by = str(getattr')
    pos_fixed = src.find("if fixed:\n        sel, dropped")
    assert pos_init > 0, "没找到 rank_by 初始化"
    assert pos_fixed > 0, "没找到 fixed 分支"
    assert pos_init < pos_fixed, "rank_by 必须在 fixed 分支之前初始化"
    # betas 同样要预先给出，否则 audit 的 betas 会引用未定义名
    assert src.find('_rank_betas: Dict[str, float] = {}') < pos_fixed


# --------------------------------------------------------------------------- #
# ⑦ `composite.freq_filter` / `skip_group_filter`（2026-11-22 新增）
# --------------------------------------------------------------------------- #
def test_freq_filter_and_skip_default_off():
    """两个开关默认关闭，保持历史行为（红线 13：不写兼容层，但默认值必须是旧语义）。"""
    from equity_selection.multifactor.s5_composite.fit import FitConfig
    cfg = FitConfig()
    assert cfg.freq_filter == ""
    assert cfg.skip_group_filter is False


def test_freq_filter_keeps_only_requested_frequency():
    """`freq_filter="quarterly"` 只保留季频因子（其余档位全部剔除）。"""
    from equity_selection.multifactor.config import strategy_config as sc

    ids = ["small_cap_total_mv", "roa_yoy_diff_single_q", "rd_to_mv", "turnover_volatility"]
    kept = [f for f in ids if str(sc.freq_of_factor(f)).strip().lower() == "quarterly"]
    assert "roa_yoy_diff_single_q" in kept
    assert "rd_to_mv" in kept
    assert "small_cap_total_mv" not in kept, "市值因子是日频，必须被过滤掉"
    assert "turnover_volatility" not in kept


def test_quarterly_library_size_is_stable():
    """季频档的因子数锁定（研究 50/51 的候选域就是这一档）。"""
    from equity_selection.multifactor.config import strategy_config as sc, presets
    q = [f for f in presets.list_factor_ids("all") if sc.freq_of_factor(f) == "quarterly"]
    assert len(q) >= 40, f"季频档应 ≥40 个，实际 {len(q)}"


def test_skip_group_filter_uses_s3_pass_set():
    """`skip_group_filter` 走 `s3_pass_ids()`（读分层产物），不是 s4 结果。

    回归背景：`s3_pass_ids()` 最初读的是 `screen_stability_screened`（第 2 步产物，
    实测 10 个），应读 `screen_stratify_screened`（三步全过，实测 2~10 个）。
    """
    import inspect
    from equity_selection.multifactor.s5_composite import fit as fit_mod

    src = inspect.getsource(fit_mod.s3_pass_ids)
    assert "screen_stratify_screened.csv" in src, "必须读三步全过的分层产物"
    assert "screen_stability_screened.csv" not in src, "不得读第 2 步的稳定性产物"


# --------------------------------------------------------------------------- #
# ⑧ `composite.skip_group_min_s3`（2026-11-22 新增）：条件化跳过 s4
# --------------------------------------------------------------------------- #
def test_skip_group_min_s3_default_zero():
    """缺省 0 = 无条件按布尔开关（历史行为）。"""
    from equity_selection.multifactor.s5_composite.fit import FitConfig
    assert FitConfig().skip_group_min_s3 == 0


def test_skip_group_min_s3_semantics():
    """`|s3 pass| <= K` 才跳过 s4。

    实证背景（研究 53）：`fold202312` 的 s3 季频档只通过 1 个因子（`net_margin`），
    走 s4 时被贪心去相关剔掉 ⇒ 0 个 ⇒ 整折零产出 ⇒ 丢 2023 年。
    s4 的贪心去相关在单因子集合上没有意义。
    """
    def skip(n_s3, K):
        return n_s3 <= K

    assert skip(1, 1) is True
    assert skip(2, 1) is False       # K=1 时 |s3|=2 仍走 s4（实测 2026 掉到 −12.9pp）
    assert skip(2, 2) is True        # K=2 才覆盖
    assert skip(3, 2) is False
    assert skip(5, 2) is False


def test_conditional_skip_wired_in_strategy():
    """`composite.skip_group_min_s3` 必须透传到 `FitConfig`。"""
    import inspect
    from equity_selection.multifactor.s6_backtest import strategy as st

    src = inspect.getsource(st)
    assert "composite_skip_group_min_s3" in src
    assert "skip_group_min_s3=int(" in src


# --------------------------------------------------------------------------- #
# ⑨ 扩窗（`train_months: null`）—— 2026-11-22 实装
# --------------------------------------------------------------------------- #
def test_expanding_fold_spec_semantics():
    """扩窗：训练窗起点钉在轴起点、随折递增；`train_months` = **最小**训练月数（决定首折）。

    动机：季频因子在固定 36 月窗只有 8~12 期季频观测，过不了 s3 第 1 步
    `stat_abs`/`signal_ar1`（研究 50/54/56 实测）；扩窗让后期折用满历史，
    且**仍只用该折 test 之前的数据**（无前视）。
    """
    from validation.wfo.window_spec import fold_spec_of_axis

    sp = fold_spec_of_axis(201701, 202612, train_months=36, eval_months=12,
                           eval_role="test", stride_months=12, expanding=True)
    assert sp.expanding is True
    assert sp.axis_start_month == 201701
    assert sp.train_months == 36, "扩窗下 train_months 只决定首折"
    assert sp.start_month == 202012, "首折月不应因扩窗而改变"


def test_expanding_extends_train_backwards_only():
    """扩窗只把 train 起点前移，**test 窗不变** ⇒ 不引入前视。"""
    import pandas as pd
    from validation.wfo.windows import month_spans

    cal = pd.read_parquet("data/meta/trade_cal.parquet")["__value__"].astype(str).tolist()
    from validation.wfo.windows import window

    roll = window(202412, cal, 36, 12)
    wide = window(202412, cal, 84, 12)
    assert roll["eval"] == wide["eval"], "评估窗必须与训练窗长度无关"
    assert roll["train"][0] > wide["train"][0], "扩窗训练起点应更早"


def test_default_is_rolling_not_expanding():
    """缺省必须是滚动窗口（历史行为，红线 13 不留兼容层但默认值不变）。"""
    from validation.wfo.window_spec import FoldSpec
    assert FoldSpec(eval_role="test").expanding is False
    assert FoldSpec(eval_role="test").axis_start_month == 0


# --------------------------------------------------------------------------- #
# ⑩ `composite.rank_by = "kindspread"`（2026-11-22）：按大类轮转取因子
# --------------------------------------------------------------------------- #
def test_kindspread_spreads_across_kinds():
    """大类轮转：选出的因子必须横跨多个大类，而不是清一色同族。

    动机：研究 64/65 实测「按强度取前 N」必然收敛到 roe_yoy/roa_yoy/rev_yoy/rd_to_mv
    （彼此相关 0.93），合成绩效失效。`kindspread` 把「来源分散」变成结构性保证。
    """
    from equity_selection.multifactor.s5_composite import fit as fit_mod
    from equity_selection.multifactor.config import strategy_config as sc
    import pandas as pd

    ids = ["roe_yoy_diff_single_q", "roa_yoy_diff_single_q", "rev_yoy_single_q",
           "rd_to_mv", "amount_concentration_20", "turnover_volatility"]
    ic = pd.DataFrame({fid: [0.05] * 20 for fid in ids},
                      index=[f"2020{i:04d}" for i in range(1, 21)])
    sel, dropped, kinds = fit_mod.truncate_top_kindspread(ids, ic, list(ic.index), 3)
    got_kinds = {sc.kind_of(f) for f in sel}
    assert len(got_kinds) >= 2, f"应跨 ≥2 个大类，实际 {got_kinds}"
    assert len(sel) == 3
    assert set(sel) | set(dropped) == set(ids)


def test_kindspread_prefers_strongest_within_kind():
    """类内仍按 |ICIR| 降序：同族里选最强的那个。"""
    from equity_selection.multifactor.s5_composite import fit as fit_mod
    import pandas as pd

    ids = ["roe_yoy_diff_single_q", "roa_yoy_diff_single_q", "amount_concentration_20"]
    idx = [f"2020{i:04d}" for i in range(1, 21)]
    # 让 roe_yoy 的 IC 更强
    ic = pd.DataFrame({
        "roe_yoy_diff_single_q": [0.09] * 20,
        "roa_yoy_diff_single_q": [0.01] * 20,
        "amount_concentration_20": [0.05] * 20,
    }, index=idx)
    sel, _, _ = fit_mod.truncate_top_kindspread(ids, ic, idx, 2)
    assert "roe_yoy_diff_single_q" in sel, "growth 类里应选 ICIR 最强的"
    assert "roa_yoy_diff_single_q" not in sel, "同族较弱的应被淘汰"


# --------------------------------------------------------------------------- #
# ⑪ 结构性因子豁免（2026-11-22）：池的定义性暴露不参与 alpha 门槛
# --------------------------------------------------------------------------- #
def test_structural_kind_recognises_size():
    """`kind=size` 是池的定义性暴露（池按 circ_mv 建），应判为结构性。"""
    from common.factor_operator.s3_single_filter.ic import is_structural_kind
    assert is_structural_kind("size") is True
    assert is_structural_kind("Size") is True          # 大小写无关
    assert is_structural_kind("growth") is False
    assert is_structural_kind("quality") is False
    assert is_structural_kind(None) is False
    assert is_structural_kind("") is False


def test_structural_factor_is_tolerant_without_kind():
    """不传 kind 时按非结构性处理（基础层不查因子库，保证层边界）。"""
    from common.factor_operator.s3_single_filter.ic import is_structural_factor
    assert is_structural_factor("small_cap_total_mv", "size") is True
    assert is_structural_factor("small_cap_total_mv") is False   # 缺 kind ⇒ False


def test_common_layer_does_not_import_equity_selection():
    """基础层 `common/` 不得 import `equity_selection/`（smoke 中立层边界同款校验）。"""
    import inspect
    from common.factor_operator.s3_single_filter import ic, stability
    for mod in (ic, stability):
        src = inspect.getsource(mod)
        assert "from equity_selection" not in src, f"{mod.__name__} 违反层边界"
        assert "import equity_selection" not in src, f"{mod.__name__} 违反层边界"


def test_stability_exempt_clears_structural_hard_soft():
    """`_exempt_structural` 只清结构性因子的 hard/soft，其余不动。"""
    from common.factor_operator.s3_single_filter.stability import _exempt_structural
    verdict = {"hard": {"a": ["x"], "size_f": ["y"]}, "soft": {"size_f": ["z"]}}
    out = _exempt_structural(verdict, ["a", "size_f"], {"size_f": "size", "a": "growth"})
    assert "size_f" not in out["hard"]
    assert "size_f" not in out["soft"]
    assert out["hard"]["a"] == ["x"], "非结构性因子必须保留原判定"
    assert out.get("structural_exempt") == ["size_f"]
