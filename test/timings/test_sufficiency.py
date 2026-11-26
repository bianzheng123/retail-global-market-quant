# -*- coding: utf-8 -*-
"""样本充足性预检（`timings.s2_preprocess.sufficiency`）自检。

跑法：`python test/timings/test_sufficiency.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖的口径（改 `sufficiency` / `ic_gate` 的抽稀口径 / `min_n` 取档前必跑）：

1. `n_cap` = `(span − (ic_window−1)) // predict_days`，与 `ic_gate` 的 `independent()` 同源；
2. `required_span` = 预热（`norm_window` + 因子最大数值参数）+ `ic_window−1` + `min_n × h`；
3. `min_n` **按 h 档取**（`by_predict_days`），不是全局一个数；
4. `judge` 的 `short_days` 为正且等于「所需 − 现有」，`ok=False`；
5. 空池 / 跨度不足 `ic_window` 时不崩（`have_obs=0`）。

不依赖真实行情：实例与门槛都在内存里合成。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.s1_candidates.candidate_pool import FactorInstance  # noqa: E402
from timings.s2_preprocess import sufficiency as suf  # noqa: E402

#: 5 年 / 10 年 / 16 年（交易日近似值，与文档里的算例一致）
SPAN_5Y, SPAN_10Y, SPAN_16Y = 1215, 2430, 3900


def _gates(min_n_map=None, ic_window: int = 60):
    """门槛基线（结构与 `config/timings/gates.yaml` 一致；`min_n` 可按档覆盖）。"""
    base = {"1": 48, "5": 48, "20": 48, "60": 48}
    over = {str(k): int(v) for k, v in dict(min_n_map or {}).items()}
    base.update(over)
    return {
        "common": {"rebalance_days": 5, "ic_window": ic_window},
        "s3_single_filter": {
            "step1_ic": {
                "t_alpha": {"large_n": 0.01, "small_n": 0.10},
                "small_sample": {"n_cut": 100, "min_n": 6, "n_boot": 99,
                                 "block_len": 0, "seed": 20261118},
                "by_predict_days": {
                    int(h): {"ic_spearman_abs": 0.02, "icir_abs": 0.2,
                             "pos_min": 0.52, "min_n": int(n)}
                    for h, n in base.items()
                },
            },
        },
    }


def _inst(predict_days: int = 5, norm_window: int = 252, **params):
    return FactorInstance("vol", dict(params), norm_window, predict_days)


def _test_n_cap():
    # 与 ic_gate 同源：ceil((span − (w−1)) / h)（`iloc[::h]` 是向上取整）
    assert suf.n_cap(SPAN_5Y, 5, 60) == -(-(SPAN_5Y - 59) // 5) == 232
    assert suf.n_cap(SPAN_5Y, 20, 60) == -(-(SPAN_5Y - 59) // 20) == 58
    assert suf.n_cap(SPAN_5Y, 60, 60) == -(-(SPAN_5Y - 59) // 60) == 20
    assert suf.n_cap(SPAN_10Y, 60, 60) == -(-(SPAN_10Y - 59) // 60) == 40
    # 退化：跨度不足一个滚动窗 / h 非法 → 0（不崩、不返回负数）
    assert suf.n_cap(30, 5, 60) == 0
    assert suf.n_cap(0, 5, 60) == 0
    assert suf.n_cap(SPAN_5Y, 0, 60) == suf.n_cap(SPAN_5Y, 1, 60)


def _test_factor_lookback():
    assert suf.factor_lookback({}) == 0
    assert suf.factor_lookback({"window": 20}) == 20
    assert suf.factor_lookback({"fast": 12, "slow": 26, "signal": 9}) == 26
    # 非数值 / 布尔 / <1 的参数不算预热
    assert suf.factor_lookback({"model": "garch", "flag": True, "lag": 0}) == 0
    # 上界保护（写 10**9 不能把预检拉到不可执行）
    assert suf.factor_lookback({"window": 10 ** 9}) == suf._MAX_LOOKBACK


def _test_required_span():
    inst = _inst(5, 252, window=20)
    need = suf.required_span([inst], _gates())
    # 252(分位预热) + 20(因子窗口) + 59(滚动 IC) + 48×5
    assert need == {5: 252 + 20 + 59 + 48 * 5}, need
    # 同档多实例取最严（分位窗口更大 / 参数窗口更长的那条）
    inst2 = _inst(5, 504, window=60)
    assert suf.required_span([inst, inst2], _gates()) == {5: 504 + 60 + 59 + 240}
    # 不同档各自独立
    two = suf.required_span([_inst(5, 252, window=20), _inst(20, 252, window=20)], _gates())
    assert two[5] == 252 + 20 + 59 + 48 * 5 and two[20] == 252 + 20 + 59 + 48 * 20, two


def _test_min_n_per_predict_days():
    """`min_n` 按档取：只把 h=20 的档调到 200，h=5 不应受影响。"""
    gates = _gates({20: 200})
    need = suf.required_span([_inst(5), _inst(20)], gates)
    assert need[5] == 252 + 0 + 59 + 48 * 5, need
    assert need[20] == 252 + 0 + 59 + 200 * 20, need


def _test_judge_ok_and_short():
    inst = _inst(20, 252, window=20)          # 需要 252+20+59+960 = 1291 日
    ok = suf.judge(SPAN_10Y, [inst], _gates())
    assert ok["ok"] and ok["short_days"] == 0, ok
    assert ok["per_h"][20]["have_obs"] == suf.n_cap(SPAN_10Y, 20, 60)

    short = suf.judge(SPAN_5Y, [inst], _gates())   # 5 年只有 1215 日，差 76 日
    assert not short["ok"], short
    assert short["short_days"] == 1291 - SPAN_5Y == 76, short
    assert short["max_needed_days"] == 1291, short
    # 5 年窗下 h=20 的独立观测本来就有 58 个（> min_n=48），所以缺口只来自预热
    assert short["per_h"][20]["have_obs"] == 58, short


def _test_judge_h60_structurally_short():
    """h=60 在任何现实跨度下都过不了 min_n=48（10 年也只有 39 个观测）。"""
    inst = _inst(60, 252, window=20)
    r10 = suf.judge(SPAN_10Y, [inst], _gates())
    assert r10["per_h"][60]["have_obs"] == 40 < 48, r10
    assert not r10["ok"], r10
    r16 = suf.judge(SPAN_16Y, [inst], _gates())
    assert r16["per_h"][60]["have_obs"] == -(-(SPAN_16Y - 59) // 60), r16


def _test_judge_empty_and_tiny():
    assert suf.judge(SPAN_5Y, [], _gates())["ok"], "空池不应报缺口"
    tiny = suf.judge(10, [_inst(5)], _gates())
    assert tiny["per_h"][5]["have_obs"] == 0 and not tiny["ok"], tiny


def _test_describe():
    txt = suf.describe(suf.judge(SPAN_5Y, [_inst(5), _inst(20)], _gates()))
    assert "h=5" in txt and "h=20" in txt and "样本预检" in txt, txt
    assert "无候选实例" in suf.describe({"per_h": {}})


def _self_test() -> None:
    _test_n_cap()
    _test_factor_lookback()
    _test_required_span()
    _test_min_n_per_predict_days()
    _test_judge_ok_and_short()
    _test_judge_h60_structurally_short()
    _test_judge_empty_and_tiny()
    _test_describe()
    print("[timings.sufficiency] ✓ self-test 通过（n_cap / 预热 / 分档 min_n / 缺口天数）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
