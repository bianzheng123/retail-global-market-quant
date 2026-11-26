# -*- coding: utf-8 -*-
"""布尔规则学习器自检（`src/timings/s5_composite/rule_learn.py`）。

跑法：`python test/timings/test_rule_learn.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

覆盖：
① 能学到植入信号（「两个因子同时低分位 → 未来收益差」）；
② **构造性嵌套**：第 i 档条件蕴含第 i+1 档（`implies(C_i, C_{i+1})`），不会出现
   「轻条件成立、重条件不成立，仓位却更低」；
③ 事件准入护栏：事件太少 / 触发率越界时不出规则，退化为兜底档并记录 `status`；
④ 冻结闭环：`to_params` 产出的配置能被 `parse_levels` 重新解析，且逐日仓位一致；
⑤ **防前视**：只扰动训练窗之外的未来收益，学出的规则必须逐字不变。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.config.params import load_gates  # noqa: E402
from timings.s1_candidates.candidate_pool import FactorInstance  # noqa: E402
from timings.s5_composite import rule_learn as RL  # noqa: E402
from timings.s5_composite import expr as E  # noqa: E402
from timings.s5_composite import levels as LV  # noqa: E402

T = 1200
H = 5
GRID = {"cmp": ["lt"], "thresholds": [0.2, 0.4]}
POSITIONS = [0.0, 0.5, 1.0]
#: 植入区域：两个因子同时落在最差 10% 分位
PLANT_Q = 0.10


def _universe(seed: int = 11, planted: bool = True):
    """6 个**真实**因子实例（用假名字会让冻结回配置在 `get_factor` 处失败——
    那正是本测试要验证的闭环，所以必须用注册过的因子名）。

    收益构造刻意做成「绝大多数日子为正、只有植入区域大跌」：
    这样 `label_quantiles` 的底部正例**几乎就是植入区域**，学习器才有唯一解；
    否则随机噪声里总有一批日子落在底部，断言「学到的规则覆盖植入区域」就不公平。
    """
    rng = np.random.default_rng(seed)
    days = [f"{i:08d}" for i in range(T)]
    specs = [("vol_ts", {"window": 20}), ("momentum_ts", {"window": 60}),
             ("drawdown", {"window": 250}), ("nav_dd", {"window": 120}),
             ("rsi_ts", {"window": 14}), ("ma_dev_ts", {"fast": 20, "slow": 60})]
    insts = [FactorInstance(factor=f, params=p, norm_window=252, predict_days=H)
             for f, p in specs]
    labels = [i.label for i in insts]
    pct = pd.DataFrame(rng.uniform(size=(T, len(insts))), index=days, columns=labels)
    # 全正收益（约 +0.4%/5 日），植入区域 −5%
    fwd = pd.Series(np.abs(rng.normal(0.004, 0.003, T)), index=days)
    if planted:
        bad = (pct[labels[0]] < PLANT_Q) & (pct[labels[3]] < PLANT_Q)
        fwd[bad] = -0.05            # 植入：两个因子同时极低 → 未来 5 日明显下跌
    return days, insts, pct, fwd


def labels_of(insts, k: int) -> str:
    """第 k 个因子实例的列名（测试里按序号取植入因子，不写死 `f0@252` 拼法）。"""
    return insts[k].label


def _learn(days, insts, pct, fwd, gates, train=None):
    ib = {i.label: i for i in insts}
    return RL.learn_levels(pct, fwd, train or days, level_positions=POSITIONS, grid=GRID,
                           gates=gates, forward_days=H, instances=ib)


def _self_test() -> None:
    gates = load_gates()["s5_rule_learn"]
    days, insts, pct, fwd = _universe()
    levels, stats = _learn(days, insts, pct, fwd, gates)
    ib = {i.label: i for i in insts}

    # ① 学到了植入信号：至少一档命中；该档必须**覆盖植入区域**（recall ≥ 0.8）
    #    ——注意不要求逐字复现 `f0 且 f3`：`f3 < 0.4` 这种更简单的规则覆盖了同一片区域，
    #    反而是好事（吸收律：`A OR (A AND B) = A`）。
    cond = LV.describe_levels(levels)
    assert len(levels) >= 2, f"应当至少给出一个条件档 + 兜底档，实际：{cond}"
    first = levels[0].dnf
    assert first, f"第一档没有条件：{cond}"
    labels_in_rule = {lit.label for term in first for lit in term}
    planted = ((pct[labels_of(insts, 0)] < 0.2) & (pct[labels_of(insts, 3)] < 0.2)).to_numpy()
    hit = (E.eval_dnf(first, pct, days).to_numpy() == 1.0)
    recall = float((hit & planted).sum() / max(int(planted.sum()), 1))
    assert recall >= 0.8, (f"学到的规则只覆盖了 {recall:.0%} 的植入区域（{cond}）；"
                           f"涉及因子 {sorted(x.split('(')[0] for x in labels_in_rule)}")
    # 触发日确实跌得更多（事件口径）
    top = stats.iloc[0]
    assert float(top["excess_win_rate"]) >= float(gates["min_excess_win_rate"]), \
        f"第一档超额胜率不达标：{top.to_dict()}"

    # ② 构造性嵌套：C_i ⇒ C_{i+1}
    for a, b in zip(levels, levels[1:]):
        if a.dnf is None or b.dnf is None:
            continue
        assert E.implies(a.dnf, b.dnf), f"档位不嵌套：{E.describe_dnf(a.dnf)} ⇏ {E.describe_dnf(b.dnf)}"

    # ③ 没有任何条件能过事件准入 → 不出规则（退化为兜底），且留下可归因 status
    #   用「未来收益恒为正」构造：触发日从不下跌 → 超额胜率 = 0 < 门槛
    flat = pd.Series(0.001, index=days)
    lv2, st2 = _learn(days, insts, pct, flat, gates)
    assert len(lv2) == 1 and lv2[0].dnf is None, "无合格项时应只剩兜底档"
    assert st2.iloc[-1]["status"] == "无合格项", st2.to_dict()

    # ④ 冻结闭环：to_params → parse_levels → 逐日仓位一致
    params = RL.to_params(levels)
    assert params[-1] == {"pos": 1.0}, params[-1]
    assert all("of" in p for p in params[:-1]), params
    reparsed = LV.parse_levels(params, where="freeze", norm_window=252)
    raw = LV.eval_levels(levels, pct, days)
    again = LV.eval_levels(reparsed, pct, days)
    assert raw.equals(again), "冻结后再解析的仓位与原规则不一致"
    frozen = str(params)
    assert any(f in frozen for f in ("vol_ts", "momentum_ts", "drawdown", "nav_dd", "rsi_ts", "ma_dev_ts")), \
        "冻结配置里必须带 factor / factor_params（否则线上无法重算）"
    assert "'factor_params'" in frozen, "冻结配置必须写 factor_params（叶子参数要显式回填）"
    assert ib, "实例表应可用（冻结不需要它，但保留以证明 label 可反查）"

    # ⑤ 防前视：只扰动训练窗之外的未来收益，规则必须不变
    #   训练窗取 75%（留 300 日做"窗外"）：截得太短会让正例不够、两边都退化成兜底档，
    #   断言就变成空断言（曾踩过：cut=1/2 时两边都是「其余→100%」）。
    cut = int(len(days) * 0.75)
    fwd2 = fwd.copy()
    fwd2.iloc[cut:] = -0.20                     # 窗外全部改成暴跌
    levels_a, st_a = _learn(days, insts, pct, fwd, gates, train=days[:cut])
    levels_b, _ = _learn(days, insts, pct, fwd2, gates, train=days[:cut])
    assert len(levels_a) >= 2, ("防前视用例自身失效：训练窗内没学出任何条件档"
                                f"（{LV.describe_levels(levels_a)}）")
    assert RL.to_params(levels_a) == RL.to_params(levels_b), \
        "训练窗外的数据变化改变了规则 → 存在前视"

    # ⑥ 暴露口径（2026-11-07 修复的核心）：事件密度合格、但触发**日**占比超限必须被拒。
    #   构造一个「事件很少、却常年处于该状态」的统计量——正是首跑把平均仓位压到 0.42 的那类规则。
    ok_stats = {
        "n_events": int(gates["min_events"]),
        "event_rate": float(gates["min_event_rate"]) * 2,
        "trigger_ratio": float(gates["max_trigger_ratio"]) * 0.5,
        "excess_win_rate": float(gates["min_excess_win_rate"]) + 0.05,
    }
    assert RL._admissible(ok_stats, gates) is None, f"合规统计被误拒：{ok_stats}"
    wide = dict(ok_stats, trigger_ratio=float(gates["max_trigger_ratio"]) * 3)
    why = RL._admissible(wide, gates)
    assert why and "触发日占比" in why, f"暴露超限必须被拒，实际：{why}"
    assert "trigger_ratio" in RL.STAT_COLUMNS, \
        "rules_folds.csv 必须带 trigger_ratio 列（暴露要可审计，否则又只能看事件密度）"

    print(f"[timings.rule_learn] ✓ self-test 通过（植入信号可学 / 构造性嵌套 / 事件+暴露护栏 / "
          f"冻结闭环 / 无前视）；学到 {len(levels)} 档：{cond}")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
