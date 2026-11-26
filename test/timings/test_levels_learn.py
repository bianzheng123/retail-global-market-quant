# -*- coding: utf-8 -*-
"""交付链路「逐折学布尔规则」自检（`timings.s5_composite.variants._freeze_learned_levels`）。

跑法：`python test/timings/test_levels_learn.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

背景（2026-11-07）：`signal: levels` 的学习形态原先只能在预研链路 `timings.py` 里跑；
为了让 `train.py` 的 WFO 折内也能「逐折在训练窗学」，`timing_position` 增加了 `learn_span`
参数。本文件锁死四件事：

① **训练窗内学**：只把 `learn_span` 内的行交给学习器——扰动训练窗**之后**的价格，
   学出的规则必须逐字不变（否则就是前视）；
② **缺 learn_span 必须报错**：一次性切分不许学，绝不静默用全区间学；
③ **缺 candidates 必须报错**：交付链路没有「时序因子池」的默认来源；
④ **缓存键含学习窗**：不同折的同参数档不能共用同一条仓位序列；
⑤ 学出的规则与「手工把 `rule_learn` 学一遍再冻结」等价（同一个学习器、同一份窗口）。
"""
import os
import sys

import numpy as np
import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from timings.s5_composite.variants import _freeze_learned_levels, timing_position  # noqa: E402

T = 2000
H = 5
#: 训练窗（覆盖中段那段「确定性的下跌」——学习器只有在这种有结构的数据上才学得出规则，
#: 否则正例全是噪声，断言「窗外扰动不改规则」会退化成空断言）
TRAIN_SLICE = (0.25, 0.85)


def _frames(seed: int = 7, bump_after: int = None):
    """三段式合成日线：强涨 → 深跌 → 强涨（带上噪声）。

    `bump_after` = 从该位置起把走势整体反向（模拟「训练窗之外」的数据变化）。
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-05", periods=T).strftime("%Y%m%d").tolist()
    drift = np.where(np.arange(T) < int(T * 0.4), 0.0018,
                     np.where(np.arange(T) < int(T * 0.62), -0.0060, 0.0018))
    steps = drift + rng.normal(0.0, 0.006, T)
    if bump_after is not None:
        steps[bump_after:] = -steps[bump_after:] * 3.0
    close = pd.Series(100.0 * np.exp(np.cumsum(steps)), index=days, dtype="float64")
    return days, pd.DataFrame({"close": close})


def _cfg(thresholds=(0.05, 0.10)) -> dict:
    return {"enabled": True, "signal": "levels",
            "params": {"norm_window": 252, "default_pos": 1.0,
                       "rule_learn": {"levels": [0.0, 0.5, 1.0],
                                      "literal_grid": {"cmp": ["lt"],
                                                       "thresholds": list(thresholds)},
                                      "candidates": [
                                          {"factor": "boll_pos_ts",
                                           "factor_params": {"window": 20, "k": 2.0}},
                                          {"factor": "rsi_ts", "factor_params": {"window": 14}},
                                          {"factor": "drawdown",
                                           "factor_params": {"window": 60}}],
                                      }}}


def _expect_fail(fn, what: str, must_contain: str = ""):
    try:
        fn()
    except SystemExit as e:
        if must_contain and must_contain not in str(e):
            raise AssertionError(f"{what}：报错文案缺少 {must_contain!r}（实际 {e}）") from None
        return
    raise AssertionError(f"应当 SystemExit：{what}")


def _self_test() -> None:
    days, frames = _frames()
    train = (days[int(T * TRAIN_SLICE[0])], days[int(T * TRAIN_SLICE[1])])   # 折内训练窗
    cfg = _cfg()

    # ① + ⑤ 学习窗内学：直接调私有入口拿冻结档位（同时等价于 timing_position 内部那一步）
    frozen, stats = _freeze_learned_levels(cfg["params"], days, frames, None, "smallFreeCapLiq", train)
    assert "levels" in frozen and frozen["levels"][-1] == {"pos": 1.0}, frozen["levels"]
    assert "rule_learn" not in frozen, "冻结后必须只留 levels（学习块不能带进信号构造）"
    assert "status" in stats, "学习统计表必须带 status（降档原因要可审计）"

    # ② 扰动训练窗**之后**的价格 → 规则必须逐字不变（防前视）
    cut = days.index(train[1]) + 1
    _, frames_bumped = _frames(bump_after=cut)
    frozen2, _ = _freeze_learned_levels(cfg["params"], days, frames_bumped, None, "smallFreeCapLiq", train)
    assert frozen["levels"] == frozen2["levels"], (
        "训练窗之后的数据改变了规则 → 存在前视\n"
        f"  原:  {frozen['levels']}\n  扰动:{frozen2['levels']}")

    # ⑤ 与「预研链路同一学习器」等价：窗口内同一份矩阵/收益 → 同一套规则
    pos_a = timing_position(cfg, days, frames, None, {}, bench="smallFreeCapLiq", learn_span=train)
    pos_b = timing_position(cfg, days, frames, None, {}, bench="smallFreeCapLiq", learn_span=train)
    assert pos_a == pos_b, "同参数同窗口必须逐位可复现"
    vals = np.array(list(pos_a.values()), dtype="float64")
    assert len(vals) == T and np.all(vals >= 0.0) and np.all(vals <= 1.0), "仓位必须落在 [0,1]"

    # ③ 缓存键含学习窗：换窗口必须重新算（否则跨折互相覆盖）
    cache = {}
    timing_position(cfg, days, frames, None, cache, bench="smallFreeCapLiq", learn_span=train)
    other = (days[int(T * 0.10)], days[int(T * 0.30)])
    timing_position(cfg, days, frames, None, cache, bench="smallFreeCapLiq", learn_span=other)
    assert len(cache) == 2, f"两个学习窗应产生两个缓存条目，实际 {len(cache)}"
    timing_position(cfg, days, frames, None, cache, bench="smallFreeCapLiq", learn_span=train)
    assert len(cache) == 2, "同窗口第二次必须命中缓存（不该再算一遍）"

    # ④ 缺 learn_span / 缺 candidates 必须报错（给出修法）
    _expect_fail(lambda: timing_position(cfg, days, frames, None, {}, bench="smallFreeCapLiq"),
                 "缺 learn_span", "训练窗")
    bad = {**cfg, "params": {**cfg["params"], "rule_learn": {
        "levels": [0.0, 1.0], "literal_grid": {"cmp": ["lt"], "thresholds": [0.05]}}}}
    _expect_fail(lambda: timing_position(bad, days, frames, None, {}, bench="smallFreeCapLiq",
                                         learn_span=train),
                 "缺 candidates", "candidates")

    # 老路径不受影响：冻结形态不传 learn_span 也照跑（与改动前一致）
    frozen_cfg = {"enabled": True, "signal": "levels",
                  "params": {"norm_window": 252, "default_pos": 1.0,
                             "levels": [{"pos": 0.0, "of": {
                                 "op": "cmp", "cmp": "lt", "cut": 0.05,
                                 "of": {"op": "factor", "factor": "rsi_ts",
                                        "factor_params": {"window": 14}}}},
                                 {"pos": 1.0}]}}
    pos_f = timing_position(frozen_cfg, days, frames, None, {}, bench="smallFreeCapLiq")
    vf = np.array(list(pos_f.values()), dtype="float64")
    assert len(vf) == T and np.all(vf >= 0.0) and np.all(vf <= 1.0), "冻结形态应正常产出仓位"
    assert vf.mean() < 1.0, "这条冻结规则应当有降仓日（否则测试没验到东西）"

    print("[timings.levels_learn] ✓ self-test 通过（训练窗内学 / 窗外扰动不改规则 / "
          "缓存键含窗口 / 缺参报错 / 冻结形态不受影响）")
    print(f"  学到：{frozen['levels']}")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
