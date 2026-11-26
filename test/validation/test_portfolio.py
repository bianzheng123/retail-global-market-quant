# -*- coding: utf-8 -*-
"""`Portfolio`（策略对象）自检 —— 六段固定阶段 + composite/event 两种模式。

跑法：`python test/validation/test_portfolio.py`（纯 pandas，不需要 GPU）

## 锁什么

1. **与旧装配逐位等价**：`_legacy_target_builder.TargetBuilder.build()` 与 `Portfolio.run()` 的
   `universe` / `weights` 必须**完全相等**（缓冲带 1.0 与 1.5 两档都验）——
   这是「合并成一个类」不改变历史数字的**唯一验收门槛**。
2. **空池 → 空目标**：当日无成员时 `weights[t] = {}`（不是省略键），且不推进缓冲带状态。
3. **剔已退市按执行日判**：信号日在市、执行日已退市的票不得入选。
4. **event 模式**：等权时目标权重原样通过（不重复缩放）；非等权时 Σ=1 后再 × (持仓数/槽位)。
5. **构造期报错**：`mode` 非法 / composite 缺 `top_n` / event 缺 `targets` / `hold_buffer < 1`。
6. **记忆化**：`run()` 二次调用返回**同一对象**（避免网格里重复算权重）。
"""
import os
import sys

import numpy as np
import pandas as pd

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # 同目录的冻结参照实现

from _legacy_target_builder import TargetBuilder  # noqa: E402
from validation.backtest.calendar import execution_signal_map  # noqa: E402
from validation.backtest.portfolio import Portfolio  # noqa: E402

CODES = ["A", "B", "C", "D", "E"]
DAYS = [f"202001{d:02d}" for d in range(1, 21)]


def _frames(seed=7):
    rng = np.random.default_rng(seed)
    panels = [pd.DataFrame(rng.normal(size=(len(DAYS), len(CODES))),
                           index=DAYS, columns=CODES)]
    ret = pd.DataFrame(rng.normal(scale=0.01, size=(len(DAYS), len(CODES))),
                       index=DAYS, columns=CODES)
    return panels, ret


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


# --------------------------------------------------------------------------- #
def _case_equivalence():
    """① 与旧装配逐位等价（缓冲带关闭 / 开启两档）。"""
    panels, ret = _frames()
    pools = {d: set(CODES) for d in DAYS}
    es = execution_signal_map(DAYS, "daily")
    for hb in (1.0, 1.5):
        old = TargetBuilder(panels, ret, pools, DAYS, 2, es,
                            holding_weight="equal", hold_buffer=hb).build()
        new = Portfolio("eq", mode="composite", trade_days=DAYS, exec_signal=es,
                        holding_weight="equal", pools=pools, panels=panels,
                        ret_panel=ret, top_n=2, hold_buffer=hb).run()
        _assert(old.universe == new.universe, f"[等价] hb={hb} universe 不一致")
        _assert(old.weights == new.weights, f"[等价] hb={hb} weights 不一致")
        print(f"  ✓ 逐位等价 hb={hb}（{len(new.weights)} 个执行日，"
              f"{sum(1 for w in new.weights.values() if w)} 个有目标）")


def _case_non_equal_scheme():
    """② 非等权方案（市值倒数）也要逐位等价：懒加载市值器必须被同样调用。"""
    panels, ret = _frames(seed=11)
    pools = {d: set(CODES) for d in DAYS}
    es = execution_signal_map(DAYS, "daily")
    mv = {c: float(10 + i * 7) for i, c in enumerate(CODES)}

    def mv_loader(_day):
        return dict(mv)

    old = TargetBuilder(panels, ret, pools, DAYS, 3, es, holding_weight="inverse_market_cap",
                        mv_loader=mv_loader, hold_buffer=1.0).build()
    new = Portfolio("eq2", mode="composite", trade_days=DAYS, exec_signal=es,
                    holding_weight="inverse_market_cap", pools=pools, panels=panels,
                    ret_panel=ret, top_n=3, hold_buffer=1.0, mv_loader=mv_loader).run()
    _assert(old.weights == new.weights, "[等价] inverse_market_cap 权重不一致")
    print(f"  ✓ 逐位等价 inverse_market_cap（{len(new.weights)} 个执行日）")


def _case_empty_pool():
    """③ 空池：当日写空目标，且不推进缓冲带状态。"""
    panels, ret = _frames(seed=3)
    es = execution_signal_map(DAYS, "daily")
    pools = {d: set(CODES) for d in DAYS}
    pools[DAYS[0]] = set()                      # 首个**信号日**无成员 → 首个执行日无目标
    pf = Portfolio("empty", mode="composite", trade_days=DAYS, exec_signal=es,
                   holding_weight="equal", pools=pools, panels=panels, ret_panel=ret,
                   top_n=2)
    w = pf.weights()
    first_exec = next(iter(es))                 # DAYS[0] → DAYS[1]
    _assert(w.get(first_exec) == {}, f"[空池] {first_exec} 应为空目标，实际 {w.get(first_exec)}")
    _assert(len(w) == len(es), "[空池] 空目标日也应写入键（不能省略）")
    print(f"  ✓ 空池：{first_exec} 写空目标，共 {len(w)} 个执行日")


def _case_delist_by_exec_day():
    """④ 剔退市按**执行日**判：信号日在市、执行日已退市的票不得入选。"""
    panels, ret = _frames(seed=5)
    es = execution_signal_map(DAYS, "daily")
    pools = {d: set(CODES) for d in DAYS}
    first_sig, first_exec = next(iter(es.items()))
    # 让 A 在**第一个执行日**当天退市：信号日还活着，执行日必须被剔
    delist = {CODES[0]: first_exec}
    pf = Portfolio("dl", mode="composite", trade_days=DAYS, exec_signal=es,
                   holding_weight="equal", pools=pools, panels=panels, ret_panel=ret,
                   top_n=3, delist_map=delist)
    w = pf.weights()
    _assert(CODES[0] not in w.get(first_exec, {}),
            f"[剔退市] 执行日已退市的 {CODES[0]} 仍被买入：{w.get(first_exec)}")
    print(f"  ✓ 剔退市：{CODES[0]} 在 {first_exec} 未被买入")


def _case_event_mode():
    """⑤ event 模式：等权原样通过；非等权 Σ=1 后 × (持仓数/槽位)。"""
    _panels, ret = _frames(seed=9)
    targets = {DAYS[2]: {CODES[0]: 0.5, CODES[1]: 0.5},
               DAYS[5]: {CODES[2]: 0.25}}
    eq = Portfolio("ev_eq", mode="event", trade_days=DAYS,
                   exec_signal={DAYS[2]: DAYS[2], DAYS[5]: DAYS[5]},
                   targets=targets, universe_codes=CODES, holding_weight="equal",
                   n_slots=2, ret_panel=ret)
    w_eq = eq.weights()
    _assert(w_eq[DAYS[2]] == targets[DAYS[2]],
            f"[event] 等权应原样通过，实际 {w_eq[DAYS[2]]}")
    _assert(w_eq[DAYS[5]] == targets[DAYS[5]],
            f"[event] 单票日等权也应原样通过，实际 {w_eq[DAYS[5]]}")

    mv = {c: 100.0 for c in CODES}

    def mv_loader(_d):
        return dict(mv)

    ne = Portfolio("ev_ne", mode="event", trade_days=DAYS,
                   exec_signal={DAYS[2]: DAYS[2]},
                   targets={DAYS[2]: {CODES[0]: 0.5, CODES[1]: 0.5}},
                   universe_codes=CODES, holding_weight="inverse_market_cap",
                   n_slots=4, mv_loader=mv_loader, ret_panel=ret)
    w_ne = ne.weights()[DAYS[2]]
    _assert(abs(sum(w_ne.values()) - 0.5) < 1e-12,
            f"[event] 2 只持仓 / 4 槽 → Σw 应为 0.5，实际 {sum(w_ne.values())}")
    print(f"  ✓ event 模式：等权原样、非等权 Σw={sum(w_ne.values()):.4f}（2/4 槽）")


def _case_validation():
    """⑥ 构造期报错（不要等跑到一半）。"""
    _panels, ret = _frames()
    es = {"20200101": "20200101"}
    cases = [
        (dict(mode="bad"), "mode 非法"),
        (dict(mode="composite"), "composite 缺 top_n"),
        (dict(mode="event"), "event 缺 targets"),
    ]
    for kw, label in cases:
        try:
            Portfolio("v", trade_days=DAYS, exec_signal=es, **kw)
        except SystemExit:
            print(f"  ✓ 构造期报错：{label}")
        else:
            raise AssertionError(f"[校验] {label} 应当报错但没有")
    try:
        Portfolio("v", mode="composite", trade_days=DAYS, exec_signal=es, top_n=2,
                  hold_buffer=0.5, panels=[pd.DataFrame(index=DAYS, columns=CODES)])
    except SystemExit:
        print("  ✓ 构造期报错：hold_buffer < 1.0")
    else:
        raise AssertionError("[校验] hold_buffer < 1.0 应当报错但没有")


def _case_memoized():
    """⑦ 记忆化：重复 run() 返回同一对象（网格里不重复算权重）。"""
    panels, ret = _frames()
    es = execution_signal_map(DAYS, "daily")
    pf = Portfolio("memo", mode="composite", trade_days=DAYS, exec_signal=es,
                   holding_weight="equal", pools={d: set(CODES) for d in DAYS},
                   panels=panels, ret_panel=ret, top_n=2)
    _assert(pf.run() is pf.run(), "[记忆化] run() 两次应返回同一对象")
    print("  ✓ 记忆化：run() 复用同一 BacktestInput")


def _case_scope_guard():
    """⑧ 候选域守卫：只从**当期**池成员选股；越界即报错；缺 pools 构造期报错。

    候选域逐日变化（2026-11-13 用户口径）——本用例让池里只有 A/B，但因子排名最高的是
    C/D/E：选出集合必须仍 ⊆ {A,B}（不是全期并集、不是全市场）。
    """
    panels, ret = _frames(seed=17)
    es = execution_signal_map(DAYS, "daily")

    # 缺 pools：composite 模式必须在构造期报错（「缺池」≠「当日无成员」）
    try:
        Portfolio("no_pool", mode="composite", trade_days=DAYS, exec_signal=es,
                  holding_weight="equal", panels=panels, ret_panel=ret, top_n=2)
    except SystemExit as e:
        _assert("pools" in str(e), str(e))
    else:
        raise AssertionError("[守卫] composite 缺 pools 应当报错")

    pools = {d: {"A", "B"} for d in DAYS}
    pf = Portfolio("scope", mode="composite", trade_days=DAYS, exec_signal=es,
                   holding_weight="equal", pools=pools, panels=panels, ret_panel=ret,
                   top_n=3)
    w = pf.weights()
    used = {c for tw in w.values() for c in tw}
    _assert(used <= {"A", "B"}, f"[守卫] 选出了池外票：{sorted(used - {'A', 'B'})}")

    # 越界必须失败（模拟未来改动把候选域换成全期并集/全市场）：直接让 _pick 返回池外票
    pf._pick = lambda ranked: ["Z"]
    try:
        pf.weights()
    except SystemExit as e:
        _assert("不在当期候选池内" in str(e), str(e)[:120])
    else:
        raise AssertionError("[守卫] 池外票应当被拦下")
    print("  ✓ 候选域守卫：只在当期池内选股；越界失败；缺 pools 构造期报错")


def _self_test():
    _case_equivalence()
    _case_non_equal_scheme()
    _case_empty_pool()
    _case_delist_by_exec_day()
    _case_event_mode()
    _case_validation()
    _case_memoized()
    _case_scope_guard()
    test_selector_lookup_not_shared_across_panels()
    print("[validation.backtest.portfolio] ✓ 9 项全部通过")


def test_selector_lookup_not_shared_across_panels():
    """`CrossSectionSelector` 的有效值查表**不能跨面板串用**（2026-11-21 修的缓存 bug）。

    旧实现把查表缓存做成类级单槽 + 只按 `id()` 命中：WFO 折内同时存在多份收益面板，
    单槽会被互相踢掉；`id()` 又可能在面板 GC 后被新对象复用 —— 两者叠加会拿到
    **别人面板的可交易掩码**，表现为某一折从某个执行日起整段漂移、且每次跑结果不同
    （实测同一份代码两次跑出 0.4484 / 0.4516 两组年化）。
    """
    import numpy as np
    import pandas as pd
    from validation.backtest.weighting import CrossSectionSelector

    days = [f"2020{m:02d}{d:02d}" for m in (1, 2) for d in range(1, 11)]
    codes = [f"{i:06d}.SZ" for i in range(10)]
    full = pd.DataFrame(np.zeros((20, 10)), index=days, columns=codes)
    gappy = full.copy()
    gappy.iloc[0, 0] = np.nan                     # 首日少一只票
    a = CrossSectionSelector([], full, 5)
    b = CrossSectionSelector([], gappy, 5)        # 不同面板 → 不能复用 a 的表
    a2 = CrossSectionSelector([], full, 5)        # 再建一次 a（缓存应命中且内容相同）
    n_full = len(a._tradable(days[0], codes))
    n_gappy = len(b._tradable(days[0], codes))
    n_full2 = len(a2._tradable(days[0], codes))
    _assert(n_full == 10 and n_full2 == 10,
            f"[selector] 同一面板两次查表应一致：{n_full} vs {n_full2}")
    _assert(n_gappy == 9,
            f"[selector] 不同面板不能串用查表：有缺失的面板首日应 9 只，实际 {n_gappy}")
    print("  ✓ 有效值查表按面板隔离（跨面板不串用、同面板命中）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
