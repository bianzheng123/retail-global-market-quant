# -*- coding: utf-8 -*-
"""排名缓冲带自检：`validation.backtest.portfolio.Portfolio._pick`（纯 CPU，无 GPU / 不读盘）。

跑法：`python test/validation/backtest/test_hold_buffer.py`

覆盖的契约（对应 `docs/02_开发infra/模块_执行总览与选股链路.md`「换手与成本」章）：
  1. **`buffer = 1.0` 逐位等价旧行为**：`_pick(ranked) == ranked[:top_n]`，
     即「关闭缓冲带 = 每期重选前 N 只」，存量实验净值不得变化；
  2. **`buffer > 1` 只留「仍在缓冲区内的老票」**：掉出前 K 名的老票必卖，
     前 K 名内的老票必留（这是换手下降的唯一来源，与信号强弱无关）；
  3. **空位按排名补新票**：持仓数恒为 `min(top_n, len(ranked))`，不会被缓冲带放大；
  4. **无前视**：`_pick` 只吃「当日 ranked + 上一期 picks」，不碰其它状态；
  5. 非法参数（`hold_buffer < 1.0`）直接 `SystemExit`，不静默当 1.0。
"""
import os
import sys

import pandas as pd

# 本文件在 test/validation/ 下：工作区根 = 三层 dirname（test/<包>/file.py）
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from validation.backtest.portfolio import Portfolio  # noqa: E402


def _builder(top_n, buffer):
    """只测 `_pick`：给空面板 + 占位池（`_pick` 不依赖面板/池，只吃 ranked + 上一期名单）。

    ⚠️ 2026-11-13 起 composite 模式**必须给 `pools`**（缺池 ≠ 当日无成员，构造期直接报错）；
    这里给一个占位池仅为过构造校验，`_pick` 不读它。
    """
    stub = pd.DataFrame(index=["20200101"], columns=["x"])
    return Portfolio("hb", mode="composite", trade_days=["20200101"], exec_signal={},
                     holding_weight="equal", pools={"20200101": {"x"}},
                     panels=[stub], ret_panel=stub,
                     top_n=top_n, hold_buffer=buffer)


def check_buffer_off_equals_legacy():
    """buffer=1.0：每期都等于「直接取前 top_n」。"""
    b = _builder(3, 1.0)
    for ranked in (["a", "b", "c", "d"], ["d", "c", "b", "a"], ["a"]):
        picks = b._pick(ranked)
        assert picks == ranked[:3], (ranked, picks)
        b._last_picks = list(picks)          # 逐期推进（与 weights() 的状态机一致）


def check_buffer_keeps_old_names():
    """buffer=2.0（top_n=3 → K=6）：老票只要还在前 6 名就留下。"""
    b = _builder(3, 2.0)
    b._last_picks = ["a", "b", "c"]
    # a 掉到第 5 名（仍在 K=6 内 → 留），c 掉到第 8 名（出缓冲区 → 卖），b 仍第 1
    ranked = ["b", "x", "y", "z", "a", "w", "v", "c", "d", "e"]
    picks = b._pick(ranked)
    assert picks[0] == "b" and "a" in picks, picks          # 老票 b / a 保留
    assert "c" not in picks, picks                          # 掉出前 6 名的 c 被卖
    assert len(picks) == 3, picks                           # 持仓数不变
    assert picks == ["b", "x", "a"], picks                  # 输出按当日排名排序（b1 / x2 / a5）


def check_fill_by_rank():
    """空位按排名补最优新票（不是按名字/按上一期顺序）。"""
    b = _builder(2, 2.0)
    b._last_picks = ["a", "b"]
    picks = b._pick(["n1", "n2", "a", "b"])                 # a/b 在第 3/4 名，K=4 → 都留
    assert picks == ["a", "b"], picks
    b._last_picks = ["b"]
    picks = b._pick(["n1", "n2", "n3", "b"])                # b 在第 4 名（K=4 → 留）
    assert picks == ["n1", "b"], picks                      # 空 1 位补排名最高的 n1（输出按排名序）


def check_all_sold_when_out_of_zone():
    """老票全部跌出 K 名 → 完全按当日排名重选（等价换名单）。"""
    b = _builder(2, 1.5)                                    # K=3
    b._last_picks = ["a", "b"]
    picks = b._pick(["m1", "m2", "m3", "a", "b"])
    assert picks == ["m1", "m2"], picks


def check_empty_and_short():
    """空名单 / 候选不足：不抛错，持仓数取可用值。"""
    b = _builder(3, 2.0)
    assert b._pick([]) == [], b._pick([])
    b._last_picks = ["a"]
    assert b._pick(["x", "a"]) == ["x", "a"]                # 候选 2 只 < top_n 3：全取（排名序）


def check_bad_param():
    """hold_buffer < 1.0 直接报错。"""
    for bad in (0.9, 0.0, -1):
        try:
            _builder(3, bad)
        except SystemExit:
            continue
        raise AssertionError(f"hold_buffer={bad} 未报错")


def main():
    checks = [
        ("buffer=1.0 等价旧行为", check_buffer_off_equals_legacy),
        ("buffer>1 保留缓冲区内老票", check_buffer_keeps_old_names),
        ("空位按排名补新票", check_fill_by_rank),
        ("老票全出缓冲区则重选", check_all_sold_when_out_of_zone),
        ("空/短名单", check_empty_and_short),
        ("非法参数", check_bad_param),
    ]
    for name, fn in checks:
        fn()
        print(f"  ✓ {name}")
    print(f"\n[hold-buffer] ✓ {len(checks)} 组断言全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
