# -*- coding: utf-8 -*-
"""多因子策略专属指标（测试段 IC）自检：`s6_backtest/strategy_metrics.py`。

跑法：`python test/equity_selection/multifactor/test_strategy_metrics.py`
（IC 内核走 `common.factor_operator.ic_engine.run_ic_vectorized`，本机硬依赖 CUDA）

## 锁什么（对应用户 2026-11-11 的口径要求）

1. **数值对齐**：按调仓频率采样后，IC 与 `scipy.stats.spearmanr(score[t], 期间收益)` 一致；
2. **期间收益口径**：IC 用「信号日 t → 下一个信号日 t2」的**累计**收益（`(t, t2]` 连乘），
   不是 t 当天的日收益，也不是 t2 当天；
3. **不读非信号日打分**：把非信号日的打分改成极端值，IC 不变；
4. **不跨测试段（截断反证）**：把 `span` 之后的收益改成极端值，IC 不变；
   末期若「下一个信号日」越过 `span.end`，该期丢弃（宁可少一期）；
5. **样本不足**：全 NaN 打分 → `ic_n=0`，其余四列 `None`，不抛异常；
6. **provider 契约**：恰好 5 个键、带前缀、`None` 而不是 NaN（保证 JSON 合法）。
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# 本文件在 test/equity_selection/multifactor/ 下：工作区根 = 三层 dirname
_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_WS, "src"))

from equity_selection.multifactor.s6_backtest.strategy_metrics import (  # noqa: E402
    IC_FREQ_OF_MODE, composite_ic_hook, period_ic_series)

CODES = ["A", "B", "C", "D", "E"]
# 2020-01-06(一) ~ 2020-01-31(五)：4 个 ISO 周 → 4 个信号日（周五收盘）
DAYS = [d.strftime("%Y%m%d") for d in pd.bdate_range("2020-01-06", "2020-01-31")]
SIG = ["20200110", "20200117", "20200124", "20200131"]


def _scores():
    """只在信号日给分（非信号日 NaN），四期各自一组截面值。"""
    rows = [[1.0, 2.0, 3.0, 4.0, 5.0],      # 01-10 升序
            [5.0, 4.0, 3.0, 2.0, 1.0],      # 01-17 降序
            [2.0, 5.0, 1.0, 4.0, 3.0],      # 01-24
            [3.0, 1.0, 4.0, 2.0, 5.0]]      # 01-31
    df = pd.DataFrame(np.nan, index=DAYS, columns=CODES, dtype="float64")
    for d, row in zip(SIG, rows):
        df.loc[d] = row
    return df


def _rets(period_rets):
    """`period_rets[i]` = 第 i 期（sig[i] → sig[i+1]）各股收益，落在 t2 当天（其余日 0）。"""
    df = pd.DataFrame(0.0, index=DAYS, columns=CODES, dtype="float64")
    for i, row in enumerate(period_rets):
        df.loc[SIG[i + 1]] = row
    return df


PERIOD_RETS = [
    [0.01, 0.02, 0.03, 0.04, 0.05],      # 与 01-10 升序打分同向 → IC ≈ +1
    [0.05, 0.04, 0.03, 0.02, 0.01],      # 与 01-17 降序打分同向 → IC ≈ +1
    [0.02, 0.05, 0.00, 0.03, 0.04],
]


def _pools():
    return {d: list(CODES) for d in SIG}


def _expected(t_idx, period_idx):
    """用 scipy 独立算第 t_idx 期的 IC（因子取信号日收盘打分，收益取期间累计）。"""
    a = _scores().loc[SIG[t_idx], CODES].to_numpy(dtype="float64")
    b = np.asarray(PERIOD_RETS[period_idx], dtype="float64")
    return float(spearmanr(a, b).correlation)


def main():
    ok = 0

    # ① 数值对齐：两期都在 span 内
    series = period_ic_series(_scores(), _rets(PERIOD_RETS), _pools(), DAYS,
                              freq="weekly", span=("20200106", "20200131"), min_n=5)
    # 最后一个交易日在 `execution_signal_map` 里没有「下一交易日可执行」→ 不成期；
    # 所以 4 个自然周只产生 3 个信号日、2 个持有期（这是日历口径，不是丢样本）。
    assert [d for d, _ in series] == SIG[:2], series
    assert abs(series[0][1] - _expected(0, 0)) < 1e-6, (series, _expected(0, 0))
    assert abs(series[1][1] - _expected(1, 1)) < 1e-6
    ok += 1

    # ② 期间收益口径：t 当天 / t2 之后的收益都不算进这一期
    #    把 01-10（t 当天）与 01-27（t2 之后）改成极端值 → 第 1 期 IC 不变
    dirty = _rets(PERIOD_RETS)
    dirty.loc["20200110"] = [-0.4, 0.3, -0.2, 0.5, -0.1]
    dirty.loc["20200127"] = [0.5, -0.5, 0.4, -0.4, 0.3]
    s2 = period_ic_series(_scores(), dirty, _pools(), DAYS,
                          freq="weekly", span=("20200106", "20200131"), min_n=5)
    assert abs(s2[0][1] - series[0][1]) < 1e-6, "t 当天收益被误计入期间收益"
    ok += 1

    # ③ 不读非信号日打分
    noisy = _scores()
    noisy.loc[[d for d in DAYS if d not in SIG]] = 1e6
    s3 = period_ic_series(noisy, _rets(PERIOD_RETS), _pools(), DAYS,
                          freq="weekly", span=("20200106", "20200131"), min_n=5)
    assert [v for _, v in s3] == [v for _, v in series], "非信号日打分影响了 IC"
    ok += 1

    # ④ 截断反证：span 之后的收益改成极端值 → IC 不变
    cut = _rets(PERIOD_RETS)
    cut.loc[[d for d in DAYS if d > "20200124"]] = 0.5
    s4 = period_ic_series(_scores(), cut, _pools(), DAYS,
                          freq="weekly", span=("20200106", "20200124"), min_n=5)
    assert [d for d, _ in s4] == ["20200110", "20200117"], s4
    assert abs(s4[0][1] - series[0][1]) < 1e-6
    assert abs(s4[1][1] - series[1][1]) < 1e-6
    ok += 1

    # ⑤ 末期丢期：span.end 恰在第 2 个信号日 → 只剩第 1 期（01-17 的下一期 01-24 越界）
    s5 = period_ic_series(_scores(), _rets(PERIOD_RETS), _pools(), DAYS,
                          freq="weekly", span=("20200106", "20200117"), min_n=5)
    assert [d for d, _ in s5] == ["20200110"], s5
    ok += 1

    # ⑥ 样本不足：全 NaN 打分 → 空序列；hook 输出 ic_n=0、其余 None
    empty = pd.DataFrame(np.nan, index=DAYS, columns=CODES, dtype="float64")
    assert period_ic_series(empty, _rets(PERIOD_RETS), _pools(), DAYS,
                            freq="weekly", span=("20200106", "20200131"), min_n=5) == []
    ok += 1

    # ⑦ provider 契约（惰性计算 + 5 列 + 前缀）
    hook = composite_ic_hook(_scores(), _rets(PERIOD_RETS), _pools(), DAYS,
                             span=("20200106", "20200131"), freq="weekly", min_n=5,
                             prefix="test_")
    got = hook(None)
    assert set(got) == {"test_ic_mean", "test_icir", "test_ic_t_nw",
                        "test_ic_win_rate", "test_ic_n"}, got
    assert got["test_ic_n"] == 2.0
    assert abs(got["test_ic_mean"] - float(np.mean([v for _, v in series]))) < 1e-6
    assert got["test_ic_win_rate"] == 1.0          # 两期 IC 全为正
    empty_hook = composite_ic_hook(empty, _rets(PERIOD_RETS), _pools(), DAYS,
                                   span=("20200106", "20200131"), freq="weekly",
                                   min_n=5, prefix="train_")
    e = empty_hook(None)
    assert e["train_ic_n"] == 0.0 and e["train_ic_mean"] is None and e["train_icir"] is None
    assert e["train_ic_t_nw"] is None and e["train_ic_win_rate"] is None
    ok += 1

    # ⑧ 频率映射：四种调仓频率都能落在 ic_criteria 的档位上；未知频率必须报错
    #    （`biweekly` 没有独立阈值档 → 借 weekly，NW 滞后阶更大 = 更保守）
    assert set(IC_FREQ_OF_MODE) == {"daily", "weekly", "biweekly", "monthly"}
    assert IC_FREQ_OF_MODE["biweekly"] == "weekly"
    try:
        composite_ic_hook(_scores(), _rets(PERIOD_RETS), _pools(), DAYS,
                          span=("20200106", "20200131"), freq="quarterly")
    except SystemExit as exc:
        assert "未知调仓频率" in str(exc), exc
    else:
        raise AssertionError("未知调仓频率应当报错，不能静默回落")
    ok += 1

    print(f"[strategy_metrics] ✓ {ok} 组断言全部通过")


if __name__ == "__main__":
    main()
