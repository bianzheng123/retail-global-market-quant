# -*- coding: utf-8 -*-
"""timings.s3_single_filter.ic：**第 1 步 IC 粗筛**（时序口径，调 `common.factor_operator`）。

选股看截面（每期跨股票），择时看时序（跨期单序列）：本模块把「滚动 IC 序列」当作选股的
:「每期截面 IC 序列」，直接调中立层 `common.factor_operator.s3_single_filter.ic.summarize_ic`（`summarize_ic`
底层是 `common.factor_operator.ic_engine.summarize_values`，与选股**同一份** Newey-West 实现）。

**五条件 AND**（任一项不过即淘汰）：样本 `min_n` / `|IC 均值|` / `|ICIR|` / `|NW-t|` /
方向一致率 `pos_min`。`ic_spearman_abs`（原 `ic_abs`，2026-11-16 改名）比的是
**滚动 IC 序列均值**，不是全窗标量 RankIC。

## 门槛按预测期分档（2026-11-05 用户决议）

`step1_ic` 只有一层：`by_predict_days.{1,5,20,60}` 各 5 键。
NW 滞后阶（原 `common.nw_max_lag`）已于 2026-11-16 删除，改由书 p65 式(2.65)
`J = ⌊4×(T/100)^(2/9)⌋` 按序列期数现算（`ic_engine.nw_lag_auto`）。
为什么必须分档：同一套门槛对不同频率的严格度完全不同——实测同一份 `screen.csv` 上
h=5 档通过 75/78（96%），h=20 档只通过 9/63（14%）；`|IC|≥0.02` 对日频几乎无约束
（h=5 的 P10 就有 0.071），对月频却低于其中位数（P50=0.041）。
取档入口唯一：`timings.config.params.ic_criteria()`，**按因子自己的 `predict_days`**
（不是 `common.rebalance_days` 执行周期）。

## 计量单位：独立观测数（2026-11-05 用户决议）

滚动 IC 序列是**日频重叠**的：`predict_days=20` 时相邻 20 个 IC 值几乎由同一批未来收益算出，
序列长度 3900 天里只有约 195 个**独立**观测。此前按「日频条数」判样本（`min_n=250`）+ 再除
`h` 算 `n_eff`，等于对低频因子双重折扣——实测 5 年训练窗 `1141/20 = 57.05 < 60`，
`predict_days=20` 的宏观因子在所有折被结构性判死，与信号强弱无关。

现在改为：**先按因子自己的 `predict_days` 抽稀（`iloc[::h]`），再算全部统计量与判门槛**。
抽稀后 `n` 就是独立观测数，不再做任何 `/h` 换算：
`min_n` 直接比独立观测数（缺省 48 ≈ 4 年月度观测）；ICIR 与 NW-t 在独立序列上无需重叠校正
（实测抽稀前后 ICIR 几乎不变，见 `test/timings/test_screen_weights.py` 的自检）。

`icir_raw` 保留为**日频重叠序列**的 ICIR（旧口径对照），`icir_adj` 是它的 `/√h` 旧校正值
（仅报告对照，**不参与判定**）；`n_roll` 是日频条数、`n_eff` 是抽稀后的独立观测数。

`n_cap` / `sample_short`（2026-11-05 新增）是**归因列、不参与判定**：`n_cap` = 当前训练窗
跨度下该档能达到的独立观测数上界（`s2_preprocess.sufficiency.n_cap`）；`sample_short` =
「挂了 `min_n`」且「上界也不够」→ 说明是**样本天花板**判死，而不是因子弱。
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from common.factor_operator.s3_single_filter.ic import IC_CONDITIONS, judge_ic, summarize_ic
from timings.config.params import ic_criteria
from timings.s2_preprocess import sufficiency
from timings.s3_single_filter import evaluate as ev


def ic_series_by_label(matrix: pd.DataFrame, fwd: pd.Series, window: int) -> pd.Series:
    """单个实例的**时序 IC 序列**（滚动 `window` 日相关）；选股侧对应「每期截面 IC」。"""
    return ev.ic_series(matrix, fwd, window=int(window))


def summarize(ic_values: Any, label: str,
              max_lag: Any = None, small_sample: Any = None) -> dict:
    """调中立层的 `summarize_ic` 算 `ic_mean / icir / t / n`（与选股统计口径完全一致）。

    `small_sample` 给了就产出判定用的 `ic_stat_hac` / `stat_crit` / `stat_method`
    （`n < n_cut` 走AR 残差块均值（MBB，不做 studentization），否则 NW + 正态分位）。
    """
    vals = [float(ic_value) for ic_value in np.asarray(ic_values, dtype="float64") if np.isfinite(ic_value)]
    return summarize_ic(vals, label, max_lag=max_lag, small_sample=small_sample)


def ic_panel(matrix: pd.DataFrame, fwd_of: Mapping[str, pd.Series], window: int) -> pd.DataFrame:
    """伪 IC 面板 `日期 × 实例`（每列 = 该实例的滚动 IC 序列）。

    这是把「时序」塞进选股截面算子（`common.factor_operator.s3_single_filter.stability.screen_stability`）的关键：
    它本来的行是交易日、列是因子 id，值是该日的 IC——择时的列就是「因子实例」，
    值同样是 IC，只是由滚动窗算出。

    `fwd_of` = `{实例 label: 未来收益}`，**逐列取各自 predict_days 的那一条**
    （宏观月频用 20 日、日频量价用 5 日；共用一个 fwd 就是口径错配）。

    ⚠️ 本 panel 保持**日频**（不抽稀）：`②稳定性` 的行情段折算与 `⑦折外确认` 的自然年切折
    都依赖「行 = 交易日」的语义。抽稀只发生在 `ic_gate` 的判定统计前。
    """
    cols = {}
    for label in matrix.columns:
        fwd = fwd_of.get(str(label))
        if fwd is None:
            continue
        ic_series = ev.ic_series(matrix[label], fwd, window=int(window))
        if len(ic_series):
            cols[str(label)] = ic_series
    return pd.DataFrame(cols) if cols else pd.DataFrame()


def thinning_step(predict_days: int) -> int:
    """抽稀步长 = 因子自己的 `predict_days`（h=5 → 每 5 个日频 IC 取 1 个 = 独立观测）。"""
    return max(int(predict_days), 1)


def independent(series: pd.Series, predict_days: int) -> pd.Series:
    """日频滚动 IC 序列 → 独立观测序列（`iloc[::h]`；h=1 原样返回）。"""
    step = thinning_step(predict_days)
    ic_series = pd.Series(series, dtype="float64")
    return ic_series.iloc[::step] if step > 1 else ic_series


def ic_gate(labels: Sequence[str], panel: pd.DataFrame, *,
            criteria: Mapping,
            predict_days: Mapping[str, int] = None,
            span_days: int = None,
            ic_window: int = None) -> pd.DataFrame:
    """第 ① 步：**按独立观测数**的五条件判定（复用 `common.factor_operator.summarize_ic`）。

    | 条件 | 门槛键 | 口径 |
    |---|---|---|
    | 样本 | `min_n` | **抽稀后**（独立观测数）有效样本 |
    | 预测力 | `ic_spearman_abs` | `|ic_mean|`（独立观测序列均值，不是全窗标量 RankIC） |
    | 稳定性 | `icir_abs` | `|mean / std|`（独立观测序列，**不做 /√h**） |
    | 显著性 | `t_alpha`（二分，**不在档内**） | `|ic_stat_hac|` 比现算的 `stat_crit`：`n≥n_cut` 为 Newey-West t，临界值取配置常量 `large_n`（当前 2.0）；`n<n_cut` 为 AR 残差块均值（MBB），判自助 p `< small_n` |
    | 方向一致 | `pos_min` | `max(IC>0 占比, IC<0 占比)`——反向因子不被一票否决 |

    前 4 键**每一档各有一份**（`criteria["by_predict_days"][h]`），按实例自己的
    `predict_days` 取档（缺档 → `SystemExit`）；显著性判据是二分块（`criteria["t_alpha"]`），
    四档共用、只按独立观测数 n 选支。
    `predict_days` = `{实例 label: 该因子声明的预测期}`；缺省按 1（不抽稀、取 h=1 档）。
    返回 `实例 / ic_mean / icir / icir_raw / icir_adj / ic_stat_hac / stat_crit / stat_method /
    ic_t_nw / win_ratio / n_roll / n_eff / n_cap / min_n / sample_short / ic_pass / ic_fail`
    ——判定用 `icir`（独立观测）与 `ic_stat_hac`/`stat_crit`，`icir_raw` / `icir_adj` /
    `ic_t_nw` 只作旧口径对照。

    **`n_cap` / `sample_short` 只是归因列，不参与判定**（2026-11-05）：
    `n_cap` = 该训练窗跨度下这个档能达到的独立观测数上界（`sufficiency.n_cap`），
    `sample_short` = 「挂了 `min_n`」且「上界也不够」→ 说明是**样本天花板**判死，
    而不是因子弱。调用方不传 `span_days` / `ic_window` 时两列为 `None` / `False`（旧行为不变）。
    `predict_days` 不进返回值（上游 `stats.evaluate` 的 `frame` 已有该列，重复会在 merge 撞名）。
    """
    step1 = dict(criteria or {})
    hz = {str(k): max(int(ic_value), 1) for k, ic_value in dict(predict_days or {}).items()}
    span = None if span_days is None else max(int(span_days), 0)
    win = None if ic_window is None else max(int(ic_window), 1)
    rows = []
    for label in [str(label_key) for label_key in labels]:
        h = hz.get(label, 1)
        # **按因子自己的 predict_days 取档**（2026-11-05）：同一套门槛对不同频率的严格度
        # 差异极大（实测 h=5 档 75/78 通过、h=20 档 9/63 通过），必须分档。
        crit = ic_criteria(step1, h)
        min_n = int(crit["min_n"])
        cap = None if (span is None or win is None) else sufficiency.n_cap(span, h, win)
        if label not in panel.columns:
            rows.append({"实例": label, "ic_mean": None, "icir": None,
                         "icir_raw": None, "icir_adj": None, "ic_t_nw": None,
                         "win_ratio": None, "n_roll": 0, "n_eff": 0.0,
                         "n_cap": cap, "min_n": min_n, "sample_short": False,
                         "ic_pass": False, "ic_fail": "缺分位序列"})
            continue
        dense = pd.Series(panel[label], dtype="float64")
        sparse = independent(dense, h)
        info = summarize(sparse, label, small_sample=crit["small_sample"])
        dense_info = summarize(dense, label)
        pos = info.get("ic_pos_ratio")
        win_ratio = (max(float(pos), 1.0 - float(pos))
                     if pos is not None and np.isfinite(float(pos)) else None)
        n = int(info.get("n") or 0)                       # 独立观测数
        n_roll = int(dense_info.get("n") or 0)            # 日频条数（旧口径，仅对照）
        ic_mean, icir = info.get("ic_mean"), info.get("icir")
        # 判定用 t（按独立观测数分档：n<n_cut → AR 残差块均值（MBB））；`ic_t_nw` 保留为诊断列
        t_stat, stat_crit = info.get("ic_stat_hac"), info.get("stat_crit")
        icir_raw = dense_info.get("icir")
        icir_adj = (None if icir_raw is None or not np.isfinite(icir_raw)
                    else float(icir_raw) / (math.sqrt(h) if h > 1 else 1.0))
        # 判定核在 `common.factor_operator.s3_single_filter.ic.judge_ic`（选股同一份）：
        # 择时**含 min_n**（独立观测数下限）、比较符是 `>=`（选股是严格 `>`）。
        # `t_abs` 比的是 `ic_stat_hac` 与现算的 `stat_crit`。
        verdict = judge_ic(
            {"n": n, "ic_mean": ic_mean, "icir": icir, "ic_stat_hac": t_stat,
             "stat_crit": stat_crit, "win_ratio": win_ratio},
            crit, conditions=IC_CONDITIONS, comparator=">=")
        rows.append({"实例": label, "ic_mean": ic_mean, "icir": icir,
                     "icir_raw": icir_raw, "icir_adj": icir_adj,
                     "ic_stat_hac": t_stat, "stat_crit": stat_crit,
                     "stat_method": info.get("stat_method"), "ic_t_nw": info.get("ic_t_nw"),
                     "win_ratio": win_ratio, "n_roll": n_roll, "n_eff": float(n),
                     "n_cap": cap, "min_n": min_n,
                     "sample_short": bool(n < min_n and cap is not None and cap < min_n),
                     "ic_pass": verdict["pass"], "ic_fail": verdict["fail_on"]})
    return pd.DataFrame(rows)


__all__ = ["ic_gate", "ic_panel", "ic_series_by_label", "independent", "summarize",
           "thinning_step"]
