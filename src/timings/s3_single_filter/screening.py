# -*- coding: utf-8 -*-
"""timings.s3_single_filter.screening：**第 3 阶段编排（单因子筛查 ①~④）**。

对应选股 `s3_single_filter/screening.py` 的位置：把「基础统计 → IC → 稳定性 → 分层 → 换手」
串起来，产出带四步判定列的宽表。**后三步（共线 / 增量 / 折外）在
`s4_group_filter/group_filtering.py`**，它调用本模块再把结果接上（阶段单向依赖：s4 → s3）。

本模块只做编排：算子分别在 `ic.py` / `stability.py` / `stratify.py` / `turnover.py`，
其中 IC / 稳定性 / 换手判定直接调 `common.factor_operator`（中立层，与选股同一份实现）。

**两处「按因子自己的 predict_days」的口径串联**（2026-11-05 用户决议）：
① IC 判定按 h 抽稀成独立观测（在 `ic.py` 内做）；③ 分层同样按 h 抽稀，并把 `sign`
当方向传进去（反向因子翻分位后再判单调）。两者都从 `frame` 的 `predict_days` / `sign`
列取。
"""
from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from timings.s3_single_filter.ic import ic_gate, ic_panel
from timings.s3_single_filter.stability import stability_gate
from timings.s3_single_filter.stratify import monotonicity_gate
from timings.s3_single_filter.turnover import signal_turnover, tradability_gate

#: 本阶段关键步骤（顺序即执行顺序）。timings 不落 `result/` 分步编号产物，
#: 因此没有选股侧 `artifacts.STAGE_STEPS` 那样的绑定；步号只用于日志与追溯。
STEPS: tuple[tuple[int, str, str], ...] = (
    (1, "ic", "IC / ICIR 粗筛"),
    (2, "stability", "稳定性"),
    (3, "stratify", "分层单调性"),
    (4, "tradability", "换手 / 可交易性"),
)


def _guard_steps() -> None:
    """import 期自检：步号必须 1..N 连续（日志里的「第 N 步」直接读 `STEPS`）。"""
    orders = [n for n, _, _ in STEPS]
    if orders != list(range(1, len(STEPS) + 1)):
        raise SystemExit(f"[timings.s3] STEPS 步号必须 1..{len(STEPS)} 连续：{orders}")


_guard_steps()


def _step1_ic(out: pd.DataFrame, matrix: pd.DataFrame,
              fwd_of: Mapping[str, pd.Series], labels: Sequence[str], *,
              window: int, criteria: Mapping, predict_days: Mapping[str, int],
              n_days: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """① IC 粗筛（伪 IC 面板只算一次，⑦ 折外确认复用同一份；判定按独立观测数）。

    `n_days` 只用于 `n_cap` / `sample_short` 两列归因（「样本天花板」vs「因子弱」），
    不参与判定；它是本次筛选实际使用的交易日（全样本视图 = 全区间，折内 = 训练窗）。
    """
    panel = ic_panel(matrix[[column_name for column_name in labels if column_name in matrix.columns]], fwd_of, window)
    out = out.merge(ic_gate(labels, panel, criteria=criteria, predict_days=predict_days,
                            span_days=n_days, ic_window=window),
                    on="实例", how="left")
    # ICIR 缺失（缺分位序列 / 样本不足）的实例**不进 map**：下游共线/增量按 `.get(id, nan)` 取，
    # 放进 None 会让中立层算子的 `float(None)` 崩（2026-11-05 实测 test_funnel 触发）。
    icir = {row_item["实例"]: row_item["icir"] for _, row_item in out.iterrows()
            if row_item["icir"] is not None and pd.notna(row_item["icir"])}
    return out, panel, icir


def _step2_stability(out: pd.DataFrame, matrix: pd.DataFrame,
                     fwd_of: Mapping[str, pd.Series], labels: Sequence[str],
                     days: Sequence[str], *, window: int, rebalance_days: int,
                     predict_days: Mapping[str, int], criteria: Mapping) -> pd.DataFrame:
    """② 稳定性（段长按「交易日 / 因子 predict_days」逐组折算；panel 保持日频，不抽稀）。"""
    st = stability_gate(matrix, fwd_of, labels, days, window=window,
                        rebalance_days=rebalance_days,
                        predict_days=predict_days, criteria=criteria)
    return out.merge(st, on="实例", how="left")


def _step3_stratify(out: pd.DataFrame, matrix: pd.DataFrame,
                    fwd_of: Mapping[str, pd.Series], labels: Sequence[str], *,
                    directions: Mapping[str, int], predict_days: Mapping[str, int],
                    criteria: Mapping) -> pd.DataFrame:
    """③ 分层单调性（组数是本步的度量口径；未来收益与分层都按 predict_days 抽稀，反向因子翻分位）。"""
    mo = monotonicity_gate(matrix, fwd_of, labels,
                           n_groups=int(criteria["n_groups"]),
                           min_mono=float(criteria["min_mono"]),
                           min_group_obs=int(criteria["min_group_obs"]),
                           directions=directions, predict_days=predict_days)
    return out.merge(mo, on="实例", how="left")


def _step4_tradability(out: pd.DataFrame, matrix: pd.DataFrame,
                       labels: Sequence[str], *, criteria: Mapping) -> pd.DataFrame:
    """④ 换手 / 可交易性。"""
    turn = {label_key: signal_turnover(matrix, label_key) for label_key in labels}
    tr = tradability_gate(matrix, turn, labels, criteria=criteria)
    return out.merge(tr, on="实例", how="left")


def apply_single_filter(frame: pd.DataFrame, matrix: pd.DataFrame,
                        fwd_of: Mapping[str, pd.Series],
                        days: Sequence[str], gates: Mapping) -> tuple:
    """在 `stats.evaluate` 的基础统计上跑 ①IC → ②稳定性 → ③分层 → ④换手。

    `fwd_of` = `{实例 label: 未来收益}`（各因子按自己声明的 predict_days 取，
    见 `stats.fwd_by_label`）。
    `frame` 必须带 `predict_days` 列（`stats.evaluate` 已输出）；缺列按执行口径
    `common.rebalance_days` 兜底，并在日志里提示（防止调用方漏传导致口径静默退回一刀切）。

    返回 `(out, ctx)`：`ctx` 给 `s4_group_filter.group_filtering` 继续用
    （`labels` / `icir` / `panel`）。
    """
    out = frame.copy()
    labels = out["实例"].astype(str).tolist()
    common = gates["common"]
    window = int(common["ic_window"])
    rebalance_days = int(common["rebalance_days"])
    s3 = gates["s3_single_filter"]
    if "predict_days" in out.columns:
        predict_days = {str(row_item["实例"]): int(row_item["predict_days"] or rebalance_days)
                        for _, row_item in out.iterrows()}
    else:
        print("[timings] ⚠️ 筛选表缺 predict_days 列（应按因子声明取预测期），"
              f"退回执行周期 {rebalance_days} 日", flush=True)
        predict_days = {label_key: rebalance_days for label_key in labels}
    # 方向：+1 正向 / -1 反向（`stats.evaluate` 的 sign = sign(rank_ic)）。
    # 缺列或 None 时按 +1（等价于旧口径「只认正向单调」），不静默改符号。
    directions = ({str(row_item["实例"]): (int(row_item["sign"]) if pd.notna(row_item.get("sign")) else 1)
                   for _, row_item in out.iterrows()} if "sign" in out.columns
                  else {label_key: 1 for label_key in labels})

    panel = None
    icir: dict = {}
    for _no, name, _desc in STEPS:
        if name == "ic":
            out, panel, icir = _step1_ic(
                out, matrix, fwd_of, labels, window=window,
                criteria=s3["step1_ic"], predict_days=predict_days, n_days=len(days))
        elif name == "stability":
            out = _step2_stability(
                out, matrix, fwd_of, labels, days, window=window,
                rebalance_days=rebalance_days, predict_days=predict_days,
                criteria=s3["step2_stability"])
        elif name == "stratify":
            out = _step3_stratify(
                out, matrix, fwd_of, labels, directions=directions,
                predict_days=predict_days, criteria=s3["step3_stratify"])
        elif name == "tradability":
            out = _step4_tradability(out, matrix, labels, criteria=s3["step4_tradability"])
        else:  # pragma: no cover - `STEPS` 与分支不同步时立刻暴露
            raise SystemExit(f"[timings.s3] STEPS 声明了未实现的步骤 {name!r}")

    return out, {"labels": labels, "icir": icir, "panel": panel,
                 "directions": directions, "predict_days": predict_days}


__all__ = ["STEPS", "apply_single_filter"]
