# -*- coding: utf-8 -*-
"""timings.s6_backtest.scan：**回测辅助件**（扫描表 / 逐折循环）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:timings/s6_backtest/scan.py

**本模块不再有编排入口**：7 步顺序写在 `index/study.py::run_index_strategy`（2026-11-11 起），
这里只提供它用到的零件——

| 零件 | 作用 |
|---|---|
| `scan_rows()` | 全区间扫描表 + IC 表 + 分位表（**样本内参考**） |
| `train_window()` | 折内训练窗起点规则（`target.extend_back`：扩到数据起点 / 等长 / 钉死日期） |
| `run_folds()` | 滚动样本外：逐折重跑 ③~⑤ → 测试窗只评估 → 拼样本外净值 |

「方案 → 仓位」的零件（`Data` / `Plan` / `learn_signal` / `apply_positions` /
`baseline_plan`）2026-11-11 起在 `timings.s5_composite.position_plan`：因子组合完直接产出仓位，
回测只消费 `Plan.pos` / `Plan.ret`，中间不再有独立阶段。

## 防前视（硬契约）

* **扩窗只动起点、不动终点**：`train_window()` 的 `train_end` 恒等于原折训练窗终点，
  所有信息仍严格早于测试窗（不等长折不引入前视，只带来折间口径不一致，`wfo_folds` 用
  `是否扩窗 / 训练窗起点 / 训练交易日` 三列留痕）；
* 筛选与权重**只看训练窗**，且 `timings` 内部先截掉尾部 `rebalance_days` 个交易日；
* 测试窗只用来评估，不参与「选因子 / 定权重 / 选方案」；
* 仓位序列的点-in-time 由 `timings.s5_composite.signals.positions_from_series` 的唯一 `shift(1)` 保证。

## 性能

分位矩阵按实例缓存（`instances × 交易日` 一张表）；折内只 `reindex` 切片；权重学习是矩阵运算；
**无逐日 Python 循环**。
"""
from __future__ import annotations

from typing import Any
import math

import pandas as pd

from validation.wfo import windows as wfo_windows
from timings.s3_single_filter import evaluate as ev
from timings.config.study_types import MIN_TEST_DAYS, TimingStudySpec
from timings.s3_single_filter import screening as s3_stage
from timings.s3_single_filter import stats as screen
from timings.s4_group_filter import group_filtering as ops
from timings.s5_composite import levels as LV

#: 本阶段关键零件（顺序即调用顺序）。7 步编排在 `index/study.py::run_index_strategy`，
#: 本模块只提供它用到的三个零件；步号只用于日志与追溯。
STEPS: tuple[tuple[int, str, str], ...] = (
    (1, "scan", "全区间扫描表 + IC 表 + 分位表（样本内参考）"),
    (2, "folds", "滚动样本外：逐折重跑 ③~⑤，测试窗只评估"),
    (3, "concat", "拼样本外净值"),
)


def _guard_steps() -> None:
    """import 期自检：步号必须 1..N 连续（日志里的「第 N 步」直接读 `STEPS`）。"""
    orders = [n for n, _, _ in STEPS]
    if orders != list(range(1, len(STEPS) + 1)):
        raise SystemExit(f"[timings.s6] STEPS 步号必须 1..{len(STEPS)} 连续：{orders}")


_guard_steps()
from timings.s5_composite import rules as R
from timings.s5_composite import weights as W
# 训练窗尾部截断（防未来收益跨进测试窗）的唯一实现：2026-11-11 起在 s5_composite/pool_screen，
# 预研链路与交付链路的择时因子池（`params.screen`）共用同一处规则。
from timings.s5_composite.pool_screen import fold_fit_days
# 「方案 → 仓位」的零件在 s5（因子组合完直接出仓位）；本模块对外转发这些零件，
# 调用方按 `runner.Data` / `runner.Plan` / `runner.learn_signal` / `runner.apply_positions` 用。
from timings.s5_composite.position_plan import (  # noqa: F401
    BASELINE_LABEL, Data, Plan, apply_positions, baseline_plan, learn_signal,
)
from timings.s5_composite.variants import expand_timings, needs_factor_screen
from timings.s6_backtest import metrics as M
from timings.config.params import ANNUALIZE


def slice_days(series: pd.Series, days: Any) -> pd.Series:
    """按交易日切片（只保留两边都有的日期；不重算、不位移）。"""
    return series.reindex([str(day_text) for day_text in days]).dropna()


def _stats(rets: pd.Series) -> dict:
    """日收益 → 绩效指标（复用 `timings.evaluate.nav_stats`，不另写一套）。"""
    return ev.nav_stats(rets)


def _pos_stats(pos: pd.Series) -> dict:
    """仓位侧统计：平均仓位 / 调仓天数占比 / 年化换手（单边）。"""
    if pos is None or pos.empty:
        return {"avg_position": None, "switch_ratio": None, "annual_turnover": None}
    turn = pos.diff().abs().fillna(0.0)
    years = max(len(pos) / float(ANNUALIZE), 1e-9)
    return {
        "avg_position": float(pos.mean()),
        "switch_ratio": float((turn > 1e-12).mean()),
        "annual_turnover": float(turn.sum() / years),
    }


def _nan_to_none(value: Any) -> Any:
    """NaN / inf → None（JSON 里 NaN 非法）。"""
    try:
        float_value = float(value)
    except (TypeError, ValueError):
        return None
    return float_value if math.isfinite(float_value) else None


def scan_rows(spec: TimingStudySpec, timing_data: Data, plans: Any) -> tuple:
    """**s6 的样本内视图**：全区间扫描表 + IC 表 + 分位表 + 逐方案净值（全部标注为样本内）。"""
    fwd = timing_data.fwd
    rows, ic_rows, q_rows, navs = [], [], [], {}
    for combo_item in plans:
        st = _stats(combo_item.ret)
        ps = _pos_stats(combo_item.pos)
        is_levels = combo_item.levels is not None
        # 「直接给仓位」的方案（levels 档位表 / dual_ma 均线比较）：非满仓日占比对它们有意义
        is_direct = is_levels or bool(combo_item.direct_pos)
        rows.append({
            "方案": combo_item.label, "启用择时": bool(combo_item.scheme != "none"),
            "权重档": combo_item.scheme, "分位窗口": combo_item.norm_window or None,
            "sigmoid": R.describe_sigmoid(combo_item.sigmoid) if combo_item.sigmoid else "无",
            "入选因子数": len(combo_item.labels),
            "入选因子": ", ".join(combo_item.labels),
            "说明": combo_item.describe,
            # 多档位规则：档数 + 非满仓日占比（布尔方案没有"权重"，这两列替代它回显）
            "档数": (len(combo_item.levels) if is_levels
                     else (len(combo_item.buckets) if combo_item.buckets else None)),
            "非满仓日占比": (_nan_to_none(float((combo_item.pos < 1.0 - 1e-12).mean()))
                             if (is_direct and combo_item.pos is not None and len(combo_item.pos)) else None),
            "年化": _nan_to_none(st.get("annual_return")),
            "最大回撤": _nan_to_none(st.get("max_drawdown")),
            "夏普": _nan_to_none(st.get("sharpe")),
            "Calmar": _nan_to_none(st.get("calmar")),
            "平均仓位": _nan_to_none(ps["avg_position"]),
            "调仓天数占比": _nan_to_none(ps["switch_ratio"]),
            "年化换手": _nan_to_none(ps["annual_turnover"]),
            "样本内": True,
        })
        navs[combo_item.label] = (1.0 + combo_item.ret.fillna(0.0)).cumprod()
        if combo_item.labels:
            ic = ev.ic_stats(combo_item.value, fwd,
                             forward_days=int(spec.gates["common"]["rebalance_days"]))
            ic_rows.append({
                "方案": combo_item.label, "权重档": combo_item.scheme,
                "执行周期(日)": spec.gates["common"]["rebalance_days"],
                "样本": ic.get("n"),
                "IC": _nan_to_none(ic.get("ic")), "RankIC": _nan_to_none(ic.get("rank_ic")),
                "t_naive": _nan_to_none(ic.get("t_naive")),
                "t_overlap": _nan_to_none(ic.get("t_overlap")),
                "滚动IC正比例": _nan_to_none(ic.get("pos_ratio")),
            })
            # 分位表沿用第 3 步的分组数（同一口径，不另设数字）
            q = ev.quantile_stats(
                combo_item.value, fwd, n_groups=int(spec.gates["s3_single_filter"]["step3_stratify"]["n_groups"]))
            for _, row_item in q.iterrows():
                q_rows.append({
                    "方案": combo_item.label, "分组": int(row_item["group"]), "样本": int(row_item["n"]),
                    "平均未来收益": _nan_to_none(row_item["mean_fwd"]),
                    "胜率": _nan_to_none(row_item["hit_ratio"]),
                })
    return pd.DataFrame(rows), pd.DataFrame(ic_rows), pd.DataFrame(q_rows), navs


def rank_key(metrics: dict, select: dict) -> Any:
    """选档排序键（越大越好；缺值排最后）：`rank_by` 优先，`tie_break` 决定并列。"""
    keys = [select["rank_by"]] + list(select.get("tie_break") or [])
    return tuple([-(metrics.get(k) if metrics.get(k) is not None else -1e18) for k in keys])


def train_window(days: Any, win: Any, spec: TimingStudySpec) -> tuple:
    """**样本补足的第一级：训练窗起点规则** → `(train_start, train_end, expanded)`。

    | `target.extend_back` | 训练窗起点 | 用途 |
    |---|---|---|
    | `auto`（缺省） | **数据起点** `days[0]` | uniform expanding：窗口长度只由数据可用性决定，与门槛无关（若「刚好补到 `n ≥ min_n` 就停」，窗口长度就成了门槛的函数 = 对同一份数据做规格搜索） |
    | `off` | 原 `train_months` 起点 | 旧行为（等长折、不联网） |
    | `YYYYMMDD` | `min(原起点, 该日期)` | 复现某次跑批：只往前扩到指定日，不越过数据起点 |

    **终点永远取 `win["train"][1]`**：扩窗只动起点、不动终点 → 折内所有决策依赖的信息
    仍严格早于测试窗，不引入前视（`test/timings/test_expand_window.py` 断言）。
    """
    train_end = win["train"][1]
    original = win["train"][0]
    mode = str(getattr(spec, "extend_back", "auto") or "auto")
    if mode == "off":
        start = original
    elif mode == "date":
        pin = str(getattr(spec, "extend_back_start", "") or "")
        start = min(original, pin) if pin else original
    else:                                   # auto = 扩到数据起点（uniform expanding）
        start = days[0]
    if start > train_end:                    # 退化保护：起点不得越过训练窗终点
        start = original
    return start, train_end, start != original


def _load_contrasts(spec: Any) -> dict:
    """按 `spec.bench_pool` 装配**对照买入持有**收益（只作展示，不参与判据）。

    * 一次性装配（折循环之前），逐折只按 `test_days` 切片 → 对照看不到测试窗之外的信息；
    * 装配路径与主择时对象同一条（`load_target`），不新建第二套 loader；
    * 模拟 ETF 与官方宽基都允许；与择时对象相同的键跳过（由 `wfo.buy_hold` 表达）。
    """
    keys = tuple(getattr(spec, "bench_pool", ()) or ())
    if not keys:
        return {}
    from dataclasses import replace

    from timings.s2_preprocess.asset_series import load_target

    out: dict = {}
    for key in keys:
        name = str(key)
        if not name or name == str(getattr(spec, "index", "")):
            continue
        try:
            target = load_target(replace(spec, index=name))
        except TypeError as e:                       # spec 不是 dataclass：明确报错，不静默降级
            raise SystemExit(f"[timings] 对照基准 {name} 装配失败（spec 不可替换）：{e}") from None
        out[name] = target.rets
        print(f"[timings] 对照基准 {name}：{target.label}（{len(target.days)} 日）", flush=True)
    return out


def run_folds(spec: TimingStudySpec, timing_data: Data, instances_by_label: Any, matrix: Any) -> tuple:
    """**s6 的样本外视图**：逐折在训练窗重跑 ③~⑤，测试窗只评估，拼样本外净值。

    折内调的是与 `stages.py` 同名的 stage 函数（`s3_stage.apply_single_filter` /
    `ops.apply_group_filter` / `learn_signal` / `apply_positions`），不是另一套实现。
    """
    days = timing_data.days
    base = baseline_plan(timing_data)
    contrast_rets = _load_contrasts(spec)
    contrast_parts: dict = {}
    enabled_variants = [value for value in expand_timings(spec.timings) if value["enabled"]]
    if not enabled_variants:
        raise SystemExit(
            "[timings] validation.split.mode=wfo 需要至少一档 enabled: true 的择时方案"
            "（否则每折都没有可挑的方案）")
    fold_rows, screen_rows, weight_rows, rule_rows = [], [], [], []
    learned: dict = {}
    oos_parts, bh_parts = [], []
    skipped = []
    fold = spec.fold
    rebalance_days = int(spec.gates["common"]["rebalance_days"])
    # 全部启用档都不吃因子矩阵时跳过 ③④：线性 IC / 单调 / 换手门槛对「尾部布尔规则」
    # 与「价格均线比较」都判不出有意义的东西（跑了只会产出误导性的 screen_folds，
    # 还白烧几十分钟）。判定收敛在 `variants.needs_factor_screen`（与 asset.py 同一处）。
    needs_screen = needs_factor_screen(enabled_variants)
    if not needs_screen:
        print("[timings] 本配置没有 `composite` 档：跳过 ③④ 七步筛选"
              "（线性 IC / 单调 / 换手门槛对尾部布尔规则与价格均线比较无意义），"
              "准入改用各信号自己的口径（rules_folds.csv / 均线比较）", flush=True)
    for fold_month in fold.resolve_months():
        try:
            win = wfo_windows.window(fold_month, days, train_months=fold.train_months,
                                     eval_months=fold.eval_months)
        except SystemExit as e:
            skipped.append({"折": int(fold_month), "原因": str(e).splitlines()[0]})
            print(f"[timings] ⚠️ 跳过折 {fold_month}：{e}", flush=True)
            continue
        # 两段式折几何（2026-11-23）的评估段键是 `eval`；`eval_role` 决定它参与选参还是只验收。
        test_days = wfo_windows.days_between(days, *win["eval"])
        if len(test_days) < MIN_TEST_DAYS:
            skipped.append({"折": int(fold_month),
                            "原因": f"测试窗只有 {len(test_days)} 个交易日（< {MIN_TEST_DAYS}）"})
            print(f"[timings] ⚠️ 跳过折 {fold_month}：测试窗只有 {len(test_days)} 个交易日", flush=True)
            continue
        # 对照买入持有：与主对照同轴切片（只取本折测试窗，不提前看未来）
        for _key, _series in contrast_rets.items():
            contrast_parts.setdefault(_key, []).append(slice_days(_series, test_days))
        # **样本补足第一级**：训练窗起点按 `target.extend_back` 决定（缺省扩到数据起点）。
        # 只动起点、终点不动 → 无前视；`expanded` 写进 `wfo_folds` 以便区分扩窗折 / 原窗折。
        train_start, train_end, expanded = train_window(days, win, spec)
        train_days = wfo_windows.days_between(days, train_start, train_end)

        # ③④ 训练窗内筛因子（门槛真身 config/timings/gates.yaml）
        # **A · 前视修复（2026-11-05）**：喂给 s3/s4 的必须是**折内子矩阵 + 子未来收益**。
        # 此前传的是全样本 matrix/fwd，只有 days 是训练窗 → ①IC/③单调/④换手/⑤共线/⑥增量
        # 都看到了测试窗（实测 icir/mono_ratio 跨 11 折恒定）。尾部再截
        # max(执行周期, 各因子 predict_days) 天，保证「未来收益」不跨进测试窗。
        fit_days, fit_h = fold_fit_days(train_days, spec.instances, rebalance_days)
        frame = None
        if needs_screen:
            sub_matrix = matrix.reindex(pd.Index(fit_days))
            sub_fwd_by_h = {h: series_value.reindex(pd.Index(fit_days)) for h, series_value in timing_data.fwd_by_h.items()}
            fwd_of = screen.fwd_by_label(spec.instances, sub_fwd_by_h)
            frame, s3ctx = s3_stage.apply_single_filter(
                screen.evaluate(sub_matrix, fwd_of, fit_days, instances=spec.instances),
                sub_matrix, fwd_of, fit_days, spec.gates)
            frame = ops.apply_group_filter(frame, s3ctx, sub_matrix, fwd_of, fit_days, spec.gates)
            frame = frame.assign(折=int(fold_month))
            screen_rows.append(frame)
            print(f"[timings] 折 {fold_month}：训练窗 {train_start}~{train_end} {len(train_days)} 日"
                  f"（{'扩窗' if expanded else '等长折'}；折内实际用 {len(fit_days)} 日，"
                  f"尾部截 {fit_h} 日）→ {ops.describe_funnel(frame)}", flush=True)
        else:
            print(f"[timings] 折 {fold_month}：训练窗 {train_start}~{train_end} {len(train_days)} 日"
                  f"（{'扩窗' if expanded else '等长折'}；折内实际用 {len(fit_days)} 日，"
                  f"尾部截 {fit_h} 日）", flush=True)

        # ⑤⑥ 训练窗内定权 + 出仓位
        plans, seen_w = [], set()
        for value in enabled_variants:
            signal = learn_signal(spec, timing_data, value, instances_by_label, frame, matrix, train_days)
            if signal is None:
                print(f"[timings] ⚠️ 折 {fold_month} 跳过方案 {value['label']}："
                      f"分位窗口 {value['params'].get('norm_window')} 没有入选因子", flush=True)
                continue
            plan = apply_positions(signal, timing_data)
            plans.append(plan)
            key = (plan.scheme, plan.norm_window, tuple(plan.labels))
            if plan.weights and key not in seen_w:
                seen_w.add(key)
                weight_rows.append(W.to_frame(plan.weights, scheme=plan.scheme, fold=int(fold_month)))
            if plan.rule_stats is not None and len(plan.rule_stats):
                rule_rows.append(plan.rule_stats.assign(折=int(fold_month), 方案=plan.label))
        if not plans:
            skipped.append({"折": int(fold_month), "原因": "训练窗没有任何因子通过门槛"})
            print(f"[timings] ⚠️ 跳过折 {fold_month}：训练窗没有因子通过筛选门槛", flush=True)
            continue

        # 训练窗内选档
        best, best_key = None, None
        for combo_item in plans:
            k = rank_key(_stats(slice_days(combo_item.ret, train_days)), spec.select)
            if best_key is None or k < best_key:
                best, best_key = combo_item, k
        if best.levels is not None:
            # 冻结闭环：把该折最终采用的档位原样存下来（可直接粘回 `params.levels`）
            learned[int(fold_month)] = {"方案": best.label, "levels": LV.to_params(best.levels)}

        # 测试窗只评估；训练/测试两段都用统一的 9 列口径（timings.s6_backtest.metrics）
        row = {
            "折": int(fold_month),
            "训练窗": f"{train_start}~{train_end}",
            "训练窗起点": train_start,
            "训练窗终点": train_end,
            "是否扩窗": bool(expanded),
            "测试窗": "~".join(str(item) for item in win["eval"]),
            "训练交易日": len(train_days), "测试交易日": len(test_days),
            "入选因子数": len(best.labels),
            "选中方案": best.label,
            "选中权重档": best.scheme,
            "入选因子": ", ".join(best.labels),
        }
        train_eval_days = screen._usable_days(train_days, rebalance_days)
        row.update(M.segment_row(
            "训练段", slice_days(best.ret, train_eval_days), slice_days(best.pos, train_eval_days),
            slice_days(base.ret, train_eval_days)))
        row.update(M.segment_row(
            "测试段", slice_days(best.ret, test_days), slice_days(best.pos, test_days),
            slice_days(base.ret, test_days)))
        row["训练段_年化"] = row.get("训练段年化")
        row["测试段_年化"] = row.get("测试段年化")
        fold_rows.append(row)
        oos_parts.append(slice_days(best.ret, test_days))
        bh_parts.append(slice_days(base.ret, test_days))

    if not fold_rows:
        raise SystemExit(
            "[timings] 没有任何折跑出结论（全部被跳过）："
            f"检查 validation.split 的折月、数据覆盖期与筛选门槛（skipped={skipped}）")
    oos = pd.concat(oos_parts).sort_index()
    bh = pd.concat(bh_parts).sort_index()
    oos_nav = pd.DataFrame({
        "择时(样本外拼接)": (1.0 + oos.fillna(0.0)).cumprod(),
        "买入持有(同区间)": (1.0 + bh.fillna(0.0)).cumprod(),
    })
    summary = {
        "n_folds": len(fold_rows),
        "skipped": skipped,
        "learned_levels": learned,
        "period": [str(oos.index[0]), str(oos.index[-1])],
        "timings": {k: _nan_to_none(value) for k, value in _stats(oos).items()},
        "buy_hold": {k: _nan_to_none(value) for k, value in _stats(bh).items()},
    }
    summary["excess_annual"] = _nan_to_none(
        (summary["timings"].get("annual_return") or float("nan"))
        - (summary["buy_hold"].get("annual_return") or float("nan")))
    # 样本外信息比率（2026-11-07）：择时拼接序列 vs 同区间买入持有，与分段表同一实现。
    # 只进报告，不参与任何判定（历史 `excess_annual` 保留不动）。
    summary["information_ratio"] = _nan_to_none(M.segment_ir(oos, bh))
    # 年化让渡 / 回撤改善（派生字段：只做算术，不改任何既有读数）。
    # 语义：让渡 = 买入持有年化 − 择时年化（正 = 牺牲年化）；改善 = |买入持有 MDD| − |择时 MDD|（正 = 回撤更浅）；
    # 比值 = 让渡 / 改善（pp/pp），改善 ≤ 0 时无意义 → None。
    _bh_ar = summary["buy_hold"].get("annual_return")
    _tm_ar = summary["timings"].get("annual_return")
    _bh_mdd = summary["buy_hold"].get("max_drawdown")
    _tm_mdd = summary["timings"].get("max_drawdown")
    _give_up = _improve = None
    if _bh_ar is not None and _tm_ar is not None:
        _give_up = float(_bh_ar) - float(_tm_ar)
    if _bh_mdd is not None and _tm_mdd is not None:
        _improve = abs(float(_bh_mdd)) - abs(float(_tm_mdd))
    _ratio = (_give_up / _improve
              if _give_up is not None and _improve is not None and _improve > 0 else None)
    summary["timing_tradeoff"] = {
        "annual_give_up": _nan_to_none(_give_up),
        "mdd_improvement": _nan_to_none(_improve),
        "give_up_per_mdd": _nan_to_none(_ratio),
    }
    # 对照买入持有（`backtest.benchmark_pool`）：同折集、同区间；只作展示、不参与判据。
    contrasts = {}
    for _key, _parts in contrast_parts.items():
        if not _parts:
            continue
        contrasts[_key] = {k: _nan_to_none(v)
                           for k, v in _stats(pd.concat(_parts).sort_index()).items()}
    if contrasts:
        summary["contrasts"] = contrasts
    return (pd.DataFrame(fold_rows), oos_nav, summary,
            pd.concat(screen_rows, ignore_index=True) if screen_rows else pd.DataFrame(),
            pd.concat(weight_rows, ignore_index=True) if weight_rows else pd.DataFrame(),
            pd.concat(rule_rows, ignore_index=True) if rule_rows else pd.DataFrame())


__all__ = ["STEPS", 
    "BASELINE_LABEL", "Data", "Plan", "apply_positions", "baseline_plan", "fold_fit_days",
    "learn_signal", "rank_key", "run_folds", "scan_rows", "slice_days", "train_window",
]  # 前六个转自 `timings.s5_composite.position_plan`
