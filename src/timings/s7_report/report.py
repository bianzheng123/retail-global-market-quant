# -*- coding: utf-8 -*-
"""timings.s7_report.report：**择时研究 HTML 报告**（自包含、离线可开）。
📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:timings/s7_report/report.py

**库模块**（无可执行入口）：被 `index/study.py::step7_report` 调用。

报告只读**已落盘的产物**（`screen.csv` / `scan.csv` / `ic.csv` / `quantile.csv` /
`screen_folds.csv` / `weights_folds.csv` / `wfo_*.csv` / `nav_<方案>.csv`）——不在渲染阶段
重算任何指标，因此「报告说的事」与「表里的数」永远是同一份。

章节顺序（= 读结论的顺序）：

1. 口径（择时对象 / 区间 / 成本 / **七步筛选门槛** / sigmoid→buckets 的先后 / 样本外机制）
2. 因子筛选（**七步漏斗计数** + **按因子类别的漏斗矩阵与类别小结** + 逐实例判定明细
   + 淘汰原因分布 + 按类别计数的逐折漏斗）
3. 结论速览（样本内 top + 样本外拼接 vs 买入持有）
4. 净值曲线（各方案 + 买入持有基线；样本外拼接）
5. 因子预测力（IC / RankIC / t_overlap）与分位单调性
6. 权重（每折每档学到的权重）
7. 滚动样本外逐折
8. 扫描全表
9. 怎么读这张表（已知坑）

渲染统一走 `src/rendering/html/`（构件 + 图表），不手写 HTML 骨架。
"""
from __future__ import annotations

import os

import pandas as pd
from typing import Any, Optional

from rendering.html import Report, charts
from timings.factors import CATEGORIES, category_of
from timings.s7_report import artifacts as art
from timings.s6_backtest.metrics import METRIC_COLUMNS

#: 类别 → 中文展示名（来源：`timings/factors/__init__.py` 的因子库表格；属「词汇」不是阈值）
CATEGORY_LABELS = {
    "trend": "趋势", "momentum": "动量振荡", "volatility": "波动率",
    "position": "位置回撤", "volume": "量能资金", "breadth": "市场宽度",
    "valuation": "估值情绪", "macro": "宏观状态", "seasonality": "季节日历",
}
#: 认不出类别时的兜底名（旧产物 / 新因子都不让报告崩）
OTHER_LABEL = "其他"

#: 速览表展示的列（其余列在「扫描全表」里）
QUICK_COLS = ["方案", "权重档", "sigmoid", "入选因子数", "入选构成", "年化", "最大回撤", "夏普",
              "Calmar", "平均仓位", "调仓天数占比", "年化换手"]
PCT_COLS = {"年化", "最大回撤", "平均仓位", "调仓天数占比", "胜率", "平均未来收益",
            "测试段_年化", "测试段_最大回撤", "测试段_买入持有年化",
            "测试段_买入持有最大回撤", "测试段_超额年化", "训练段_年化", "训练段_最大回撤",
            "训练段年化", "训练段最大回撤", "训练段超额收益",
            "测试段年化", "测试段最大回撤", "测试段超额收益", "cover",
            # 六步筛选的**比例列**（0~1）：方向一致率 / 同向段占比 / 单调组对比例
            "win_ratio", "same_sign_ratio", "mono_ratio",
            # 按类别聚合后的入选率（该类别入选实例 ÷ 该类别候选实例）
            "入选率"}
NUM_COLS = {"夏普", "Calmar", "年化换手", "IC", "RankIC", "t_naive", "t_overlap",
            "滚动IC正比例", "训练段_sharpe", "测试段_夏普", "ic", "rank_ic", "icir",
            "权重", "训练段夏普", "测试段夏普", "平均单边换手",
            # 分段信息比率（2026-11-07）：数值列，小数列，**不是百分比**
            "训练段信息比率", "测试段信息比率",
            # 第 ① 步的五条件指标：滚动 IC 均值 / NW-t / 原始与校正后 ICIR / 有效样本
            "ic_mean", "ic_t_nw", "icir_raw", "icir_adj", "n_eff",
            # 七步筛选的**数值列**：信号 AR1 / 日单边换手 / VIF（不是比例，按小数显示）
            "ar1", "turnover", "vif"}


def _read(root: str, name: str, index: bool = False) -> pd.DataFrame:
    """读本链路产物（缺失返回空表，报告不因缺一段而崩）。"""
    out_path = art.path(root, name)
    if not os.path.exists(out_path):
        return pd.DataFrame()
    try:
        return pd.read_csv(out_path, index_col=0 if index else None, encoding="utf-8-sig")
    except (OSError, ValueError):
        return pd.DataFrame()


def _fmt(panel_df: pd.DataFrame, columns: Any = None, *,
         signed: bool = False) -> pd.DataFrame:
    """数值列格式化：百分比两位小数、数值三位小数；其余原样（`rendering.html` 只负责渲染）。"""
    if panel_df is None or panel_df.empty:
        return panel_df
    out = panel_df.copy()
    cols = [column for column in (columns or out.columns) if column in out.columns]
    out = out[cols]
    for column in out.columns:
        if column in PCT_COLS:
            out[column] = out[column].map(lambda raw_value: "—" if pd.isna(raw_value) else f"{float(raw_value) * 100:.1f}%")
        elif column in NUM_COLS:
            pat = "{:+.3f}" if signed else "{:.3f}"
            out[column] = out[column].map(lambda raw_value: "—" if pd.isna(raw_value) else pat.format(float(raw_value)))
    return out


def _pct(value: Any, nd: int = 2) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value) * 100:.{nd}f}%"


def _num(value: Any, nd: int = 3) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.{nd}f}"


def _pp(value: Any, nd: int = 2) -> str:
    """小数收益差 → `+1.23pp`（带符号，便于读「让渡 / 改善」方向）。"""
    return "—" if value is None or pd.isna(value) else f"{float(value) * 100:+.{nd}f}pp"


#: 六步漏斗：判定列 → 展示名（顺序 = `s4_group_filter.group_filtering.apply_group_filter` 的判定顺序）。
#: `ic_pass` = 第 ① 步**五条件**（样本 / |IC 均值| / |ICIR| / |NW-t| / 方向一致率）的结论。
FUNNEL_COLS = [("ic_pass", "①IC 粗筛"), ("stability_pass", "②稳定性"),
               ("mono_pass", "③分层单调"), ("tradability_pass", "④换手"),
               ("corr_pass", "⑤共线"), ("incr_pass", "⑥增量正交")]


def _ok_series(panel_df: pd.DataFrame, col: str) -> pd.Series:
    """某步判定列 → bool Series。缺列 / `None` / NaN 一律视为「不拦」。

    与 `apply_group_filter` 的 `_ok` **同语义**：那一步没算（数据不足）不该当作淘汰，
    否则报告漏斗会比筛选实际更严，读起来像「被卡掉了」。
    """
    if col not in panel_df.columns:
        return pd.Series(True, index=panel_df.index)
    return panel_df[col].map(
        lambda raw_value: True if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)) else bool(raw_value)
    ).astype(bool)


def _passed_series(panel_df: pd.DataFrame) -> pd.Series:
    """最终入选列（`passed` 缺列 = 全 False：旧产物/半份产物不该让报告崩）。"""
    if "passed" not in panel_df.columns:
        return pd.Series(False, index=panel_df.index)
    return panel_df["passed"].map(
        lambda raw_value: False if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)) else bool(raw_value)
    ).astype(bool)


def _funnel_counts(panel_df: pd.DataFrame, *, with_candidates: bool = True) -> pd.DataFrame:
    """逐级**累计**通过数（漏斗语义：上一级没过的实例不进入下一级统计）。"""
    cols = ["步骤", "通过", "本步淘汰"]
    if panel_df is None or panel_df.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    prev = int(len(panel_df))
    if with_candidates:
        rows.append({"步骤": "候选实例", "通过": prev, "本步淘汰": 0})
    cum = pd.Series(True, index=panel_df.index)
    for col, label in FUNNEL_COLS:
        cum = cum & _ok_series(panel_df, col)
        now = int(cum.sum())
        rows.append({"步骤": label, "通过": now, "本步淘汰": prev - now})
        prev = now
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 按因子类别聚合（类别是 `timings.factors` 的注册元数据，报告侧派生，不是指标）
# --------------------------------------------------------------------------- #
def _cat_label(name: Any) -> str:
    """因子名 / 实例 label → 类别中文名；参数后缀自动剥掉，未知名回落「其他」。"""
    base = str(name).split("(")[0].strip()
    try:
        cat = category_of(base)
    except (SystemExit, KeyError, TypeError, ValueError):
        # `category_of` 对未知名是 SystemExit（不是 Exception）：旧产物里的历史因子名
        # 不该让报告直接退出，统一回落「其他」
        return OTHER_LABEL
    return CATEGORY_LABELS.get(cat, cat)


def _split_labels(text: Any) -> list[str]:
    """把 `入选因子` 串按**括号外**的 `,` / `、` 切开。

    参数里本身带逗号（`ma_dev(fast=20, slow=60)@126`），按 `,` 盲切会把
    `slow=60)@126` 当成一个因子名——这是 2026-11-05 实际踩到的坑。
    """
    out, buffer, depth = [], [], 0
    for ch in str(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch in ",、;；" and depth == 0:
            out.append("".join(buffer))
            buffer = []
        else:
            buffer.append(ch)
    out.append("".join(buffer))
    return [item.strip() for item in out]


def _cat_order(label: str) -> int:
    """类别展示顺序：按 `CATEGORIES`，`其他` 永远排最后（顺序不随数据漂移）。"""
    for i, cat in enumerate(CATEGORIES):
        if CATEGORY_LABELS.get(cat) == label:
            return i
    return len(CATEGORIES)


def _rate(numerator: Any, den: Any) -> Optional[float]:
    """比例（分母为 0 → `None`，交给 `_fmt` 显示 `—`）。"""
    return (float(numerator) / float(den)) if den else None


def _with_category(panel_df: pd.DataFrame) -> pd.DataFrame:
    """按「因子」列派生「类别」列（幂等：已有 `类别` 列原样返回；缺 `因子` 列整表记「其他」）。"""
    if panel_df is None or panel_df.empty:
        return panel_df
    out = panel_df.copy()
    if "类别" in out.columns:
        return out
    names = out["因子"] if "因子" in out.columns else pd.Series("", index=out.index)
    out["类别"] = [_cat_label(metric_value) for metric_value in names]
    return out


def _funnel_matrix(panel_df: pd.DataFrame) -> pd.DataFrame:
    """**类别 × 七步** 的累计通过数矩阵（末行 = 全池合计，末列 = 最终入选率）。

    与本文件的全池漏斗**同一套语义**（直接复用 `_funnel_counts`）：上一级没过的实例
    不进入下一级统计，`None` / NaN 视为该步不拦。`入选率` 是「最终入选 ÷ 该类候选」，
    不参与漏斗累计，所以单独一列。
    """
    if panel_df is None or panel_df.empty:
        return pd.DataFrame()
    categorized_df = _with_category(panel_df)
    step_cols = [label for _, label in FUNNEL_COLS]
    rows = []
    for cat, g in categorized_df.groupby("类别", sort=False):
        row = {"类别": cat}
        row.update({str(data_row["步骤"]): int(data_row["通过"])
                    for _, data_row in _funnel_counts(g, with_candidates=True).iterrows()})
        row["入选率"] = _rate(int(_passed_series(g).sum()), len(g))
        rows.append(row)
    rows.sort(key=lambda data_row: _cat_order(data_row["类别"]))
    total = {"类别": "合计"}
    total.update({str(data_row["步骤"]): int(data_row["通过"])
                  for _, data_row in _funnel_counts(categorized_df, with_candidates=True).iterrows()})
    total["入选率"] = _rate(int(_passed_series(categorized_df).sum()), len(categorized_df))
    rows.append(total)
    return pd.DataFrame(rows).reindex(columns=["类别", "候选实例"] + step_cols + ["入选率"])


def _category_gap(panel_df: pd.DataFrame) -> pd.DataFrame:
    """各类别小结：候选 / 入选 / 入选率 / **主要卡点**（该类本步淘汰最多的一步与数量）。

    「本步淘汰」是相对上一级的流失数（不是累计），因此能直接回答「这一类死在哪一步」。
    """
    if panel_df is None or panel_df.empty:
        return pd.DataFrame()
    categorized_df = _with_category(panel_df)
    rows = []
    for cat, g in categorized_df.groupby("类别", sort=False):
        n_pass = int(_passed_series(g).sum())
        worst, worst_n = "—", 0
        for _, data_row in _funnel_counts(g, with_candidates=False).iterrows():
            if int(data_row["本步淘汰"]) > worst_n:
                worst, worst_n = str(data_row["步骤"]), int(data_row["本步淘汰"])
        rows.append({"类别": cat, "候选实例": int(len(g)), "入选": n_pass,
                     "入选率": _rate(n_pass, len(g)),
                     "主要卡点": worst if worst_n else "无（全部通过）",
                     "卡点淘汰数": worst_n})
    rows.sort(key=lambda data_row: _cat_order(data_row["类别"]))
    return pd.DataFrame(rows)


def _mix_text(labels: Any) -> str:
    """入选因子 → 「趋势1·宏观1」构成文案（接受 list 或 csv 里的分隔串；空 / NaN → `—`）。"""
    if labels is None or (isinstance(labels, float) and pd.isna(labels)):
        return "—"
    raw = _split_labels(labels) if isinstance(labels, str) else [str(item) for item in (labels or [])]
    names = [item.strip() for item in raw]
    names = [item for item in names if item and item not in ("（无）", "无", "-", "—", "nan", "None")]
    if not names:
        return "—"
    label_counts: dict = {}
    for nm in names:
        label = _cat_label(nm)
        label_counts[label] = label_counts.get(label, 0) + 1
    return "·".join(f"{column}{label_counts[column]}" for column in sorted(label_counts, key=_cat_order))


def _add_mix(panel_df: pd.DataFrame) -> pd.DataFrame:
    """给方案 / 逐折表补「入选构成」列（源列 = `入选因子`；缺列时原样返回）。"""
    if panel_df is None or panel_df.empty or "入选因子" not in panel_df.columns:
        return panel_df
    out = panel_df.copy()
    out["入选构成"] = out["入选因子"].map(_mix_text)
    return out


def _pool_mix_text(panel_df: pd.DataFrame) -> str:
    """候选池按类别计数文案（多的在前，同数按 `CATEGORIES` 顺序）；空表 → 空串。"""
    if panel_df is None or panel_df.empty:
        return ""
    vc = _with_category(panel_df)["类别"].value_counts()
    order = sorted(vc.index, key=lambda column: (-int(vc[column]), _cat_order(column)))
    return " · ".join(f"{column} {int(vc[column])}" for column in order)


def _gate_text(gates: dict, path: str) -> str:
    """按 `顶层键` 或 `块.键` 取门槛值（缺失显示破折号：旧产物/旧门槛不该让报告崩）。"""
    node = gates
    for key in str(path).split("."):
        if not isinstance(node, dict):
            return "—"
        node = node.get(key)
    return "—" if node is None else str(node)


def _ic_gate_text(gates: dict) -> str:
    """①IC 的五条件**按预测期分档**（`step1_ic.by_predict_days`，2026-11-05）→ 一行文案。

    分档后没有「一个全局 min_n」了：`common.rebalance_days` 只是执行周期，门槛要按因子
    自己的预测期取。这里逐档列出，缺档写「—」（旧 `report.json` 也能渲染）。
    """
    step1 = ((gates or {}).get("s3_single_filter") or {}).get("step1_ic") or {}
    by = (step1.get("by_predict_days") or step1.get("by_horizon") or {})
    if not by:
        return "（未读到分档门槛，见 config/timings/gates.yaml::step1_ic.by_predict_days）"
    keys = sorted(by, key=lambda item: int(item))
    parts = []
    for h in keys:
        row_data = by.get(h) or {}
        parts.append(
            f"h={h}：样本 ≥ {row_data.get('min_n', '—')}、|IC均值| ≥ {row_data.get('ic_spearman_abs', '—')}、"
            f"|ICIR| ≥ {row_data.get('icir_abs', '—')}、"
            f"方向一致率 ≥ {row_data.get('pos_min', '—')}")
    return ("；".join(parts)
            + "（显著性判据二分：n≥n_cut 判 |NW-t|≥large_n，n<n_cut 判自助 p<small_n；"
              "NW 滞后阶按书式 2.65 自动：J=⌊4×(T/100)^(2/9)⌋）")


def _sample_text(sample: dict) -> str:
    """样本补足回显：生效模式 / 实际起点 / 各档观测上限 / 补数动作 / 覆盖率告警。"""
    if not sample:
        return "样本补足：本次没有留下快照（旧产物）。"
    mode = str(sample.get("extend_back") or "auto")
    mode_txt = {"auto": "auto（扩训练窗到数据起点 + 缺口自动补数）",
                "off": "off（等长折、不联网）"}.get(mode, f"钉死起点 {sample.get('extend_back_start')}")
    after = sample.get("judge_after") or {}
    per_h = after.get("per_h") or {}
    caps = "、".join(
        f"h={h} 上限 {metric_value.get('have_obs')} / 门槛 {metric_value.get('min_n')}"
        + (f"（差 {metric_value.get('short_days')} 日）" if metric_value.get("short_days") else "")
        for h, metric_value in sorted(per_h.items(), key=lambda kv: int(kv[0])))
    log = sample.get("backfill") or []
    if log:
        ok = sum(1 for data_row in log if data_row.get("rc") == 0)
        skip = sum(1 for data_row in log if data_row.get("skipped"))
        back = (f"补数 {len(log)} 项（成功 {ok}"
                + (f"，跳过 {skip}（取数锁占用/超时）" if skip else "")
                + f"）；" + "、".join(str(data_row.get("dataset")) for data_row in log))
    else:
        back = "未触发补数（现有数据已够 或 extend_back=off）"
    warns = sample.get("coverage_warnings") or []
    return (f"<b>样本补足</b>：<code>target.extend_back={mode}</code> → {mode_txt}；"
            f"实际数据起点 <b>{sample.get('data_start_used')}</b>"
            f"（{sample.get('n_days_used')} 个交易日）；{caps}；{back}"
            + (f"；<b>覆盖率告警 {len(warns)} 条</b>（见文末「怎么读」）" if warns else ""))


def build_report(summary: dict, spec: Any) -> str:
    """渲染并写盘 HTML 报告，返回文件路径。"""
    root = spec.result_dir
    target = summary.get("target") or {}
    gates = summary.get("gates") or {}
    pool = summary.get("factor_pool") or {}
    screen_all = _read(root, "screen")
    scan = _read(root, "scan")
    ic = _read(root, "ic")
    quant = _read(root, "quantile")
    screen_folds = _read(root, "screen_folds")
    weights_folds = _read(root, "weights_folds")
    rule_folds = _read(root, "rules_folds")
    folds = _read(root, "wfo_folds")
    oos_nav = _read(root, "wfo_oos_nav", index=True)

    report_doc = Report(spec.title, "指数择时预研（七步因子 / 双均线 / 多档规则，仓位口径，不含选股）")

    # ---- 零、口径 ----
    report_doc.h2("零、口径（读结论前必须知道）")
    cost = summary.get("cost") or {}
    split = summary.get("split") or {}
    sel = (summary.get("screen") or {}).get("selected") or []
    pool_mix = _pool_mix_text(screen_all)       # 候选池按类别计数（空表 → 空串）
    # 本轮的信号构成：报告不该对「纯双均线」实验讲因子池与七步筛选的门槛
    entries = list(((summary.get("timings") or {}).get("entries")) or [])
    schemes = {str(e.get("weight_scheme") or "") for e in entries}
    has_pool = bool(pool.get("n_instances"))
    bullets = [
        f"择时对象：<b>{target.get('label')}</b>（key=<code>{target.get('key')}</code>，"
        f"kind=<code>{target.get('kind')}</code>，可用列 {target.get('columns')}）；"
        f"区间 {target.get('period')}，共 {target.get('n_days')} 个交易日。"
        "<b>整份实验只测这一条指数</b>。",
        _sample_text(summary.get("sample") or {}),
    ]
    if has_pool:
        bullets.append(
            f"因子池：<b>{pool.get('n_instances')}</b> 个候选实例（因子类型 × 参数 × 分位窗口 "
            f"{pool.get('norm_windows')}）"
            + (f"；按类别 {pool_mix}" if pool_mix else "")
            + "；训练窗内按门槛筛选后进入合成（各类别逐级通过数见「一、因子筛选」的类别矩阵）。")
        bullets.append(
            "<b>预测期与样本口径（2026-11-05 起）</b>：每个因子按自己的 "
            "<code>predict_days</code> 取未来收益"
            "（日频量价 5 日 / 月度宏观与估值 20 日 / 季频 60 日），不再全池共用执行周期；"
            "筛选链路的样本数一律为<b>独立观测数</b>——滚动 IC 序列先按 <code>predict_days</code> 抽稀"
            "（<code>iloc[::h]</code>）再判门槛，<code>n_eff</code> 即抽稀后的条数；"
            "<code>icir_raw</code> / <code>icir_adj = icir_raw/√h</code> 仅保留为旧口径"
            "（日频重叠序列）对照列，<b>不参与判定</b>。分层同样按 <code>predict_days</code> 抽稀，"
            "且方向为负（<code>sign(rank_ic) &lt; 0</code>）的因子先翻分位再判单调。"
            "折内筛选**只用训练窗子矩阵**（测试窗数据不参与筛选）。")
        bullets.append(
            "筛选门槛（真身 <code>config/timings/gates.yaml</code>，一段阈值按七步分块；"
            "七步漏斗与选股 s3/s4 **同一套算子**，只是把截面换成时间轴）："
            f"①IC（五条件，按因子自己的预测期分档）：{_ic_gate_text(gates)}；"
            f"②稳定性：段长 ≥ {_gate_text(gates, 's3_single_filter.step2_stability.regime.min_seg_days')} 交易日"
            f"（按预测期折算成期数）、"
            f"|NW-t| ≥ {_gate_text(gates, 's3_single_filter.step2_stability.stability_nw_t')}、"
            f"同向段占比 ≥ {_gate_text(gates, 's3_single_filter.step2_stability.regime.min_same_sign_ratio')}；"
            f"③单调：分 ≤ {_gate_text(gates, 's3_single_filter.step3_stratify.n_groups')} 组"
            f"（每组 ≥ {_gate_text(gates, 's3_single_filter.step3_stratify.min_group_obs')} 个独立观测，"
            f"不足则自动并组）、按方向翻转后递增组对比例"
            f" ≥ {_gate_text(gates, 's3_single_filter.step3_stratify.min_mono')}；"
            f"④换手：AR1 ≥ {_gate_text(gates, 's3_single_filter.step4_tradability.ar1_min')}、"
            f"日单边换手 ≤ {_gate_text(gates, 's3_single_filter.step4_tradability.turnover_pct_max')}；"
            f"⑤共线：|ρ| ≥ {_gate_text(gates, 's4_group_filter.step1_collinearity.corr_threshold')}、"
            f"VIF ≤ {_gate_text(gates, 's4_group_filter.step1_collinearity.vif_threshold')}；"
            f"⑥Fama–MacBeth：时序回归系数 |NW-t| ≥ {_gate_text(gates, 's4_group_filter.step2_fama_macbeth.min_inc_t')}"
            f"（书 p231 时序回归分支 3.8）。"
            f"执行周期 {_gate_text(gates, 'common.rebalance_days')} 日、滚动 IC 窗口 "
            f"{_gate_text(gates, 'common.ic_window')} 日、训练窗<b>尾部截掉 "
            f"{_gate_text(gates, 'common.rebalance_days')} 个交易日</b>"
            "（否则未来收益跨进测试窗）。")
    else:
        bullets.append(
            "因子池：<b>不适用</b>——本配置的启用档都在价格/规则层直接给出仓位"
            f"（信号 {sorted(step_item for step_item in schemes if step_item and step_item != 'none') or '（无）'}），"
            "既不筛因子、也不算滚动分位，"
            "因此没有 ①~⑦ 七步筛选、没有权重学习，也不存在「因子被门槛判死」的问题。")
    if "composite" in schemes:
        bullets.append(
            "仓位链路（composite）：<b>加权合成 0~1 → sigmoid(k, center) → buckets 分档 → shift(1)</b>；"
            "分档阈值作用在<b>仓位值</b>上（0.5 阈值 = 四舍五入取整）。")
    if schemes & {"levels", "levels_learn"}:
        bullets.append(
            "仓位链路（levels）：<b>逐档布尔表达式 → 首个命中档的仓位 → shift(1)</b>；"
            "档位表已直接给出仓位，不经 sigmoid / 分档。")
    if "dual_ma" in schemes:
        bullets.append(
            "仓位链路（dual_ma）：<b>收盘快线 vs 慢线（MA(fast) / MA(slow)）→ "
            "快线在上取 above_pos、在下取 below_pos → shift(1)</b>；"
            "不经过滚动分位、sigmoid、分档，均线未形成（预热期）落 <code>default_pos</code>。"
            "均线的 <code>min_periods</code> 与因子层同源（真身 "
            "<code>config/timings/gates.yaml::min_periods</code>），因此比「满窗口」更早成形。")
    bullets.append(
        f"净值 = <b>仓位 × 指数日收益 − |仓位变动| × 单边成本</b>"
        f"（单边 {_pct(cost.get('rate'), 3)}，口径 <code>{cost.get('raw')}</code>）；"
        "**不选股、不加超额**，只回答「这套择时能不能打过一直持有该指数」。")
    bullets.append(
        f"滚动样本外：train {split.get('train_months')}m → test {split.get('test_months')}m，"
        f"折月 {split.get('folds')}；每折<b>只在训练窗内</b>做全部选择"
        "（筛因子 / 定权重 / 在这些方案里选档），测试窗只评估，样本外净值按折拼接。")
    report_doc.ul(bullets)

    # ---- 一、因子筛选（七步漏斗）----
    report_doc.h2("一、因子筛选（七步漏斗：IC → 稳定性 → 单调 → 换手 → 共线 → 增量 → 折外确认）")
    if screen_all.empty:
        if not has_pool:
            report_doc.p("本次<b>没有因子筛选</b>：配置里没有 <code>composite</code> 档（因子池为空），"
                "启用档全部由价格/规则层直接给仓位（如 <code>signal: dual_ma</code>）——"
                "七步筛选（线性 IC / 单调 / 换手 / 共线）判的是因子的线性预测力，"
                "对这类方案没有意义，因此 ①~⑦ 整段跳过。方案定义见「二、结论速览」的"
                "<code>说明</code>列与「九、扫描全表」。", raw=True)
        else:
            report_doc.p("本次没有筛选结果：本配置全是 `signal: levels` 方案"
                "（线性 IC / 单调 / 换手门槛判的是全区间线性预测力，对「少数尾部事件才触发」的"
                "布尔规则没有意义，因此 ③④ 被整体跳过）——准入依据见「布尔规则」一节。",
                raw=True)
    else:
        report_doc.p("**全池漏斗（全样本，样本内参考）**——每一级只统计上一级通过的实例：", raw=True)
        report_doc.table(_funnel_counts(screen_all))
        report_doc.p("**按因子类别的漏斗**——行 = 因子类别（顺序固定为因子库的 `CATEGORIES`，"
            "只列本池出现的类别），列 = 七步的**累计通过实例数**，末行合计；"
            "`入选率` = 最终入选 ÷ 该类候选：", raw=True)
        report_doc.table(_fmt(_funnel_matrix(screen_all)))
        report_doc.p("**类别小结**——`主要卡点` 取该类**本步淘汰**（相对上一级的流失，不是累计）最多的一步：",
            raw=True)
        report_doc.table(_fmt(_category_gap(screen_all)))
        report_doc.p(
            f"全样本最终入选 <b>{len(sel)}</b> / {len(screen_all)} 个实例"
            f"（按类别 {_mix_text(list(sel))}，入选率 {_pct(_rate(len(sel), len(screen_all)), 1)}）。"
            + ("入选：" + "、".join(f"<code>{item}</code>" for item in sel) if sel else
               "<b>没有任何因子通过七步</b> → 全部方案退化为满仓基线，结论无意义，"
               "需按「淘汰原因分布」放宽对应那一步的门槛，或换因子。"),
            raw=True)
        if "sample_short" in screen_all.columns:
            n_short = int(screen_all["sample_short"].astype(bool).sum())
            if n_short:
                report_doc.p(f"其中 <b>{n_short}</b> 个实例标了 <code>sample_short</code>：它们挂在 ① 的 "
                    "<code>min_n</code> 上，且**该训练窗跨度下的观测数上限也不够**"
                    "（<code>n_cap &lt; min_n</code>）——这是<b>样本天花板</b>判死，补数据也救不回来，"
                    "与「因子弱（ic_spearman_abs / icir / nw_t 不过）」是两件事。", raw=True)
        report_doc.p("逐实例判定明细（`类别` 由 `因子` 反查因子库；"
            "`passed_steps` 直接写出没过哪几步；`—` = 该步数据不足、不拦截）：", raw=True)
        report_doc.table(_fmt(_with_category(screen_all),
                     ["类别", "实例", "ic", "rank_ic", "ic_mean", "icir", "ic_t_nw",
                      "win_ratio", "n_roll", "n_eff", "n_cap", "sample_short",
                      "same_sign_ratio", "mono_ratio",
                      "ar1", "turnover", "vif", "incr_t_nw",
                      "passed_steps"]))
        if "passed_steps" in screen_all.columns:
            fail = screen_all.loc[~_passed_series(screen_all), "passed_steps"]
            if len(fail):
                vc = fail.astype(str).value_counts()
                report_doc.p("**淘汰原因分布**（按未通过的步骤组合聚合，能看出门槛卡在哪一步）：", raw=True)
                report_doc.table(pd.DataFrame({"未通过步骤": vc.index, "实例数": vc.to_numpy()}))
        dropped = (screen_all.loc[~_passed_series(screen_all), "dropped_by"]
                   if "dropped_by" in screen_all.columns else pd.Series(dtype=object))
        dropped = dropped.dropna().astype(str)
        dropped = dropped[dropped != ""]
        if len(dropped):
            report_doc.ul([f"⑤共线被剔明细（`dropped_by` = 先入选者）："
                  + "、".join(f"<code>{k}</code>" for k in dropped.unique())])
    if not screen_folds.empty:
        sf = _with_category(screen_folds)
        cats = sorted(set(sf["类别"]), key=_cat_order)      # 本池出现过的类别（顺序固定）
        rows = []
        for fold, g in sf.groupby("折", sort=True):
            ok = _passed_series(g)
            hit = g.loc[ok, "实例"].astype(str).tolist()
            counts = _funnel_counts(g, with_candidates=False)
            row = {"折": int(fold), "候选数": int(len(g))}
            row.update({str(r_["步骤"]): int(r_["通过"]) for _, r_ in counts.iterrows()})
            row["入选数"] = len(hit)
            row["入选构成"] = _mix_text(hit)
            row.update({f"入选·{column}": int((ok & (g["类别"] == column)).sum()) for column in cats})
            row["入选因子"] = "、".join(hit) if hit else "（无）"
            rows.append(row)
        report_doc.p("逐折（训练窗）漏斗——**每折独立筛选**，这是样本外的第一步；"
            "右侧按类别给出该折入选数与构成：", raw=True)
        report_doc.table(pd.DataFrame(rows))

    # ---- 二、结论速览 ----
    report_doc.h2("二、结论速览")
    if not scan.empty:
        scan_v = _add_mix(scan)             # 「入选构成」= 该方案入选因子的类别构成
        enabled = scan_v[scan_v["启用择时"].astype(bool)]
        baseline = scan_v[~scan_v["启用择时"].astype(bool)]
        top = enabled.sort_values(["夏普", "年化"], ascending=False,
                                  na_position="last").head(6)
        report_doc.table(_fmt(pd.concat([top, baseline], ignore_index=True), QUICK_COLS))
    wfo = summary.get("wfo")
    if wfo:
        timings_summary, b = wfo.get("timings") or {}, wfo.get("buy_hold") or {}
        report_doc.p(
            f"<b>样本外拼接</b>（{wfo['period'][0]}~{wfo['period'][1]}，{wfo['n_folds']} 折）："
            f"择时年化 <b>{_pct(timings_summary.get('annual_return'))}</b> / 回撤 {_pct(timings_summary.get('max_drawdown'))} / "
            f"夏普 {_num(timings_summary.get('sharpe'))}；"
            f"同区间买入持有年化 {_pct(b.get('annual_return'))} / 回撤 {_pct(b.get('max_drawdown'))}；"
            f"<b>样本外超额 {_pct(wfo.get('excess_annual'))}</b>，"
            f"<b>样本外信息比率 {_num(wfo.get('information_ratio'))}</b>"
            "（日超额均值 ÷ 标准差(ddof=1) × √252）。", raw=True)
        # 择时判据的性价比读数：年化让渡 / 回撤改善（分母 ≤ 0 时「不适用」）。
        tradeoff = wfo.get("timing_tradeoff") or {}
        if tradeoff:
            ratio = tradeoff.get("give_up_per_mdd")
            give_up = _pp(tradeoff.get("annual_give_up"))
            improve = _pp(tradeoff.get("mdd_improvement"))
            if ratio is None:
                report_doc.ul([
                    f"**年化让渡 / 回撤改善**：回撤未改善（或更差），性价比不适用"
                    f"（年化让渡 {give_up}、回撤改善 {improve}）。"])
            else:
                report_doc.ul([
                    f"**年化让渡 / 回撤改善 = {_num(ratio)}**"
                    f"（年化让渡 {give_up} ÷ 回撤改善 {improve}，单位 pp/pp；"
                    "达标线 < 2，见 `docs/03_策略研究/自动研究要求.md` §3.5）。"])
        # 对照买入持有：只作对照，不参与判定（键来自 `backtest.benchmark_pool`）。
        contrasts = wfo.get("contrasts") or {}
        if contrasts:
            timings_ar = timings_summary.get("annual_return")
            rows = []
            for name, stats in contrasts.items():
                stats = stats or {}
                contrast_ar = stats.get("annual_return")
                gap = (float(contrast_ar) - float(timings_ar)
                       if contrast_ar is not None and timings_ar is not None else None)
                rows.append({
                    "对照": name,
                    "年化": _pct(contrast_ar),
                    "最大回撤": _pct(stats.get("max_drawdown")),
                    "夏普": _num(stats.get("sharpe")),
                    "与择时年化差": _pp(gap),
                })
            report_doc.p("**对照买入持有**（同折集、同区间；只作对照、不参与判定，"
                         "键来自 `backtest.benchmark_pool`）：", raw=True)
            report_doc.table(pd.DataFrame(rows))
        if wfo.get("skipped"):
            report_doc.ul([f"跳过 {skip_item['折']} 折：{skip_item['原因']}" for skip_item in wfo["skipped"]])

    # ---- 三、训练段 / 测试段绩效（11 列，与多因子选股同构）----
    report_doc.h2("三、训练段 / 测试段绩效")
    # 分段表只有一张：滚动样本外逐折表（`wfo_folds.csv`）。
    seg = folds
    if seg is None or seg.empty:
        report_doc.p("本次没有分段绩效（缺 `wfo_folds.csv`：回测阶段未跑通）。")
    else:
        seg_v = _add_mix(seg)               # 「入选构成」= 该折入选因子的类别构成
        keep = [column for column in ("折", "方案", "选中方案", "权重档", "选中权重档",
                            "入选因子数", "入选构成") if column in seg_v.columns]
        cols = keep + [column for column in METRIC_COLUMNS if column in seg_v.columns]
        sort_key = "测试段超额收益" if "测试段超额收益" in seg_v.columns else None
        view = (seg_v.sort_values(sort_key, ascending=False, na_position="last")
                if sort_key else seg_v)
        report_doc.table(_fmt(view, cols))
        report_doc.ul([
            "**超额收益 = 该段年化 − 同区间买入持有该指数的年化**（指数择时没有选股基准）；"
            "回撤为负值，越大（越接近 0）越好。",
            "**信息比率 = 该段日超额（择时日收益 − 同区间买入持有日收益）的均值 ÷ "
            "标准差(ddof=1) × √252**（含波动惩罚，与超额收益不是同一口径）；"
            "与多因子选股报告的 IR 同一实现，仅对照臂换成「买入持有该指数」。",
            "**平均单边换手**取**测试段**：`Σ|Δ仓位| ÷ (段内交易日/252)`，单边、年化、不含成本；"
            "训练段不重复出这一列（同一条规则的换手在两段里量级接近）。",
            "训练段指标按**筛选用的同一段**算（尾部已截掉 `rebalance_days` 个交易日），"
            "因此和「筛选用到的样本」严格对齐。",
            "`入选构成` 是**类别视角**的因子集摘要（如 `趋势1·宏观1`），逐个实例名见「七、滚动样本外逐折」。",
        ])

    # ---- 四、净值曲线 ----
    report_doc.h2("四、净值曲线（全区间，样本内）")
    navs = {}
    for label in (scan["方案"].tolist() if not scan.empty else []):
        nav_df = _read(root, art.nav_name(label), index=True)
        if not nav_df.empty:
            navs[label] = nav_df["nav"]
    if navs:
        dates = list(next(iter(navs.values())).index)
        report_doc.chart(charts.lines(dates, {k: metric_value.to_numpy() for k, metric_value in navs.items()},
                             title="择时方案净值 vs 买入持有（全区间）", base=1.0, height=380,
                             note="成本按单边费率逐日扣；仓位含 shift(1)；sigmoid 后的仓位再分档"))
    if not oos_nav.empty:
        report_doc.chart(charts.lines(list(oos_nav.index),
                             {column: oos_nav[column].to_numpy() for column in oos_nav.columns},
                             title="样本外拼接净值（逐折测试窗连起来）", base=1.0, height=340,
                             note="每折方案在训练窗内挑定，测试窗不参与挑选"))

    # ---- 四、因子预测力 ----
    report_doc.h2("五、合成信号的预测力与分位单调性")
    if ic.empty:
        if "composite" in schemes:
            report_doc.p("本次没有可评价的合成信号（没有因子通过筛选）。")
        else:
            report_doc.p("本次没有 IC / 分位单调性表：配置里没有 <code>composite</code> 档。"
                "双均线（<code>dual_ma</code>）与多档规则（<code>levels</code>）给的是"
                "<b>离散仓位</b>，不是连续得分，IC / 分位组统计对它们不成立——"
                "看「二、结论速览」与「三、训练段 / 测试段绩效」的仓位与净值口径。", raw=True)
    else:
        report_doc.table(_fmt(ic, ["方案", "权重档", "样本", "IC", "RankIC", "t_naive",
                          "t_overlap", "滚动IC正比例"]))
        report_doc.ul([
            "<code>|RankIC| ≥ 0.03</code> 且 <code>t_overlap ≥ 1.65</code> 才算「有预测力」；"
            "绝对值小是常态，别拿 0.01 当结论。",
            "分位单调性比 IC 更重要：分档规则只用阈值，组间不单调的合成分再高的 IC 也做不出仓位。",
        ])
        if not quant.empty:
            piv = quant.pivot_table(index="方案", columns="分组", values="平均未来收益",
                                    aggfunc="first")
            piv = (piv * 100).round(2)
            piv.columns = [f"组{column}" for column in piv.columns]
            report_doc.p("分位分组未来收益（%，组号越大 = 信号越强）：")
            report_doc.table(piv.reset_index())

    # ---- 五、权重 ----
    report_doc.h2("六、权重（每折在训练窗内学出来）")
    if weights_folds.empty:
        if "composite" in schemes:
            report_doc.p("本次没有权重表（未跑 WFO，或所有方案都是等权且无 WFO 折）。")
        else:
            report_doc.p("本次没有权重表：本配置的方案都不学权重——"
                "<code>dual_ma</code> 直接比较两条均线，<code>levels</code> 直接读档位表。", raw=True)
    else:
        piv = weights_folds.pivot_table(index="实例", columns="折", values="权重",
                                        aggfunc="first")
        tbl = piv.reset_index()
        tbl.insert(1, "类别", [_cat_label(item) for item in tbl["实例"]])   # 权重表也按类别排布
        report_doc.table(_fmt(tbl, signed=True))
        report_doc.ul([
            "`equal` = 配置权重（等权）；`max_icir` = <code>Σ̂⁻¹μ</code>（IC 序列协方差 + LW 收缩）归一；"
            "`max_icir` = Σ̂⁻¹μ（IC 序列协方差 + Ledoit-Wolf 收缩，Σ|w|=1）。",
            "权重只在训练窗学：测试窗的仓位用**上一折训练窗**的权重，不存在「用未来数据定权」。",
        ])

    # ---- 六·补、布尔规则（signal: levels）----
    if not rule_folds.empty:
        report_doc.h2("七、布尔规则（`signal: levels`：逐折在训练窗内学出）")
        keep = [column for column in ("折", "方案", "档位", "仓位", "或项数", "字面量数", "触发事件",
                            "event_rate", "excess_win_rate", "payoff",
                            "评估项数", "合格项数", "status")
                if column in rule_folds.columns]
        report_doc.table(_fmt(rule_folds, keep))
        report_doc.ul([
            "规则是**每折重学**的：训练窗内穷尽枚举全部合取项（1~max_leaves 个字面量），"
            "再用事件统计（<code>触发性 &gt; min_events</code>、触发率区间、"
            "<code>excess_win_rate</code> 相对全样本超额）做准入，"
            "最后从最严重档开始逐档「加项」→ 条件天然嵌套（更严重必被更轻的蕴含）。",
            "「评估项数 / 合格项数」是**多重检验披露**：试了多少条取最好，必须与样本外结果一起读；"
            "单折学出的最优规则没有统计意义。",
            "`status` 为「跳过…」的档是**被淘汰的**（事件数不足 / 触发率越界 / 超额胜率不够），"
            "该折最终档数会少于配置要求——这是如实降档，不是静默跳过。",
            "冻结：`learned_levels.json` 里每折的档位可直接粘回 `params.levels` 复现/上线。",
        ])

    # ---- 六、滚动样本外 ----
    if not folds.empty:
        report_doc.h2("八、滚动样本外逐折")
        fv = _add_mix(folds)
        cols = [column for column in fv.columns
                if column not in ("训练窗", "训练窗终点", "测试窗", "入选因子")]
        if "入选构成" in cols and "入选因子数" in cols:      # 紧跟「入选因子数」，别滑到表尾
            cols.remove("入选构成")
            cols.insert(cols.index("入选因子数") + 1, "入选构成")
        report_doc.table(_fmt(fv, cols))
        report_doc.ul([
            "「选中方案」是**训练窗**里按 <code>strategy.select.rank_by</code> 挑出来的；"
            "测试段成绩不参与挑选，才是样本外。",
            "「是否扩窗 / 训练窗起点 / 训练交易日」三列是**样本补足**的留痕：扩窗后各折训练窗"
            "长度不等（越晚的折可往前借得越多）。扩窗**只动起点、终点不动**，因此不引入前视；"
            "但「早期折样本少、晚期折样本多」会让折间口径不一致——不要拿前后段的差异当策略退化。",
            "逐折方案可能不同（因子集 / 权重档 / sigmoid 斜率都可能变），样本外净值是这些方案的拼接，"
            "因此它回答的是「这套**流程**能不能打过买入持有」。",
        ])

    # ---- 七、扫描全表 ----
    report_doc.h2("九、扫描全表（样本内）")
    if scan.empty:
        report_doc.p("没有扫描结果。")
    else:
        scan_tbl = _add_mix(scan)
        report_doc.table(_fmt(scan_tbl, [column for column in scan_tbl.columns if column != "说明"]))

    # ---- 八、坑 ----
    report_doc.h2("十、怎么读这张表（坑）")
    report_doc.ul([
        "**样本内排名不等于成绩**：扫描表是全区间算的（连筛选也是全样本的），定稿只看样本外拼接与逐折表。",
        "「一、因子筛选」的**类别矩阵**是累积口径（上一级没过的实例不进入下一级统计），"
        "而「类别小结」的 <code>主要卡点</code> 是**本步淘汰**（相对上一级的流失数）——两者别混着读："
        "矩阵看「这一类还剩几个」，卡点看「死在哪一级」。",
        "类别由 `因子` 反查因子库（`timings.factors.category_of`），只是展示维度；"
        "某类一条都没通过时该行全 0，不代表那一类没跑过。",
        "门槛越松、入选因子越多，合成信号越接近「平均分位」，IC 会被摊薄；反过来门槛太紧会一折都选不出因子。",
        "择时跑赢买入持有要同时看<b>回撤</b>与<b>调仓天数占比</b>：sigmoid 让仓位连续，分档后换手才降下来。",
        "自建小市值指数（smallFreeCapLiq / smallcap / *_etf）只有 close：`range_pos` 这类依赖最高/最低价的"
        "因子会在启动阶段被拒，可用因子见报错提示。",
        "净值口径与 `validation.metrics` 的组合指标**不是同一套**（这里没有选股、没有涨跌停、没有最低佣金），"
        "不要跨口径比数值。",
        "**样本补足会改变样本长度**：<code>target.extend_back: auto</code>（缺省）会把训练窗扩到"
        "数据起点、并在观测数不够时自动往前补抓历史 —— 同一份 YAML 两次跑可能样本长度不同。"
        "先看「零、口径」的 <code>实际数据起点</code> 与各档 <code>n_cap</code>，再比较两次结果。",
        "**覆盖率告警 ≠ 因子弱**：扩起点后某类数据（宽度 / 估值 / 宏观）早年没覆盖，因子会整段 NaN，"
        "仓位落 <code>default_pos</code>。报告口径章的「覆盖率告警」条数非 0 时，先补数再看结论。",
        "预研定稿的晋升路径：把 <code>strategy_timings.items</code> / <code>strategy.select</code> / "
        "<code>backtest.cost</code> / <code>validation.split</code> 原样粘进 <code>train.yaml</code>，"
        "并把选中的因子与学到的权重写死进 <code>factors[i].weight</code>（主配置没有筛选阶段）；"
        "<code>target</code> / <code>factors</code> 是预研专属，分别对应主配置的 "
        "<code>backtest.timing_bench</code> 与定稿因子清单。",
    ])

    path = os.path.join(spec.doc_dir, f"报告_{spec.title}.html")
    return report_doc.write(path)


__all__ = ["build_report"]
