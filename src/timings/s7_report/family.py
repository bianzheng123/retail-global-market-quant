# -*- coding: utf-8 -*-
"""timings.s7_report.family：**指数择时族级汇总报告**（自包含、离线可开）。
📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: timings/s7_report/family.py

**库模块**（无可执行入口）：被 `scripts/report_index_family.py` 调用。

与 `timings/s7_report/report.py`（单档报告）的分工：单档报告由 `train.py` 每次训练自动重出，
回答「这一条指数这一套规则跑成什么样」；本模块**只在人要横向比族内各档时手动跑**，
回答「这一族的各个指数各自的折外表现如何、谁值得用」。两者读同一批已落盘产物，**都不重算任何指标**。

报告只读各档 `result/` 的 `report.json` / `scan.csv` / `wfo_folds.csv` / `wfo_oos_nav.csv`；
任一必需产物缺失即抛 `SystemExit` 并给出该档的重跑命令（不写兼容分支、不静默补空表）。

**档数、市场分组与残样本提示全部按实际成员动态生成**：族目录里几档就写几档，
出现的市场才出该市场小节，命中机械标记（短样本 / 超长样本 / 几乎全程空仓）才出对应提示条——
同一份代码既能渲染单市场主题（如 A 股 4 档），也能渲染混合市场族，不写死任何档名。

章节顺序（= 读结论的顺序）：

1. 口径（成本 / 成交 / 杠杆 / 折外拼接 / 数据末端）
2. 族内总表（折外读数 + 残样本标记）
3. 按市场逐档（规则 + 与买入持有对照 + 逐折 + 该档净值）
4. 折外净值横向对比（各自起点归一 = 1.0）
5. 残样本与读表坑
6. 结论与失效条件

渲染统一走 `src/rendering/html/`（构件 + 图表），不手写 HTML 骨架。
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

import pandas as pd
import yaml

from rendering.html import Report, charts
from rendering.html.fragments import esc

#: 市场 key → 展示名（`benchmark` 层的 market 字段，`cn` 是缺省）
MARKET_LABELS = {"cn": "A 股", "hk": "港股"}
#: 分组展示顺序（A 股在前）
MARKET_ORDER = ("cn", "hk")
#: 每档必需产物（缺一即判「该档没跑通」，不渲染半份报告）
REQUIRED_FILES = ("report.json", "scan.csv", "wfo_folds.csv", "wfo_oos_nav.csv")
#: 短样本阈值（折数 ≤ 3）：折外只覆盖 3 年，任何结论都不可外推
SHORT_SAMPLE_FOLDS = 3
#: 超长样本阈值（折数 ≥ 20）：每折训练窗只有 3 年，读数是「同一规则反复折外」不是单路径
LONG_SAMPLE_FOLDS = 20
#: 低暴露阈值（平均仓位 < 10%）：Sharpe 被「常年空仓」抬高，不可与满仓策略比
LOW_EXPOSURE = 0.10
#: 总表里规则描述的截断长度（完整规则与表达式写在各档小节）
RULE_MAX_CHARS = 40


# --------------------------------------------------------------------------- #
# 读数：只读已落盘产物
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv(path: str, *, index: bool = False) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0 if index else None, encoding="utf-8-sig")


def _read_spec(exp_dir: str) -> dict:
    """读该档 `train.yaml`（只取**人读的规则定义**，不参与任何数值计算）。

    缺文件 / 解析失败一律返回空 dict：规则描述是装饰信息，不该让「只想看读数」的人被卡住。
    """
    path = os.path.join(exp_dir, "train.yaml")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            spec = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError):
        return {}
    return spec if isinstance(spec, dict) else {}


def _enabled_item(spec: dict) -> dict:
    """取 `strategy_timings.items` 里 enabled 的那一项（expr 档的真身）。"""
    for item in ((spec.get("strategy_timings") or {}).get("items") or []):
        if isinstance(item, dict) and item.get("enabled"):
            return item
    return {}


def _vars_text(vars_cfg: Any) -> str:
    """变量表 → 一行摘要（`pe_pct=pe_pct(window_years=5, min_obs=250)`）。"""
    if not isinstance(vars_cfg, dict):
        return ""
    parts = []
    for name, cfg in vars_cfg.items():
        if not isinstance(cfg, dict):
            parts.append("%s=%s" % (name, cfg))
            continue
        primitive = cfg.get("primitive") or cfg.get("of") or "?"
        args = ["%s=%s" % (key, value) for key, value in cfg.items()
                if key not in ("primitive", "column") and not isinstance(value, (dict, list))]
        parts.append("%s=%s(%s)" % (name, primitive, ", ".join(args)))
    return " · ".join(parts)


def _missing_error(name: str, exp_dir: str, missing: list[str]) -> SystemExit:
    """缺产物 → 硬失败 + 可原样复制的重跑命令（红线 13）。"""
    return SystemExit(
        "指数择时族级报告：档 `%s` 缺产物 %s（%s/result/）。\n"
        "先重跑该档：\n  .venv/bin/python train.py --config %s/train.yaml"
        % (name, missing, exp_dir, exp_dir)
    )


def _pick_expr_row(scan: pd.DataFrame) -> Optional[pd.Series]:
    """取「启用择时」那一行（单档报告里就是 expr 档）；全为 False 时退回第一行。"""
    if scan is None or scan.empty:
        return None
    enabled = scan[scan["启用择时"].astype(bool)] if "启用择时" in scan.columns else scan
    return (enabled if not enabled.empty else scan).iloc[0]


def _with_scan(member: dict, scan: pd.DataFrame) -> dict:
    """把 `scan.csv` 的样本内参考列并进成员读数（缺列 → None，不编数）。"""
    row = _pick_expr_row(scan)
    if row is None:
        return member
    member["rule"] = str(row.get("说明") or "—")
    member["avg_pos"] = _to_float(row.get("平均仓位"))
    member["turnover"] = _to_float(row.get("年化换手"))
    member["flat_ratio"] = _to_float(row.get("非满仓日占比"))
    return member


def _to_float(raw_value: Any) -> Optional[float]:
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        return None
    return parsed if pd.notna(parsed) else None


def _flags(member: dict) -> list[str]:
    """残样本 / 口径风险标记（机械判据，不写死档名）。"""
    flags: list[str] = []
    folds = int(member.get("folds") or 0)
    if folds and folds <= SHORT_SAMPLE_FOLDS:
        flags.append("短样本（%d 折）" % folds)
    if folds >= LONG_SAMPLE_FOLDS:
        flags.append("超长样本（每折训练窗仅 3 年）" % ())
    if member.get("skipped"):
        flags.append("末折跳过（%d 折测试窗 < 120 日）" % len(member["skipped"]))
    avg_pos = member.get("avg_pos")
    if avg_pos is not None and avg_pos < LOW_EXPOSURE:
        flags.append("几乎全程空仓（平均仓位 %.1f%%）" % (avg_pos * 100))
    return flags


def collect_members(root: str) -> list[dict]:
    """扫 `<root>/*/result/`，返回按「市场 → 折数降序 → 折外起点」排序的成员读数。

    只认「有 `result/` 目录」的子目录；有 `result/` 但缺必需产物的直接硬失败
    （那是「跑挂在半路」，不能让它在汇总表里显示成一行空值）。
    """
    if not os.path.isdir(root):
        raise SystemExit("指数择时族级报告：族目录不存在：%s" % root)

    members: list[dict] = []
    for name in sorted(os.listdir(root)):
        exp_dir = os.path.join(root, name)
        res_dir = os.path.join(exp_dir, "result")
        if not os.path.isdir(res_dir):
            continue
        missing = [fname for fname in REQUIRED_FILES if not os.path.isfile(os.path.join(res_dir, fname))]
        if missing:
            raise _missing_error(name, exp_dir, missing)

        report = _read_json(os.path.join(res_dir, "report.json"))
        spec = _read_spec(exp_dir)
        item = _enabled_item(spec)
        wfo = report.get("wfo") or {}
        target = report.get("target") or {}
        timings_summary = wfo.get("timings") or {}
        buy_hold = wfo.get("buy_hold") or {}
        period = wfo.get("period") or report.get("data_range") or ["", ""]

        member: dict = {
            "name": name,
            "exp_dir": exp_dir,
            "title": str((spec.get("report") or {}).get("title") or report.get("name") or name),
            "expr": str((item.get("params") or {}).get("expr") or "—"),
            "vars_text": _vars_text((item.get("params") or {}).get("vars")),
            "market": str(target.get("market") or "cn"),
            "index_label": str(target.get("label") or target.get("key") or "—"),
            "index_key": str(target.get("key") or "—"),
            "period": list(period),
            "folds": int(wfo.get("n_folds") or 0),
            "skipped": list(wfo.get("skipped") or []),
            "n_days": _to_float(timings_summary.get("n")),
            "annual": _to_float(timings_summary.get("annual_return")),
            "mdd": _to_float(timings_summary.get("max_drawdown")),
            "sharpe": _to_float(timings_summary.get("sharpe")),
            "calmar": _to_float(timings_summary.get("calmar")),
            "buy_annual": _to_float(buy_hold.get("annual_return")),
            "buy_mdd": _to_float(buy_hold.get("max_drawdown")),
            "excess": _to_float(wfo.get("excess_annual")),
            "ir": _to_float(wfo.get("information_ratio")),
            "cost": _to_float((report.get("cost") or {}).get("rate")),
            "avg_pos": None,
            "turnover": None,
            "flat_ratio": None,
            "rule": "—",
            "folds_df": _read_csv(os.path.join(res_dir, "wfo_folds.csv")),
            "nav": _read_csv(os.path.join(res_dir, "wfo_oos_nav.csv"), index=True),
        }
        member = _with_scan(member, _read_csv(os.path.join(res_dir, "scan.csv")))
        member["flags"] = _flags(member)
        members.append(member)

    if not members:
        raise SystemExit("指数择时族级报告：%s 下没有任何带 result/ 的档" % root)

    def _key(member: dict) -> tuple:
        market = member["market"]
        rank = MARKET_ORDER.index(market) if market in MARKET_ORDER else len(MARKET_ORDER)
        start = str((member["period"] or ["", ""])[0])
        return (rank, -int(member["folds"] or 0), start, member["name"])

    return sorted(members, key=_key)


# --------------------------------------------------------------------------- #
# 格式化（报告只做展示，不改数值）
# --------------------------------------------------------------------------- #
def _pct(raw_value: Any, nd: int = 2) -> str:
    value = _to_float(raw_value)
    return "—" if value is None else f"{value * 100:.{nd}f}%"


def _pp(raw_value: Any, nd: int = 2) -> str:
    value = _to_float(raw_value)
    return "—" if value is None else f"{value * 100:+.{nd}f}pp"


def _num(raw_value: Any, nd: int = 3) -> str:
    value = _to_float(raw_value)
    return "—" if value is None else f"{value:.{nd}f}"


def _cnt(raw_value: Any) -> str:
    value = _to_float(raw_value)
    return "—" if value is None else f"{int(value)}"


def _period_text(period: list) -> str:
    lo, hi = (list(period) + ["", ""])[:2]
    return f"{lo}~{hi}" if lo or hi else "—"


def _rule_short(member: dict) -> str:
    text = str(member.get("title") or member.get("rule") or "—").replace("指数择时 · ", "")
    return text if len(text) <= RULE_MAX_CHARS else text[: RULE_MAX_CHARS - 1] + "…"


def _verdict(member: dict) -> str:
    """一句话读法：只转写表内数值，不做新统计。"""
    parts = [
        "折外年化 <b>%s</b> / 最大回撤 <b>%s</b> / 夏普 %s；"
        "同期买入持有 %s / %s ⇒ 年化超额 <b>%s</b>"
        % (_pct(member["annual"]), _pct(member["mdd"]), _num(member["sharpe"]),
           _pct(member["buy_annual"]), _pct(member["buy_mdd"]), _pp(member["excess"]))
    ]
    if member["mdd"] is not None and member["buy_mdd"] is not None:
        # 回撤改善 = 买入持有回撤深度 − 择时回撤深度（两者都是负数，取绝对值再相减才读得通）
        parts.append("、回撤改善 <b>%s</b>"
                     % _pp(abs(member["buy_mdd"]) - abs(member["mdd"])))
    text = "".join(parts) + "。"
    if member["excess"] is not None and member["mdd"] is not None:
        if member["excess"] >= 0.05 and member["mdd"] >= -0.40:
            text += "按「超额 ≥ +5pp 且 MDD ≥ −40%」双门槛：<b>过线</b>。"
        elif member["excess"] >= 0.05:
            text += "超额过线，但<b>回撤破 −40%</b>。"
        elif member["mdd"] >= -0.40:
            text += "回撤在 −40% 内，但<b>超额不足 +5pp</b>。"
        else:
            text += "两项<b>都不过线</b>。"
    if member["flags"]:
        text += "<br>⚠️ " + "；".join(member["flags"]) + "——读数不可外推。"
    return text


def _overview_table(member: dict) -> pd.DataFrame:
    rows = [
        ("年化", _pct(member["annual"]), _pct(member["buy_annual"])),
        ("最大回撤", _pct(member["mdd"]), _pct(member["buy_mdd"])),
        ("夏普（rf=0）", _num(member["sharpe"]), "—"),
        ("Calmar", _num(member["calmar"]), "—"),
        ("折外交易日", _cnt(member["n_days"]), _cnt(member["n_days"])),
        ("年化超额 / 信息比率", f"{_pp(member['excess'])} / {_num(member['ir'])}", "—"),
        ("平均仓位（样本内参考）", _pct(member["avg_pos"], 1), "100.0%"),
        ("年化换手（样本内参考）", "—" if member["turnover"] is None else f"{member['turnover']:.2f}x", "0.00x"),
    ]
    return pd.DataFrame(rows, columns=["指标", "择时", "买入持有"])


def _folds_table(member: dict) -> pd.DataFrame:
    folds = member["folds_df"]
    cols = [column for column in ("折", "测试窗", "测试交易日", "测试段年化", "测试段最大回撤",
                                  "测试段夏普", "测试段信息比率", "测试段超额收益")
            if column in folds.columns]
    view = folds[cols].copy()
    for column in ("测试段年化", "测试段最大回撤", "测试段超额收益"):
        if column in view.columns:
            view[column] = view[column].map(lambda value: _pct(value))
    for column in ("测试段夏普", "测试段信息比率"):
        if column in view.columns:
            view[column] = view[column].map(lambda value: _num(value))
    return view


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def _render_member(report: Report, member: dict, index: int) -> None:
    report.h3("%d. %s · %s（%s）" % (index, member["name"], member["index_label"],
                                    MARKET_LABELS.get(member["market"], member["market"])))
    report.p("<b>规则</b>：%s（指数 key=<code>%s</code>，标的名取自 "
             "<code>report.json::target.label</code>）"
             % (esc(member["title"]), esc(member["index_key"])), raw=True)
    report.p("技术口径：<code>%s</code>" % esc(member["rule"]), raw=True)
    if member.get("vars_text"):
        report.p("变量：<code>%s</code>" % esc(member["vars_text"]), raw=True)
    if member.get("expr") and member["expr"] != "—":
        report.p("表达式（<code>params.expr</code>）：<code>%s</code>" % esc(member["expr"]), raw=True)
    report.p("<b>折外口径</b>：%s，<b>%s 折</b>折外拼接，成本单边 %s、无杠杆、次日开盘成交、"
             "仓位逐日生效（不是每月调仓）。"
             % (_period_text(member["period"]), _cnt(member["folds"]),
                "0.050%" if member["cost"] == 0.0005 else _pct(member["cost"], 3)), raw=True)
    report.table(_overview_table(member))
    report.p("<b>一句话</b>：" + _verdict(member), raw=True)
    if member["skipped"]:
        report.ul(["跳过 %s 折：%s" % (item.get("折"), item.get("原因")) for item in member["skipped"]])
    report.p("<b>逐折（测试段）</b>——每折的规则在训练窗内定，测试窗只评估：", raw=True)
    report.table(_folds_table(member))
    nav = member["nav"]
    if not nav.empty:
        dates = [str(date) for date in nav.index]
        series = {str(column): nav[column].to_numpy() for column in nav.columns}
        report.chart(charts.lines(dates, series,
                                  title="%s · 折外拼接净值" % member["name"], base=1.0,
                                  height=300, note="逐折测试窗首尾相接；成本按单边费率逐日扣"))


def _render_nav_compare(report: Report, members: list[dict]) -> None:
    all_dates = sorted({str(date) for member in members for date in member["nav"].index})
    series: dict[str, list] = {}
    for member in members:
        nav = member["nav"]
        if nav.empty:
            continue
        base_series = nav.iloc[:, 0].astype(float)
        anchor = base_series.dropna()
        if anchor.empty:
            continue
        base_series = base_series / float(anchor.iloc[0])
        series[member["name"]] = [float(base_series.get(date, float("nan"))) for date in all_dates]
    report.chart(charts.lines(all_dates, series,
                              title="%d 档折外净值（各自起点归一 = 1.0）" % len(members),
                              base=1.0, height=440,
                              note="各档折外起点不同（最早 1993 / 最晚 2024），只比形状与斜率，不比绝对高度"))


def build_family_report(root: str, out_html: str) -> str:
    """读 `<root>/*/result/` 渲染族级 HTML，返回写出路径。"""
    members = collect_members(root)
    markets = {member["market"] for member in members}
    total_folds = sum(member["folds"] for member in members)
    min_start = min(str((member["period"] or ["", ""])[0]) for member in members)
    max_end = max(str((member["period"] or ["", ""])[1]) for member in members)
    cost = members[0].get("cost")

    report = Report("%s · %d 档折外表现汇总" % (os.path.basename(root.rstrip("/")), len(members)),
                    "每条指数一档择时规则；同一套成本、成交与折外拼接口径横向对比")

    # ---- 零、口径 ----
    report.h2("零、口径（读结论前必须知道）")
    report.ul([
        "逐档年化 / 最大回撤 / 夏普 / Calmar / 超额 / 信息比率全部取自各档 "
        "<code>result/report.json::wfo</code>（= <code>metrics.json::metrics.wfo</code>），"
        "本报告<b>不重算</b>；平均仓位与年化换手取自 <code>result/scan.csv</code> 的<b>样本内参考行</b>，"
        "只用来判断「是不是靠常年空仓拿到的夏普」。",
        "口径统一：成本单边 <b>%s</b>、<b>无杠杆</b>、<code>fill_at=next_open</code>（次日开盘成交）、"
        "<code>empty_target=liquidate</code>（仓位 0 真平仓）、仓位逐日生效；"
        "净值 = 仓位 × 指数日收益 − |仓位变动| × 单边成本。"
        % ("0.050%" if cost == 0.0005 else _pct(cost, 3)),
        "折外 = <b>滚动样本外拼接</b>（train 36m / val 0 / test 12m / 步长 12m）：每折只在训练窗内定规则，"
        "测试窗不参与挑选；本族 %d 档合计 <b>%d 折</b>，折外区间覆盖 <b>%s~%s</b>。"
        % (len(members), total_folds, min_start, max_end),
        "市场分组：%s。<b>指数理论值 ≠ 模拟组合值 ≠ 实盘值</b>：本表是「买入持有该指数 + 择时缩放仓位」的"
        "模拟值，未计冲击成本以外的摩擦，也不是任何产品的实盘业绩。"
        % "、".join("%s %d 档" % (MARKET_LABELS.get(market, market),
                                 sum(1 for member in members if member["market"] == market))
                   for market in MARKET_ORDER if market in markets),
    ])

    # ---- 一、总表 ----
    report.h2("一、%d 档总表（折外拼接）" % len(members))
    rows = []
    for member in members:
        rows.append({
            "指数": member["index_label"],
            "档": member["name"],
            "市场": MARKET_LABELS.get(member["market"], member["market"]),
            "规则": _rule_short(member),
            "折数": _cnt(member["folds"]),
            "折外区间": _period_text(member["period"]),
            "年化": _pct(member["annual"]),
            "最大回撤": _pct(member["mdd"]),
            "夏普": _num(member["sharpe"]),
            "年化超额": _pp(member["excess"]),
            "信息比率": _num(member["ir"]),
            "平均仓位": _pct(member["avg_pos"], 1),
            "标记": "；".join(member["flags"]) or "—",
        })
    report.table(pd.DataFrame(rows))
    report.p("**排序 = 市场分组（A 股在前）→ 折数降序 → 折外起点。**"
             "「标记」列只列机械判据：折数 ≤ 3 记「短样本」、折数 ≥ 20 记「超长样本」、"
             "有跳过折记「末折跳过」、平均仓位 < 10% 记「几乎全程空仓」。"
             "带标记的行读数是<b>同一规则在很短的样本上反复折外</b>的结果，不能当策略优劣的依据。", raw=True)

    # ---- 二、逐档 ----
    market_names = [MARKET_LABELS.get(market, market) for market in MARKET_ORDER if market in markets]
    market_names += [MARKET_LABELS.get(market, market) for market in sorted(markets - set(MARKET_ORDER))]
    report.h2("二、逐档明细（%s）" % " → ".join(market_names))
    for market in MARKET_ORDER:
        group = [member for member in members if member["market"] == market]
        if not group:
            continue
        report.h3("%s · %d 档" % (MARKET_LABELS.get(market, market), len(group)))
        for offset, member in enumerate(group, start=1):
            _render_member(report, member, offset)
    other = [member for member in members if member["market"] not in MARKET_ORDER]
    for offset, member in enumerate(other, start=1):
        _render_member(report, member, offset)

    # ---- 三、横向净值 ----
    report.h2("三、折外净值横向对比")
    _render_nav_compare(report, members)
    report.p("每档从自己的折外起点归一为 1.0；<b>只比形状与斜率</b>——起点越晚的档样本越短，"
             "一段两三年的斜率不能外推成长期年化。", raw=True)

    # ---- 四、坑（按实际成员命中的机械标记条件生成，不写死档名） ----
    report.h2("四、残样本与读表坑")
    flags_all = [flag for member in members for flag in member["flags"]]
    pits: list[str] = []
    if any(flag.startswith("短样本") for flag in flags_all):
        pits.append(
            "<b>折数 ≤ %d 的档不可外推</b>：折外覆盖不足 3 年（短样本档折外约 734 个交易日），"
            "长窗 PE 分位在指数历史不足时只能出一小段信号。这些档的年化/夏普只是"
            "「这段时间发生了什么」，不是规则的性质。" % SHORT_SAMPLE_FOLDS)
    if any(flag.startswith("几乎全程空仓") for flag in flags_all):
        pits.append(
            "<b>低暴露会抬高夏普</b>：平均仓位 < %.0f%% 的档（PE 分位低位才起投、常年接近空仓）把波动压小，"
            "夏普会显得比满仓策略好，看年化与超额才是真实收益能力；表中「平均仓位」列就是为此而列。"
            % (LOW_EXPOSURE * 100))
    if any(flag.startswith("超长样本") for flag in flags_all):
        pits.append(
            "<b>折数 ≥ %d 的档是「同一规则反复折外」不是单路径</b>：每折只有 3 年训练窗，"
            "读数是多段独立折外的拼接；它与 `research` 侧早期「全期单路径」读数窗口不同，"
            "<b>两者不可直接比</b>，以 `research/keep/研究台账.md` 为准。" % LONG_SAMPLE_FOLDS)
    pits += [
        "<b>样本内 vs 样本外</b>：`scan.csv` 的年化 / 回撤是<b>全区间样本内</b>，只作规则定义与仓位参考；"
        "一切结论只看 `wfo` 的折外拼接与逐折表。",
        "<b>逐折 MDD 均值 ≠ 整段 MDD</b>：单折只有 1 年窗口，整段是各折测试窗首尾相接的连续曲线，"
        "最大回撤可能出现在跨折区间。本报告「最大回撤」列一律是<b>整段折外拼接</b>的口径。",
        "<b>成本只算单边 5bp</b>：不含冲击成本、不含最低佣金、不含 ETF 跟踪误差；"
        "年化换手数倍的高频缩放档在真实账户里会更差。",
    ]
    report.ul(pits)

    # ---- 五、结论 ----
    report.h2("五、结论与失效条件")
    report.ul([
        "<b>怎么用这张表</b>：先看总表的「年化超额 + 最大回撤」两列判断有没有过双门槛"
        "（超额 ≥ +5pp 且 MDD ≥ −40%），再看「标记」列决定这条读数能不能当证据；"
        "逐档小节里的一句话已经把两者与买入持有对照写在一起。",
        "<b>横向比的是「规则」不是「指数」</b>：本族 %d 档各自换了指数也换了规则（估值分位滞回 / PE 定投阶梯 / "
        "双均线 / 波动率目标化），因此「哪个市场更好」这类结论不成立——只能说「这条指数上的这条规则在"
        "这段折外窗口里跑成什么样」。" % len(members),
        "<b>失效条件（任一即结论作废）</b>：① 成本口径变化（改成含冲击成本 / 最低佣金）；"
        "② 折几何变化（train/test/步长改动 → 折外窗口与折数变化）；③ 数据末端大幅推进后短样本档跨出原窗口；"
        "④ 规则参数被改动（`train.yaml::strategy_timings.items[].params`，含 `vars` 的窗口长度与 `expr`）。",
        "<b>本报告不回答</b>：哪一档该上线（交付要走 `scripts/publish.py` 人工核对）、"
        "组合层面怎么配（多档叠加未测）、以及实盘可执行的换手约束（只报了年化换手）。",
    ])

    out_dir = os.path.dirname(os.path.abspath(out_html))
    os.makedirs(out_dir, exist_ok=True)
    return report.write(out_html)


__all__ = ["build_family_report", "collect_members"]
