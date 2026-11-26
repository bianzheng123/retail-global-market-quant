# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.report：美股财报事件策略报告（HTML 直出，自包含）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md（第 9 节·事件驱动策略；本文件在 `scripts/smoke.py::_ANCHOR_SKIP` 内，不参与锚点校验）

2026-11-02 改版：**只产出 HTML**（不再生成 Markdown），版式与图表统一交给中立层
`src/rendering/html/`：骨架/样式/表格由它提供，图表底层调用该包自带的
`lightweight-charts.standalone.production.js`（TradingView Lightweight
Charts v4.2.3），报告可离线双击打开、可缩放拖拽时间轴。

两个入口签名保持不变（`run.py` / `attribution.py` 调用点不动）：
    write_all(out, doc_dir, curve, by_pub=None, by_exit=None)
    write_attribution(out_dir, result_dir, spec, params, attr, cases, dist, ...)

口径与文案沿用改版前：指标计算、止损线 `_stop_level`（唯一真身）、达标判定、
文件名规则都不变，本次只换渲染通道。
"""
import os
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rendering.html import Report, charts, tables
from rendering.html.fragments import esc

# --------------------------------------------------------------------------- #
# 语义色（与 rendering.html.style 一致；此处只取本报告用到的）
# --------------------------------------------------------------------------- #
C_PORT = "#2f6fbf"
C_BENCH = "#9aa9bb"
C_DD = "#b4232a"
C_UP = "#c0392b"
C_DN = "#1e8449"
C_STOP = "#b4232a"
C_EARN = "#7d3c98"
C_MA = "#5f6e80"
C_MA_FAST = "#2f6fbf"
C_STOP_MA = "#e08a1e"

# 数字格式化统一走 rendering.html（两条报告线共用一套，避免各写一份）
pct = tables.fmt_pct
format_number = tables.fmt_num
format_count = tables.fmt_cnt
_sgn = tables.fmt_signed_pct

#: 工作区根：`report.compare_with` 的相对路径按它解析（与命令行 `--config` 的相对口径一致）
_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# --------------------------------------------------------------------------- #
# 基线与择时对照（读另一份运行的 metrics.json，2026-11-05）
# --------------------------------------------------------------------------- #
def _resolve_ws_path(path_str: str) -> str:
    path_str = str(path_str or "").strip()
    return path_str if os.path.isabs(path_str) else os.path.join(_WS, path_str)


def _compare_metrics(paths: Sequence[str]
                     ) -> list[tuple[str, dict[str, Any]]]:
    """读 `report.compare_with` 指向的 `metrics.json` → `[(文件名, RunSummary)]`。

    统一摘要由 `validation.summary.read_summary()` 解析（旧格式自动降级）。
    文件缺失/读不了只打印告警并跳过（报告降级为不渲染该节，不阻断出报告）。
    """
    from validation.summary import RunSummary

    out = []
    for path_str in paths or []:
        fp = _resolve_ws_path(path_str)
        if not os.path.exists(fp):
            print(f"[et-report] ⚠️ 对照文件不存在，跳过：{fp}", flush=True)
            continue
        try:
            metrics_map = read_summary(fp)
        except Exception as e:  # noqa: BLE001  对照只是补充信息，坏了不该让主报告失败
            print(f"[et-report] ⚠️ 对照文件读不了，跳过：{fp}（{e}）", flush=True)
            continue
        out.append((os.path.relpath(fp, _WS), metrics_map))
    return out


def _flat_view(metrics_map: Mapping[str, Any]) -> dict[str, Any]:
    """`RunSummary` → 扁平指标 dict（对照表用；dict 原样返回）。

    统一摘要把绩效收进 `metrics`、把择时口径收进 `params.timings`；对照表沿用旧的
    平铺读法，因此这里只做一层「视图展开」，不产生第二份数据。
    """
    if isinstance(metrics_map, dict):
        return metrics_map
    metrics = dict(getattr(metrics_map, "metrics", {}) or {})
    params = dict(getattr(metrics_map, "params", {}) or {})
    flat = dict(metrics)
    flat["benchmarks"] = getattr(metrics_map, "benchmarks", {}) or metrics.get("benchmarks") or {}
    flat["data_range"] = getattr(metrics_map, "data_range", []) or []
    flat["timings"] = params.get("timings") or metrics.get("timings") or {}
    # 报告其余章节沿用旧平铺键（池口径 / 策略公共字段 / 单边成本）
    flat["pool"] = params.get("pool") or {}
    flat["strategy_params"] = params.get("strategy") or {}
    flat["cost_single_side"] = (getattr(metrics_map, "cost", {}) or {}).get("single_side")
    return flat


def _timing_cell(metrics_map: Mapping[str, Any]) -> str:
    """口径列：不择时 / 择时（describe 截断）。只看 metrics.json 的 `timings` 块（由参数生成）。"""
    tm = metrics_map.get("timings") or {}
    if not tm.get("describe"):
        return "不择时（满仓）"
    return str(tm["describe"])


def _compare_table_rows(current_m: Mapping[str, Any],
                        others: Sequence[Any]) -> list[dict[str, Any]]:
    """当前运行 + 对照运行 → 展示用行（指标名与「六、口径」表口径一致）。"""
    def _row(label: str, metrics_map: Mapping[str, Any]) -> dict[str, Any]:
        bms = metrics_map.get("benchmarks") or {}
        pool = bms.get("池内等权") or {}
        ann = metrics_map.get("annual_return")
        exc = (None if ann is None or pool.get("annual_return") is None
               else float(ann) - float(pool["annual_return"]))
        tm = metrics_map.get("timings") or {}
        ex = metrics_map.get("exposure") or {}
        rng = metrics_map.get("data_range") or ["", ""]
        # 信息比率（2026-11-07）：`metrics.full_metrics` 已按 `bench_ret=池内等权` 算好，
        # 与超额并列展示；缺失（旧产物没跑 bench_ret）显示「—」。
        ir = (metrics_map.get("excess") or {}).get("information_ratio")
        return {
            "运行": label,
            "口径": _timing_cell(metrics_map),
            "区间": f"{rng[0]}~{rng[-1]}",
            "年化": pct(ann),
            "超额(vs池内等权)": pct(exc),
            "IR(vs池内等权)": format_number(ir, 2),
            "最大回撤": pct(metrics_map.get("max_drawdown")),
            "夏普": format_number(metrics_map.get("sharpe")),
            "卡玛": format_number(metrics_map.get("calmar")),
            "平均仓位": pct(ex.get("avg_gross", tm.get("avg_pos"))),
            "空仓日占比": pct(tm.get("empty_ratio")),
        }

    rows = [_row("本次运行", _flat_view(current_m))]
    for i, (fp, metrics_map) in enumerate(others or [], 1):
        rows.append(_row(f"对照 {i}（{fp}）", _flat_view(metrics_map)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 表构造
# --------------------------------------------------------------------------- #
# 基准列（缺数据时自动省略）。官方指数的登记与计算在中立层 `src/benchmark/`：
# 美股 `spx` = 真实标普500 指数日线（收盘到收盘）；`池内等权` = 策略自己那套成分的等权净值。
BENCH_COLS = ("池内等权", "spx")


def metric_table(metrics_map: Mapping[str, Any],
                 bench_labels: Sequence[str] | None = None) -> pd.DataFrame:
    """核心指标表：策略 + 多条基准并列（池内等权 / 官方指数 spx）。"""
    bms = metrics_map.get("benchmarks") or {}
    labels = bench_labels or [column for column in BENCH_COLS if column in bms] or (["池内等权"] if bms else [])
    if not labels and metrics_map.get("bench"):
        bms = {"池内等权": metrics_map["bench"]}
        labels = ["池内等权"]

    def row(name: str, key: str, fmt: Any) -> None:
        row_dict = {"指标": name, "策略": fmt(metrics_map.get(key))}
        for lb in labels:
            row_dict[lb] = fmt((bms.get(lb) or {}).get(key))
        return row_dict

    def sh(cell: Any) -> str:
        return format_number(cell, 2)

    out = [
        row("年化收益", "annual_return", pct),
        row("总收益", "total_return", pct),
        row("年化波动", "annual_vol", pct),
        {"指标": "夏普比率", "策略": sh(metrics_map.get("sharpe")),
         **{lb: sh((bms.get(lb) or {}).get("sharpe")) for lb in labels}},
        # 信息比率（2026-11-07）：分母是「池内等权」的日收益，属策略 vs 对照的成对指标，
        # 各基准列不是被解释对象 → 一律「—」（与超额列的处理一致）。
        {"指标": "信息比率（vs 池内等权）",
         "策略": sh((metrics_map.get("excess") or {}).get("information_ratio")),
         **{lb: "—" for lb in labels}},
        {"指标": "索提诺比率", "策略": sh(metrics_map.get("sortino")), **{lb: "—" for lb in labels}},
        row("最大回撤", "max_drawdown", pct),
        {"指标": "卡玛比率", "策略": sh(metrics_map.get("calmar")),
         **{lb: sh((bms.get(lb) or {}).get("calmar")) for lb in labels}},
        {"指标": "日胜率", "策略": pct(metrics_map.get("win_day_ratio")), **{lb: "—" for lb in labels}},
        {"指标": "平均仓位（sum of weights）", "策略": pct((metrics_map.get("exposure") or {}).get("avg_gross")),
         **{lb: "100%" for lb in labels}},
        {"指标": "有持仓的交易日占比", "策略": pct((metrics_map.get("exposure") or {}).get("days_invested_ratio")),
         **{lb: "100%" for lb in labels}},
        {"指标": "最大回撤区间",
         "策略": f"{(metrics_map.get('mdd_peak_date') or '—')} → {(metrics_map.get('mdd_trough_date') or '—')}",
         **{lb: "—" for lb in labels}},
    ]
    return pd.DataFrame(out)


TRADE_LABELS = [
    ("n_round_trips", "已平仓笔数", format_count),
    ("n_open", "未平仓笔数（不计入）", format_count),
    ("win_rate", "胜率（盈利笔数/已平仓）", pct),
    ("avg_win", "平均盈利幅度", pct),
    ("avg_loss", "平均亏损幅度", pct),
    ("payoff_ratio", "赔率（均盈/均亏）", format_number),
    ("profit_factor", "盈亏比（总盈/总亏）", format_number),
    ("expectancy", "单笔期望收益", pct),
    ("median", "单笔中位数", pct),
    ("best", "最好一笔", pct),
    ("worst", "最差一笔", pct),
    ("avg_hold_days", "平均持仓天数", format_number),
    ("max_consecutive_losses", "最大连续亏损笔数", format_count),
]


def trade_table(trade_summary: Mapping[str, Any]) -> pd.DataFrame:
    trade_summary = trade_summary or {}
    return pd.DataFrame([{"指标": lb, "数值": formatter(trade_summary.get(k))} for k, lb, formatter in TRADE_LABELS])


def _fmt_group(metrics_df: pd.DataFrame, key: str) -> pd.DataFrame:
    if metrics_df is None or len(metrics_df) == 0:
        return metrics_df
    return pd.DataFrame({
        key: metrics_df[key],
        "已平仓": metrics_df["n_round_trips"],
        "胜率": metrics_df["win_rate"].map(lambda cell: pct(cell)),
        "平均盈利": metrics_df["avg_win"].map(lambda cell: pct(cell)),
        "平均亏损": metrics_df["avg_loss"].map(lambda cell: pct(cell)),
        "赔率": metrics_df["payoff_ratio"].map(lambda cell: format_number(cell)),
        "盈亏比": metrics_df["profit_factor"].map(lambda cell: format_number(cell)),
        "期望值": metrics_df["expectancy"].map(lambda cell: pct(cell)),
        "平均持仓天数": metrics_df["avg_hold_days"].map(lambda cell: format_number(cell, 1)),
    })


def funnel_table(funnel: Mapping[str, Any]) -> pd.DataFrame:
    if funnel is None or len(funnel) == 0:
        return pd.DataFrame()
    st = funnel["status"].value_counts().to_dict()
    en = funnel["entry_status"].value_counts().to_dict()
    rows = [{"环节": "财报事件总数", "数量": len(funnel), "占比": "100.0%"}]
    base = len(funnel)
    for k, lb in [("breakout", "窗口内出现突破"), ("no_breakout", "窗口内未突破"),
                  ("no_ma", "未突破（均线未成形）"), ("no_data", "无行情"), ("no_window", "无观察窗口")]:
        if k in st:
            rows.append({"环节": lb, "数量": st[k], "占比": f"{st[k] / base * 100:.1f}%"})
    for k, lb in [("entered", "实际入场（有槽位）"), ("no_slot", "突破但无空槽"),
                  ("already_held", "突破时已持有"), ("no_price", "突破但次日无行情")]:
        if k in en:
            rows.append({"环节": lb, "数量": en[k], "占比": f"{en[k] / base * 100:.1f}%"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 主报告：write_all
# --------------------------------------------------------------------------- #
def write_all(out: Mapping[str, Any], doc_dir: str, curve: Any,
              by_pub: Mapping[str, Any] | None = None,
              by_exit: Mapping[str, Any] | None = None,
              attribution: Any = None,
              html_path: str | None = None) -> dict[str, Any]:
    """写 `doc/报告_<标题>.html`（只产 HTML）。

    `html_path`：显式文件路径（由 `validation.experiment_folder.RunPaths.report_path()` 给，
    三条线的报告文件名统一 `报告_<标题>.html`）；缺省按实验名兜底（只给调试/单测用）。

    `attribution`（2026-11-11 起随回测自动产出）：`attribution.attribute_result()` 的摘要，
    非空时渲染「止损归因（自动）」章节（止损距离分箱 + 反复止损 + 案例数 + 详细页链接）。
    """
    os.makedirs(doc_dir, exist_ok=True)
    metrics_map = out["metrics"]
    trade_summary = metrics_map.get("trade") or {}
    mech = out.get("mechanism") or ""          # 由 spec.mechanism_text() 从参数生成，非手写散文
    stats = out["res"]["stats"]
    dates = list(curve["trade_date"])
    nav = list(curve["nav"])
    bench_nav = list(curve["bench_nav"])
    dd = list(curve["drawdown"])

    bms = metrics_map.get("benchmarks") or {}
    bench_note = "；".join(
        f"<strong>{k}</strong> = {bench_item.get('annual_return', 0):.2%}/年"
        for k, bench_item in bms.items() if bench_item) or "—"
    cash_info = metrics_map.get("cash") or {}
    cost_info = metrics_map.get("cost") or {}
    if cost_info.get("model") == "per_order":
        cost_txt = (f"按笔模型 {cost_info.get('broker')}：单笔 ${cost_info.get('notional', 0):.0f}，"
                    f"买 {cost_info.get('buy_bps', 0):.2f} / 卖 {cost_info.get('sell_bps', 0):.2f} bps，"
                    f"回测用单边 {cost_info.get('flat_bps', 0):.2f} bps（含每笔最低佣金 + SEC/TAF + 滑点）")
    else:
        cost_txt = f"扁平单边 {cost_info.get('single_side_bps', 0):.2f} bps"
    cash_txt = ("现金 0 收益" if str(cash_info.get("park_in") or "none") == "none"
                else f"空仓停泊 {cash_info.get('park_in')} 等权（{cash_info.get('n_members')} 只，"
                     f"coverage={cash_info.get('coverage')}），平均现金比 "
                     f"{pct(cash_info.get('avg_cash_ratio'))}，切换换手 "
                     f"{pct(cash_info.get('switch_turnover'))}")

    yt = out["yearly"].copy()
    for column in ("annual_return", "bench_return", "excess"):
        if column in yt:
            yt[column] = yt[column].map(lambda cell: pct(cell))
    if "ir" in yt:                       # 2026-11-07：分年度信息比率（vs 池内等权）
        yt["ir"] = yt["ir"].map(lambda cell: format_number(cell, 2))
    yt.columns = ["年份", "交易日", "策略收益", "池内等权", "超额", "信息比率"]

    title = (out["spec"].get("report") or {}).get("title") or "财报事件时机策略回测报告"
    # 择时块来自 `out["timings"]`（run.py 的 timing_meta，含 describe / avg_pos / empty_ratio）；
    # `out["metrics"]` 是 metrics.full_metrics 的产物、不含它 → 先合并再渲染，避免「明明开了择时却写无」
    timing_info = (out.get("timings") or metrics_map.get("timings") or {}) if isinstance(out.get("timings"), dict) \
        else (metrics_map.get("timings") or {})
    _obj = timing_info.get("object") or "池内等权净值（close-only）"
    _om = timing_info.get("object_meta") or {}
    if _om.get("n_members"):
        # 择时对象的口径说明（官方指数日线 / 池内等权净值）
        _obj += (f"，{_om['n_members']} 只，coverage={_om.get('coverage') or '—'}")
    timing_txt = ("无（不做仓位缩放，恒按信号满仓）" if not timing_info.get("describe")
                  else (f"{timing_info.get('describe')}（择时对象 = {_obj}；"
                        f"平均仓位 {pct(timing_info.get('avg_pos'))}，"
                        f"空仓日占比 {pct(timing_info.get('empty_ratio'))}）"))
    report_doc = Report(title)
    report_doc.h1(f"{title}")
    report_doc.quote(
        f"<strong>机制</strong>（由可执行参数生成）：{esc(mech)}<br>"
        f"<strong>市场 / 池</strong>：market={esc(out['market'])}；{esc(out['label'])}"
        f"（并集 {len(out['codes'])} 只，板块 {esc(list(out.get('boards') or []))}，"
        f"topk={esc(out.get('topk') or '不截断')}；市值口径=<strong>总市值</strong>，"
        f"取值日 {esc((out.get('pool_mv') or {}).get('mv_date') or '—')}"
        + ("，<strong>含市值前视</strong>" if (out.get("pool_mv") or {}).get("mv_lookahead") else "")
        + "；基准/停泊 coverage=" + esc(out.get("bench_coverage")) + "）。<br>"
        f"<strong>区间</strong>：{out['trade_days'][0]} ~ {out['trade_days'][-1]}"
        f"（回测自 {out['bt_start']} 起）。<br>"
        f"<strong>择时</strong>：{esc(timing_txt)}。<br>"
        f"<strong>现金去向</strong>：{cash_txt}。<br>"
        f"<strong>成本</strong>：{cost_txt}。<br>"
        f"<strong>基准（等权代理，非真指数）</strong>：{bench_note}。")

    report_doc.h2("一、核心指标（组合级）")
    report_doc.table(metric_table(metrics_map))
    report_doc.quote("「池内等权」= 同池全部标的每日等权买入持有的日收益复合，仅作参照；"
            "两者成分池相同，因此幸存者偏差对双方同向影响。")

    report_doc.h2("二、交易级统计：胜率与赔率")
    report_doc.table(trade_table(trade_summary))
    report_doc.p("赔率 = 平均盈利幅度 ÷ 平均亏损幅度；盈亏比 = 总盈利 ÷ 总亏损；"
        "期望值 = 已平仓交易的平均收益。未平仓（<code>exit_reason=open_position</code>）"
        "不计入胜率/赔率。", raw=True)

    report_doc.h3("按财报公布时点分组")
    report_doc.table(_fmt_group(by_pub, "pub_g"))
    report_doc.quote("<code>before</code>=盘前公布（观察起点为财报日当天）；<code>after</code>=盘后公布"
            "（观察起点为次一交易日）；<code>unknown</code>=富途未给盘前/盘后标记（约 28%），"
            "按次一交易日保守处理。")

    report_doc.h3("按离场原因分组")
    report_doc.table(_fmt_group(by_exit, "exit_reason"))
    report_doc.quote("<code>stop</code>=跌破 MA×(1−stop) 止损；<code>target_out</code>=其它换仓卖出；"
            "<code>open_position</code>=回测末仍持有的浮盈/浮亏（不计入胜率）。")

    report_doc.h2("三、净值与回撤")
    report_doc.chart(charts.lines(dates, {"策略净值": nav, "池内等权净值": bench_nav},
                         title="净值曲线", base=1.0, base_label="1.0 基准",
                         height=320))
    report_doc.chart(charts.area(dates, dd, title="回撤曲线", pct=True, base=0.0,
                        label="策略回撤", height=240))

    report_doc.h2("四、分年度收益")
    report_doc.table(yt)

    report_doc.h2("五、事件漏斗")
    report_doc.table(funnel_table(out["funnel"]))
    report_doc.quote("漏斗说明「财报事件 → 突破 → 入场」的损耗：多数事件在窗口内根本没有突破，"
            "而突破后还可能因为持仓已满（no_slot）而错过。")

    # ---- 止损归因（2026-11-11 起随回测自动产出；无已平仓交易时不渲染）----
    attr_info = attribution if isinstance(attribution, dict) and attribution else (
        metrics_map.get("attribution") or {})
    if attr_info.get("trades"):
        report_doc.h2("六、止损归因（随回测自动产出）")
        dist_rows = attr_info.get("dist") or []
        if dist_rows:
            report_doc.table(pd.DataFrame(dist_rows))
            report_doc.quote("止损距离 = 1 − 止损线 ÷ 买入价（规则层面「允许亏多少」）。"
                    "距离越大，说明买点离均线越远（财报跳空暴涨），止损到触发时已经亏很多，"
                    "名义止损形同虚设。")
        detail = attr_info.get("report_html") or ""
        report_doc.ul([
            f"已平仓交易 <strong>{attr_info.get('trades')}</strong> 笔；"
            f"止损距离中位 <strong>{pct(attr_info.get('stop_distance_median'))}</strong>"
            f"（P90 {pct(attr_info.get('stop_distance_p90'))}，"
            f"最大 {pct(attr_info.get('stop_distance_max'))}）",
            f"峰值回吐中位 {pct(attr_info.get('giveback_median'))}；"
            f"被止损 ≥3 次的票 <strong>{attr_info.get('repeat_codes')}</strong> 只",
            "明细：<code>result/trade_attribution.csv</code>、"
            "<code>result/stop_case_index.csv</code>、"
            "<code>result/repeat_stop_index.csv</code>"
            + ("、<code>result/extremes_index.csv</code>" if "extremes_index.csv"
               in (attr_info.get("files") or []) else ""),
        ])
        if detail:
            report_doc.p(f'逐笔轨迹与案例复盘见 '
                f'<a href="{esc(os.path.basename(detail))}">详细归因页</a>。', raw=True)

    report_doc.h2("七、口径、偏差与复算")
    report_doc.ul([
        "<strong>幸存者偏差</strong>：成分池是当前时点快照（标普500 现行成分 ∪ 纳斯达克市值 TopN），"
        "用今天的名单跑 2010 年至今的历史，当年被剔除/退市的公司不在样本内，结果天然偏乐观；"
        "本地无法还原历史成分，误差无法消除。",
        f"<strong>未来数据已剔除</strong>：财报事件表含未来财报日，回测只用到 "
        f"{out['trade_days'][-1]}；事件表是<strong>事后快照</strong>，本策略只用日期与盘前/盘后标记，"
        f"未用任何 <code>eps_actual</code> / <code>revenue_*</code> 财务数字。",
        "<strong>成交口径</strong>：收盘出信号、次日开盘成交（与 A 股回测同一口径）；"
        "开盘缺数据视为不可成交。",
        f"<strong>成本</strong>：单边 {pct(out['rate'], 3)}；未建模借券费、盘前盘后滑点、税。",
        f"<strong>执行统计</strong>：不可成交 {stats.get('no_open', 0)} 次，"
        f"摊分 {stats.get('realloc', 0)} 次，换手日 {stats.get('n_trades', 0)} 个。",
    ])
    report_doc.h3("复算命令")
    report_doc.code(f"python train.py --config "
           f"{os.path.relpath(out['cfg_path'], os.getcwd())}")
    report_doc.h3("输出清单")
    report_doc.ul([
        "<code>result/metrics.json</code> — 组合级 + 交易级指标（含胜率/赔率、归因摘要）",
        "<code>result/equity_curve.csv</code> — 净值 / 回撤 / 基准净值",
        "<code>result/trade_log.csv</code> — 逐笔交易（含未平仓，标注盘前/盘后与离场原因）",
        "<code>result/trade_attribution.csv</code> — 逐笔止损归因（自动产出）",
        "<code>result/stop_case_index.csv</code> / <code>repeat_stop_index.csv</code> — 案例与反复止损索引",
        "<code>result/events_funnel.csv</code> — 每个财报事件的漏斗",
        "<code>result/stats_by_pub_type.csv</code>、<code>result/stats_by_exit.csv</code> — 分组交易统计",
        "<code>result/yearly_returns.csv</code> — 分年度收益",
    ])

    # ---- 附：基线与择时对照（`report.compare_with`；没有对照文件就不渲染本节）----
    _others = _compare_metrics(
        ((out.get("spec") or {}).get("report") or {}).get("compare_with") or [])
    if _others:
        report_doc.h2("附、基线与择时对照")
        report_doc.table(_compare_table_rows({**metrics_map, "timings": timing_info}, _others))
        report_doc.quote("「本次运行」= 本报告对应的配置；对照行读自各自的 <code>metrics.json</code>"
                "（配置字段 <code>report.compare_with</code>，相对路径按工作区根解析）。"
                "<strong>只能同参数对比</strong>：除 <code>strategy_timings.items</code> 档位外，"
                "持仓数 / 止损 / 成本 / 成交口径必须完全一致，否则差异不能归因于择时。")

    # 文件名优先用调用方给的统一路径（`RunPaths.report_path`），否则按实验名兜底
    _name = str((out.get("spec") or {}).get("name") or "us_earnings_breakout")
    html_path = html_path or os.path.join(doc_dir, f"报告_{_name}.html")
    report_doc.write(html_path)
    print(f"[et-report] 报告 -> {html_path}", flush=True)
    return html_path


# --------------------------------------------------------------------------- #
# WFO 选参报告：write_wfo（2026-11-05）
# --------------------------------------------------------------------------- #
def write_wfo(doc_dir: str, spec: Mapping[str, Any], *, folds_df: Any,
              oos_df: Any, summary: Mapping[str, Any],
              scan_df: Any = None,
              html_path: str | None = None) -> dict[str, Any]:
    """写 `doc/报告_<title>.html`：逐折选参 + 样本外曲线 + 各档被选次数。

    人读唯一口径（红线 12）：结论只看**样本外拼接**（逐折只用训练窗选参），
    绝不看「全样本最优档」。
    """
    os.makedirs(doc_dir, exist_ok=True)
    title = (spec.get("report") or {}).get("title") or "择时参数 WFO 选参"
    rule = summary.get("rule") or {}
    folds = summary.get("folds") or {}
    oos = summary.get("oos") or {}
    best = oos.get("best") or {}
    none = oos.get("none") or {}
    promo = summary.get("promotion") or {}
    sel = summary.get("selected")

    report_doc = Report(title)
    report_doc.h1(title)
    report_doc.quote(
        f"<strong>学什么</strong>：只学择时参数（<code>strategy_timings.items</code>）；"
        f"策略本体不动 —— 财报事件触发、"
        f"<strong>财报发出后 {esc(summary.get('observe_window'))} 个交易日内买入</strong>、"
        f"趋势确认、止损、持仓数、成本口径全部沿用配置现值。<br>"
        f"<strong>折几何</strong>：{esc(folds.get('kind'))}，训练 "
        f"{esc(folds.get('train_months'))} 个月 → 测试 {esc(folds.get('test_months'))} 个月，"
        f"折月 {esc((folds.get('months') or [None])[0])}~{esc((folds.get('months') or [None])[-1])}"
        f"（有效 {esc(folds.get('n_ok'))} 折）。<br>"
        f"<strong>选优</strong>：训练窗按 <code>{esc(rule.get('rank_by'))}</code> 排序，"
        f"平手依次看 {esc(rule.get('tie_break'))}，仍平手优先「不择时」、再优先因子更少。<br>"
        f"<strong>样本外</strong>：{esc((oos.get('period') or ['—', '—'])[0])}~"
        f"{esc((oos.get('period') or ['—', '—'])[-1])}（各折测试段拼接，不回头调参）。")

    report_doc.cards([
        {"label": "定稿方案（被选次数最多）", "value": esc(sel) if sel else "—",
         "sub": f"逐折被选次数 {esc(promo)}"},
        {"label": "样本外年化（选中档）", "value": pct(best.get("oos_annual")),
         "sub": f"MDD {pct(best.get('oos_mdd'))} · 夏普 {format_number(best.get('oos_sharpe'))}"},
        {"label": "样本外年化（不择时）", "value": pct(none.get("none_annual")),
         "sub": f"MDD {pct(none.get('none_mdd'))} · 夏普 {format_number(none.get('none_sharpe'))}"},
        {"label": "择时增量（年化）",
         "value": pct(None if (best.get("oos_annual") is None or none.get("none_annual") is None)
                      else float(best["oos_annual"]) - float(none["none_annual"])),
         "sub": "正 = 择时改善样本外收益；负 = 不如一直满仓"},
    ])

    report_doc.h2("一、样本外净值（逐折拼接）")
    if oos_df is not None and len(oos_df):
        report_doc.chart(charts.lines(list(oos_df["trade_date"]),
                             {"选中档（训练窗逐折选出）": list(oos_df["nav_best"]),
                              "不择时（满仓）": list(oos_df["nav_none"])},
                             title="样本外净值（各折测试段首尾相接）",
                             base=1.0, base_label="1.0", height=320))
    report_doc.quote("曲线从第一折测试段起点开始，只含**样本外**交易日；折与折之间不重置净值，"
            "但每折的持仓集合由该折自己的调度从空仓起步（与评估口径一致）。")

    report_doc.h2("二、逐折选参（训练窗选出 → 测试窗只评估）")
    if folds_df is not None and len(folds_df):
        view = folds_df.copy()
        for column in ("train_annual", "test_annual", "test_mdd", "test_sharpe", "test_calmar",
                  "none_annual", "none_mdd", "none_sharpe", "none_calmar",
                  "test_excess_vs_none", "test_ir_vs_none"):
            if column in view.columns:
                view[column] = view[column].map(lambda cell, _c=column: pct(cell) if "annual" in _c or "mdd" in _c
                                      or "excess" in _c else format_number(cell))
        report_doc.table(view)
    report_doc.quote("「选中档」= 该折训练窗按选优规则胜出的候选；「不择时」= 同一折同一窗口、"
            "仅把 `strategy_timings.items` 关掉的对照。两列之差才是择时的净贡献："
            "`test_excess_vs_none` = 同折年化相减；`test_ir_vs_none` = 该折日超额"
            "（选中档 − 不择时）的均值 ÷ 标准差(ddof=1) × √252（含波动惩罚）。")

    report_doc.h2("三、各档被选次数")
    if promo:
        ks = list(promo.keys())
        report_doc.chart(charts.bars(ks, [int(promo[k]) for k in ks],
                            title="训练窗逐折选中的方案（次数）", pct=False, height=260))
    else:
        report_doc.p("（没有任何折选出方案）")

    report_doc.h2("四、口径与复算")
    report_doc.ul([
        f"<strong>候选网格</strong>：{esc(len(summary.get('grid') or []))} 档"
        f"（上限 {esc(60)}）；全部候选逐折在训练窗内评估，测试窗只跑被选中的那一档 + 不择时对照。",
        "<strong>无前视</strong>：择时仓位由滚动分位（右端含当日）+ 唯一一次 `shift(1)` 生成；"
        "训练窗只到该折测试年前一年末；测试窗不参与选优。",
        "<strong>折内从空仓起步</strong>：每折调度 `start_c=折首日`，不继承折前持仓。",
        "<strong>成本</strong>：与主实验同一套（美股按笔，含每笔最低佣金 + SEC/TAF + 滑点）。",
        "<strong>结论口径</strong>：只看样本外拼接（本页第一节），不要用「全样本最优档」的数字。",
    ])
    report_doc.h3("复算命令")
    config_name = summary.get("config") or "<实验>/train.yaml"
    report_doc.code(f"python train.py --config {config_name}")

    _name = str(spec.get("name") or "us_earnings_timing_wfo")
    html_path = html_path or os.path.join(doc_dir, f"报告_{_name}.html")
    report_doc.write(html_path)
    print(f"[et-report] WFO 报告 -> {html_path}", flush=True)
    return html_path


# --------------------------------------------------------------------------- #
# 归因报告：write_attribution
# --------------------------------------------------------------------------- #
def _crosses(fast: Any, slow: Any, max_n: int = 6) -> list[Any]:
    """窗口内金叉/死叉的下标（各限 max_n 个，避免密集时糊成一片）。

    金叉 = 今日 fast>slow 且昨日 fast<=slow；死叉反之。NaN 一律不算。
    """
    fa = np.asarray(fast, dtype="float64")
    sl = np.asarray(slow, dtype="float64")
    if fa.size < 2:
        return [], []
    ok = np.isfinite(fa) & np.isfinite(sl)
    up = ok[1:] & ok[:-1] & (fa[1:] > sl[1:]) & (fa[:-1] <= sl[:-1])
    dn = ok[1:] & ok[:-1] & (fa[1:] < sl[1:]) & (fa[:-1] >= sl[:-1])
    iu = [int(k) + 1 for k in np.flatnonzero(up)]
    idn = [int(k) + 1 for k in np.flatnonzero(dn)]
    return iu[:max_n], idn[:max_n]


def _same_series(a: Any, b: Any) -> bool:
    """两条价格序列是否逐点相等（pct=0 时「止损线」≡「均线」，画两条会完全重叠）。"""
    av = np.asarray(a, dtype="float64")
    bv = np.asarray(b, dtype="float64")
    ok = np.isfinite(av) & np.isfinite(bv)
    if ok.sum() < 3:
        return False
    return bool(np.allclose(av[ok], bv[ok], rtol=1e-9, atol=1e-12))


def _repeat_conclusion(st: Mapping[str, Any]) -> str:
    """按票的数据生成一句结论：反复止损是「成本」还是「负期望」。"""
    n, nw, nl = int(st["n_stops"]), int(st["n_win"]), int(st["n_loss"])
    cum, best = float(st["cum_ret"]), float(st["best"])
    if cum > 0:
        tail = (f"其中最好一笔 {_sgn(best)} 覆盖了全部亏损 → 反复止损是这套策略的成本，不是失败"
                if best >= abs(cum) else "小亏多次、大赚一次的结构仍在起作用，累计为正")
    else:
        tail = (f"最好一笔只有 {_sgn(best)}，没有大赢家覆盖 → 反复入场在这只票上是负期望"
                if best <= abs(cum) else "累计为负，反复入场在这只票上拖累净值")
    return (f"{n} 次止损（{nw} 盈 / {nl} 亏），累计 {_sgn(cum)}，"
            f"均笔 {_sgn(float(st['avg_ret']))}，"
            f"平均买入溢价 {_sgn(float(st['avg_premium']))}，"
            f"平均持有 {float(st['avg_hold']):.0f} 天 → {tail}")


def _case_conclusion(case: Mapping[str, Any]) -> str:
    """按数据生成一句结论（不手写散文，跟着参数/样本自动变）。"""
    bits = [f"{case['code']}：持有 {int(case['hold_days'])} 天，收益 {pct(case['ret'])}"]
    if case.get("ma_premium") is not None:
        bits.append(f"买入时股价{'高于' if case['ma_premium'] >= 0 else '低于'} MA "
                    f"{abs(case['ma_premium']):.1%}")
    if case.get("stop_distance") is not None:
        bits.append(f"止损线距买入价 {case['stop_distance']:.1%}（规则层面允许亏这么多）")
    if case.get("giveback") is not None:
        bits.append(f"期间峰值 +{case['peak_gain']:.1%} → 卖出，回吐 {case['giveback']:.1%}")
    _lag = case.get("first_break_lag")
    if _lag is not None and _lag == _lag:          # 排除 NaN（部分笔找不到破线日）
        bits.append(f"破线到卖出 {int(_lag)} 天")
    trig = case.get("trigger")
    if trig:
        bits.append(f"触发源 {trig}"
                    f"{'（成本止损/强制线）' if trig == 'stop_fixed' else '（均线止损）'}")
    return "；".join(bits)


def write_attribution(out_dir: str, result_dir: str, spec: Mapping[str, Any],
                      params: Mapping[str, Any], attr: Any, cases: Any,
                      dist: Any, close_df: Any, open_df: Any, ma_df: Any,
                      trade_days: Sequence[str], max_cases: int = 12,
                      replay: Any = None, repeat_idx: Any = None,
                      max_replay: int = 6, high_df: Any = None,
                      low_df: Any = None, slope_df: Any = None,
                      adx_df: Any = None, adx_min: Any = None,
                      extremes: Any = None, extremes_feat: Any = None,
                      fast_df: Any = None,
                      meta: Any = None) -> dict[str, Any]:
    """生成 `止损归因_US_EARNINGS.html`（自包含、只产 HTML，不再写同名 `.md`）。

    `replay` / `repeat_idx` 来自 `attribution.pick_repeat_cases`（默认 None → 该节不渲染，
    向后兼容既有调用）。
    `meta`（2026-11-11）：页头指标（池 / 区间 / 持仓上限 / 成本）。归因现在**在
    `save_outputs` 之前**跑（要进主报告章节），那时 `result/metrics.json` 还没写，
    因此由调用方直接用内存结果拼一份传入；不传则退回读 `metrics.json`（调试路径）。
    """
    import json

    os.makedirs(out_dir, exist_ok=True)
    pos = {trade_date: i for i, trade_date in enumerate(trade_days)}
    C = close_df.to_numpy(dtype="float64")
    H = (high_df.reindex(index=trade_days, columns=close_df.columns).to_numpy(dtype="float64")
         if high_df is not None else None)
    L = (low_df.reindex(index=trade_days, columns=close_df.columns).to_numpy(dtype="float64")
         if low_df is not None else None)
    use_candle = H is not None and L is not None
    O = open_df.reindex(index=trade_days, columns=close_df.columns).to_numpy(dtype="float64")
    M = ma_df.reindex(index=trade_days, columns=close_df.columns).to_numpy(dtype="float64")
    col = {column: j for j, column in enumerate(close_df.columns)}
    mode = str(params.get("stop_mode") or "none")
    stop_pct = params.get("stop_loss_pct")        # 不要用 pct/fixed_pct 命名，会遮住格式化函数
    stop_fixed_pct = params.get("stop_fixed_pct")
    fill_at = str((spec.get("backtest") or {}).get("fill_at") or "next_open")
    stop_hard_pct = float(stop_fixed_pct) if stop_fixed_pct else np.nan

    from equity_selection.earnings_event.attribution import _stop_level  # 复用同一止损线口径（唯一真身）

    meta = dict(meta or {})
    mp = os.path.join(result_dir, "metrics.json")
    if not meta and os.path.exists(mp):
        from validation.summary import RunSummary

        meta = _flat_view(read_summary(mp))

    title = "止损归因 · 财报事件后均线突破（US_EARNINGS）"
    report_doc = Report(title)
    report_doc.h1(title)
    report_doc.quote(
        f"口径：池 {esc(meta.get('pool', {}).get('label', '—'))}"
        f"（{esc(meta.get('pool', {}).get('n_codes', '—'))} 只）· "
        f"区间 {esc(meta.get('data_range', ['—', '—'])[0])}~{esc(meta.get('data_range', ['—', '—'])[1])} · "
        f"持仓上限 {esc((meta.get('strategy_params') or {}).get('n_holdings', '—'))} 只 · "
        f"均线 {esc(params.get('ma_window'))} 日 · 止损口径 <strong>{esc(mode)}</strong>"
        f"（pct={pct(stop_pct)}，fixed_pct={pct(stop_fixed_pct) if stop_fixed_pct else '—'}） · "
        f"成本 单边 {pct((meta.get('cost_single_side') or 0), 3)}")

    report_doc.cards([
        {"label": "年化收益", "value": pct(meta.get("annual_return")),
         "sub": f"MDD {pct(meta.get('max_drawdown'))}"},
        {"label": "夏普 / 卡玛",
         "value": f"{format_number(meta.get('sharpe'))} / {format_number(meta.get('calmar'))}"},
        {"label": "胜率 / 赔率",
         "value": f"{pct((meta.get('trade') or {}).get('win_rate'))} / "
                  f"{format_number((meta.get('trade') or {}).get('payoff_ratio'))}",
         "sub": f"已平仓 {(meta.get('trade') or {}).get('n_round_trips')} 笔"},
        {"label": "平均持仓",
         "value": f"{format_number((meta.get('trade') or {}).get('avg_hold_days'), 1)} 天",
         "sub": f"仓位 {pct((meta.get('exposure') or {}).get('avg_gross'))}"},
    ])

    # ---- 一、止损距离分布 ----
    report_doc.h2("一、止损距离分布（买入价 → 止损线）")
    if dist is not None and len(dist):
        report_doc.chart(charts.bars([str(cell) for cell in dist["止损距离"]],
                            [int(count_value) for count_value in dist["笔数"]],
                            title="止损距离分布（越远越红）", pct=False,
                            color_by_sign=False, height=280))
        report_doc.table(dist)
    else:
        report_doc.p("（无数据）")
    report_doc.quote("止损距离 = 1 − 止损线 ÷ 入场价（正数 = 规则层面允许亏多少）。距离越大，"
            "说明「均线止损」离成本越远、这个止损越形同虚设（&gt;30% 那一档要重点看）。")

    # ---- 二、赢家 vs 输家（三面板）----
    if (extremes_feat is not None and len(extremes_feat)
            and slope_df is not None and adx_df is not None):
        num_cols = ["ret", "hold_days", "adx_entry", "slope_entry", "slope_pos_ratio",
                    "slope_min", "adx_mean", "adx_max", "adx_exit", "slope_exit"]
        feat = extremes_feat.copy()
        agg = feat.groupby("group")[num_cols].mean()
        n_cnt = feat.groupby("group").size()
        w = agg.loc["winner"] if "winner" in agg.index else None
        lo = agg.loc["loser"] if "loser" in agg.index else None
        rows_ = []
        for k, label, fmt in (
                ("ret", "单笔收益", "{:+.2%}"),
                ("hold_days", "持有天数", "{:.0f}"),
                ("adx_entry", "入场时 ADX", "{:.1f}"),
                ("slope_entry", "入场时 斜率", "{:+.3%}"),
                ("slope_pos_ratio", "持仓期斜率>0 占比", "{:.0%}"),
                ("slope_min", "持仓期斜率最小值", "{:+.3%}"),
                ("adx_mean", "持仓期 ADX 均值", "{:.1f}"),
                ("adx_max", "持仓期 ADX 最大", "{:.1f}"),
                ("adx_exit", "卖出时 ADX", "{:.1f}"),
                ("slope_exit", "卖出时 斜率", "{:+.3%}")):
            if w is None or lo is None:
                continue
            vw, vl = float(w[k]), float(lo[k])
            rows_.append({"特征": label, f"赢家（n={int(n_cnt.get('winner', 0))}）": fmt.format(vw),
                          f"输家（n={int(n_cnt.get('loser', 0))}）": fmt.format(vl),
                          "差值（赢−输）": f"{vw - vl:+.4g}"})
        report_doc.h2("二、赢家 vs 输家（各 5 笔，仅供看形态：n=5 不能当统计结论）")
        report_doc.quote("同一时间轴上：上=价格（含均线、止损线、财报日标记），中=MA 斜率（正红/负绿，"
                "固定 ±0.15 已裁切），下=ADX(14)（0~100，"
                f"虚线是阈值 {float(adx_min or 25):.0f}）。")
        report_doc.h3("特征对比（组均值）")
        report_doc.table(pd.DataFrame(rows_))

        order = {"winner": 0, "loser": 1}
        feat_sorted = feat.assign(_o=feat["group"].map(order)).sort_values(
            ["_o", "ret"], ascending=[True, False])
        for _, row in feat_sorted.iterrows():
            code = str(row["code"])
            j = col.get(code)
            i0, i1 = pos.get(str(row["entry_date"])), pos.get(str(row["exit_date"]))
            if j is None or i0 is None or i1 is None:
                continue
            _ed = row.get("earn_date")
            if _ed is not None and _ed == _ed:
                _ed = str(_ed).split(".")[0][:8]
            i_earn = pos.get(_ed) if _ed else None
            a = max(0, min((i_earn - 5) if i_earn is not None else i0 - 25, i0 - 25))
            b = min(len(trade_days) - 1, i1 + 15)
            window_index = list(range(a, b + 1))
            entry_px = float(row["entry_px"] if "entry_px" in row else C[i0, j])
            stop_hard = (entry_px * (1.0 - stop_hard_pct)) if np.isfinite(stop_hard_pct) else np.nan
            stop_ma = np.array([(value * (1.0 - (float(stop_pct) if stop_pct is not None else 1.0)))
                                if np.isfinite(value) else np.nan for value in M[window_index, j]])
            grp = "赢家" if row["group"] == "winner" else "输家"
            sub = (f'{grp}　{pct(float(row["ret"]))}　持有 {int(row["hold_days"])} 天')
            note = (f'入场时 ADX {float(row["adx_entry"]):.1f} / 斜率 {_sgn(float(row["slope_entry"]))}；'
                    f'持仓期斜率>0 占比 {float(row["slope_pos_ratio"]):.0%}、'
                    f'最小值 {_sgn(float(row["slope_min"]))}；'
                    f'卖出时 ADX {float(row["adx_exit"]):.1f} / 斜率 {_sgn(float(row["slope_exit"]))}'
                    f'（触发 {row.get("trigger") or "—"}）')
            ohlc = ({"open": O[window_index, j], "high": H[window_index, j], "low": L[window_index, j], "close": C[window_index, j]}
                    if use_candle else {"open": C[window_index, j], "high": C[window_index, j],
                                        "low": C[window_index, j], "close": C[window_index, j]})
            marks = [{"time": trade_days[i0], "position": "belowBar", "shape": "arrowUp",
                      "color": C_PORT, "text": f"★买入 {entry_px:.2f}"}]
            if i1 <= b:
                marks.append({"time": trade_days[i1], "position": "aboveBar", "shape": "arrowDown",
                              "color": C_STOP, "text": "▼卖出"})
            report_doc.h3(f"{code}　<span class=\"tag\">{esc(sub)}</span>")
            report_doc.chart(charts.panes(
                [trade_days[i] for i in window_index],
                [{"kind": "candles", "title": "价格", "weight": 2.6, "ohlc": ohlc,
                  "markers": marks,
                  "price_lines": ([{"price": stop_hard, "color": C_STOP,
                                    "title": f"硬止损 {stop_hard:.2f}"}]
                                  if np.isfinite(stop_hard) else []),
                  "overlays": ([{"data": stop_ma, "color": C_STOP_MA, "title": "均线止损线"}]
                               if not _same_series(stop_ma, M[window_index, j]) else []),
                  "vlines": ([{"time": _ed, "text": f"E 财报 {_ed}"}]
                             if (_ed and i_earn is not None and a <= i_earn <= b) else [])},
                 {"kind": "histogram", "title": "MA 斜率（正红/负绿，±0.15 已裁切）",
                  "data": slope_df.to_numpy(dtype="float64")[window_index, j],
                  "fixed_range": (-0.15, 0.15), "weight": 1.0},
                 {"kind": "line", "title": "ADX(14) 趋势强度（0~100）",
                  "data": adx_df.to_numpy(dtype="float64")[window_index, j], "color": C_EARN,
                  "fixed_range": (0, 100), "weight": 1.0,
                  "hline": {"price": float(adx_min or 25.0), "title": "阈值",
                            "color": C_STOP_MA}}],
                title=f"{code} 赢家/输家对照", height=560, note=esc(note)))

    # ---- 三、代表案例（K 线轨迹）----
    report_doc.h2("三、亏损最多 / 回吐最大的几笔（K 线轨迹）")
    report_doc.p("蓝实线 = 收盘价 / K 线；灰线 = 均线；红虚线 = 止损线；橙色虚线 = 均线止损线；"
        "标记 = 买入 / 峰值 / 破线 / 卖出。每张图下方一句话按数据自动生成。", raw=True)
    for _, case in cases.head(max_cases).iterrows():
        j = col.get(case["code"])
        i0, i1 = pos.get(case["entry_date"]), pos.get(case["exit_date"])
        if j is None or i0 is None or i1 is None:
            continue
        # 窗口左界要能看见财报日（财报日在入场前 0~20 个交易日）
        _ed = case.get("earn_date")
        if _ed is not None and _ed == _ed:      # 排除 NaN；trade_log 里是字符串，读回可能变 float
            _ed = str(_ed).split(".")[0][:8]
        i_earn = pos.get(_ed) if _ed else None
        earn_is_td = i_earn is not None
        if i_earn is None and _ed:              # 财报日不是交易日（周末/休市）→ 取之前最近的交易日
            k = int(np.searchsorted(np.array(trade_days), _ed, side="right")) - 1
            i_earn = k if 0 <= k < len(trade_days) else None
        a = max(0, min(i_earn - 5 if i_earn is not None else i0 - 20, i0 - 20))
        b = min(len(trade_days) - 1, i1 + 5)
        window_index = list(range(a, b + 1))
        dates = [trade_days[i] for i in window_index]
        close = C[window_index, j]
        ma = M[window_index, j]
        entry_px = float(case["entry_price"])
        _sp = float(stop_pct) if stop_pct is not None else 1.0
        stop_ma = np.array([(value * (1.0 - _sp)) if np.isfinite(value) else np.nan for value in ma])
        stop_hard = (entry_px * (1.0 - stop_hard_pct)) if np.isfinite(stop_hard_pct) else np.nan
        peak_i = pos.get(str(case["peak_date"]), i0)
        brk = None
        for k, i in enumerate(window_index):
            lv = _stop_level(M[i, j], entry_px, mode, stop_pct, stop_fixed_pct)
            if not np.isfinite(lv) or i > i1:
                continue
            if fill_at == "intraday":
                hit = np.isfinite(L[i, j]) and L[i, j] <= lv
            else:
                hit = np.isfinite(C[i, j]) and C[i, j] < lv
            if hit:
                brk = (k, float(C[i, j]))
                break
        exit_px = (float(O[i1, j]) if np.isfinite(O[i1, j]) else float(C[i1, j]))

        # ---- 买卖依据（图注与标记附注共用同一份判定，避免图与文字各说一套）----
        ma_lbl = f"MA{params.get('ma_window')}"
        o_e, h_e, l_e, c_e, m_e = (float(O[i0, j]), float(H[i0, j]) if use_candle else float(C[i0, j]),
                                   float(L[i0, j]) if use_candle else float(C[i0, j]),
                                   float(C[i0, j]), float(M[i0, j]))
        pc_e = float(C[i0 - 1, j]) if i0 > 0 else float("nan")
        pm_e = float(M[i0 - 1, j]) if i0 > 0 else float("nan")
        gap_in = bool(np.isfinite(o_e) and np.isfinite(m_e) and o_e > m_e)
        if fill_at == "intraday":
            entry_why = ("跳空高开越过均线（穿越在缺口里）" if gap_in
                         else ("盘中上影线触及均线，收盘站上（实体穿越）" if (np.isfinite(c_e) and c_e >= m_e)
                               else "盘中上影线触及均线，收盘回落至均线下方"))
        else:
            entry_why = "收盘站上均线" if (np.isfinite(c_e) and np.isfinite(m_e)
                                          and c_e > m_e) else "按信号成交"

        o_x, l_x, c_x, m_x = (float(O[i1, j]), float(L[i1, j]) if use_candle else float(C[i1, j]),
                              float(C[i1, j]), float(M[i1, j]))
        lv_x = _stop_level(m_x, entry_px, mode, stop_pct, stop_fixed_pct)
        trig = str(case.get("trigger") or "")
        lv_name = "成本线" if trig == "stop_fixed" else ma_lbl
        gap_out = bool(np.isfinite(o_x) and np.isfinite(lv_x) and o_x < lv_x)
        if fill_at == "intraday":
            exit_why = ("跳空低开直接破线（成交在开盘）" if gap_out
                        else f"盘中跌破{lv_name}")
        else:
            exit_why = "收盘跌破" + lv_name

        num_line = (
            f"买入 {case['entry_date']}：O {o_e:.2f} H {h_e:.2f} L {l_e:.2f} C {c_e:.2f}，"
            f"{ma_lbl} {m_e:.2f}（前收 {pc_e:.2f} / 前 {ma_lbl} {pm_e:.2f}）→ {entry_why}，"
            f"成交 {entry_px:.2f}；卖出 {case['exit_date']}：O {o_x:.2f} L {l_x:.2f} C {c_x:.2f}，"
            f"{lv_name} {lv_x:.2f} → {exit_why}，成交 {float(case['exit_price']):.2f}")
        why = str(case.get("_why") or "")
        concl = _case_conclusion(case)
        if trig == "stop_fixed" and np.isfinite(stop_hard):
            concl += (f"；止损位来源：硬止损线 = 入场价×{1.0 - stop_hard_pct:.2f}"
                      f" = {stop_hard:.2f}")
        elif trig == "stop":
            concl += f"；止损位来源：均线止损线 MA{params.get('ma_window')}"

        marks = []
        peak_px = float(C[peak_i, j])
        marks.append({"time": trade_days[i0], "position": "belowBar", "shape": "arrowUp",
                      "color": C_PORT, "text": f"★买入 {entry_px:.2f}"})
        if a <= peak_i <= b:
            marks.append({"time": trade_days[peak_i], "position": "aboveBar", "shape": "circle",
                          "color": C_BENCH, "text": f"▲峰值 {peak_px:.2f}"})
        if brk:
            marks.append({"time": dates[brk[0]], "position": "aboveBar", "shape": "square",
                          "color": C_STOP, "text": f"破线 {brk[1]:.2f}"})
        marks.append({"time": trade_days[i1], "position": "aboveBar", "shape": "arrowDown",
                      "color": C_STOP, "text": f"▼卖出 {exit_px:.2f}"})

        report_doc.h3(f"{case['code']}　<span class=\"tag\">{esc(why)}</span>")
        if use_candle:
            report_doc.chart(charts.candles(
                dates,
                {"open": O[window_index, j], "high": H[window_index, j], "low": L[window_index, j], "close": C[window_index, j]},
                ma=ma, overlays=[{"data": stop_ma, "color": C_STOP_MA,
                                  "title": f"均线止损线 MA×(1−{pct(_sp, 0)})"}]
                if not _same_series(stop_ma, ma) else [],
                price_lines=([{"price": stop_hard, "color": C_STOP, "title": "硬止损",
                               "style": "large_dashed"}] if np.isfinite(stop_hard) else []),
                markers=marks,
                vlines=([{"time": _ed, "text": f"E 财报 {_ed}"}]
                        if (_ed and i_earn is not None and a <= i_earn <= b) else []),
                title=f"{case['code']} 交易轨迹", ma_label=ma_lbl,
                note=esc(concl)))
        else:
            report_doc.chart(charts.lines(dates, {"收盘价": close, ma_lbl: ma},
                                 title=f"{case['code']} 交易轨迹（无 OHLC，退化为折线）",
                                 height=320, note=esc(concl)))
        report_doc.quote(f"{esc(concl)}<br><span class=\"muted\">{esc(num_line)}</span>")

    # ---- 四、反复止损复盘 ----
    n_rep = 0
    rep_blocks = []
    if replay:
        for rp in list(replay)[:max_replay]:
            code, st, tr = rp["code"], rp["stats"], rp["trades"]
            j = col.get(code)
            if j is None or not len(tr):
                continue
            # 显示窗口：在全部交易里找「连续笔数最多且跨度 ≤ 700 个交易日」的一段
            sub = None
            for mm in range(min(5, len(tr)), 1, -1):
                for st_i in range(len(tr) - mm + 1):
                    cand = tr.iloc[st_i:st_i + mm]
                    a0 = pos.get(cand.iloc[0]["entry_date"])
                    b0 = pos.get(cand.iloc[-1]["exit_date"])
                    if a0 is not None and b0 is not None and (b0 - a0) <= 700:
                        sub = cand
                        break
                if sub is not None:
                    break
            if sub is None:
                sub = tr.tail(min(2, len(tr)))
            i0, i1 = pos.get(sub.iloc[0]["entry_date"]), pos.get(sub.iloc[-1]["exit_date"])
            if i0 is None or i1 is None:
                continue
            a, b = max(0, i0 - 25), min(len(trade_days) - 1, i1 + 20)
            window_index = list(range(a, b + 1))
            marks, shows = [], []
            for trade_index, (_, row) in enumerate(sub.iterrows(), 1):
                ei, xi = pos.get(row["entry_date"]), pos.get(row["exit_date"])
                if ei is None or xi is None:
                    continue
                shows.append(trade_index)
                marks.append({"time": trade_days[ei], "position": "belowBar", "shape": "arrowUp",
                              "color": C_PORT, "text": f"★买入 {float(row['entry_price']):.2f} #{trade_index}"})
                marks.append({"time": trade_days[xi], "position": "aboveBar", "shape": "arrowDown",
                              "color": C_STOP, "text": f"▼卖出 {float(row['exit_price']):.2f} #{trade_index}"})
            if not shows:
                continue
            n_rep += 1
            rep_blocks.append((code, st, [trade_days[i] for i in window_index], window_index, j, marks, len(shows)))

    report_doc.h2(f"四、反复止损复盘（同一只票被止损最多的 {n_rep} 个例子）")
    report_doc.quote(
        "① <strong>为什么反复触发</strong>：价格长期在均线上下震荡，而规则 "
        f"<code>strategy_equity_selection.para.confirm.rule = {esc(params.get('rule', '—'))}</code> "
        "只要求「收盘站上」均线、"
        "不要求「由下向上穿越」→ 震荡市里就是「买入-破线-卖出-再买入」。<br>"
        "② <strong>是成本还是错误</strong>：下面每只票的结论由数据生成 —— 累计为正（有大赢家覆盖多次小亏）"
        "属成本，累计为负（无大赢家）属负期望。<br>"
        "③ <strong>对后续方案的启示</strong>：把规则换成 <code>cross_above_ma</code>（要求真穿越）"
        "能直接减少「财报后第 0 天就已在均线上方」的入场；观察窗口长短决定「等确认的耐心」。")
    for code, st, dates, block_index, j, marks, n_show in rep_blocks:
        report_doc.h3(f"{code}　<span class=\"tag\">共 {int(st['n_stops'])} 次止损</span>"
             f"<span class=\"muted\">（图上为最密集的 {n_show} 笔，按时间编号）</span>")
        ohlc = ({"open": O[window_index, j], "high": H[window_index, j], "low": L[window_index, j], "close": C[window_index, j]}
                if use_candle else None)
        if ohlc:
            report_doc.chart(charts.candles(dates, ohlc, ma=M[window_index, j], markers=marks,
                                   title=f"{code} 反复止损节奏", height=340,
                                   note=esc(_repeat_conclusion(st))))
        else:
            report_doc.chart(charts.lines(dates, {"收盘价": C[window_index, j], f"MA{params.get('ma_window')}": M[window_index, j]},
                                 title=f"{code} 反复止损节奏", height=320,
                                 note=esc(_repeat_conclusion(st))))
        report_doc.quote(esc(_repeat_conclusion(st)))
    if repeat_idx is not None and len(repeat_idx):
        ri = repeat_idx.copy()
        for k in ("cum_ret", "worst", "best", "avg_ret", "avg_premium"):
            if k in ri:
                ri[k] = ri[k].map(lambda cell: pct(cell))
        if "avg_hold" in ri:
            ri["avg_hold"] = ri["avg_hold"].map(lambda cell: format_number(cell, 1))
        ri = ri.rename(columns={"code": "票", "n_stops": "止损次数", "n_win": "盈利笔",
                                "n_loss": "亏损笔", "cum_ret": "累计收益", "worst": "最差单笔",
                                "best": "最好单笔", "avg_ret": "均笔",
                                "avg_hold": "平均持仓(天)", "avg_premium": "平均买入溢价"})
        report_doc.h3(f"按票聚合（止损 ≥3 次，共 {len(repeat_idx)} 只；上面画图的是次数最多的 {n_rep} 只）")
        report_doc.table(ri)
        if "cum_ret" in repeat_idx:
            w2 = repeat_idx.nsmallest(2, "cum_ret")
            report_doc.quote("注意：次数最多 ≠ 亏得最多。按<strong>累计收益</strong>排，最差的是 "
                    + "、".join(f"{row_.code}（{int(row_.n_stops)} 次，{_sgn(row_.cum_ret)}）"
                               for row_ in w2.itertuples(index=False))
                    + "；它们的止损次数未必进前 6，但才是真正拖净值的那几只。")

    # ---- 五、逐笔归因明细 ----
    attr = attr.sort_values(["trigger", "ret"], key=lambda s: s.map(
        {"stop_fixed": 0, "stop": 1}) if s.name == "trigger" else s)
    attr_show = attr.copy()
    for k in ("ret", "mae", "peak_gain", "giveback", "stop_distance", "ma_premium"):
        if k in attr_show:
            attr_show[k] = attr_show[k].map(lambda cell: pct(cell))
    attr_show = attr_show.rename(columns={
        "code": "票", "entry_date": "买入", "exit_date": "卖出", "ret": "收益",
        "hold_days": "持有天数", "mae": "最大不利", "peak_gain": "最大浮盈",
        "giveback": "峰值回吐", "stop_distance": "止损距离", "ma_premium": "买入时距MA",
        "first_break_lag": "破线→卖出", "trigger": "触发源"})
    show_cols = ["票", "买入", "卖出", "收益", "持有天数", "买入时距MA", "止损距离",
                 "最大不利", "最大浮盈", "峰值回吐", "破线→卖出", "触发源"]
    report_doc.h2(f"五、逐笔归因明细（{len(attr)} 笔已平仓，前 40 笔）")
    report_doc.table(attr_show.reindex(columns=show_cols).head(40))

    # ---- 六、复算 ----
    report_doc.h2("六、复算")
    report_doc.code(f"python train.py --config "
           f"{os.path.relpath(os.path.join(out_dir, '..', 'train.yaml'), os.getcwd())}"
           f"\n# 归因随回测自动产出：result/trade_attribution.csv + 本报告止损归因章节")
    report_doc.quote("偏差：基准为等权代理（非真指数，含幸存者偏差）；成本按固定 1 万美金账户折成常数 bps；"
            "止损线口径与回测完全一致（均取 <code>MA×（1-pct）</code>，成本止损取 "
            "<code>入场价×（1-fixed_pct）</code>，两者取先）。")

    html_path = os.path.join(out_dir, "止损归因_US_EARNINGS.html")
    report_doc.write(html_path)
    print(f"[et-report] 止损归因 -> {html_path}", flush=True)
    return html_path


__all__ = ["write_all", "write_attribution", "metric_table", "trade_table", "funnel_table"]
