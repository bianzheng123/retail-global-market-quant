#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""scripts.gauge：**小微盘温度计**的只读看板入口（唯一可执行入口）。

📌 文档同步点: docs/03_策略研究/训练_指数择时.md（§10.10 温度计看板）
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：`gauge/temperature_daily.parquet` /
   `gauge/temperature_dims.parquet` / `gauge/calibration.parquet` / `gauge/html/*.html`）

## 它是什么

把 `src/timings/factors/` 里已注册的状态量按统一尺度摊平，回答「市场现在多热、小微盘多脆」。
**不产出仓位、不接 `strategy_timings`、不参与回测与推理**（连读都不读策略配置）。

## 用法

```bash
# 1) 跑最新交易日，落盘 + 出 HTML
.venv/bin/python scripts/gauge.py

# 2) 指定日期（必须是载体交易日）
.venv/bin/python scripts/gauge.py --asof 20261112

# 3) 换载体（默认 config 里的 zz1000 vs hs300）
.venv/bin/python scripts/gauge.py --asset zz2000 --peer hs300

# 4) 只看数、不写盘（调试/核对）
.venv/bin/python scripts/gauge.py --asof 20261112 --no-write --json
```

## 产物

| 文件 | 内容 |
|---|---|
| `data/cache/gauge/temperature_daily.parquet` | 逐指标长表（date/scope/dimension/factor/raw/pct/temp/status） |
| `data/cache/gauge/temperature_dims.parquet` | 逐日四维温度 + 总分（`dim:total`）+ 相对温度（`dim:relative`） |
| `data/cache/gauge/calibration.parquet` | 温度分档 × 三个未来标签的条件概率 / 基准率 / lift / Wilson 95%CI |
| `data/cache/gauge/html/温度计_<asof>.html` | 人读看板（自包含、离线可开） |

## 三条读法（必须一起读）

1. **灯是刻度、不是信号**：红只代表「处于历史高分位」，不代表「该减仓」。
   `research/keep/温度计/变盘点_指标解剖_结案.md` 第三轮实测：拥挤度到点后未来 20 日跌 ≥10% 的条件概率
   17.1% vs 基准 15.7%（不成立）；能站住的只有「波动会放大」。
2. **拥挤度维度只读波动通道**：四个拥挤度指标对「深回撤」的平均 lift 0.47~0.68（< 1），
   对「HS300 波动放大」才是 2.88~4.33。看板的校准表把这两件事分开列。
3. **偏旧（stale）不等于无值**：信用利差 / 指数估值的落盘末端常比行情晚几天，看板取最近可用值
   并标出数据截至日；落后超过 `norm.max_stale_days` 会标灰。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rendering.html import Report, charts                      # noqa: E402
from rendering.html import fragments as F                      # noqa: E402
from rendering.html import style as S                          # noqa: E402
from timings.gauge import (build_temperature, gauge_dir, load_spec,  # noqa: E402
                           write_outputs)

#: 灯 → (中文, 颜色)：颜色沿用 `rendering.html.style` 的项目调色板（红涨绿跌口径之外的风险色）
LIGHT_STYLE = {
    "cold": ("冷", S.C_DN),
    "warm": ("温", S.C_STOP_MA),
    "hot": ("热", S.C_STOP),
    "": ("—", S.C_BENCH),
}

#: 状态 → 中文（`stale` 不隐藏：读数照给，但明确标「不是今天的」）
STATUS_LABEL = {"ok": "正常", "stale": "偏旧", "unavailable": "无数据"}

#: 校准表的三个标签 → 中文
TARGET_LABEL = {"vol_ratio": "波动放大", "limit_down": "跌停潮", "deep_dd": "深回撤"}


def _num(value, nd: int = 1, pct: bool = False) -> str:
    """数值 → 字符串（缺值写 `—`，不写 0；`pct=True` 时乘 100 加 %）。"""
    if value is None:
        return "—"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    if value != value:                                  # NaN
        return "—"
    if pct:
        return f"{value * 100:.{nd}f}%"
    return f"{value:.{nd}f}"


def _bar_html(title: str, value, light: str, sub: str, weight: float | None = None) -> str:
    """一条横向温度条（0~100 刻度 + 20/80 断点刻线）。用行内样式，避免给全局 CSS 加类。"""
    name, color = LIGHT_STYLE.get(str(light or ""), LIGHT_STYLE[""])
    width = 0.0 if value is None else max(0.0, min(100.0, float(value)))
    weight_html = (f'<span style="color:{S.C_MUTED};font-size:12px;margin-left:6px">'
                   f'权重 {weight:.0%}</span>' if weight is not None else "")
    ticks = "".join(
        f'<span style="position:absolute;top:-2px;left:{p}%;width:1px;height:14px;'
        f'background:{S.C_MUTED};opacity:.45"></span>' for p in (20, 80))
    return (
        '<div style="margin:10px 0 14px">'
        '<div style="display:flex;align-items:baseline;gap:8px">'
        f'<span style="font-weight:600;color:{S.C_MAIN}">{F.esc(title)}</span>{weight_html}'
        f'<span style="margin-left:auto;font-family:ui-monospace,monospace;font-size:20px;'
        f'color:{color};font-weight:700">{_num(value, 1)}</span>'
        f'<span style="background:{color};color:#fff;border-radius:3px;padding:1px 6px;'
        f'font-size:12px">{name}</span></div>'
        '<div style="position:relative;height:10px;background:#eef2f7;border-radius:5px;'
        'margin-top:6px">'
        f'<div style="position:absolute;left:0;top:0;height:10px;width:{width:.1f}%;'
        f'background:linear-gradient(90deg,{color}88,{color});border-radius:5px"></div>'
        f'{ticks}</div>'
        f'<div style="color:{S.C_MUTED};font-size:12px;margin-top:4px">{sub}</div>'
        '</div>')


def _items_table(result: dict) -> "object":
    """明细表：每个指标一行（原始值 / 三档分位 / 温度 / 数据截至 / 状态）。"""
    import pandas as pd

    rows = []
    for dim in result["dims"]:
        for item in dim["items"]:
            rows.append({
                "维度": dim["label"], "指标": item["label"],
                "参数": ", ".join(f"{k}={v}" for k, v in item["params"].items()) or "—",
                "原始值": _num(item["raw"], 4),
                "分位 252": _num(item["pct"].get(252), 1, pct=True),
                "分位 756": _num(item["pct"].get(756), 1, pct=True),
                "分位 1260": _num(item["pct"].get(1260), 1, pct=True),
                "温度": _num(item["temp"], 1),
                "方向": "越大越热" if item["hot_when"] == "high" else "越小越热",
                "数据截至": item["value_date"] or "—",
                "落后": str(item.get("stale_days", 0)),
                "状态": STATUS_LABEL.get(item["status"], item["status"]),
                "口径备注": item["reason"] or item["note"] or "",
            })
    for item in result["relative"]["items"]:
        rows.append({
            "维度": "相对强弱", "指标": item["label"],
            "参数": ", ".join(f"{k}={v}" for k, v in item["params"].items()) or "—",
            "原始值": _num(item["gap"], 4),
            "分位 252": "—", "分位 756": "—", "分位 1260": "—",
            "温度": _num(item["temp"], 1),
            "方向": "越大越偏小盘" if item["hot_when"] == "high" else "越大越偏大盘",
            "数据截至": item["value_date"] or "—",
            "落后": str(item.get("stale_days", 0)),
            "状态": STATUS_LABEL.get(item["status"], item["status"]),
            "口径备注": item["reason"] or item["note"] or "",
        })
    return pd.DataFrame(rows)


def _shape_hint(lifts) -> str:
    """从逐档 lift 向量给出一句**数据自述**的形状判断（不写死结论，数据变了就跟着变）。

    只做描述不做归因：`首端高/尾端高/两端高/无明显单调性`。判据是「该端 lift 是否 ≥ 1.15」，
    1.15 只是「比基准高 15%」这个读图门限，不是统计显著性（显著性看 ✅ 列）。
    """
    vals = [float(v) for v in lifts if v is not None and v == v]
    if len(vals) < 3:
        return "档位不足"
    head, tail = vals[0], vals[-1]
    mid = vals[1:-1]
    head_high, tail_high = head >= 1.15, tail >= 1.15
    mid_high = sum(1 for v in mid if v >= 1.15)
    if head_high and tail_high:
        return "两端都高（U 型）"
    if tail_high and not head_high:
        return "尾端升高（单调偏升）"
    if head_high and not tail_high:
        return "首端升高（与温度方向相反）"
    if mid_high == 0:
        return "两端与中间都接近基准（无明显规律）"
    return "无明显单调性"


def _calibration_table(calib, dim_label: str) -> "object":
    """把校准长表按维度透成宽表：区间 / n / 每个标签的「概率 · lift」。"""
    import pandas as pd

    part = calib[calib["dimension"] == dim_label] if len(calib) else calib
    if len(part) == 0:
        return pd.DataFrame()
    rows = []
    for bucket in sorted(part["bucket"].unique()):
        block = part[part["bucket"] == bucket]
        row = {"温度区间（等频）": block["range"].iloc[0], "样本数": int(block["n"].iloc[0])}
        for target, label in TARGET_LABEL.items():
            piece = block[block["target"] == target]
            if len(piece) == 0:
                row[f"{label} 概率"] = "—"
                row[f"{label} lift"] = "—"
                continue
            rec = piece.iloc[0]
            mark = "✅ " if rec["conclusive"] else ""
            row[f"{label} 概率"] = mark + _num(rec["p"], 1, pct=True)
            row[f"{label} lift"] = (f'{_num(rec["lift"], 2)} '
                                    f'[{_num(rec["lift_lo"], 2)}, {_num(rec["lift_hi"], 2)}]')
        rows.append(row)
    return pd.DataFrame(rows)


def render_html(result: dict, out_path: str = "") -> str:
    """把一次读数渲染成自包含 HTML 看板（不重算任何指标，只排版 `result`）。

    `out_path` 空 = 只返回 HTML 字符串（`--no-write` 的排版自检走这条路，不落盘）。
    """
    spec = result["spec"]
    asof = result["asof"]
    asset, peer = result["asset"], result["peer"]
    total, covered = result["total"], result["covered_weight"]
    rel = result["relative"]
    light_name, light_color = LIGHT_STYLE.get(str(result["total_light"] or ""), LIGHT_STYLE[""])

    report = Report(f"小微盘温度计 · {asof}",
                    f"{asset['label']}（{asset['key']}）自身温度 + 相对 {peer['label']} 的强弱刻度")
    report.h1(f"小微盘温度计 · {asof}")

    report.p(
        f"载体 <b>{asset['label']}</b>（{asset['key']}，{asset['start']}~{asset['end']}，"
        f"{asset['n_days']} 个交易日）× 对照 <b>{peer['label']}</b>（{peer['key']}）。"
        f"分位主档 {spec['norm']['main']} 交易日（三档 {spec['norm']['windows']} 并排展示）、"
        f"预热 {spec['norm']['min_periods']} 日；红黄绿断点 "
        f"{spec['lights']['cold_below']:.0f}/{spec['lights']['hot_above']:.0f} 分位。"
        "<b>本看板只读，不产生仓位，也不给买卖建议。</b>", raw=True)

    report.cards([
        {"label": "总温度（0~100）", "value": _num(total, 1),
         "sub": f"{light_name} · 覆盖权重 {covered:.0%}"},
        {"label": "相对强弱（>50 偏小盘）", "value": _num(rel["score"], 1),
         "sub": f"{LIGHT_STYLE.get(str(rel['light'] or ''), LIGHT_STYLE[''])[0]} · "
                f"{rel['n_ok']}/{rel['n_total']} 指标有值"},
        {"label": "行情数据截至", "value": asset["end"], "sub": f"温度计 asof={asof}"},
        {"label": "最旧维度数据截至", "value":
            min([d["value_date"] for d in result["dims"] if d["value_date"]], default="—"),
         "sub": "信用利差 / 指数估值常落后几天，见明细表「落后」列"},
    ])

    # ---- 一、单资产四维温度 -------------------------------------------------- #
    report.h2("一、单资产温度（越大越脆弱）")
    for dim in result["dims"]:
        sub = (f"数据截至 {dim['value_date'] or '—'} · {dim['n_ok']}/{dim['n_total']} 指标有值"
               + (f" · {dim['n_stale']} 个偏旧" if dim["n_stale"] else ""))
        report.raw(_bar_html(dim["label"], dim["score"], dim["light"], sub, dim["weight"]))
        rows = [f"<b>{F.esc(it['label'])}</b>：温度 {_num(it['temp'], 1)}"
                + (f"（原始值 {_num(it['raw'], 4)}）" if it["raw"] is not None else "")
                + (f" · <span style='color:{S.C_MUTED}'>{F.esc(it['reason'])}</span>"
                   if it["reason"] else "")
                for it in dim["items"]]
        report.ul(rows)

    # ---- 二、相对强弱 -------------------------------------------------------- #
    report.h2("二、相对强弱（微盘 vs 大盘，>50 偏小盘）")
    for item in rel["items"]:
        window = item["params"].get("window")
        title = f"{item['label']}" + (f"（{window} 日）" if window else "")
        temp = 50.0 if item["temp"] is None else float(item["temp"])
        report.raw(_bar_html(
            title, item["temp"],
            "hot" if temp >= 60 else ("cold" if temp <= 40 else "warm"),
            f"gap（分位差）= {_num(item['gap'], 3)} · 数据截至 {item['value_date'] or '—'}"
            + (f" · {item['reason']}" if item["reason"] else "")))
    report.p("相对温度 = 同一因子在两载体上的滚动分位相减（华泰「小市值组 − 大市值组」口径），"
             "再对差值取一次滚动分位。宏观/信用/宽度/拥挤度是全市场共享列，两侧相同、相减恒为 0，"
             "已在配置层与运行期双重拦截，不进入本表。", raw=True)

    # ---- 三、历史曲线 -------------------------------------------------------- #
    report.h2("三、历史温度曲线")
    dims_frame = result["frames"]["dims"]
    if len(dims_frame):
        dates = [str(d) for d in dims_frame["date"]] if "date" in dims_frame.columns \
            else [str(d) for d in dims_frame.index]
        series = {}
        for col in dims_frame.columns:
            if col == "date":
                continue
            label = {"dim:total": "总温度", "dim:relative": "相对强弱"}.get(
                col, dict((f"dim:{d['name']}", d["label"]) for d in result["dims"]).get(col, col))
            series[label] = dims_frame[col].to_numpy()
        report.chart(charts.lines(dates, series, title="温度历史（0~100；相对强弱的 50 为中性）",
                                  height=360,
                                  note="阴影断点 20/80 为红黄绿分界；相对强弱以 50 为中性线"))
        if "dim:total" in dims_frame.columns:
            report.chart(charts.lines(dates, {"总温度": dims_frame["dim:total"].to_numpy()},
                                      title="总温度（单列放大）", height=260, base=50.0,
                                      base_label="中性 50"))

    # ---- 四、明细表 ---------------------------------------------------------- #
    report.h2("四、指标明细")
    report.table(_items_table(result), escape=False,
                 empty="（无数据：先检查 config/timings/gauge.yaml 的 carrier 与数据源）")

    # ---- 五、校准表 ---------------------------------------------------------- #
    report.h2("五、历史校准（这档到底有没有用）")
    report.p(
        f"把每个维度的温度按<b>等频</b>切 {spec['calibration']['buckets']} 档，统计未来 "
        f"{spec['calibration']['horizon']} 个交易日的三个标签：<b>波动放大</b>（未来 20 日波动 ÷ "
        "前 20 日 ≥ 1.3）、<b>跌停潮</b>（跌停占比 ≥ 3% 且 ≥ 2 天）、<b>深回撤</b>（未来 20 日最深回撤 "
        "≤ −10%）。三个标签与基准率照抄本地已注册判据（`research/keep/温度计/变盘点_指标解剖_结案.md` §9），"
        "不新造阈值。lift 括号内是 Wilson 95%CI；✅ = 区间下界 > 1（显著高于基准率），"
        "样本数 < `calibration.min_n` 时一律不标。", raw=True)
    calib = result["calibration"]
    for dim in result["dims"]:
        table = _calibration_table(calib, dim["name"])
        if not len(table):
            continue
        hints = []
        for target, label in TARGET_LABEL.items():
            block = calib[(calib["dimension"] == dim["name"]) & (calib["target"] == target)]
            if len(block):
                hints.append(f"{label}：{_shape_hint(block.sort_values('bucket')['lift'])}")
        report.h3(f"{dim['label']} · " + "；".join(hints))
        report.table(table, escape=False)
    report.p("⚠️ <b>lift < 1 的档位没有解释力</b>（不是反向信号，也不代表相反方向有效）。"
             "逐档形状由数据自述：<b>尾端升高</b>说明「温度高 → 该风险概率高」，可直接读；"
             "<b>首端升高 / U 型</b>说明风险集中在另一端（例如流动性最宽松时反而常伴随后续回撤），"
             "此时「温度高 = 危险」这句话在本载体上不成立，只能当状态描述。"
             "这也正是本看板不把任何一维当「减仓信号」的原因——"
             "`research/keep/温度计/变盘点_指标解剖_结案.md` 第三轮已实测：拥挤度到点后未来 20 日"
             "跌 ≥10% 的条件概率 17.1%，基准 15.7%（不成立）。", raw=True)

    # ---- 六、口径与复现 ------------------------------------------------------ #
    report.h2("六、口径、已知限制与复现")
    notes = list(result["notes"])
    notes += [
        "时点：宏观走 `TimingContext` 的 `MACRO_LAGS`（45 自然日保守平移），滚动分位窗口右端含 t，"
        "不做任何 `shift`；温度[t] = t 日收盘后可见的状态。",
        "「偏旧（stale）」= 该指标最近可用值落后 asof 超过 `norm.max_stale_days` 个交易日"
        "（信用利差 / 指数估值的落盘末端常比行情晚几天）。看板照给读数，但标明数据截至日。",
        "逐日温度序列按「当日截面」合成（某指标当日无值就不参与）；端点大字按「各指标最近可用值」"
        "合成——两者在有过期指标的日子会略有差异。",
        "已否证的用法（不要再试）：拥挤度当「到点减仓」信号（假警报率 67%~100%、"
        "到点后跌 ≥10% 的概率 17.1% vs 基准 15.7%）；前 5% 成交额占比对微盘方向相反（AUC 0.433）；"
        "估值比价 5 年滚动分位在 2017 年后结构性下移（事件样本仅 2~3 个）。",
        "本看板不参与任何策略：不写 `strategy_timings`、不改 `experiment/`、不被 `predict.py` 读取。",
    ]
    report.ul([F.esc(n) for n in notes], raw=False)
    report.code("python scripts/gauge.py --asof " + asof
                + "\npython -m pytest test/timings/test_gauge.py -q")
    report.p(f'总温度 {_num(total, 1)}（{light_name}）· 相对强弱 {_num(rel["score"], 1)}。'
             f'<span style="color:{light_color}">■</span> '
             f'生成时间口径 asof={asof}；数据截至见各维度标注。', raw=True)
    return report.write(out_path) if out_path else report.html()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="小微盘温度计（只读看板）：四维温度 + 相对强弱 + 历史校准")
    parser.add_argument("--asof", default="", help="截止交易日 YYYYMMDD（缺省=载体最后一根 K 线）")
    parser.add_argument("--asset", default="", help="测量载体（缺省取 config 的 asset.index）")
    parser.add_argument("--peer", default="", help="相对强弱对照载体（缺省取 config 的 peer.index）")
    parser.add_argument("--out", default="", help="产物目录（缺省 data/cache/gauge）")
    parser.add_argument("--no-html", action="store_true", help="只落 parquet，不生成 HTML")
    parser.add_argument("--no-write", action="store_true", help="只打印，不写盘")
    parser.add_argument("--json", action="store_true", help="额外打印一行 JSON 摘要")
    args = parser.parse_args(argv)

    spec = load_spec()
    result = build_temperature(spec, asof=args.asof, asset=args.asset, peer=args.peer)

    print(f"[gauge] asof={result['asof']} 载体={result['asset']['key']}"
          f"（{result['asset']['start']}~{result['asset']['end']}）"
          f" 对照={result['peer']['key']}", flush=True)
    for dim in result["dims"]:
        print(f"[gauge]   {dim['label']}：{_num(dim['score'], 1)}（{dim['light'] or '—'}）"
              f" {dim['n_ok']}/{dim['n_total']} 有值，数据截至 {dim['value_date'] or '—'}", flush=True)
    print(f"[gauge] 总温度 {_num(result['total'], 1)}（覆盖权重 {result['covered_weight']:.0%}）· "
          f"相对强弱 {_num(result['relative']['score'], 1)}", flush=True)

    written = {}
    if not args.no_write:
        written = write_outputs(result, args.out or "")
        for key, path in written.items():
            print(f"[gauge] 写出 {key}: {path}", flush=True)
        if not args.no_html:
            html_dir = os.path.join(args.out or gauge_dir(spec), spec["out"]["html_subdir"])
            os.makedirs(html_dir, exist_ok=True)
            path = render_html(result, os.path.join(html_dir, f"温度计_{result['asof']}.html"))
            written["html"] = path
            print(f"[gauge] 看板: {path}", flush=True)
    else:
        render_html(result)                   # 只读模式也走一遍排版，提前暴露渲染异常

    if args.json:
        print(json.dumps({
            "asof": result["asof"],
            "total": result["total"], "covered_weight": result["covered_weight"],
            "relative": result["relative"]["score"],
            "dims": {d["name"]: d["score"] for d in result["dims"]},
            "written": written,
        }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
