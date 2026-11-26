# -*- coding: utf-8 -*-
"""charts：声明式图表 API（底层调用 lightweight-charts v4，中立层）。

报告代码只声明「画什么、喂什么数据」，本模块负责：

* 日期归一（`YYYYMMDD` / `YYYY-MM-DD` / float → `YYYY-MM-DD`，v4 要求升序字符串）；
* NaN/None 清洗（`json.dumps(allow_nan=False)` 不允许 NaN，遇到就跳过该点）；
* 数据量保护（单图超过 `MAX_POINTS` 点等距下采样）；
* 生成挂载脚本（`createChart` + `add*Series` + `setMarkers` + `createPriceLine`）；
* 空数据返回占位块而非抛异常（缺行情时报告不该被一张图拦住）。

图表库本身由 `rendering.html.assets` 内嵌进 HTML，本模块只引用全局 `LightweightCharts`。

交互口径（2026-11-03）：折线/面积序列一律开 `crosshairMarkerVisible`——v4.2 在它为 false 时
让 crosshair 取值接口直接返回 null，右轴一个数值标签都不给（净值图曾因此只剩参照虚线标签）；
再用 `_legend_js` 让图例在 hover 时逐项显示当日值，右轴标签被库合并时仍能读全每条序列。

入口：
    lines(dates, {"策略": nav, "基准": bench}, title="净值")   # 折线（多序列）
    lines(dates, {...}, title="成交额", log_scale=True, max_points=0)  # 对数轴 + 不下采样（跨数量级/极值）
    area(dates, drawdown, title="回撤", pct=True)              # 面积（单序列）
    bars(["2020", "2021"], [0.1, -0.2], title="逐年收益")      # 柱状
    candles(dates, ohlc, ma=..., price_lines=..., markers=...) # K 线 + 叠加 + 标记
    panes(dates, [{"kind": "candles", ...}, {"kind": "line", ...}], title="三面板")

📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（「不参与锚点扫描的库包」清单）
"""
from __future__ import annotations

import json
import math
import uuid
from string import Template
from typing import Any, Mapping, Optional, Sequence

from rendering.html import style
from rendering.html.fragments import esc, legend as _legend_html

#: 单图最大点数：超过即等距下采样（净值 20 年 ~5000 点，压到 1200 视觉无损）
MAX_POINTS = 1200
#: 柱状图伪时间轴步长（秒）：7 天一根，柱宽才够看
_BAR_STEP = 7 * 86400
_BAR_T0 = 946684800          # 2000-01-01 UTC

_LINESTYLE = {"solid": 0, "dotted": 1, "dashed": 2, "large_dashed": 3}

_BOX = Template("""<div class="chart-box">
<div class="chart-title">$title</div>
$legend$chart
$note</div>""")

_SCRIPT = Template("""<script>
(function(){
  var el = document.getElementById("$cid");
  if (!el) return;
  var LWC = window.LightweightCharts;
  if (!LWC) { el.innerHTML = '<div class="chart-note">图表库未加载</div>'; return; }
  var _o = $opts;
  // 显式宽高（不用 autoSize）：autoSize 下时间轴 canvas 会算偏十几像素，
  // 刻度被下一个元素压住只剩一条缝。
  _o.width = el.clientWidth || 900;
  _o.height = el.clientHeight || 300;
  var chart = LWC.createChart(el, _o);
  $body
})();
</script>""")

#: 只做「库里在不在」的守卫，不创建图表（多面板用它，图表由各面板自己建）
_SCRIPT_GUARD = Template("""<script>
(function(){
  var el = document.getElementById("$cid");
  if (!el) return;
  var LWC = window.LightweightCharts;
  if (!LWC) { el.innerHTML = '<div class="chart-note">图表库未加载</div>'; return; }
  $body
})();
</script>""")


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _cid(prefix: str = "c") -> str:
    return f"{prefix}{uuid.uuid4().hex[:10]}"


def _val(raw_value: Any, default: Any) -> Any:
    """`x or default` 对 numpy 数组会因真值判断报错（ValueError: ambiguous），统一走这里。"""
    return default if raw_value is None else raw_value


def _num(raw_value: Any) -> Optional[float]:
    try:
        parsed_number = float(raw_value)
    except (TypeError, ValueError):
        return None
    return parsed_number if math.isfinite(parsed_number) else None


def _round(raw_value: float) -> float:
    """序列化前收敛精度（体积敏感：5000 点 × 6 位小数差几十 KB）。"""
    return round(float(raw_value), 6)


def _time(raw_value: Any) -> str:
    """统一成 v4 接受的 `YYYY-MM-DD`（也容忍 float/含小数点的日期串）。"""
    text = str(raw_value).strip()
    if "." in text:
        text = text.split(".")[0]
    if len(text) >= 10 and text[4] in "-/":
        return f"{text[0:4]}-{text[5:7]}-{text[8:10]}"
    if len(text) == 8 and text.isdigit():
        return f"{text[0:4]}-{text[4:6]}-{text[6:8]}"
    return text


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _downsample(items: Sequence[Any], limit: int = MAX_POINTS) -> list:
    """等距下采样（保留首尾）；超长曲线用，K 线窗口通常不会触发。

    `limit <= 0` = 不下采样（调用方要为 HTML 体积负责：点数 × 序列数 × 约 40 字节）。
    为什么需要这个开关：等距抽点会抹掉「单日尖峰」（成交额/换手这类重尾序列的极值
    常年只出现在个别交易日），要做极值研究就不能下采样。
    """
    n = len(items)
    if limit <= 0 or n <= limit:
        return list(items)
    step = (n - 1) / (limit - 1)
    sample_positions = sorted({int(round(i * step)) for i in range(limit)} | {0, n - 1})
    return [items[i] for i in sample_positions]


def _line_data(dates: Sequence[Any], values: Sequence[Any], scale: float = 1.0,
               limit: int = MAX_POINTS) -> list:
    """[(date, value)] → `[{time, value}]`：跳过 NaN、按时间升序、去重。

    `scale` 用于百分比轴：lightweight-charts 的 `percent` 只加 `%` 后缀、**不乘 100**，
    所以小数收益率要在这里先 ×100，否则 -3% 会显示成 -0.03%。

    `limit` 透传给 `_downsample`（`<=0` = 不下采样，见该函数的极值说明）。
    """
    # dict 也是可迭代的，但迭代出的是 **key**：`Series.to_dict()` 会把日期当数值，
    # 静默画成一条 value=20261029 的对角线（2026-11-06 wfo 报告事故）。宁可当场报错。
    if isinstance(values, Mapping):
        raise TypeError(
            f"charts.lines/area 的 values 必须是**与 dates 等长同序的序列**"
            f"（ndarray / Series / list），收到 {type(values).__name__}。"
            "传 `Series.to_dict()` 会让 zip(dates, values) 迭代出日期 key，"
            "把日期当净值画成一条重合的对角线；请改传 `.to_numpy()` 或显式 list。")
    # ⚠️ NaN 必须保留成**空白点**（`{time}` 无 `value`），不能直接跳过：
    # 一旦跳过，该序列的点数与同图其它序列不同，`_downsample` 选出的日期集合也就不同 →
    # 多面板图的各面板时间轴错位（实测：分位线从 2014 起有值、净值从 2010 起，两面板错位近 4 年，
    # 十字线 2018-09-10 在上图落到 2022 附近）。lightweight-charts v4 支持 whitespace data。
    seen: dict[str, Any] = {}
    for trade_date, raw_value in zip(dates, values):
        time_key = _time(trade_date)
        parsed_number = _num(raw_value)
        if parsed_number is None:
            seen.setdefault(time_key, None)
            continue
        seen[time_key] = _round(parsed_number * scale)
    points = [{"time": key} if value is None else {"time": key, "value": value}
              for key, value in sorted(seen.items())]
    return _downsample(points, limit)


def _ohlc_data(dates: Sequence[Any], ohlc: Mapping[str, Sequence[Any]]) -> list:
    out = []
    for i, trade_date in enumerate(dates):
        try:
            o, h, l, close_value = (_num(ohlc["open"][i]), _num(ohlc["high"][i]),
                          _num(ohlc["low"][i]), _num(ohlc["close"][i]))
        except (KeyError, IndexError):
            return []
        if None in (o, h, l, close_value):
            continue
        out.append({"time": _time(trade_date), "open": _round(o), "high": _round(h),
                    "low": _round(l), "close": _round(close_value)})
    out.sort(key=lambda point_item: point_item["time"])
    return _downsample(out)


def _price_format(pct: bool) -> dict:
    # percent 类型只加 `%` 后缀、不缩放（见 `_line_data(scale=)`），因此这里 minMove 按
    # 「百分比数值」给 0.01（即 0.01%）。
    return {"type": "percent" if pct else "price", "precision": 2, "minMove": 0.01}


def _chart_opts(pct: bool = False, log_scale: bool = False) -> dict:
    # `mode`: 0 = Normal / 1 = Logarithmic（v4 的 PriceScaleMode 枚举值；写数值不依赖全局常量名）。
    # 对数轴用于跨数量级的序列（成交额 90 千元 ~ 750 万千元、市值），线性轴上小值会被压成一条。
    # ⚠️ 对数轴要求数值 > 0：0/负值会被库丢弃，调用方须先清洗（见 `_line_data` 的 NaN 处理）。
    scale_opts: dict = {"borderColor": style.C_GRID,
                        "scaleMargins": {"top": 0.08, "bottom": 0.08}}
    if log_scale:
        scale_opts["mode"] = 1
    return {
        "layout": {"background": {"type": "solid", "color": "#ffffff"},
                   "textColor": style.C_TEXT, "fontSize": 11},
        "grid": {"vertLines": {"color": "#f2f5f9"}, "horzLines": {"color": style.C_GRID}},
        "rightPriceScale": scale_opts,
        "timeScale": {"borderColor": style.C_GRID, "rightOffset": 2, "fixLeftEdge": True},
        "crosshair": {"mode": 0},          # 0 = Normal（不依赖 LWC 常量名）
    }


#: 时间轴刻度格式（不依赖 locale/Intl：中文 locale 在无 CJK 字体的容器里会渲染成方块，
#: 且不同浏览器 Intl 输出不一致 → 显式按 `YYYY` / `YY-MM` / `MM-DD` 三档输出）
_TIME_FMT = (
    # 必须走 chart.applyOptions({...})：`chart.timeScale().applyOptions()` 会忽略
    # tickMarkFormatter（v4.2 实测），表现为自定义格式完全不生效、退回浏览器 locale 的中文日期。
    #
    # 两条路径要分别设：
    #   · `timeScale.tickMarkFormatter` → 底部**轴刻度**
    #   · `localization.timeFormatter`  → **十字线悬停标签**（不设就退回 locale 默认，
    #     中文浏览器下会出现 "2024/1/2" 或英文月份缩写，与轴刻度风格不一致）
    "chart.applyOptions({localization:{locale:'zh-CN',timeFormatter:function(t){"
    "var y,m,d;"
    "if(typeof t==='string'&&t.length>=10){y=+t.slice(0,4);m=+t.slice(5,7);d=+t.slice(8,10);}"
    "else if(t&&typeof t==='object'&&t.year!==undefined){y=t.year;m=t.month;d=t.day;}"
    "else{var dt=new Date(Number(t)*1000);if(isNaN(dt.getTime()))return '';"
    "y=dt.getUTCFullYear();m=dt.getUTCMonth()+1;d=dt.getUTCDate();}"
    "return y+'-'+(m<10?'0':'')+m+'-'+(d<10?'0':'')+d;"
    "}},"
    "timeScale:{tickMarkFormatter:function(t,type){"
    "var y,m,d;"
    # v4 传给 formatter 的 time 可能是 'YYYY-MM-DD' 字符串、BusinessDay 对象或 UNIX 秒，
    # 三种都要接住：漏接会得到 NaN 拼出的乱码（渲染成黑块）。
    "if(typeof t==='string'&&t.length>=10){y=+t.slice(0,4);m=+t.slice(5,7);d=+t.slice(8,10);}"
    "else if(t&&typeof t==='object'&&t.year!==undefined){y=t.year;m=t.month;d=t.day;}"
    "else{var dt=new Date(Number(t)*1000);if(isNaN(dt.getTime()))return '';"
    "y=dt.getUTCFullYear();m=dt.getUTCMonth()+1;d=dt.getUTCDate();}"
    # 粒度跟随库给的 tickMarkType（Year=0 / YearMonth=1 / Month=2 / DayOfMonth=3）：
    # 月内 tick 一律带日（3-15），否则同一月份会被标成多个重复的「3月」
    "if(type===0)return String(y);"
    "if(type===1)return m+'月';"
    "return m+'-'+(d<10?'0':'')+d;}}});")


def _time_fmt(var: str = "chart") -> str:
    return _TIME_FMT.replace("chart.", f"{var}.", 1)


def _auto_range(var: str, fixed_range: Sequence[float]) -> str:
    """固定 y 轴范围（因子面板要与赢家/输家横向可比，不能随样本自适应）。"""
    lo, hi = float(fixed_range[0]), float(fixed_range[1])
    return (f"{var}.applyOptions({{autoscaleInfoProvider: function(){{"
            f"return {{priceRange: {{minValue: {lo}, maxValue: {hi}}}}};}}}});")


def _markers_list(marks: Optional[Sequence[dict]]) -> list:
    out = []
    for mark in marks or []:
        point_time = mark.get("time")
        if point_time is None:
            continue
        out.append({"time": _time(point_time),
                    "position": mark.get("position", "aboveBar"),
                    "shape": mark.get("shape", "circle"),
                    "color": mark.get("color", style.C_ACCENT),
                    "text": str(mark.get("text", ""))})
    out.sort(key=lambda point_item: point_item["time"])
    return out


def _vline_marks(vlines: Optional[Sequence[dict]]) -> list:
    """财报日等事件竖线：v4 无垂线图元 → 顶部箭头 + 文本标记。"""
    out = []
    for raw_value in vlines or []:
        point_time = raw_value.get("time")
        if point_time is None:
            continue
        out.append({"time": _time(point_time), "position": "aboveBar", "shape": "arrowDown",
                    "color": raw_value.get("color", style.C_EARN), "text": str(raw_value.get("text", ""))})
    return out


def _price_line_obj(pl: Mapping[str, Any]) -> Optional[dict]:
    raw_value = _num(pl.get("price"))
    if raw_value is None:
        return None
    return {"price": _round(raw_value),
            "color": pl.get("color", style.C_BENCH),
            "lineWidth": int(pl.get("width", 1)),
            "lineStyle": _LINESTYLE.get(str(pl.get("style", "dashed")), 2),
            "axisLabelVisible": True,
            "title": str(pl.get("title", ""))}


def _empty(title: str, note: str = "") -> str:
    tail = f"（{esc(note)}）" if note else ""
    return f'<div class="chart-empty">{esc(title)}：无可用数据{tail}</div>'


def _box(cid: str, title: str, height: int, legend_html: str = "", note: str = "",
         inner: Optional[str] = None) -> str:
    chart = inner if inner is not None else (
        f'<div id="{cid}" class="chart" style="height:{int(height)}px"></div>')
    return _BOX.substitute(cid=cid, title=esc(title), height=int(height),
                           legend=legend_html, chart=chart,
                           note=f'<div class="chart-note">{note}</div>' if note else "")


def _script(cid: str, opts: Optional[dict] = None, body: Sequence[str] = (),
            *, guard_only: bool = False) -> str:
    if guard_only:
        return _SCRIPT_GUARD.substitute(cid=cid, body="\n  ".join(body))
    return _SCRIPT.substitute(cid=cid, opts=_dump(opts or {}), body="\n  ".join(body))


def _legend(entries: Sequence[tuple], *, lid: Optional[str] = None) -> str:
    """图例（唯一实现在 `fragments.legend`，这里只做转调，避免两份拷贝漂移）。"""
    return _legend_html(entries, lid=lid)


def _legend_js(lid: str, specs: Sequence[Mapping[str, Any]]) -> str:
    """图例 hover 数值联动脚本：鼠标移到图上时每项后面显示该序列当日值。

    `specs` 每项：`{"var": "s0", "i": 0, "key": None | "close", "prec": 3, "pct": False}`
    （`var` 是 series 变量名，`i` 对应图例里 `data-i` 数值槽，`key` 给 K 线这类对象序列取字段）。

    为什么不用库自带的右轴标签就够了：多条序列数值接近时 v4 会把轴标签合并/避让，
    读不全；图例逐项显示是兜底。非 hover 状态（含鼠标移出）回填各自最后一个点，
    保持「最新值」语义；回调里只写 `textContent`，不重建 DOM。
    """
    items = ",".join(
        "{" + f'i:{int(spec["i"])},v:{spec["var"]},key:{_dump(spec.get("key"))},'
              f'prec:{int(spec.get("prec", 3))},pct:{"true" if spec.get("pct") else "false"}' + "}"
        for spec in specs)
    return (
        "(function(){"
        f"var _lg=document.getElementById({_dump(lid)});if(!_lg)return;"
        "if(!_lg.querySelector('.chart-legend-v'))return;"
        f"var _sp=[{items}];"
        "function _pick(d,k){if(d===undefined||d===null)return null;"
        "if(!k)return (typeof d==='object')?d.value:d;"
        "return (typeof d==='object')?d[k]:d;}"
        "function _fmt(v,s){if(typeof v!=='number'||!isFinite(v))return '';"
        "return v.toFixed(s.prec)+(s.pct?'%':'');}"
        "function _put(s,d){var n=_lg.querySelector('.chart-legend-v[data-i=\"'+s.i+'\"]');"
        "if(n)n.textContent=_fmt(_pick(d,s.key),s);}"
        "function _last(s){var d=s.v.data();return d.length?d[d.length-1]:null;}"
        "function _fill(src){for(var k=0;k<_sp.length;k++){_put(_sp[k],src(_sp[k]));}}"
        "_fill(_last);"
        "chart.subscribeCrosshairMove(function(p){"
        "var on=!!(p&&p.time);"
        "_lg.classList.toggle('is-hover',on);"
        "_fill(on?function(s){return p.seriesData.get(s.v);}:_last);"
        "});"
        "})();")


# --------------------------------------------------------------------------- #
# 序列构造（返回 JS 语句列表）
# --------------------------------------------------------------------------- #
def _js_line(var: str, series_data: list, *, color: str, width: int = 2,
             dash: bool = False, pct: bool = False, title: str = "",
             fixed_range: Any = None, hline: Any = None,
             chart_var: str = "chart", marker: bool = True,
             last_value: Optional[bool] = None) -> list:
    """折线序列。

    `marker`（= `crosshairMarkerVisible`）**必须保持 True**：v4.2 的 `kt()` 对
    Line/Area/Baseline 在它为 false 时直接返回 null，鼠标悬停时该序列在右侧价格轴上
    一个数值标签都不给（2026-11-03 修的就是这个：净值图 5 条线只有参照虚线和最后值
    两个标签）。它的可见副作用是线上多出 hover 圆点，属预期。

    `last_value` 缺省沿用旧口径（有 title 才显示最后值标签）；多条序列同图时由调用方
    传 False，把「最后值」交给图例展示，避免多个轴标签互相压住。
    """
    opts = {"color": color, "lineWidth": int(width), "priceLineVisible": False,
            "lastValueVisible": bool(title) if last_value is None else bool(last_value),
            "crosshairMarkerVisible": bool(marker),
            "priceFormat": _price_format(pct)}
    if dash:
        opts["lineStyle"] = 2
    if title:
        opts["title"] = title
    out = [f"var {var} = {chart_var}.addLineSeries({_dump(opts)});",
           f"{var}.setData({_dump(series_data)});"]
    if fixed_range:
        out.append(_auto_range(var, fixed_range))
    if hline:
        line_obj = _price_line_obj({**hline, "style": hline.get("style", "dashed")})
        if line_obj:
            out.append(f"{var}.createPriceLine({_dump(line_obj)});")
    return out


def _js_hist(var: str, series_data: list, *, sign_colors: bool = True,
             pos_color: str = style.C_UP, neg_color: str = style.C_DN,
             fixed_range: Any = None, hline: Any = None, pct: bool = False,
             chart_var: str = "chart") -> list:
    if sign_colors:
        series_data = [{**point, "color": (pos_color if point["value"] >= 0 else neg_color)} for point in series_data]
    opts = {"priceLineVisible": False, "lastValueVisible": False}
    if pct:
        opts["priceFormat"] = _price_format(True)
    out = [f"var {var} = {chart_var}.addHistogramSeries({_dump(opts)});",
           f"{var}.setData({_dump(series_data)});"]
    if fixed_range:
        out.append(_auto_range(var, fixed_range))
    if hline:
        line_obj = _price_line_obj({**hline, "style": hline.get("style", "dashed")})
        if line_obj:
            out.append(f"{var}.createPriceLine({_dump(line_obj)});")
    return out


def _candle_opts() -> dict:
    return {"upColor": style.C_UP, "downColor": style.C_DN, "borderVisible": False,
            "wickUpColor": style.C_UP, "wickDownColor": style.C_DN}


def _js_candles(var: str, series_data: list, *, marks: Optional[list] = None,
                price_lines: Sequence[Mapping[str, Any]] = ()) -> list:
    out = [f"var {var} = chart.addCandlestickSeries({_dump(_candle_opts())});",
           f"{var}.setData({_dump(series_data)});"]
    if marks:
        out.append(f"{var}.setMarkers({_dump(marks)});")
    for pl in price_lines or []:
        line_obj = _price_line_obj(pl)
        if line_obj:
            out.append(f"{var}.createPriceLine({_dump(line_obj)});")
    return out


# --------------------------------------------------------------------------- #
# 折线 / 面积
# --------------------------------------------------------------------------- #
def lines(dates: Sequence[Any], series: Mapping[str, Sequence[Any]], *, title: str,
          height: int = 300, pct: bool = False, base: Optional[float] = None,
          base_label: str = "基准", colors: Optional[Sequence[str]] = None,
          note: str = "", width: int = 2, log_scale: bool = False,
          max_points: Optional[int] = None) -> str:
    """多序列折线图（净值 vs 基准、仓位等）；`base` 给定时加一条水平参照线。

    交互口径（2026-11-03）：鼠标悬停时**每条序列**在右侧价格轴各出一个标签
    （「序列名 + 当日值」），同时图例逐项显示当日值；两者互为兜底——轴标签在数值接近
    时会被库合并挤压，图例始终能逐条读。非 hover 状态图例回填各自最新值。

    `log_scale=True`：右轴对数刻度（跨数量级序列，如成交额/市值）；要求数据 > 0，
    0 与负值由库丢弃，调用方须先清洗。
    `max_points`：单序列点数上限；缺省沿用 `MAX_POINTS`（等距下采样），**传 0 = 不下采样**
    （保留单日尖峰，用于极值研究；代价是 HTML 体积按点数线性增长）。
    """
    scale = 100.0 if pct else 1.0
    limit = MAX_POINTS if max_points is None else int(max_points)
    pairs = [(lb, _line_data(dates, vals, scale, limit)) for lb, vals in series.items()]
    pairs = [(lb, point) for lb, point in pairs if point]
    if not pairs:
        return _empty(title, note)
    palette = list(colors or style.PALETTE)
    cid = _cid()
    lid = f"{cid}-lg"
    body, legend, specs = [_time_fmt()], [], []
    for i, (label, point) in enumerate(pairs):
        color = palette[i % len(palette)]
        legend.append((color, label, i))
        # last_value=True 是 hover 标签带数值的前提：v4 的价格轴标签文本由
        # `gh()` 拼成「title + 数值」，而数值段只在 lastValueVisible 时追加。
        body += _js_line(f"s{i}", point, color=color, width=width, pct=pct, title=label)
        specs.append({"var": f"s{i}", "i": i, "pct": pct,
                      "prec": 2 if pct else 3})
    if base is not None and _num(base) is not None:
        line_obj = _price_line_obj({"price": base, "color": style.C_BENCH, "width": 1,
                               "style": "dashed", "title": base_label})
        if line_obj:
            body.append(f"s0.createPriceLine({_dump(line_obj)});")
    body.append("chart.timeScale().fitContent();")
    body.append(_legend_js(lid, specs))
    return (_box(cid, title, height, _legend(legend, lid=lid), note)
            + _script(cid, _chart_opts(pct, log_scale), body))


def area(dates: Sequence[Any], values: Sequence[Any], *, title: str, height: int = 240,
         pct: bool = False, base: Optional[float] = None, color: str = style.C_STOP,
         note: str = "", label: str = "") -> str:
    """单序列面积图（回撤曲线）。图例同样跟随 hover 显示当日值（单条不会重叠，双保险）。"""
    date_label = _line_data(dates, values, 100.0 if pct else 1.0)
    if not date_label:
        return _empty(title, note)
    cid = _cid()
    lid = f"{cid}-lg"
    opts = {"lineColor": color, "topColor": "rgba(180,35,42,0.18)",
            "bottomColor": "rgba(180,35,42,0.02)", "lineWidth": 2,
            "priceLineVisible": False, "lastValueVisible": bool(label),
            "priceFormat": _price_format(pct)}
    if label:
        opts["title"] = label
    body = [_time_fmt(),
            f"var s0 = chart.addAreaSeries({_dump(opts)});",
            f"s0.setData({_dump(date_label)});"]
    if base is not None and _num(base) is not None:
        line_obj = _price_line_obj({"price": base, "color": style.C_BENCH, "width": 1,
                               "style": "dashed", "title": "0%" if pct else "0"})
        if line_obj:
            body.append(f"s0.createPriceLine({_dump(line_obj)});")
    body.append("chart.timeScale().fitContent();")
    legend = [(color, label, 0)] if label else []
    if legend:
        body.append(_legend_js(lid, [{"var": "s0", "i": 0, "pct": pct,
                                      "prec": 2 if pct else 3}]))
    return (_box(cid, title, height, _legend(legend, lid=lid), note)
            + _script(cid, _chart_opts(pct), body))


# --------------------------------------------------------------------------- #
# 蜡烛图 / 多面板
# --------------------------------------------------------------------------- #
def candles(dates: Sequence[Any], ohlc: Mapping[str, Sequence[Any]], *, title: str,
            ma: Optional[Sequence[Any]] = None, ma_fast: Optional[Sequence[Any]] = None,
            overlays: Optional[Sequence[Mapping[str, Any]]] = None,
            price_lines: Optional[Sequence[Mapping[str, Any]]] = None,
            markers: Optional[Sequence[dict]] = None, vlines: Optional[Sequence[dict]] = None,
            height: int = 380, note: str = "", ma_label: str = "MA",
            ma_fast_label: str = "MA 快线") -> str:
    """K 线 + 均线/叠加线 + 水平参考线（止损线）+ 买卖点标记 + 事件竖线（财报日）。

    `overlays` 用于逐日变化的止损线（均线止损线 = MA×(1−pct)）：`createPriceLine`
    只能画水平线，非水平的参考线必须走 line series。
    """
    series_data = _ohlc_data(dates, ohlc)
    if not series_data:
        return _empty(title, note)
    cid = _cid()
    lid = f"{cid}-lg"
    marks = _markers_list(markers) + _vline_marks(vlines)
    marks.sort(key=lambda point_item: point_item["time"])
    body = [_time_fmt()] + _js_candles("s0", series_data, marks=marks,
                                       price_lines=price_lines or ())
    # 图例数值槽：K 线取收盘价（对象序列要指定字段），均线/叠加线直接取 value。
    legend = [(style.C_UP, "K 线（红涨/绿跌）", 0)]
    specs = [{"var": "s0", "i": 0, "key": "close", "prec": 2}]
    if ma is not None:
        body += _js_line("s1", _line_data(dates, ma), color=style.C_MA, width=2, title=ma_label)
        legend.append((style.C_MA, ma_label, len(specs)))
        specs.append({"var": "s1", "i": len(specs), "prec": 2})
    if ma_fast is not None:
        body += _js_line("s2", _line_data(dates, ma_fast), color=style.C_MA_FAST, width=1,
                         title=ma_fast_label)
        legend.append((style.C_MA_FAST, ma_fast_label, len(specs)))
        specs.append({"var": "s2", "i": len(specs), "prec": 2})
    for j, ov in enumerate(overlays or []):
        color = ov.get("color", style.C_STOP_MA)
        body += _js_line(f"o{j}", _line_data(dates, _val(ov.get("data"), [])), color=color,
                         width=int(ov.get("width", 2)), dash=bool(ov.get("dash", True)),
                         title=str(ov.get("title", "")))
        legend.append((color, str(ov.get("title", "叠加线")), len(specs)))
        specs.append({"var": f"o{j}", "i": len(specs), "prec": 2})
    for pl in price_lines or []:
        legend.append((pl.get("color", style.C_BENCH), str(pl.get("title", "参考线"))))
    if vlines:
        legend.append((style.C_EARN, "E = 财报日"))
    body.append("chart.timeScale().fitContent();")
    body.append(_legend_js(lid, specs))
    return (_box(cid, title, height, _legend(legend, lid=lid), note)
            + _script(cid, _chart_opts(False), body))


def panes(dates: Sequence[Any], panels: Sequence[Mapping[str, Any]], *, title: str,
          height: int = 575, sync: bool = True, note: str = "") -> str:
    """多面板（共享时间轴）：价格 K 线 / 因子柱 / 指标线。

    `panels` 每项：
        {"kind": "candles"|"line"|"histogram", "title": str, "weight": 1.0,
         "ohlc": {...},                     # candles
         "data": [...],                     # line / histogram（与 dates 等长）
         "overlays": [{"data": [...], "color": ..., "width": 2, "dash": False}],
         "markers": [...], "price_lines": [...], "vlines": [...],
         "fixed_range": (lo, hi), "hline": {...}, "sign_colors": bool}
    """
    prepared = []
    for panel in panels or []:
        if not panel:
            continue
        kind = str(panel.get("kind", "line"))
        series_data = (_ohlc_data(dates, _val(panel.get("ohlc"), {})) if kind == "candles"
                else _line_data(dates, _val(panel.get("data"), []),
                                100.0 if panel.get("pct") else 1.0))
        if series_data:
            prepared.append((panel, kind, series_data))
    if not prepared:
        return _empty(title, note)

    weights = [float(panel.get("weight", 1.0)) for panel, _, _ in prepared]
    total_w = sum(weights) or 1.0
    avail = max(int(height) - 8 * (len(prepared) - 1), 120)
    heights = [max(int(avail * weight_value / total_w), 60) for weight_value in weights]

    cid = _cid("p")
    panels_html, body, charts_vars = [], [], []
    for i, (panel, kind, series_data) in enumerate(prepared):
        pid = f"{cid}-{i}"
        panels_html.append(
            f'<div class="chart-title" style="margin-top:6px">'
            f'{esc(str(panel.get("title", "")))}</div>'
            f'<div id="{pid}" class="chart" style="height:{heights[i]}px"></div>')
        var = f"ch{i}"
        charts_vars.append(var)
        body.append(f"var {var}El = document.getElementById({_dump(pid)});")
        body.append(f"var {var}O = {_dump(_chart_opts(bool(panel.get('pct', False))))};")
        body.append(f"{var}O.width = {var}El.clientWidth || 900; "
                    f"{var}O.height = {var}El.clientHeight || 120;")
        body.append(f"var {var} = LWC.createChart({var}El, {var}O);")
        body.append(_time_fmt(var))
        if kind == "candles":
            marks = _markers_list(panel.get("markers")) + _vline_marks(panel.get("vlines"))
            marks.sort(key=lambda point_item: point_item["time"])
            body += [f"var {var}s = {var}.addCandlestickSeries({_dump(_candle_opts())});",
                     f"{var}s.setData({_dump(series_data)});"]
            if marks:
                body.append(f"{var}s.setMarkers({_dump(marks)});")
            body.append(f"{var}.__mainSeries = {var}s;")
            for pl in panel.get("price_lines") or []:
                line_obj = _price_line_obj(pl)
                if line_obj:
                    body.append(f"{var}s.createPriceLine({_dump(line_obj)});")
            body.append(f"{var}.__mainSeries = {var}s;")
            for j, ov in enumerate(panel.get("overlays") or []):
                body += _js_line(f"{var}o{j}", _line_data(dates, _val(ov.get("data"), [])),
                                 color=ov.get("color", style.C_BENCH),
                                 width=int(ov.get("width", 2)),
                                 dash=bool(ov.get("dash", False)), chart_var=var)
        elif kind == "histogram":
            body += _js_hist(f"{var}s", series_data,
                             sign_colors=bool(panel.get("sign_colors", True)),
                             pos_color=panel.get("pos_color", style.C_UP),
                             neg_color=panel.get("neg_color", style.C_DN),
                             fixed_range=panel.get("fixed_range"),
                             hline=panel.get("hline"), chart_var=var)
            body.append(f"{var}.__mainSeries = {var}s;")
        else:
            body += _js_line(f"{var}s", series_data,
                             color=panel.get("color", style.C_ACCENT),
                             width=int(panel.get("width", 2)),
                             pct=bool(panel.get("pct", False)),
                             fixed_range=panel.get("fixed_range"),
                             hline=panel.get("hline"), chart_var=var)
            body.append(f"{var}.__mainSeries = {var}s;")
    if sync and len(charts_vars) > 1:
        body.append("var _cs = [" + ",".join(charts_vars) + "]; var _lock = false;")
        body.append("_cs.forEach(function(c){ c.timeScale().subscribeVisibleLogicalRangeChange("
                    "function(r){ if(!r || _lock) return; _lock = true; "
                    "_cs.forEach(function(o){ if(o !== c) o.timeScale().setVisibleLogicalRange(r); }); "
                    "_lock = false; }); });")
        # 十字线联动：任一面板 hover，其余面板在同一天画出十字线（`_lock2` 与缩放锁分离，
        # 否则 hover 时的重入会被 `_lock` 挡掉）。`setCrosshairPosition` 的 price 参数传 0，
        # 只为把垂线定位到同一时间点；水平线落在 0 处（各面板量纲不同，不该跨面板对齐水平线）。
        body.append("var _lock2 = false;")
        body.append("_cs.forEach(function(src){ src.subscribeCrosshairMove(function(param){"
                    " if(_lock2) return; _lock2 = true;"
                    " if(!param || param.time === undefined){"
                    "  _cs.forEach(function(dst){ if(dst !== src) dst.clearCrosshairPosition(); });"
                    " } else {"
                    "  _cs.forEach(function(dst){ if(dst === src) return;"
                    "   var ms = dst.__mainSeries; if(!ms) return;"
                    "   try { dst.setCrosshairPosition(0, param.time, ms); } catch(e) {} });"
                    " }"
                    " _lock2 = false; }); });")
    body.append("[" + ",".join(charts_vars)
                + "].forEach(function(c){ c.timeScale().fitContent(); });")
    # 外层 id=cid 的包裹层是脚本的守卫元素（`getElementById(cid)` 非空才执行），
    # 缺了它整段挂载脚本会静默 return，画布一片空白。
    inner = f'<div id="{cid}">' + "".join(panels_html) + "</div>"
    return (_box(cid, title, height, "", note, inner=inner)
            + _script(cid, body=body, guard_only=True))


# --------------------------------------------------------------------------- #
# 柱状图（分类 x 轴）
# --------------------------------------------------------------------------- #
def bars(labels: Sequence[str], values: Sequence[Any], *, title: str,
         color_by_sign: bool = True, height: int = 260, note: str = "",
         pos_color: str = style.C_UP, neg_color: str = style.C_DN,
         pct: bool = True) -> str:
    """单序列柱状图（逐年收益、止损距离分布）。

    x 轴是分类标签，而 lightweight-charts 只认时间轴 → 用「等距伪时间 + tickMarkFormatter
    回映标签」实现；分类轴没有缩放语义，关闭缩放/拖拽。
    """
    scale = 100.0 if pct else 1.0
    series_data, labs = [], []
    for lab, raw_value in zip(labels, values):
        parsed_number = _num(raw_value)
        if parsed_number is None:
            continue
        labs.append(str(lab))
        series_data.append({"time": _BAR_T0 + len(series_data) * _BAR_STEP, "value": _round(parsed_number * scale)})
    if not series_data:
        return _empty(title, note)
    if color_by_sign:
        series_data = [{**point, "color": (pos_color if point["value"] >= 0 else neg_color)} for point in series_data]
    else:
        # 不给颜色时 lightweight-charts 会用自家的青绿色，与报告品牌色不一致
        series_data = [{**point, "color": pos_color} for point in series_data]
    cid = _cid()
    bar_spacing = min(56, max(6, int(520 / max(len(series_data), 1))))
    # t 可能是数字（我们用伪时间戳）、BusinessDay 对象或日期串，统一折算成秒；
    # tickMarkFormatter 必须走 chart.applyOptions（timeScale().applyOptions 会忽略它）。
    apply_js = (
        "chart.timeScale().applyOptions({barSpacing:" + str(bar_spacing) + "});"
        "chart.applyOptions({timeScale:{fixLeftEdge:true, fixRightEdge:true, "
        "tickMarkFormatter:function(t){var n=Number(t);"
        "if(isNaN(n)){n=(t&&t.year!==undefined)?Date.UTC(t.year,t.month-1,t.day)/1000:"
        "Date.parse(t)/1000;}"
        "var i=Math.round((n-" + str(_BAR_T0) + ")/" + str(_BAR_STEP) + ");"
        "return _labels[i]||'';}}});"
    )
    hist_opts = {"priceLineVisible": False, "lastValueVisible": False}
    if pct:
        hist_opts["priceFormat"] = _price_format(True)
    body = [_time_fmt(),
            f"var s0 = chart.addHistogramSeries({_dump(hist_opts)});",
            f"s0.setData({_dump(series_data)});",
            "chart.applyOptions({handleScroll:false, handleScale:false});",
            "var _labels = " + _dump(labs) + ";",
            apply_js,
            "chart.timeScale().fitContent();"]
    return (_box(cid, title, height, "", note) + _script(cid, _chart_opts(pct), body))


__all__ = ["lines", "area", "candles", "panes", "bars", "MAX_POINTS"]
