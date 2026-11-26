# -*- coding: utf-8 -*-
"""HTML 报告构件自检（`src/rendering/html/page.py`）。

跑法：`python test/rendering/test_page.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

> 2026-11-02 从 `src/rendering/html/page.py::_self_test` **整体迁移**至此：`src/` 不再保留任何自检代码。
> 断言函数是原样搬过来的（口径不变）；本文件用 `globals().update(vars(_M))` 把被检模块的
> 全部模块级名字（含 `np` / `pd` 与私有辅助函数）注入命名空间，故函数体可以逐字复用。
"""
import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_M = importlib.import_module("rendering.html.page")
globals().update({k: v for k, v in vars(_M).items() if not k.startswith("__")})


def _self_test() -> None:
    import tempfile

    from rendering.html import charts
    import pandas as pd

    dates = ["20200102", "20200103", "20200106", "20200107", "20200108"]
    ohlc = {"open": [10, 10.2, 10.1, 10.5, 10.3], "high": [10.4, 10.5, 10.6, 10.8, 10.6],
            "low": [9.8, 10.0, 10.0, 10.2, 10.0], "close": [10.2, 10.1, 10.5, 10.3, 10.4]}
    r = Report("rendering 自检")
    r.h1("rendering 自检").p("HTML 直出 / 内嵌图表库 / 声明式画图。")
    r.table(pd.DataFrame([{"指标": "年化", "策略": "35.0%"}]))
    r.chart(charts.lines(dates, {"策略": [1.0, 1.01, 1.02, 1.0, 1.05],
                                 "基准": [1.0, 1.0, 1.01, 1.02, 1.03]},
                          title="净值", base=1.0, base_label="1.0"))
    r.chart(charts.area(dates, [0, -0.01, 0, -0.03, 0], title="回撤", pct=True, label="回撤"))
    r.chart(charts.candles(dates, ohlc, ma=[10.1] * 5, title="K 线",
                           price_lines=[{"price": 9.9, "color": "#b4232a", "title": "止损"}],
                           markers=[{"time": "20200103", "shape": "circle", "text": "★买入"}],
                           vlines=[{"time": "20200102", "text": "E 财报"}]))
    r.chart(charts.bars(["2020", "2021", "2022"], [0.2, -0.1, 0.35], title="逐年收益"))
    r.chart(charts.panes(dates, [
        {"kind": "candles", "title": "价格", "ohlc": ohlc, "weight": 2.4,
         "overlays": [{"data": [10.1] * 5, "color": "#5f6e80"}]},
        {"kind": "histogram", "title": "斜率", "data": [0.02, -0.01, 0.03, -0.02, 0.01],
         "fixed_range": (-0.15, 0.15)},
        {"kind": "line", "title": "ADX", "data": [20, 22, 26, 24, 28],
         "fixed_range": (0, 100), "hline": {"price": 25, "title": "阈值 25"}},
    ], title="三面板"))

    html = r.html()
    assert "<!DOCTYPE html>" in html and 'lang="zh"' in html
    assert "color-scheme:light" in html and "background:#fff" in html
    assert html.count("<title>") == 1
    assert "addCandlestickSeries" in html and "addHistogramSeries" in html
    assert "addLineSeries" in html and "addAreaSeries" in html
    assert "subscribeVisibleLogicalRangeChange" in html
    # 折线图 hover 必须能读到全部序列值：序列开 crosshairMarkerVisible（否则 v4 的
    # crosshair 取值接口返回 null，右轴一个标签都不给），且图例带 hover 数值槽。
    assert '"crosshairMarkerVisible":true' in html, "折线序列未打开 crosshair 数据"
    assert "subscribeCrosshairMove" in html, "图例未绑定 hover 数值联动"
    assert 'class="chart-legend-v"' in html and 'data-i="0"' in html
    # 净值 2 条 + 回撤 1 条 + K 线（K 线自身 + MA）2 条，各自一个数值槽
    assert html.count('class="chart-legend-v"') == 5
    # 回归（2026-11-06）：折线的 value 必须是**喂进去的数值**，不能是日期索引。
    # 事故背景：wfo 报告把 `Series.to_dict()` 传给 charts.lines，zip 迭代出 dict 的 key（日期），
    # 5 条净值线全部变成 value=20261029 的对角线且完全重合。
    assert '"value":1.05' in html, "折线末点数值不等于输入值（疑似把日期索引当净值画了）"
    assert '"value":20200102' not in html, "折线把日期当成了数值"
    # 同一错法必须当场报错，不能再静默画错：values 传 dict（如 to_dict()）抛 TypeError。
    try:
        charts.lines(dates, {"错法": {d: 1.0 for d in dates}}, title="dict 入参")
    except TypeError as _e:
        assert "等长同序" in str(_e), f"TypeError 提示不可操作：{_e}"
    else:
        raise AssertionError("charts.lines 接受 dict 作 values（会把日期当数值静默画出）")
    for _ph in ("$cid", "$body", "$title", "$chart", "$legend", "$opts", "$note"):
        assert _ph not in html, f"模板占位符未替换：{_ph}"
    assert html.count("createChart") >= 5

    out = os.path.join(tempfile.mkdtemp(prefix="rendering_"), "self_test.html")
    r.write(out)
    size = os.path.getsize(out) / 1024
    print(f"[rendering] self-test OK -> {out}（{size:.0f} KB）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
