# -*- coding: utf-8 -*-
"""第 1 步：「增量抓数」的输入归一与需求合并（`src/inference/s1_fetch.py`）。

跑法：`python test/inference/test_s1_fetch.py`（`python test/run_all.py` 自动收集）。

**不抓数**：只测纯函数（`FetchRequest.from_dict` / `merge_requests` / `FetchReport`），
`fetch()` 本身在 CLI 用例里覆盖。

覆盖：
  1. `FetchRequest.from_dict`：代码大写去重、市场小写、未知字段直接报错（不静默忽略）
  2. 合并规则：市场/板块/代码取并集；`window` 取「最早起点 ~ 最晚终点」
  3. **裁剪规则**：任一请求 `steps` 为空 → 整体不裁剪（宁多抓，不漏数）
  4. `FetchReport` 的机读结构与 `summary_lines()`（跳过 / 失败 / 最慢步骤）
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from inference.s1_fetch import (  # noqa: E402
    FetchReport,
    FetchRequest,
    merge_requests,
)


def test_from_dict_normalises():
    r = FetchRequest.from_dict({
        "markets": ["CN", " us "], "boards": ["cn_main", "cn_main"],
        "codes": ["600519.sh", "600519.SH"], "steps": ["kline"],
        "window": ("20260101", "20261111"),
    })
    assert r.markets == ("cn", "us")
    assert r.boards == ("cn_main",)
    assert r.codes == ("600519.SH",)
    assert r.steps == ("kline",)
    assert r.window == ("20260101", "20261111")


def test_from_dict_rejects_unknown_field():
    try:
        FetchRequest.from_dict({"market": ["cn"]})       # 拼错的字段名
    except SystemExit as e:
        assert "未知字段" in str(e) and "markets" in str(e)
        return
    raise AssertionError("未知字段应当报错（不静默忽略）")


def test_from_dict_rejects_bad_window():
    try:
        FetchRequest.from_dict({"markets": ["cn"], "window": ("20260101",)})
    except SystemExit as e:
        assert "window" in str(e)
        return
    raise AssertionError("非法 window 应当报错")


def test_merge_union():
    a = FetchRequest.from_dict({"markets": ["cn"], "boards": ["cn_main"],
                                "codes": ["600519.SH"], "steps": ["kline", "meta"],
                                "window": ("20250101", "20260601")})
    b = FetchRequest.from_dict({"markets": ["cn", "us"], "boards": ["cn_gem"],
                                "codes": ["600519.SH", "AAPL"], "steps": ["kline", "mv"],
                                "window": ("20240101", "20260801")})
    m = merge_requests([a, b])
    assert m.markets == ("cn", "us")
    assert m.boards == ("cn_main", "cn_gem")
    assert m.codes == ("600519.SH", "AAPL")
    assert m.steps == ("kline", "meta", "mv")
    assert m.window == ("20240101", "20260801")           # 最早起点 ~ 最晚终点


def test_merge_empty_steps_disables_pruning():
    """任一条没声明 steps = 它要「默认步骤表全跑」→ 整体不裁剪（宁多抓）。"""
    a = FetchRequest.from_dict({"markets": ["cn"], "steps": ["kline"]})
    b = FetchRequest.from_dict({"markets": ["cn"]})
    assert merge_requests([a, b]).steps == ()
    assert merge_requests([a]).steps == ("kline",)


def test_merge_live_codes_fallback():
    r = FetchRequest.from_dict({"markets": ["cn"], "codes": ["600519.SH"]})
    assert merge_requests([r]).live_codes == ("600519.SH",)   # 缺省 = codes


def test_merge_empty_requests():
    m = merge_requests([])
    assert m.is_empty() and m.steps == ()


def test_report_skipped_shape():
    rep = FetchReport(skipped="--no-fetch：不抓数")
    assert rep.to_dict() == {"skipped": "--no-fetch：不抓数"}
    assert rep.summary_lines() == ["抓数：--no-fetch：不抓数"]


def test_report_summary_lines():
    rep = FetchReport(
        steps=10, done=9, boards=["cn_main"], n_codes=3,
        skipped_markets=["hk"],
        failures=[{"market": "cn", "step": "kline", "exit_code": 1, "error": "boom"}],
        timings=[{"market": "cn", "step": "kline", "seconds": 12.5, "status": "ok"},
                 {"market": "cn", "step": "meta", "seconds": 1.0, "status": "ok"}],
    )
    lines = rep.summary_lines()
    assert any("hk" in ln for ln in lines)
    assert any("抓数失败" in ln and "boom" in ln for ln in lines)
    assert any("最慢 5 步" in ln and "kline=12.5s" in ln for ln in lines)
    payload = rep.to_dict()
    assert payload["steps"] == 10 and payload["n_codes"] == 3
    assert "skipped" not in payload


def main() -> int:
    cases = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in cases:
        try:
            fn()
            print(f"  ✓ {name}")
        except AssertionError as e:
            failed.append(name)
            print(f"  ✗ {name}: {e}")
    print(f"[inference.s1_fetch] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
