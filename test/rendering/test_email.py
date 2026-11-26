# -*- coding: utf-8 -*-
"""邮件正文渲染自检（`src/rendering/email/`）。

跑法：`python test/rendering/test_email.py`（`test/` 下不放 `__init__.py`，一律按脚本直跑）。

守住三件事：
1. **构件口径**：`TextMail` 的分节 / 定宽列 / 占位符与格式化（`pct` / `score`）行为稳定；
2. **payload 契约**：三个场景渲染器吃得下纯 dict/list、产得出字符串（字段名即契约，
   改契约要同步改调用方的映射，见各模块 docstring）；
3. **中立层边界**：`rendering/` 不得 import 任何业务包（与 `scripts/smoke.py` 第 19 项同源，
   这里做一次「跑得起来」的快速兜底）。
"""
import ast
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rendering.email import html as H  # noqa: E402
from rendering.email.ic_alert import render_ic_alert  # noqa: E402
from rendering.email.signal_daily import render_text  # noqa: E402
from rendering.email.text import TextMail, columns, pct, pad, score  # noqa: E402
from rendering.email.us_earnings_daily import render_daily_html  # noqa: E402


def test_text_builders():
    """纯文本构件：分节 / 缩进 / 定宽列 / 格式化。"""
    m = TextMail()
    m.line("标题").blank().section("一、结论").bullet("无").indent("缩进", indent=2)
    m.row(["a", "1"], [("<", 4), (">", 3)], prefix="  ", suffix="|")
    out = m.render()
    assert out.splitlines()[0] == "标题", out
    assert "—— 一、结论 ——" in out, out
    assert "· 无" in out and "  缩进" in out, out
    assert out.splitlines()[-1] == "  a      1|", repr(out.splitlines()[-1])

    assert pads_ok()
    assert pct(0.1234, 1) == "12.3%" and pct(None) == "—"
    assert score(0.5) == "+0.500000" and score(None) == "—"
    assert pad("x", 3) == "x  " and pad(1, 3, align=">") == "  1"
    assert columns(["ab", 2], [("<", 3), (">", 2)]) == "ab   2"


def pads_ok() -> bool:
    """`pad` 超宽不截断（与 `%*s` 一致）。"""
    return pad("abcdef", 3) == "abcdef"


def test_html_builders():
    """HTML 邮件构件：表头转义、行拼接、空行占位、外壳。"""
    t = H.table(["代码", "名称"], H.tr(["<b>AAPL</b>", "Apple"]), head_bg="#ffe6e6")
    assert t.startswith(f"<table {H.TABLE_ATTRS}>\n<tr style=\"background:#ffe6e6\">"), t
    assert "<th>代码</th>" in t and "<td><b>AAPL</b></td>" in t, t
    assert t.endswith("</table>"), t
    assert "&lt;b&gt;" in H.th_row(["<b>"]), "表头必须转义"
    assert H.empty_row(2, "无数据") == ('<tr><td colspan="2" style="color:#888">'
                                       "无数据</td></tr>")
    page = H.page("<h2>x</h2>")
    assert page.startswith(f'<html><body style="{H.BODY_STYLE}">') and page.endswith("</body></html>")


def _diff(stock_weight=1.0, added=True):
    """两块对比的 payload 骨架（与 `inference/history.py::diff_holdings` 同结构）。"""
    return {
        "kind": "rebalance_change", "ok": True,
        "base": {"asof": "20261023", "exec_day": "20261026", "n": 2,
                 "stock_weight": stock_weight, "status": "ok"},
        "other": {"asof": "20261030", "exec_day": "20261102", "n": 2,
                  "stock_weight": stock_weight, "status": "ok"},
        "n_delta": 0, "n_added": 1 if added else 0, "n_removed": 1 if added else 0,
        "added": ([{"rank": 2, "code": "600000.SH", "name": "浦发银行",
                    "position": 0.5, "score": 0.9}] if added else []),
        "removed": ([{"rank": 2, "code": "600519.SH", "name": "贵州茅台",
                      "position": 0.5, "score": 0.1}] if added else []),
        "kept": [{"code": "000001.SZ", "name": "平安银行", "prev_rank": 1, "rank": 1,
                  "rank_delta": 0, "prev_position": 0.5, "position": 0.5,
                  "position_delta": 0.0}],
        "stock_weight": {"base": stock_weight, "other": stock_weight, "delta": 0.0},
        "notes": [],
        "target": {"asof": "20261030", "exec_day": "20261102", "n": 1,
                   "stock_weight": stock_weight, "status": "ok",
                   "holdings": [{"rank": 1, "code": "000001.SZ", "name": "平安银行",
                                 "position": stock_weight, "score": 0.1}]},
    }


def _cands(n=3):
    """候选股 payload 骨架（与 `inference/history.py::load_candidates` 同结构，**只有池内字段**）。"""
    rows = [{"rank": i + 1, "code": "00000%d.SZ" % (i + 1), "name": "样例%d" % (i + 1),
             "score": 1.0 - 0.1 * i} for i in range(n)]
    return {"ok": bool(n), "asof": "20261030", "pool": "小市值低流动指数（主板∪创业板）", "n": n,
            "rows": rows, "notes": [] if n else ["该期没有归档候选股"]}


def _ic(ok=True):
    if not ok:
        return {"ok": False, "notes": ["在线 IC 数据截至 20261105，晚于本页信号日 20261030，已跳过"]}
    return {"ok": True, "through": "20261030", "forward_days": 5, "windows": [60, 120],
            "pct_threshold": 0.2, "neg_streak": 3, "n_factors": 1, "n_alert": 1,
            "rows": [{"factor_id": "small_cap_total_mv", "n": 4088, "ic_last": 0.1425,
                      "ic_roll60": -0.0005, "pct60": 0.122, "ic_roll120": -0.0111,
                      "pct120": 0.012, "neg_streak": 0,
                      "last3": "+0.0652 +0.2999 +0.1425", "alert": True}],
            "notes": []}


def test_signal_daily_ok_single_strategy():
    """单策略成功日报：结论 + 两块对比 + 当前应持 + 末尾在线 IC。"""
    payload = {
        "run_date": "20261030", "params_source": "config/inference/data_ready.yaml",
        "signal": {
            "strategy": "多因子", "market": "cn", "status": "ok", "asof": "20261030",
            "latest_trade_day": "20261030", "is_rebalance": False,
            "stock_weight": 0.95, "cash_weight": 0.05,
            "rebalance": {"prev_rebalance": "20261102", "next_rebalance": "20261109"},
            "holdings": [{"rank": 1, "code": "000001.SZ", "name": "平安银行",
                          "score": 0.1, "position": 0.95, "level": None}],
            "rebalance_change": dict(_diff(0.95), candidates=_cands()),
            "drift": dict(_diff(0.95), kind="drift"),
            "candidates": _cands(),
            "live_ic": _ic(),
        },
        "notes": ["抓数跳过"],
    }
    subject, body = render_text(payload)
    assert subject == "[量化上线] 多因子 每日收盘信号 20261030（成功）", subject
    # 一、结论
    assert "今日换仓：否（维持当前持仓）" in body, body
    # 二、调仓日持仓变化（完整 diff：新增 / 剔除 / 保留）
    assert "—— 二、调仓日持仓变化 ——" in body, body
    assert "持仓 2 只 → 2 只（新增 1 / 剔除 1）" in body, body
    assert "+ 新增 600000.SH" in body and "浦发银行" in body, body
    assert "- 剔除 600519.SH" in body and "贵州茅台" in body, body
    assert "~ 保留 000001.SZ" in body and "名次 1→1" in body, body
    # 三、今日模型预测结果（2026-11-13 用户口径：与「对比」拆成两节）
    assert "—— 三、今日模型预测结果 ——" in body, body
    assert "目标持仓 1 只 ｜ 股票仓位 95%" in body, body
    assert "1. 000001.SZ" in body and "95.0%" in body, body
    # 四、今日模型 vs 最近调仓日持股（换仓预告对比）
    assert "—— 四、今日模型 vs 最近调仓日持股 ——" in body, body
    assert "若今天调仓，将换掉 1 只" in body, body
    # 五、当前应持持仓：取最近调仓日归档（不是今日 top N）
    assert "—— 五、当前应持持仓 ——" in body, body
    assert "最近调仓日 20261102" in body and "的归档" in body, body
    # 六、七、候选股（2026-11-13 用户口径）：**只给池口径与成分只数，不列任何个股**
    assert "—— 六、调仓日候选股" in body, body
    assert "—— 七、今日模型候选股" in body, body
    assert body.count("候选池：小市值低流动指数（主板∪创业板）") == 2, body
    assert body.count("当日成分 3 只 ｜ 不逐一列出") == 2, body
    assert "★" not in body, "候选股不再列个股，不应出现持仓标记"
    assert "样例1" not in body and "000002.SZ" not in body, "候选股明细不得出现在邮件正文"
    assert "全市场" not in body, "候选股与全链路不得出现任何全市场口径（2026-11-13 用户口径）"
    # 九、在线 IC 必须在最后一节，且带全部字段
    assert "—— 九、因子在线 IC ——" in body, body
    assert "最新 +0.1425" in body and "60 日均 -0.0005（分位 12.2%）" in body, body
    assert "120 日均 -0.0111（分位 1.2%）" in body, body
    assert "连续负 0 期 ｜ 有效样本 4088 期 ｜ 最近 3 期" in body, body
    assert "⚠ 告警" in body and "判据：滚动均值历史分位 < 20%" in body, body
    assert body.index("九、因子在线 IC") > body.index("八、口径"), body
    assert body.endswith("（本邮件由根 predict.py 自动生成）"), body[-40:]


def test_signal_daily_failed_has_no_holdings():
    """失败：只有原因与口径，不编造持仓、不展示对比。"""
    payload = {
        "run_date": "20261030", "params_source": "config/inference/data_ready.yaml",
        "signal": {"strategy": "多因子", "market": "cn", "status": "failed",
                   "asof": "20261030", "error": "缺列 close\n  修：python scripts/fetch.py refresh"},
    }
    subject, body = render_text(payload)
    assert subject == "[量化上线] 多因子 每日收盘信号 20261030（失败）", subject
    assert "—— 一、失败原因 ——" in body, body
    assert "缺列 close" in body and "python scripts/fetch.py refresh" in body, body
    assert "目标持仓" not in body and "调仓日持仓变化" not in body, body
    assert body.endswith("（本邮件由根 predict.py 自动生成）"), body[-40:]


def test_signal_daily_degraded_sections():
    """无可比基准 + 今日即调仓日 + IC 被跳过：都只留说明，不编数字。"""
    payload = {
        "run_date": "20261030", "params_source": "config/inference/data_ready.yaml",
        "signal": {
            "strategy": "多因子", "market": "cn", "status": "ok", "asof": "20261030",
            "is_rebalance": True, "stock_weight": 1.0, "cash_weight": 0.0,
            "rebalance": {"prev_rebalance": "20261026"},
            "holdings": [{"rank": 1, "code": "000001.SZ", "name": "平安银行",
                          "position": 1.0, "score": 0.1}],
            "rebalance_change": {"ok": False, "notes": ["首次运行，暂无对比基准（还没有历史归档）"]},
            "drift": {"ok": False, "notes": ["今日即调仓日，本次目标见上"]},
            "live_ic": _ic(ok=False),
        },
    }
    _subject, body = render_text(payload)
    assert "首次运行，暂无对比基准" in body, body
    assert "今日即调仓日" in body, body
    assert "晚于本页信号日" in body, body
    assert "今日换仓：是（按下方目标持仓调仓）" in body, body


def test_ic_alert():
    """IC 告警：判据句由调用方传入（渲染层不读配置）。"""
    body = render_ic_alert({
        "strategy_id": "多因子", "mode": "weekly", "forward_days": 5, "through": "20261030",
        "total": 2,
        "alerts": [{"factor_id": "f_mom20", "ic_roll60": 0.01, "pct60": 0.05,
                    "ic_roll120": 0.02, "pct120": 0.11, "neg_streak": 3,
                    "last3": "+0.0100 +0.0050 -0.0020"}],
        "criteria": "滚动均值历史分位 < 5% 或连续负 >= 3 期。",
    })
    assert "告警因子  ：1 / 2" in body, body
    assert "· f_mom20：roll60=0.01 (分位 0.05)" in body, body
    assert "判据：滚动均值历史分位 < 5% 或连续负 >= 3 期。" in body, body


def test_us_earnings_daily():
    """美股财报线：六节齐全，空列表走占位行。"""
    out = render_daily_html(
        buys=[], adds=[], sells=[], holds_out=[],
        info={"date": "20261030", "n": 8, "w0": 0.125, "max_gross": 1.5,
              "holdings_n": 0, "gross_now": 0.0, "gross_after": 0.0, "headroom_pct": 1.5,
              "timing_pos": None, "prev_html": ""},
        strategy={"pyramid": {"step_days": 5, "min_profit": 0.06,
                              "step_weight": [0.25, 0.25]},
                  "stop_loss": {"fixed_pct": 0.07}},
    )
    for sec in ("① 卖出", "② 买入", "③ 加仓", "④ 当前持有", "⑤ 上期 vs 本期", "⑥ 规则"):
        assert sec in out, sec
    assert "今日无新建仓" in out and "当前空仓" in out, out
    assert "（首期，无上期建议）" in out, out
    assert "hardcode-check" not in out and out.startswith("\n<html>"), out[:20]


def test_rendering_is_neutral():
    """渲染层不得 import 任何业务包（与 smoke 第 19 项同源）。"""
    root = os.path.join(_SRC, "rendering")
    banned = {"equity_selection", "timings", "index", "inference",
              "data", "backtest", "validation", "factor_operator", "common", "equity_candidates"}
    bad = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                roots = set()
                if isinstance(node, ast.Import):
                    roots = {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots = {node.module.split(".")[0]}
                hit = roots & banned
                if hit:
                    bad.append(f"{os.path.relpath(path, _SRC)} -> {sorted(hit)}")
    assert not bad, bad


if __name__ == "__main__":
    test_text_builders()
    test_html_builders()
    test_signal_daily_ok_single_strategy()
    test_signal_daily_failed_has_no_holdings()
    test_signal_daily_degraded_sections()
    test_ic_alert()
    test_us_earnings_daily()
    test_rendering_is_neutral()
    print("[rendering.email] self-test OK（构件 / 单策略两态 / 三份 payload / 中立层边界）")
