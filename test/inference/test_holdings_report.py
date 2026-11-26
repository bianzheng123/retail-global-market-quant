# -*- coding: utf-8 -*-
"""持仓与监控页自检（`src/inference/report.py::holdings_payload / render_holdings_html`）。

跑法：`python test/inference/test_holdings_report.py`（`python test/run_all.py` 自动收集）。

**不读 `data/`、不连网**：样本全部在内存造，落盘只写 `tempfile.mkdtemp()`。

覆盖：
  1. 正常态：payload 键齐全 + `json.dumps` 可序列化 + HTML 含四块标题 / 新增剔除代码 / ICIR
  2. `write_holdings_html` 落盘后文件非空（`Report.write` 建目录）
  3. 无归档（`target=None` / `diff=None`）→ 降级文案，不抛异常
  4. 无 IC 快照（`ok=False` + notes）→ 只渲染 notes
  5. 空仓（`holdings=[]`）不崩
  6. 失败信号（`status=failed` + `error`）→ 只渲染原因，不编造持仓
"""
import json
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import inference.history as hist  # noqa: E402
import inference.report as rep_mod  # noqa: E402
from inference.contract import Holding, StrategySignal  # noqa: E402


# --------------------------------------------------------------------------- #
# 造样本
# --------------------------------------------------------------------------- #
def _sig(codes=("600000.SH", "000001.SZ"), *, status="ok", asof="20261113"):
    holdings = [Holding(rank=i + 1, code=c, name="样例%d" % i, position=0.1, score=1.0 - 0.1 * i)
                for i, c in enumerate(codes)]
    sw = round(0.1 * len(holdings), 6)
    return StrategySignal(
        strategy="样例策略", kind="multi_factor", market="cn", status=status, asof=asof,
        stock_weight=sw, cash_weight=round(1.0 - sw, 6), is_rebalance=False,
        holdings=holdings,
        rebalance={"mode": "weekly", "prev_rebalance": "20261109",
                   "next_rebalance": "20261116", "next_rebalance_estimated": True},
        notes=["示例口径提示"],
        error=("宽表未覆盖信号日：不要据此下单\n  修：python scripts/fetch.py" if status == "failed" else ""),
    )


def _target():
    return {
        "asof": "20261106", "exec_day": "20261109", "n": 2, "stock_weight": 0.2, "status": "ok",
        "holdings": [
            {"rank": 1, "code": "600000.SH", "name": "样例0", "position": 0.1, "score": 1.0},
            {"rank": 2, "code": "600002.SH", "name": "样例2", "position": 0.1, "score": 0.9},
        ],
    }


def _live_ic(ok=True):
    if not ok:
        return {"ok": False, "through": "", "forward_days": None, "windows": [], "rows": [],
                "notes": ["该策略未生成在线 IC 产物（result/live_ic/summary_latest.json 缺失）"]}
    return {
        "ok": True, "through": "20261112", "forward_days": 5, "windows": [60, 120],
        "pct_threshold": 0.2, "neg_streak": 3, "n_factors": 1, "n_alert": 1, "notes": [],
        "rows": [{"factor_id": "small_cap_total_mv", "n": 4089, "ic_last": 0.239797,
                  "ic_roll60": 0.004602, "icir60": 0.018, "pct60": 0.1563,
                  "ic_roll120": -0.007308, "icir120": -0.027, "pct120": 0.0151,
                  "neg_streak": 0, "last3": "+0.2999 +0.3014 +0.2398", "alert": True}],
    }


def _payload(*, target=None, diff=None, live_ic=None, sig=None, basis="current_target"):
    sig = sig or _sig()
    return rep_mod.holdings_payload(
        sig=sig, target=target, diff=diff, live_ic=live_ic, run_date="20261113",
        generated_at="2026-11-13 19:30:00", data_source="no-fetch", basis=basis,
        today_snapshot=rep_mod._snap_of(sig))


# --------------------------------------------------------------------------- #
# 1. 正常态
# --------------------------------------------------------------------------- #
def test_payload_keys_and_json():
    sig = _sig()
    today = rep_mod._snap_of(sig)
    payload = _payload(target=_target(), diff=hist.diff_holdings(_target(), today, kind="vs_target"),
                       live_ic=_live_ic())
    for key in ("schema_version", "strategy", "status", "asof", "today", "target", "diff",
                "diff_basis", "live_ic", "run_date", "data_source", "disclaimer"):
        assert key in payload, "payload 缺键 %s" % key
    assert payload["schema_version"] == "holdings.report/1"
    assert payload["diff"]["ok"] is True
    assert payload["diff"]["n_added"] == 1 and payload["diff"]["n_removed"] == 1
    json.dumps(payload)                      # 必须可序列化（落盘 JSON 的前提）


def test_html_four_blocks():
    sig = _sig()
    today = rep_mod._snap_of(sig)
    payload = _payload(target=_target(), diff=hist.diff_holdings(_target(), today, kind="vs_target"),
                       live_ic=_live_ic())
    html = rep_mod.render_holdings_html(payload)
    for needle in ("一、今日运行得到的持仓（模型目标）", "二、当前目标持仓（线上应持）",
                   "三、换仓预告", "四、在线 IC / ICIR 监控", "ICIR", "000001.SZ",
                   "600002.SH", "本地查看件"):
        assert needle in html, "HTML 缺 %r" % needle


# --------------------------------------------------------------------------- #
# 2. 落盘
# --------------------------------------------------------------------------- #
def test_write_html_file():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "result", "holdings_20261113.html")
    out = rep_mod.write_holdings_html(
        _payload(target=_target(), diff=hist.diff_holdings(_target(), rep_mod._snap_of(_sig()), kind="vs_target"),
                 live_ic=_live_ic()), path)
    assert out == path and os.path.getsize(path) > 1000, "HTML 未落盘或过小"
    with open(path, encoding="utf-8") as f:
        assert "线上持仓与监控" in f.read()


# --------------------------------------------------------------------------- #
# 3. 无归档（target / diff 为空）
# --------------------------------------------------------------------------- #
def test_no_target_degrades():
    payload = _payload(target=None, diff=None, live_ic=_live_ic(), basis="none")
    assert payload["target"] is None and payload["diff"] is None
    html = rep_mod.render_holdings_html(payload)
    assert "无法定位线上应持" in html
    assert "无可比期" in html       # 三、换仓预告标题里的基准标签
    json.dumps(payload)


# --------------------------------------------------------------------------- #
# 4. 无 IC 快照
# --------------------------------------------------------------------------- #
def test_ic_missing_shows_notes():
    payload = _payload(target=_target(),
                       diff=hist.diff_holdings(_target(), rep_mod._snap_of(_sig()), kind="vs_target"),
                       live_ic=_live_ic(ok=False))
    html = rep_mod.render_holdings_html(payload)
    assert "未生成在线 IC 产物" in html
    assert "四、在线 IC / ICIR 监控" in html


# --------------------------------------------------------------------------- #
# 5. 空仓
# --------------------------------------------------------------------------- #
def test_empty_holdings():
    payload = _payload(target=None, diff=None, live_ic=_live_ic(), sig=_sig(codes=()))
    assert payload["today"]["n"] == 0
    html = rep_mod.render_holdings_html(payload)
    assert "空仓" in html


# --------------------------------------------------------------------------- #
# 6. 失败信号
# --------------------------------------------------------------------------- #
def test_failed_signal():
    sig = _sig(codes=(), status="failed")
    payload = _payload(sig=sig, target=None, diff=None, live_ic=None, basis="none")
    assert payload["status"] == "failed" and payload["error"]
    html = rep_mod.render_holdings_html(payload)
    assert "本次没有可用信号" in html
    assert "scripts/fetch.py" in html        # 保留可复制的修复命令
    json.dumps(payload)


def _main():
    fails = 0
    for name in sorted(n for n in dict(globals()) if n.startswith("test_")):
        try:
            globals()[name]()
            print("  ✓ %s" % name)
        except AssertionError as e:                       # noqa: PERF203
            fails += 1
            print("  ✗ %s：%s" % (name, e))
    print("通过" if not fails else "失败 %d 项" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_main())
