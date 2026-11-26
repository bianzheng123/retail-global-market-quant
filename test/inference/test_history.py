# -*- coding: utf-8 -*-
"""历史产物对比自检（`src/inference/history.py`）：归档截断 / 调仓日定位 / 完整 diff / 在线 IC。

跑法：`python test/inference/test_history.py`（`python test/run_all.py` 自动收集）。

**不读 `data/`**：执行日列表（`_execution_days`）打桩成固定值，归档全部写在 `tempfile.mkdtemp()` 下。

覆盖：
  1. `load_archive(before=)` 严格截断：晚于当前信号日的归档**绝不**进入结果（防前视）
  2. 两次调仓的完整 diff：新增 / 剔除 / 保留（名次与仓位变化）/ 只数净增减
  3. 只有一次调仓记录 → `ok=False` + 「仅 1 次调仓记录」
  4. 归档为空 → `ok=False` + 「首次运行」
  5. 信号日归档缺失 → 退化执行日当天归档 + 一条 note
  6. 旧口径 `status="stale"` 归档仍可读入（2026-11-13 前的文件）
  7. 今日即调仓日 → drift 提示见上、不重复罗列
  8. 今日 top N vs 最近调仓日：新增/剔除按今日持仓口径
  9. 在线 IC：正常快照（告警排前）/ 文件缺失 / `through` 晚于信号日（整块跳过）
"""
import json
import os
import shutil
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import inference.history as hist  # noqa: E402
from inference.contract import Holding, StrategySignal  # noqa: E402


# --------------------------------------------------------------------------- #
# 造样本
# --------------------------------------------------------------------------- #
def _archive(root, day, codes, *, is_rebalance=False, prev="", status="ok"):
    """往 `<root>/result/signal_<day>.json` 写一份归档（口径同 `output.signal_path`）。"""
    d = os.path.join(root, "result")
    os.makedirs(d, exist_ok=True)
    n = len(codes) or 1
    rec = {
        "schema_version": "inference.signal/3", "strategy": "样例", "kind": "multi_factor",
        "market": "cn", "status": status, "asof": day, "latest_trade_day": day,
        "stock_weight": 1.0, "cash_weight": 0.0, "is_rebalance": is_rebalance,
        "n_holdings": len(codes), "positions_sum": 1.0,
        "holdings": [{"rank": i + 1, "code": c, "name": c, "position": 1.0 / n}
                     for i, c in enumerate(codes)],
        "scores_head": [],
        "rebalance": {"mode": "weekly", "is_rebalance": is_rebalance,
                      "prev_rebalance": prev, "next_rebalance": ""},
        "notes": [], "error": "", "provenance": {},
    }
    with open(os.path.join(d, "signal_%s.json" % day), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False)


def _today(asof, codes, *, is_rebalance=False, prev=""):
    """当前信号（今日重算 top N）。"""
    n = len(codes) or 1
    return StrategySignal(
        strategy="样例", kind="multi_factor", market="cn", status="ok", asof=asof,
        latest_trade_day=asof, stock_weight=1.0, cash_weight=0.0,
        is_rebalance=is_rebalance,
        rebalance={"mode": "weekly", "is_rebalance": is_rebalance,
                   "prev_rebalance": prev, "next_rebalance": ""},
        holdings=[Holding(rank=i + 1, code=c, name=c, position=1.0 / n)
                  for i, c in enumerate(codes)],
    )


class _ExecDays:
    """把执行日序列打桩成固定值（不读 `data/meta/trade_cal`）。"""

    def __init__(self, days):
        self.days = list(days)

    def __enter__(self):
        self._old = hist._execution_days
        hist._execution_days = lambda mode: list(self.days)
        return self

    def __exit__(self, *exc):
        hist._execution_days = self._old
        return False


class _Tmp:
    def __enter__(self):
        self.root = tempfile.mkdtemp(prefix="hist_")
        return self.root

    def __exit__(self, *exc):
        shutil.rmtree(self.root, ignore_errors=True)
        return False


# --------------------------------------------------------------------------- #
# 归档读取
# --------------------------------------------------------------------------- #
def test_load_archive_truncates_before():
    """晚于当前信号日的归档不能进入结果（`predict_replay --date` 的前视防线）。"""
    with _Tmp() as root:
        _archive(root, "20261023", ["A", "B"])
        _archive(root, "20261027", ["X"])          # 未来归档
        got = hist.load_archive(root, before="20261026")
        assert [s.asof for s in got] == ["20261023"], [s.asof for s in got]
        assert all(s.asof < "20261026" for s in got)


def test_load_archive_skips_failed_and_reads_legacy_stale():
    """失败归档跳过；旧口径 `stale` 保留（当时确实算出了持仓）。"""
    with _Tmp() as root:
        _archive(root, "20261022", ["A"], status="failed")
        _archive(root, "20261023", ["A", "B"], status="stale")
        got = hist.load_archive(root, before="20261026")
        assert [s.asof for s in got] == ["20261023"]
        assert got[0].status == "stale"


# --------------------------------------------------------------------------- #
# 调仓日变化
# --------------------------------------------------------------------------- #
def test_rebalance_change_full_diff():
    """上一调仓日（1016）→ 最近调仓日（1023）：新增/剔除/保留与只数变化。"""
    with _Tmp() as root, _ExecDays(["20261019", "20261026"]):
        _archive(root, "20261016", ["A", "B", "C"])
        _archive(root, "20261023", ["A", "C", "D"])
        sig = _today("20261027", ["A", "C", "D"], prev="20261026")
        d = hist.rebalance_change(root, sig)
    assert d["ok"] is True, d["notes"]
    assert d["base"]["asof"] == "20261016" and d["other"]["asof"] == "20261023"
    assert [h["code"] for h in d["added"]] == ["D"]
    assert [h["code"] for h in d["removed"]] == ["B"]
    assert [h["code"] for h in d["kept"]] == ["A", "C"]
    assert d["n_delta"] == 0 and d["n_added"] == 1 and d["n_removed"] == 1
    assert d["stock_weight"]["delta"] == 0.0


def test_rebalance_change_rank_and_position_delta():
    """保留个股要带名次与仓位的前后值与差值。"""
    with _Tmp() as root, _ExecDays(["20261019", "20261026"]):
        _archive(root, "20261016", ["A", "B"])     # A 第 1、B 第 2，各 50%
        _archive(root, "20261023", ["B", "A"])
        sig = _today("20261027", ["B", "A"], prev="20261026")
        d = hist.rebalance_change(root, sig)
    kept = {h["code"]: h for h in d["kept"]}
    assert kept["A"]["prev_rank"] == 1 and kept["A"]["rank"] == 2
    assert kept["A"]["rank_delta"] == 1
    assert abs(kept["A"]["position_delta"]) < 1e-9


def test_rebalance_change_single_record():
    with _Tmp() as root, _ExecDays(["20261026"]):
        _archive(root, "20261023", ["A", "B"])
        sig = _today("20261027", ["A", "B"], prev="20261026")
        d = hist.rebalance_change(root, sig)
    assert d["ok"] is False
    assert any("仅 1 次调仓记录" in n for n in d["notes"]), d["notes"]


def test_rebalance_change_empty_archive():
    with _Tmp() as root, _ExecDays(["20261026"]):
        sig = _today("20261027", ["A"], prev="20261026")
        d = hist.rebalance_change(root, sig)
    assert d["ok"] is False
    assert any("首次运行" in n for n in d["notes"]), d["notes"]


def test_signal_day_missing_falls_back_to_exec_day():
    """上一调仓日（1019）的信号日归档缺失 → 用执行日当天归档代替，并留下 note。"""
    with _Tmp() as root, _ExecDays(["20261019", "20261026"]):
        _archive(root, "20261019", ["A", "B"])     # 执行日当天（无 1016 的信号日归档）
        _archive(root, "20261023", ["A", "C"])
        sig = _today("20261027", ["A", "C"], prev="20261026")
        d = hist.rebalance_change(root, sig)
    assert d["ok"] is True, d["notes"]
    assert d["base"]["asof"] == "20261019"
    assert any("已用执行日当天归档代替" in n for n in d["notes"]), d["notes"]


def test_rebalance_change_daily_strategy_is_skipped():
    """`is_rebalance` 为 None（无固定调仓日）→ 不做对比。"""
    with _Tmp() as root:
        sig = _today("20261027", ["A"])
        sig.is_rebalance = None
        sig.rebalance = {}
        d = hist.rebalance_change(root, sig)
    assert d["ok"] is False and any("没有固定调仓日" in n for n in d["notes"])


# --------------------------------------------------------------------------- #
# 今日 top N vs 最近调仓日
# --------------------------------------------------------------------------- #
def test_model_drift_on_rebalance_day_points_up():
    with _Tmp() as root, _ExecDays(["20261026"]):
        sig = _today("20261026", ["A"], is_rebalance=True, prev="20261019")
        d = hist.model_drift(root, sig)
    assert d["ok"] is False
    assert any("今日即调仓日" in n for n in d["notes"]), d["notes"]


def test_model_drift_full_diff():
    with _Tmp() as root, _ExecDays(["20261019", "20261026"]):
        _archive(root, "20261023", ["A", "B"])
        sig = _today("20261027", ["A", "E"], prev="20261026")   # 今日模型想换掉 B
        d = hist.model_drift(root, sig)
    assert d["ok"] is True, d["notes"]
    assert d["base"]["asof"] == "20261023"
    assert [h["code"] for h in d["added"]] == ["E"]
    assert [h["code"] for h in d["removed"]] == ["B"]
    assert d["kept"][0]["code"] == "A"


# --------------------------------------------------------------------------- #
# 在线 IC
# --------------------------------------------------------------------------- #
def _ic(root, through="20261023", rows=None):
    d = os.path.join(root, "result", "live_ic")
    os.makedirs(d, exist_ok=True)
    rows = rows or [
        {"factor_id": "f_b", "n": 100, "ic_last": 0.1, "ic_roll60": 0.01, "pct60": 0.5,
         "ic_roll120": 0.02, "pct120": 0.6, "neg_streak": 0, "last3": "+0.1", "alert": False},
        {"factor_id": "f_a", "n": 100, "ic_last": -0.2, "ic_roll60": -0.03, "pct60": 0.05,
         "ic_roll120": -0.01, "pct120": 0.1, "neg_streak": 3, "last3": "-0.2", "alert": True},
    ]
    payload = {"strategy_id": "样例", "through": through, "rebalance_frequency": "weekly",
               "forward_days": 5, "windows": [60, 120], "pct_threshold": 0.2,
               "neg_streak": 3, "n_factors": len(rows),
               "n_alert": sum(1 for r in rows if r["alert"]),
               "alerts": [r for r in rows if r["alert"]], "summary": rows}
    with open(os.path.join(d, "summary_latest.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def test_live_ic_ok_and_alert_first():
    with _Tmp() as root:
        _ic(root)
        got = hist.load_live_ic(root, asof="20261027")
    assert got["ok"] is True and got["through"] == "20261023"
    assert got["forward_days"] == 5 and got["windows"] == [60, 120]
    assert [r["factor_id"] for r in got["rows"]] == ["f_a", "f_b"]   # 告警排前
    assert got["n_alert"] == 1


def test_live_ic_missing_file():
    with _Tmp() as root:
        got = hist.load_live_ic(root, asof="20261027")
    assert got["ok"] is False and got["rows"] == []
    assert any("未生成在线 IC" in n for n in got["notes"]), got["notes"]


def test_live_ic_future_through_is_skipped():
    """IC 快照晚于当前信号日（复现历史日）→ 整块跳过，不展示未来数据。"""
    with _Tmp() as root:
        _ic(root, through="20261030")
        got = hist.load_live_ic(root, asof="20261027")
    assert got["ok"] is False and got["rows"] == []
    assert any("晚于本页信号日" in n for n in got["notes"]), got["notes"]


def _candidates(root, day, n=3):
    """往 `<root>/result/candidates_<day>.json` 写一份候选股归档（口径同 `write_artifacts`）。"""
    d = os.path.join(root, "result")
    os.makedirs(d, exist_ok=True)
    rec = {"asof": day, "pool": "小市值低流动指数", "n": n,
           "rows": [{"rank": i + 1, "code": "00000%d.SZ" % (i + 1), "name": "样例%d" % (i + 1),
                     "score": 1.0 - 0.1 * i} for i in range(n)]}
    with open(os.path.join(d, "candidates_%s.json" % day), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False)


def test_load_candidates_ok():
    """候选股归档按信号日读：行序 / 池名 / 条数原样返回。"""
    with _Tmp() as root:
        _candidates(root, "20261030")
        got = hist.load_candidates(root, "20261030")
    assert got["ok"] is True and got["n"] == 3 and got["pool"] == "小市值低流动指数"
    assert [r["code"] for r in got["rows"]] == ["000001.SZ", "000002.SZ", "000003.SZ"]
    assert all("universe_rank" not in r for r in got["rows"]), \
        "候选股归档只允许池内字段（不得再有全市场名次）"


def test_load_candidates_missing_and_no_asof():
    """缺归档 / 没给信号日：`ok=False` + 一句原因，绝不抛异常（不阻断发信）。"""
    with _Tmp() as root:
        got = hist.load_candidates(root, "20261030")
        assert got["ok"] is False and got["rows"] == []
        assert any("没有归档候选股" in n for n in got["notes"]), got["notes"]
        got2 = hist.load_candidates(root, "")
        assert got2["ok"] is False
        assert any("不知道该读哪一期" in n for n in got2["notes"]), got2["notes"]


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
    print(f"[inference.history] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
