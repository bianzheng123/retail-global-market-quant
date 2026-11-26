# -*- coding: utf-8 -*-
"""统一自检结构（`data/contract/integrity_check.py`）与三家适配自检 — **不联网、不写业务数据**。

覆盖：
  1. `Check` 的状态校验（非法状态直接 `ValueError`，不许静默当成 PASS）；
  2. `ok` 语义：`WARN` 不阻断、`FAIL` 阻断、空报告算通过；
  3. `CheckReport.to_dict()`：`extra` 平铺不丢旧键、统一键优先（不能被 extra 覆盖）；
  4. `summary_lines()`：只打印非 PASS 项、失败时带修复命令；
  5. `gaps.GapReport.to_check_report()`：可补缺口超线上限 → FAIL；无文件超告警线 → 只 WARN；
     且 **`GapReport.to_dict()` 旧结构一个键都不变**（`repair_data` / 面板预检依赖它）；
  6. `wide_verify._check()` 的状态映射（PASS / WARN / FAIL），落盘仍转回 `{name,status,detail}`。

跑法：`python test/data/test_check_report.py`（`python test/run_all.py` 也会收）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data.contract.integrity_check import (  # noqa: E402
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_WARN,
    Check,
    CheckReport,
)


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def case_check_status():
    print("[1] Check 状态校验")
    _check("默认 PASS", Check("x").status == STATUS_PASS)
    _check("ok = 非 FAIL", Check("x", STATUS_PASS).ok and Check("x", STATUS_WARN).ok
           and not Check("x", STATUS_FAIL).ok)
    try:
        Check("x", "OK")        # 大小写/别名都不认，必须显式三态
        _check("非法状态应报错", False, "没有抛异常")
    except ValueError as e:
        _check("非法状态报错且提示可选值", "可选" in str(e), str(e))
    _check("to_dict 三键", Check("x", STATUS_WARN, "读数").to_dict()
           == {"name": "x", "status": "WARN", "detail": "读数"})


def case_report_semantics():
    print("[2] CheckReport 判定与构造")
    rep = CheckReport(dataset="d")
    _check("空报告通过", rep.ok and rep.counts() == {"PASS": 0, "WARN": 0, "FAIL": 0})
    rep.add("a", True, "好")
    rep.add("b", False, "偏离常态", warn=True)
    _check("只有 WARN 仍通过", rep.ok)
    _check("counts", rep.counts() == {"PASS": 1, "WARN": 1, "FAIL": 0}, str(rep.counts()))
    rep.add("c", False, "坏")
    _check("出现 FAIL 即不通过", not rep.ok)
    _check("failures 只含 FAIL", [c.name for c in rep.failures] == ["c"])
    _check("add 返回刚追加的项", rep.checks[-1].name == "c")


def case_to_dict_compat():
    print("[3] to_dict：extra 平铺 + 统一键优先")
    rep = CheckReport(
        dataset="verify", scope="cn", elapsed=1.5,
        extra={"universe": {"n_dates": 3}, "kline": {"coverage_raw_pct": 99.0},
               "ok": "旧值应被覆盖", "dataset": "旧数据集"},
    )
    rep.add("名单覆盖", True, "3 期")
    d = rep.to_dict()
    _check("旧键 universe 保留", d["universe"] == {"n_dates": 3})
    _check("旧键 kline 保留", d["kline"]["coverage_raw_pct"] == 99.0)
    _check("统一键覆盖 extra", d["dataset"] == "verify" and d["ok"] is True)
    _check("checks 是 dict 列表（与旧 wide_verify 同形）",
           d["checks"] == [{"name": "名单覆盖", "status": "PASS", "detail": "3 期"}])
    for k in ("dataset", "ok", "scope", "detail", "fix", "elapsed", "checks"):
        _check(f"统一键 {k} 存在", k in d)


def case_summary():
    print("[4] summary_lines")
    rep = CheckReport(dataset="gap", scope="扫描 100 个单元", elapsed=0.2,
                      detail="财务四表 100 只", fix="python scripts/repair_data.py --scan")
    rep.add("可补缺口", True, "0.00%")
    rep.add("可补缺口2", False, "5.00%")
    lines = rep.summary_lines()
    _check("首行是结论", lines[0].startswith("[gap] 失败"), lines[0])
    _check("只打印非 PASS 项", any("可补缺口2" in x for x in lines)
           and not any("0.00%" in x for x in lines))
    _check("详情与修复命令都在", any("财务四表" in x for x in lines)
           and any("修：" in x for x in lines))
    _check("limit 截断有提示", any("另有" in x for x in rep.summary_lines(limit=0)))


def case_gaps_adapter():
    print("[5] GapReport → CheckReport")
    from data.freshness.gaps import GapReport

    # 可补缺口 5/100 = 5% > 2% 上限 → FAIL；无文件 20% > 10% 告警线 → 但只 WARN
    bad = GapReport(dataset="fundamental", scanned=100,
                    missing_codes=tuple("c%d" % i for i in range(20)),
                    incomplete_codes=("c0", "c1", "c2"),
                    stale_codes=("c3", "c4"),
                    missing_periods={"c3": ("20250630",)}, detail="财务四表 100 只")
    rep = bad.to_check_report(max_repairable_gap_ratio=0.02, warn_missing_file_ratio=0.10)
    _check("可补缺口超线 → 不通过", not rep.ok)
    st = {c.name: c.status for c in rep.checks}
    _check("字段/期级缺口判 FAIL", st["可补缺口"] == STATUS_FAIL, str(st))
    _check("无文件只判 WARN（票级不阻断）", st["无文件"] == STATUS_WARN, str(st))
    _check("缺期样本写进 detail", "缺期样本" in rep.detail, rep.detail)
    _check("失败时给修复命令", "repair_data.py" in rep.fix)

    ok = GapReport(dataset="fundamental", scanned=100, incomplete_codes=("c0",),
                   detail="财务四表 100 只")
    rep2 = ok.to_check_report(max_repairable_gap_ratio=0.02, warn_missing_file_ratio=0.10)
    _check("缺口在阈值内 → 通过", rep2.ok, str(rep2.summary_lines()))

    # 旧结构回归：to_dict 的键集合必须与改造前完全一致
    legacy = set(bad.to_dict())
    _check("GapReport.to_dict 键不变", legacy == {
        "dataset", "scanned", "n_missing", "n_incomplete", "n_stale", "n_gap",
        "ratio", "missing_samples", "incomplete_samples", "stale_samples",
        "missing_periods", "expected_periods", "detail", "notes", "ok"}, str(sorted(legacy)))


def case_wide_verify_check():
    print("[6] wide_verify._check 状态映射")
    from data.store import wide_verify

    _check("通过 → PASS", wide_verify._check("轴一致", True, "ok").status == STATUS_PASS)
    _check("失败 → FAIL", wide_verify._check("轴一致", False, "落后").status == STATUS_FAIL)
    _check("失败+warn → WARN",
           wide_verify._check("当日质量", False, "覆盖低", warn=True).status == STATUS_WARN)
    c = wide_verify._check("轴一致", True, "ok")
    _check("_check 返回 Check（统一结构）", isinstance(c, Check))
    _check("落盘形状不变", c.to_dict() == {"name": "轴一致", "status": "PASS", "detail": "ok"})


def main():
    case_check_status()
    case_report_semantics()
    case_to_dict_compat()
    case_summary()
    case_gaps_adapter()
    case_wide_verify_check()
    print("\n全部通过：统一自检结构（check.py）与 gaps / wide_verify 适配")


if __name__ == "__main__":
    main()
