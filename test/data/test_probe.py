# -*- coding: utf-8 -*-
"""低频数据探测闸门（`data/freshness/probe.py` + `data/freshness/lazy.py::due(probe=...)`）自检 — **不联网**。

覆盖：
  1. 财务探测：源上最新报告期 **大于** 本地 → 有新数据；**等于** → 无新数据（跳过）；
  2. 财务探测：接口异常 → **放行**（宁多抓，不漏数）；
  3. 两融 / 期货探测：按期望日返回非空 → 有新数据；空 → 无新数据；无期望日 → 放行；
  4. `has_new()`：未登记步骤 / 开关关闭 / 探测抛异常 → 一律放行；
  5. `lazy.due(probe=False)` 与旧行为一致（只看时间闸门，不联网）。

跑法：`python test/data/test_probe.py`（`python test/run_all.py` 也会收）。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

import pandas as pd  # noqa: E402

from data.freshness import lazy, probe  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def _fake_call(mapping):
    """替换 `probe._call`：按接口名返回预置对象（DataFrame / 异常）。"""

    def _call(api_name, **kwargs):
        v = mapping[api_name]
        if isinstance(v, Exception):
            raise v
        return v

    return _call


def _local_fin(max_period):
    """造一个本地财务文件（`util.io` 编码），返回 fin_dir。"""
    from common.util.io import save_json

    d = tempfile.mkdtemp(prefix="probe_fin_")
    rec = {t: [{"end_date": max_period, "ann_date": max_period}] for t in
           ("income", "fina", "balance", "cashflow")}
    save_json(rec, os.path.join(d, "600000.SH.parquet"))
    return d


def case_fundamental():
    print("[1] 财务探测：源 vs 本地报告期比对")
    fin_dir = _local_fin("20260930")
    cfg = {"probe_code": "600000.SH", "lookback_years": 2, "enabled": 1}
    orig_call, orig_fin = probe._call, None
    from data.store import paths as data_config

    orig_fin = data_config.FIN_DATA_DIR
    data_config.FIN_DATA_DIR = fin_dir
    try:
        # 1.1 源上更新 → 有新数据
        probe._call = _fake_call({"income": pd.DataFrame({"end_date": ["20260331", "20260630",
                                                                     "20260930", "20261231"]})})
        ok, why = probe.probe_fundamental("", cfg=cfg)
        _check("源 > 本地 → 有新数据", ok is True and "20261231" in why, why)

        # 1.2 源 = 本地 → 无新数据
        probe._call = _fake_call({"income": pd.DataFrame({"end_date": ["20260630", "20260930"]})})
        ok, why = probe.probe_fundamental("", cfg=cfg)
        _check("源 == 本地 → 无新数据", ok is False, why)

        # 1.3 接口异常 → 放行
        probe._call = _fake_call({"income": RuntimeError("boom")})
        ok, why = probe.probe_fundamental("", cfg=cfg)
        _check("异常 → 放行", ok is True and "探测失败" in why, why)

        # 1.4 源返回空 → 放行
        probe._call = _fake_call({"income": pd.DataFrame()})
        ok, why = probe.probe_fundamental("", cfg=cfg)
        _check("源空 → 放行", ok is True, why)
    finally:
        probe._call = orig_call
        data_config.FIN_DATA_DIR = orig_fin


def case_daily():
    print("[2] 两融 / 期货探测：按期望日判非空")
    cfg = {"enabled": 1}
    orig = probe._call
    try:
        probe._call = _fake_call({"margin_detail": pd.DataFrame({"x": [1, 2]})})
        _check("两融非空 → 有新数据", probe.probe_capital_flow("20261109", cfg=cfg)[0] is True)
        probe._call = _fake_call({"margin_detail": pd.DataFrame()})
        ok, why = probe.probe_capital_flow("20261109", cfg=cfg)
        _check("两融空 → 无新数据", ok is False and "未发布" in why, why)
        _check("无期望日 → 放行", probe.probe_capital_flow("", cfg=cfg)[0] is True)

        probe._call = _fake_call({"fut_daily": pd.DataFrame({"x": [1]})})
        _check("期货非空 → 有新数据", probe.probe_futures("20261109", cfg=cfg)[0] is True)
        probe._call = _fake_call({"fut_daily": pd.DataFrame()})
        _check("期货空 → 无新数据", probe.probe_futures("20261109", cfg=cfg)[0] is False)
    finally:
        probe._call = orig


def case_has_new_and_lazy():
    print("[3] has_new 的放行规则 + lazy 探测闸门")
    orig = probe._call
    try:
        _check("未登记步骤 → 放行", probe.has_new("no_such_step", "20261109", cfg={"enabled": 1})[0]
               is True)
        probe._call = _fake_call({"margin_detail": pd.DataFrame()})
        ok, why = probe.has_new("capital_flow", "20261109", cfg={"enabled": 1})
        _check("登记步骤无新数据 → 不放行", ok is False, why)
        ok, why = probe.has_new("capital_flow", "20261109", cfg={"enabled": 0})
        _check("探测关闭 → 放行", ok is True and "已关闭" in why, why)
        probe._call = _fake_call({"margin_detail": RuntimeError("boom")})
        _check("探测异常 → 放行", probe.has_new("capital_flow", "20261109",
                                            cfg={"enabled": 1})[0] is True)
    finally:
        probe._call = orig

    # 3.5 时间闸门不通过时**根本不探测**；probe=False 时行为与旧版一致
    d = tempfile.mkdtemp(prefix="lazy_wm_")
    path = os.path.join(d, "wm.json")
    lazy.write_watermark("fundamental", last_fetch_day="20261101",
                         last_data_day="20260930", path=path)
    ok, why = lazy.due("fundamental", expected="20261109", frontier="20261106",
                       today="20261102", budget_left=1, path=path, probe=False)
    _check("probe=False + 间隔不足 → 跳过", ok is False and "距上次" in why, why)
    ok, why = lazy.due("fundamental", expected="20261109", frontier="20261106",
                       today="20261109", budget_left=1, path=path, probe=False)
    _check("probe=False + 到期 → 放行（旧行为）", ok is True and "到期" in why, why)
    ok, why = lazy.due("fundamental", expected="20261109", frontier="20261109",
                       today="20261109", budget_left=1, path=path, probe=False)
    _check("已最新 → 跳过", ok is False and "已最新" in why, why)


def main():
    case_fundamental()
    case_daily()
    case_has_new_and_lazy()
    print("\n全部通过（test/data/test_probe.py）")


if __name__ == "__main__":
    main()
