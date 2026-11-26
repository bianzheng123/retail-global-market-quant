# -*- coding: utf-8 -*-
"""三接口门面（`data/sources/modes.py`）自检 — **不联网、不写业务数据**。

覆盖：
  1. `params_for()`：模式 → 参数只取**第一个命中**（不同数据集开关名不同：
     kline 用 `refresh`、fundamental 用 `force`），调用方显式给的参数优先；
  2. `incremental()` / `full()` 委派：参数与模式正确传到 `guard.run_entry`；
  3. `full()` 对「没有存量开关」的数据集给出 `mode_note`，不静默假装全量重建；
  4. `lazy()`：非懒数据集报错；未到期返回 skipped 且**不调入口**；
     到期且成功才写水位；入口失败不写水位（次日重试）；
  5. `MODES` 与 `dataset_registry` 的 `mode` 标注一致（每个 lazy 条目都能被 `lazy()` 认领）。

跑法：`python test/data/test_modes.py`（`python test/run_all.py` 也会收）。
"""
import contextlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data.sources import guard, modes, dataset_registry  # noqa: E402
from data.sources.fetch_contract import MODES, FetchResult  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


@contextlib.contextmanager
def _patch(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _stub_entry(recorder, result=None):
    """把 `guard.run_entry` 换成记录器（不打桩入口函数本身，避免联网）。"""
    def _fake(dataset, params=None, **kwargs):
        recorder.append((dataset, dict(params or {}), dict(kwargs)))
        return result or FetchResult(dataset=str(dataset))

    with _patch(guard, "run_entry", _fake):
        yield recorder


def case_params():
    print("[1] 模式 → 参数（只取第一个命中）")
    # A 股日线入口签名里没有 refresh：增量内置、存量无开关 → 空参数（如实标注）
    _check("kline 增量 → 无开关（入口内置增量）",
           modes.params_for("kline/cn_daily", "incremental") == {},
           str(modes.params_for("kline/cn_daily", "incremental")))
    _check("kline 存量 → 无开关（只能删文件重抓）",
           modes.params_for("kline/cn_daily", "snapshot") == {},
           str(modes.params_for("kline/cn_daily", "snapshot")))
    # fundamental 没有 refresh，候选里的第一个命中是 force
    _check("fundamental 增量 → force=False（没有 refresh 开关）",
           modes.params_for("fundamental/cn_finance", "incremental") == {"force": False},
           str(modes.params_for("fundamental/cn_finance", "incremental")))
    _check("fundamental 存量 → force=True",
           modes.params_for("fundamental/cn_finance", "snapshot") == {"force": True},
           str(modes.params_for("fundamental/cn_finance", "snapshot")))
    # capital_flow 有 refresh
    _check("capital_flow 增量 → refresh=False",
           modes.params_for("capital/cn_flow", "incremental") == {"refresh": False},
           str(modes.params_for("capital/cn_flow", "incremental")))
    _check("capital_flow 存量 → refresh=True",
           modes.params_for("capital/cn_flow", "snapshot") == {"refresh": True},
           str(modes.params_for("capital/cn_flow", "snapshot")))
    _check("懒抓不改参数", modes.params_for("fundamental/cn_finance", "lazy") == {})
    _check("调用方显式参数优先",
           modes.params_for("capital/cn_flow", "snapshot", {"refresh": False})
           == {"refresh": False})
    try:
        modes.params_for("kline/cn_daily", "bogus")
        _check("未知模式应报错", False, "没有抛 SystemExit")
    except SystemExit as e:
        _check("未知模式报错并给可选值", "incremental" in str(e), str(e))


def case_modes_vocab():
    print("[2] 模式词表与注册表一致")
    _check("MODES 三项", tuple(MODES) == ("incremental", "snapshot", "lazy"), str(MODES))
    lazy_entries = [e for e in dataset_registry.ENTRIES if e.mode == "lazy"]
    _check("懒抓条目非空", bool(lazy_entries))
    for e in lazy_entries:
        _check(f"{e.key} 的 lazy_step 可被门面认领", bool(e.lazy_step), e.key)
    _check("其它条目不挂 lazy_step",
           all(not e.lazy_step for e in dataset_registry.ENTRIES if e.mode != "lazy"))
    n_inc = sum(1 for e in dataset_registry.ENTRIES if e.mode == "incremental")
    _check("增量是缺省模式（多数条目）", n_inc >= 15, str(n_inc))
    _check("快照类已登记", sum(1 for e in dataset_registry.ENTRIES if e.mode == "snapshot") >= 5)
    _check("懒抓类三个", sum(1 for e in dataset_registry.ENTRIES if e.mode == "lazy") == 3)


def case_incremental_full():
    print("[3] incremental / full 委派")
    rec = []
    with _stub_entry(rec):
        modes.incremental("capital/cn_flow", {"codes": "600000.SH"})
        modes.full("capital/cn_flow")
    _check("两次调用", len(rec) == 2, str(rec))
    _check("增量参数", rec[0][1] == {"codes": "600000.SH", "refresh": False}, str(rec[0]))
    _check("存量参数", rec[1][1] == {"refresh": True}, str(rec[1]))
    _check("cmd 标出模式", rec[1][2].get("cmd", "").startswith("snapshot:"), str(rec[1][2]))

    # 没有存量开关的数据集：不静默假装全量重建（A 股日线只能删文件重抓）
    rec2 = []
    with _stub_entry(rec2):
        rep = modes.full("kline/cn_daily", {"codes": "600000.SH"})
    _check("无开关时参数原样", rec2[0][1] == {"codes": "600000.SH"}, str(rec2[0]))
    _check("给出 mode_note", "没有存量开关" in str(rep.detail.get("mode_note")), str(rep.detail))

    rec3 = []
    with _stub_entry(rec3):
        rep3 = modes.full("store.us_shard", {"lookback": 10})
    _check("归并类同样无开关", rec3[0][1] == {"lookback": 10}, str(rec3[0]))
    _check("归并类也给 mode_note", "没有存量开关" in str(rep3.detail.get("mode_note")))


def case_lazy():
    print("[4] lazy：四道闸 + 水位")
    from data.freshness import lazy as lazy_mod

    # 非懒数据集直接报错（配错 dataset_registry 会在这里暴露）
    try:
        modes.lazy("kline/cn_daily")
        _check("非懒数据集应报错", False, "没有抛 SystemExit")
    except SystemExit as e:
        _check("非懒数据集报错并给可选值", "fundamental" in str(e), str(e))

    # 未到期：不调入口、返回 skipped
    calls, marks = [], []
    with _patch(lazy_mod, "due", lambda step, **kw: (False, "已最新 20261111")), \
         _patch(lazy_mod, "write_watermark",
                lambda step, **kw: marks.append((step, kw))):
        with _stub_entry(calls):
            rep = modes.lazy("fundamental/cn_finance", market="cn")
    _check("未到期不调入口", not calls, str(calls))
    _check("未到期返回 skipped", rep.skipped == 1 and rep.ok, f"{rep.skipped}/{rep.ok}")
    _check("原因写进 detail", rep.detail.get("reason") == "已最新 20261111", str(rep.detail))
    _check("未到期不写水位", not marks, str(marks))

    # 到期且成功：调入口 + 写水位
    calls, marks = [], []
    with _patch(lazy_mod, "due", lambda step, **kw: (True, "距上次 8 天到期")), \
         _patch(lazy_mod, "write_watermark",
                lambda step, **kw: marks.append((step, kw))):
        with _stub_entry(calls):
            rep = modes.lazy("fundamental/cn_finance", market="cn", frontier="20261110")
    _check("到期调入口", len(calls) == 1, str(calls))
    _check("写水位一次", len(marks) == 1 and marks[0][0] == "fundamental", str(marks))
    _check("水位带 last_fetch_day", bool(marks[0][1].get("last_fetch_day")), str(marks[0][1]))
    _check("detail 标记 run", rep.detail.get("lazy") == "run", str(rep.detail))

    # 到期但入口失败：不写水位（次日重试）
    calls, marks = [], []
    bad = FetchResult(dataset="fundamental/cn_finance", ok=False, detail={"reason": "源未发布"})
    with _patch(lazy_mod, "due", lambda step, **kw: (True, "到期")), \
         _patch(lazy_mod, "write_watermark", lambda step, **kw: marks.append((step, kw))):
        with _stub_entry(calls, result=bad):
            rep = modes.lazy("fundamental/cn_finance", market="cn")
    _check("失败不写水位", not marks, str(marks))
    _check("detail 标记 fail", rep.detail.get("lazy") == "fail", str(rep.detail))


def main():
    case_params()
    case_modes_vocab()
    case_incremental_full()
    case_lazy()
    print("\n全部通过（test/data/test_modes.py）")


if __name__ == "__main__":
    main()
