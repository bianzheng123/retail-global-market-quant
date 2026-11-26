# -*- coding: utf-8 -*-
"""面板重算后的硬校验（`factors/panels/updater.py::verify_fresh`）自检。

线上口径（2026-11-13 用户决议）：**每天推理，日频 / 周频因子过期就必须报错**。
`prepare()` 先把最近 `PANEL_VERIFY_DAYS` 个交易日重算一遍，再由 `verify_fresh()` 判
「最后健康日 >= 应到日」；月频 / 季频因子按发布节奏天然滞后，不参与判定。

跑法：`python test/inference/test_panel_verify.py`（`python test/run_all.py` 自动收集）。

**不读 `data/`**：`_universe_and_days` / `freq_of` / `panel_abs` / `health` 全部打桩，
面板文件用临时文件冒充。
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.factors.panels import updater  # noqa: E402

_DAYS = ["20261110", "20261111", "20261112", "20261113"]


class _StubCatalog:
    """只回答「因子观测频率」。"""

    def __init__(self, freqs):
        self.freqs = freqs

    def freq_of(self, fid):
        return self.freqs[fid]


class _StubHealth:
    """只回答「最后健康日 / 应到日」。"""

    def __init__(self, lhd, need):
        self.lhd, self.need = lhd, need

    def last_healthy_day(self, path):
        return self.lhd.get(os.path.basename(path))

    def need_through(self, fid, days=None):
        return self.need.get(fid)


class _Patch:
    """把 `verify_fresh` 依赖的四个外部件换成桩（进出各一次，别散落）。"""

    def __init__(self, *, freqs, lhd, need, panel_paths, tmp):
        self.args = dict(freqs=freqs, lhd=lhd, need=need, panel_paths=panel_paths, tmp=tmp)
        self.saved = {}

    def __enter__(self):
        a = self.args
        for f in a["panel_paths"].values():             # 让 os.path.exists 为真
            open(f, "w", encoding="utf-8").close()
        self.saved = {k: getattr(updater, k) for k in ("_universe_and_days", "catalog",
                                                       "health", "presets")}
        updater._universe_and_days = lambda strategy, through_day=None: ({}, {}, [], _DAYS)
        updater.catalog = _StubCatalog(a["freqs"])
        updater.health = _StubHealth(a["lhd"], a["need"])
        updater.presets = type("P", (), {"panel_abs": staticmethod(
            lambda panel, fid: a["panel_paths"][fid])})
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(updater, k, v)
        return False


def _strategy(fids):
    return {"model": {"factors": [{"factor_id": fid, "panel": "p"} for fid in fids]}}


def test_all_caught_up_returns_empty():
    """日频 / 周频面板都追到应到日 → 空列表（不打扰主链路）。"""
    tmp = tempfile.mkdtemp()
    panels = {fid: os.path.join(tmp, fid + ".parquet") for fid in ("f_a", "f_b")}
    with _Patch(freqs={"f_a": "daily", "f_b": "weekly"},
                lhd={"f_a.parquet": "20261113", "f_b.parquet": "20261113"},
                need={"f_a": "20261113", "f_b": "20261113"},
                panel_paths=panels, tmp=tmp):
        assert updater.verify_fresh(_strategy(["f_a", "f_b"])) == []


def test_stale_daily_factor_is_reported():
    """日频因子落后 1 个交易日 → 报出来（线上会因此判 failed）。"""
    tmp = tempfile.mkdtemp()
    panels = {"f_a": os.path.join(tmp, "f_a.parquet"), "f_b": os.path.join(tmp, "f_b.parquet")}
    with _Patch(freqs={"f_a": "daily", "f_b": "daily"},
                lhd={"f_a.parquet": "20261113", "f_b.parquet": "20261112"},
                need={"f_a": "20261113", "f_b": "20261113"},
                panel_paths=panels, tmp=tmp):
        bad = updater.verify_fresh(_strategy(["f_a", "f_b"]))
    assert [r["factor_id"] for r in bad] == ["f_b"], bad
    assert bad[0]["freq"] == "daily"
    assert bad[0]["last_healthy_day"] == "20261112"
    assert bad[0]["need_through"] == "20261113"


def test_low_freq_factor_not_judged():
    """月频 / 季频天然滞后，不参与「逐日追平」判定。"""
    tmp = tempfile.mkdtemp()
    panels = {"f_m": os.path.join(tmp, "f_m.parquet")}
    with _Patch(freqs={"f_m": "monthly"},
                lhd={"f_m.parquet": "20260930"},
                need={"f_m": "20261113"},
                panel_paths=panels, tmp=tmp):
        assert updater.verify_fresh(_strategy(["f_m"])) == []


def test_missing_panel_is_reported():
    """面板文件不存在 → 报出来（名字里保留「无面板」，便于人读定位）。"""
    tmp = tempfile.mkdtemp()
    panels = {"f_a": os.path.join(tmp, "f_a.parquet")}
    with _Patch(freqs={"f_a": "daily"},
                lhd={}, need={"f_a": "20261113"}, panel_paths=panels, tmp=tmp):
        bad = updater.verify_fresh(_strategy(["f_a"]))
    assert len(bad) == 1 and "无面板" in bad[0]["last_healthy_day"], bad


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
    print(f"[panel_verify] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
