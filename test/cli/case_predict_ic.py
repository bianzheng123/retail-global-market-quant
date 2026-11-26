# -*- coding: utf-8 -*-
"""`test/predict_ic.py` 的入口契约：逐份隔离、全部失败才非零、`--no-mail` → notify=False。"""
import os


def test_all_failed_returns_nonzero(load_entry, run_entry, monkeypatch, samples):
    mod = load_entry("predict_ic")
    path = os.path.join(samples, "predict.yaml")
    monkeypatch.setattr(mod.live_registry, "resolve_targets", lambda arg: [path, path])
    monkeypatch.setattr(mod, "run_one",
                        lambda *a, **k: (_ for _ in ()).throw(SystemExit("boom")))
    rc, out, _err = run_entry(mod, ["--strategy", path])
    assert rc == 1
    assert "失败" in out


def test_partial_failure_returns_zero(load_entry, run_entry, monkeypatch, samples):
    """单份失败不影响其余（全部失败才非零）。"""
    mod = load_entry("predict_ic")
    path = os.path.join(samples, "predict.yaml")
    monkeypatch.setattr(mod.live_registry, "resolve_targets", lambda arg: [path, path])
    calls = {"n": 0}

    def _run_one(p, through=None, out_dir=None, no_mail=False):
        calls["n"] += 1
        if calls["n"] == 1:
            raise SystemExit("第一份炸了")
        return None

    monkeypatch.setattr(mod, "run_one", _run_one)
    rc, out, _err = run_entry(mod, ["--strategy", path])
    assert rc == 0
    assert calls["n"] == 2          # 第二份照跑
    assert "✗" in out


def test_no_mail_maps_to_notify_false(load_entry, monkeypatch, samples):
    mod = load_entry("predict_ic")
    seen = {}
    monkeypatch.setattr(mod.live_ic, "run_ic",
                        lambda path, through=None, out_dir=None, notify=True:
                        seen.update(notify=notify, through=through, out_dir=out_dir) or {})
    mod.run_one(os.path.join(samples, "predict.yaml"), through="20261027",
                out_dir="OUT", no_mail=True)
    assert seen == {"notify": False, "through": "20261027", "out_dir": "OUT"}


def test_notify_default_true(load_entry, monkeypatch, samples):
    mod = load_entry("predict_ic")
    seen = {}
    monkeypatch.setattr(mod.live_ic, "run_ic",
                        lambda path, through=None, out_dir=None, notify=True:
                        seen.update(notify=notify) or {})
    mod.run_one(os.path.join(samples, "predict.yaml"), no_mail=False)
    assert seen["notify"] is True
