# -*- coding: utf-8 -*-
"""`test/report.py` 的入口契约：目录缺省取自 `load_inputs`、参数原样透传给 `wfo_report.build`。

2026-11-15：报告只剩滚动样本外一份（`wfo_report.build(result_dir, doc_dir, title=...)`），
单次切分报告的 `--min-excess` / `pool_label` / `pool_desc` 参数随之删除。
"""
from types import SimpleNamespace


def _fake_inputs(**over):
    """`load_inputs` 的返回值只用到这几个属性（spec.report.title 供标题兜底）。"""
    base = dict(result_dir="RESULT_DIR", doc_dir="DOC_DIR",
                pool_label="样例池", pool_slug="sample_pool",
                spec=SimpleNamespace(report=SimpleNamespace(title="yaml 标题")))
    base.update(over)
    return SimpleNamespace(**base)


def test_dirs_default_from_train_spec_and_args_passed_through(load_entry, run_entry,
                                                            monkeypatch, samples):
    mod = load_entry("report")
    monkeypatch.setattr(mod, "load_inputs", lambda path: _fake_inputs())
    seen = {}
    monkeypatch.setattr(mod, "build_report",
                        lambda *a, **k: seen.update(args=a, kwargs=k))

    rc, _out, _err = run_entry(mod, [samples + "/train.yaml", "--title", "标题覆盖"])
    assert rc == 0
    assert seen["args"][0] == "RESULT_DIR"          # result_dir 缺省取 load_inputs
    assert seen["args"][1] == "DOC_DIR"             # doc_dir 缺省取 load_inputs
    assert seen["kwargs"]["title"] == "标题覆盖"     # --title 覆盖 yaml


def test_explicit_dirs_win(load_entry, run_entry, monkeypatch, samples):
    mod = load_entry("report")
    monkeypatch.setattr(mod, "load_inputs", lambda path: _fake_inputs())
    seen = {}
    monkeypatch.setattr(mod, "build_report", lambda *a, **k: seen.update(args=a))

    rc, _out, _err = run_entry(mod, [samples + "/train.yaml",
                                     "--result-dir", "R2", "--doc-dir", "D2"])
    assert rc == 0
    assert seen["args"][:2] == ("R2", "D2")


def test_title_falls_back_to_pool_label(load_entry, run_entry, monkeypatch, samples):
    mod = load_entry("report")
    fake = _fake_inputs(pool_label="兜底标题", pool_slug="slug")
    fake.spec = SimpleNamespace(report=SimpleNamespace(title=None))
    monkeypatch.setattr(mod, "load_inputs", lambda path: fake)
    seen = {}
    monkeypatch.setattr(mod, "build_report", lambda *a, **k: seen.update(kwargs=k))
    assert run_entry(mod, [samples + "/train.yaml"])[0] == 0
    assert seen["kwargs"]["title"] == "兜底标题"
