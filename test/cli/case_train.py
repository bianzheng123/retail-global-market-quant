# -*- coding: utf-8 -*-
"""`train.py` 的入口契约：唯一参数 `--config`、按 `method` 分派、认不出即报错。

断言的是**调用契约**（谁被调用、参数是什么），不是训练结果：
两条策略线的库函数全程打桩，不读 `data/`、不跑 ①~⑧。
"""
import os


def test_missing_config_exits_2(load_entry, run_entry):
    rc, _out, err = run_entry(load_entry("train"), [])
    assert rc == 2
    assert "--config" in err


def test_resolve_config_is_relative_to_workspace(load_entry, ws_root):
    mod = load_entry("train")
    assert mod.resolve_config("a/b.yaml") == os.path.join(ws_root, "a/b.yaml")
    absolute = os.path.join(ws_root, "x.yaml")
    assert mod.resolve_config(absolute) == absolute


def test_detect_kind_by_structure(load_entry):
    """分派判据是 **`strategy_equity_selection.method`**，不是文件名也不是键嗅探。

    认不出的一律返回空串（由 `main()` 报「认不出配置种类」），不猜、不兼容。
    """
    mod = load_entry("train")
    assert mod.detect_kind({"strategy_equity_selection": {"method": "multifactor"}}) == mod.KIND_MULTIFACTOR
    assert mod.detect_kind({"strategy_equity_selection": {"method": "earnings_trend"}}) == mod.KIND_EARNINGS
    assert mod.detect_kind({"strategy_equity_selection": {"method": "index"}}) == mod.KIND_INDEX
    assert mod.detect_kind({"target": {}}) == ""
    assert mod.detect_kind({"foo": 1}) == ""
    assert mod.detect_kind({"market": "us", "pool": {}, "screen": {}}) == ""


def test_multifactor_config_runs_stages(load_entry, run_entry,
                                          samples, ws_root, monkeypatch):
    """契约：相对路径按工作区根解析成绝对路径 → `load_inputs` → `run_stages`。"""
    mod = load_entry("train")
    seen = {}

    def _load_inputs(path):
        seen["path"] = path
        return object()

    def _run_stages(inputs):
        seen["ran"] = inputs is not None

    monkeypatch.setattr(mod, "load_inputs", _load_inputs)
    monkeypatch.setattr(mod, "run_stages", _run_stages)
    rc, _out, _err = run_entry(mod, ["--config", os.path.join("test", "cli", "samples",
                                                              "train.yaml")])
    assert rc == 0
    assert seen["ran"] is True
    assert seen["path"] == os.path.join(ws_root, "test", "cli", "samples", "train.yaml")
    assert os.path.exists(os.path.join(samples, "train.yaml"))


def test_earnings_config_runs_strategy_config(load_entry, run_entry,
                                             samples, ws_root, monkeypatch):
    """财报事件配置 → `equity_selection.earnings_event.event_run.run_strategy_config`（不再有单独入口）。"""
    mod = load_entry("train")
    from equity_selection.earnings_event import event_run as et_run

    seen = {}

    def _run(**kw):
        seen.update(kw)
        # 2026-11-12 起三条线统一返回 `RunSummary`；这里用最小桩验证「入口把结果交给统一打印」
        from validation.summary import RunSummary

        return RunSummary(name="stub", method="earnings_trend", result_dir="/tmp/stub",
                          data_range=["2020", "2021"],
                          metrics={"wfo": {"n_folds": 3, "timings": {"annual_return": 0.1},
                                           "buy_hold": {"annual_return": 0.05}}})

    monkeypatch.setattr(et_run, "run_strategy_config", _run)
    rc, out, _err = run_entry(mod, ["--config", os.path.join("test", "cli", "samples",
                                                             "earnings_train.yaml")])
    assert rc == 0
    assert seen["config"] == os.path.join(ws_root, "test", "cli", "samples",
                                          "earnings_train.yaml")
    # 统一摘要（三条线同一个打印）：标题 + 样本外行
    assert "运行摘要" in out and "样本外 3 折" in out
    assert os.path.exists(os.path.join(samples, "earnings_train.yaml"))


def test_config_without_method_is_rejected(load_entry, run_entry, tmp_path):
    """顶层没有 `strategy_equity_selection.method` → rc=2 并指出认不出的顶层块。"""
    cfg = tmp_path / "no_method.yaml"
    cfg.write_text("name: x\ntarget:\n  index: smallFreeCapLiq\n", encoding="utf-8")
    rc, _out, err = run_entry(load_entry("train"), ["--config", str(cfg)])
    assert rc == 2
    assert "认不出配置种类" in err and "target" in err


def test_unknown_config_is_rejected(load_entry, run_entry, tmp_path):
    cfg = tmp_path / "unknown.yaml"
    cfg.write_text("foo: 1\n", encoding="utf-8")
    rc, _out, err = run_entry(load_entry("train"), ["--config", str(cfg)])
    assert rc == 2
    assert "认不出配置种类" in err and "foo" in err
