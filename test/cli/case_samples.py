# -*- coding: utf-8 -*-
"""样例文件自身的守卫：三份样例必须能被**真实 schema** 解析，否则就是假样例。

这条用例的作用是「防止样例腐化」：schema 改了字段名而样例没跟 → 这里红。
"""
import os


def test_train_sample_parses(samples):
    from equity_selection.multifactor.config.adapter import load_train_spec

    spec = load_train_spec(os.path.join(samples, "train.yaml"))
    assert spec.name == "cli_sample"
    assert spec.out_dir.endswith("_out/result")
    # YAML 写「市场 + 短名」，解析产物仍是内部全局名
    assert spec.stock_candidates["market"] == "cn"
    assert list(spec.stock_candidates["boards"]) == ["main", "gem"]
    from equity_selection.multifactor.config.adapter import parse_pool_spec
    pool = parse_pool_spec(spec.stock_candidates)
    assert pool.boards == ("cn_main", "cn_gem")


def test_strategy_sample_loads(samples):
    from equity_selection.multifactor.predict import registry

    path = os.path.join(samples, "predict.yaml")
    contract = registry.load(path)
    assert contract.name == "cli_sample"
    assert registry.boards_of(path) == ("cn_main", "cn_gem")
    spec = registry.pool_spec_of(path)
    assert spec["boards"] == ["cn_main", "cn_gem"]
    # 推理侧要的两块：选哪些因子（带权重）、持仓几只
    assert contract.factors and contract.selection["n_holdings"] == 10


def test_earnings_config_sample_loads(samples):
    from equity_selection.earnings_event import config_view as et_spec

    spec = et_spec.load_spec(os.path.join(samples, "earnings_train.yaml"))
    # 2026-11-11 起财报线与多因子同构：市场下沉到 stock_candidates，指数原语写法已删除
    assert spec["market"] == "us"
    assert spec["stock_candidates"]["market"] == "us"
    assert spec["stock_candidates"]["boards"] == ["all"]
    # 统一包解析出的规范化 spec（板块短名 → 全局名、topk 规范化成 {field,n,order}）
    assert spec["candidates"].topk["n"] == 30
    assert "us_all" in spec["candidates"].boards
    # 选股逻辑（2026-11-11 起住 strategy_equity_selection.para）：顶层 screen 已删除
    assert "screen" not in spec
    sel = et_spec.selection_spec(spec)
    assert sel["confirm"]["observe_window"] == 20
    assert sel["cash"]["park_in"] == "none"
    # 择时档位四键（与多因子模板逐字一致）
    assert {"enabled", "signal", "params", "bench"} <= set(spec["strategy_timings"]["items"][0])


def test_strategy_sample_is_valid_yaml(samples):
    """样例必须是**能被交付契约读通**的 YAML（不是「随便一个 dict」）。"""
    from equity_selection.multifactor.config.strategy_schema import load_strategy

    view = load_strategy(os.path.join(samples, "predict.yaml"))
    assert view.name == "cli_sample"
    assert len(view.factors) == 2


def test_samples_have_directory_skeleton(samples):
    """目录骨架存在（`test/report.py` 的 --result-dir 等要用）。"""
    for name in ("result", "doc", "_out"):
        p = os.path.join(samples, name)
        assert os.path.isdir(p), f"缺目录骨架：{p}"
        assert os.path.exists(os.path.join(p, ".gitkeep")), f"{p} 缺 .gitkeep"
