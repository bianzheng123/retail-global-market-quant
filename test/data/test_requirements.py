# -*- coding: utf-8 -*-
"""按策略引用裁剪抓数需求（`data/requirements.py`）自检 — **不联网、不写盘**。

覆盖：
  1. 线上默认 A 股策略（`predict/A股_低流动池_M3_三因子_周频10只`）→ 10/14 步：
     三因子含 `fina_indicator` 与 `income`，`fundamental` 进计划；被裁的是 `rf` / `index` / `capital_flow` / `futures`；
  2. 需要财务因子的策略 → `fundamental` 进计划，且够用窗口带出财务表（income/fina/…）；
  3. 安全规则：缺 `data_dependencies` → 保守全跑；无法映射的输入词 → 保守全跑；
     `unknown_full=0` 时仍按已知部分裁剪；
  4. 空策略列表 → 只跑恒定收口步骤；
  5. `describe()` 必须显式列出被裁步骤（不允许静默消失）；
  6. 够用窗口起点 = 训练起点所在年 − `window_lookback_years`；
  7. `config_spec()` 三种配置按**顶层结构**分派（train.yaml / config.yaml / predict.yaml）：
     板块归一、区间回溯、`start > end` 与未知配置一律硬报错（不降级成全量）。

跑法：`python test/data/test_requirements.py`（`python test/run_all.py` 也会收）。
"""
import json
import os
import sys
from types import SimpleNamespace

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data import requirements as R  # noqa: E402

_STRATEGY = os.path.join(_WS, "predict", "A股_低流动池_M3_三因子_周频10只", "predict.yaml")

ALL_CN_STEPS = (
    "meta", "rf", "mv", "pools", "kline", "bench_pools", "ret",
    "index", "fundamental", "capital_flow", "futures", "status", "wide_store", "verify",
)


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def _factor_inputs():
    """从因子库注入 {factor_id: inputs}（与编排层接线时的构造方式一致）。"""
    from equity_selection.multifactor.factor_library import LIBRARY

    return {r["factor_id"]: tuple(r.get("inputs") or ()) for r in LIBRARY.rows()}


def _live_strategy():
    """线上交付物（predict.yaml）→ 派生视图（可直接喂 required_steps）。"""
    from equity_selection.multifactor.config.strategy_schema import load_strategy

    return load_strategy(_STRATEGY)


def _fake_strategy(factor_id="piotroski_f_score", *, with_dd=True, timing=None):
    """构造一份「需要财务因子」的**推理视图**对象（`StrategyDelivery` 的属性形状，内容最小化）。

    `required_steps` 只吃视图属性（`name` / `factors` / `timings` / `data_dependencies` /
    `pool_spec`），所以这里用 `SimpleNamespace` 直接按属性造。
    """
    pool = {"boards": ["cn_main"], "market": "cn", "start": "20160104"}
    dd = {}
    if with_dd:
        dd = {
            "universe": {"name": "universe_cn", "path": "meta/universe_cn.parquet"},
            "pool": {"name": "p", "path": "meta/board_pools/cn_main.parquet",
                     "spec": dict(pool)},
            "trade_cal": {"name": "trade_cal", "path": "meta/trade_cal.parquet"},
            "stock_list": {"name": "stock_list", "path": "meta/stock_list.parquet"},
            "raw": [{"name": "hfq_kline", "path": "kline/ashare_daily/hfq"},
                    {"name": "mv_by_date", "path": "daily/valuation/mv_by_date"}],
        }
    return SimpleNamespace(
        name="假策略_质量因子",
        factors=[{"factor_id": factor_id, "weight": 1.0}],
        timings=(timing if timing is not None else {"enabled": False}),
        data_dependencies=dd,
        pool_spec=dict(pool),
        pool_spec_frozen=dict(pool),
    )


def case_live_strategy():
    print("[1] 线上默认策略（M3 三因子）→ 10/14 步，被裁 4 步")
    sc = R.required_steps([_live_strategy()], factor_inputs=_factor_inputs(),
                          today="20261110", config_dict={"enabled": 1, "unknown_full": 1,
                                                 "window_lookback_years": 1})
    _check("不触发保守全跑", sc.full is False, sc.reason)
    _check("无未映射词", sc.unknown == (), str(sc.unknown))
    _check("步骤数 10", len(sc.steps) == 10, str(sorted(sc.steps)))
    for step in ("rf", "index", "capital_flow", "futures"):
        _check(f"裁掉 {step}", step not in sc.steps)
    for step in ("meta", "mv", "kline", "pools", "bench_pools", "ret",
                 "fundamental", "status", "wide_store", "verify"):
        _check(f"保留 {step}", step in sc.steps)
    _check("needs() 不是 None（裁剪生效）", sc.needs() is not None)
    _check("窗口起点 = 池起点（20170103）前一年", sc.window.start == "20160101", sc.window.start)
    _check("财务表 = fina/income（M3 含 roa/rd 因子）", set(sc.window.tables) == {"fina", "income"},
           str(sc.window.tables))
    _check("窗口带出池快照", bool(sc.window.pool_spec))

    lines = R.describe(sc, ALL_CN_STEPS)
    text = "\n".join(lines)
    _check("describe 报出 10/14", "10/14" in text, text)
    for step in ("rf", "index", "capital_flow", "futures"):
        _check(f"describe 列出被裁 {step}", f"裁掉 {step}" in text)


def case_financial_strategy():
    print("[2] 需要财务因子的策略 → fundamental 进计划且窗口带表")
    sc = R.required_steps([_fake_strategy()], factor_inputs=_factor_inputs(),
                          today="20261110", config_dict={"enabled": 1, "unknown_full": 1,
                                                "window_lookback_years": 1})
    _check("不触发保守全跑", sc.full is False, sc.reason)
    _check("fundamental 进计划", "fundamental" in sc.steps, str(sorted(sc.steps)))
    _check("财务表含 income", "income" in sc.window.tables, str(sc.window.tables))
    _check("财务表含 fina", "fina" in sc.window.tables, str(sc.window.tables))
    _check("窗口起点 = 2016 前一年", sc.window.start == "20150101", sc.window.start)
    _check("不裁 capital_flow（未引用）", "capital_flow" not in sc.steps)
    _check("why 里记了引用来源", any("piotroski_f_score" in x for x in sc.why.get("fundamental", ())))
    _check("财务表含 balance（piotroski_f_score 声明了资产负债表）", "balance" in sc.window.tables,
           str(sc.window.tables))


def case_timing_futures():
    print("[3] 择时用期货基差因子 → futures 进计划")
    timing = {"enabled": True, "bench": "smallFreeCapLiq",
              "params": {"screen": {"candidates": [{"factor": "basis_ma"}]}}}
    sc = R.required_steps([_fake_strategy(timing=timing)], factor_inputs=_factor_inputs(),
                          timing_needs={"basis_ma": ("futures",)},
                          today="20261110",
                          config_dict={"enabled": 1, "unknown_full": 1, "window_lookback_years": 1})
    _check("futures 进计划", "futures" in sc.steps, str(sorted(sc.steps)))
    _check("bench_pools 进计划", "bench_pools" in sc.steps)
    _check("ret 进计划（闸门分母）", "ret" in sc.steps)


def case_safety_rules():
    print("[4] 安全规则：缺声明 / 未映射词 / 关闭保守")
    # 4.1 缺 data_dependencies
    sc = R.required_steps([_fake_strategy(with_dd=False)], factor_inputs=_factor_inputs(),
                          today="20261110")
    _check("缺 data_dependencies → 全跑", sc.full is True and sc.needs() is None, sc.reason)
    _check("全跑原因可见", "data_dependencies" in sc.reason, sc.reason)

    # 4.2 未映射的输入词（模拟新因子用了词表外的数据）
    sc = R.required_steps([_fake_strategy(factor_id="brand_new")],
                          factor_inputs={"brand_new": ("unknown_source",)},
                          today="20261110")
    _check("未映射词 → 全跑", sc.full is True, sc.reason)
    _check("未映射词被记录", "unknown_source" in " ".join(sc.unknown), str(sc.unknown))

    # 4.3 cannot-map 但关闭 unknown_full → 按已知部分裁剪
    sc = R.required_steps([_fake_strategy(factor_id="brand_new")],
                          factor_inputs={"brand_new": ("unknown_source",)},
                          today="20261110",
                          config_dict={"enabled": 1, "unknown_full": 0, "window_lookback_years": 1})
    _check("unknown_full=0 → 不整轮全跑", sc.full is False, sc.reason)

    # 4.4 取不到因子 inputs → 保守全跑
    sc = R.required_steps([_fake_strategy(factor_id="missing_in_lib")],
                          factor_inputs={}, today="20261110")
    _check("因子 inputs 取不到 → 全跑", sc.full is True, sc.reason)


def case_empty_and_describe():
    print("[5] 空策略 → 只跑恒定步骤；describe 可读")
    sc = R.required_steps([], today="20261110")
    _check("只含恒定收口步骤", set(sc.steps) == set(R.ALWAYS_STEPS), str(sorted(sc.steps)))
    _check("窗口为空", sc.window is None)
    lines = R.describe(sc, ALL_CN_STEPS)
    _check("describe 有输出", bool(lines) and all(isinstance(x, str) for x in lines))


def case_lookback_years():
    print("[6] 回溯年数参与窗口起点")
    s = _fake_strategy()
    for lb, want in ((0, "20160101"), (1, "20150101"), (2, "20140101")):
        sc = R.required_steps([s], factor_inputs=_factor_inputs(), lookback=lb,
                              today="20261110")
        _check(f"lookback={lb} → {want}", sc.window.start == want, sc.window.start)


_SAMPLES = os.path.join(_WS, "test", "cli", "samples")


def case_config_spec():
    print("[7] config_spec：三种配置按顶层结构分派")
    kw = dict(factor_inputs=_factor_inputs(), today="20261110")
    from common.util.io import load_yaml
    from equity_selection.config.pool_ref import expand_pool_ref

    def _expanded(path):
        """原始 yaml → 已展开的 doc（A 股 `collection` 引用形态必须先展开，2026-11-13 定稿）。"""
        d = dict(load_yaml(path))
        if "stock_candidates" in d:
            d["stock_candidates"] = expand_pool_ref(d.get("stock_candidates"),
                                                    where=f"{os.path.basename(path)} 的 stock_candidates",
                                                    strict=False)
        return d

    _train = os.path.join(_SAMPLES, "train.yaml")
    sp = R.config_spec(_train, doc=_expanded(_train), **kw)
    _check("train.yaml → multifactor", sp.kind == R.KIND_TRAIN, sp.kind)
    _check("板块来自 smallFreeCapLiq（main ∪ gem）", sp.boards == ("cn_main", "cn_gem"), sp.boards)
    _check("起点回溯 1 年（样例 start 20200102 → 20190101）", sp.start == "20190101", sp.start)
    _check("终点按声明截断", sp.end == "20240131", sp.end)

    # 未展开的引用形态必须硬报错（数据层不依赖 benchmark，不自己展开）
    try:
        R.config_spec(_train, **kw)
        _check("未展开 collection 应报错", False)
    except SystemExit as e:
        _check("未展开报错指路 expand_pool_ref",
               "未展开" in str(e) and "expand_pool_ref" in str(e))

    sp = R.config_spec(os.path.join(_SAMPLES, "earnings_train.yaml"), **kw)
    _check("财报 data_ready.yaml → earnings", sp.kind == R.KIND_EARNINGS, sp.kind)
    _check("市场取 stock_candidates.market", sp.market == "us", sp.market)
    # 美股只有 us_all 一块；建池清单仍会剔掉「清单里没有成员」的板块
    _check("boards 归一为全局名且 all 展开（剔无成员板块）",
           set(sp.boards) == {"us_all"}, sp.boards)
    _tk = sp.pool_spec.get("topk") or {}
    _check("topk 透传（结构体）",
           _tk.get("field") == "total_mv" and _tk.get("n") == 30, _tk)

    # 交付物是**引用形态**（`{collection: smallFreeCapLiq}`）：数据层不展开，调用方先展开再传 doc
    sp = R.config_spec(_STRATEGY, doc=_expanded(_STRATEGY), **kw)
    # 2026-11-11 起交付物与训练配置同构（含 stock_candidates），走同一条训练分支
    _check("strategy.yaml → multifactor", sp.kind == R.KIND_TRAIN, sp.kind)
    # 池起点 20170103 回溯 1 年 → 20160101（与训练配置同一口径，不二次回溯）
    _check("起点只回溯一次", sp.start == "20160101", sp.start)
    # 交付物与训练配置同构 → 走训练分支：因子清单直接来自 composite.factors，
    # 步骤集合不裁剪（`needs=None` = 全跑；裁剪入口是 `--from-strategy` 的 scope_of_paths）
    _check("因子清单来自 composite.factors",
           sp.factors == ("small_cap_total_mv", "roa_yoy_diff_single_q", "rd_to_mv"), sp.factors)

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "bad.yaml")
        with open(bad, "w", encoding="utf-8") as f:
            # 引用形态 + 终点早于指数定义起点（smallFreeCapLiq start=20170103）→ 区间非法
            f.write("stock_candidates: {collection: smallFreeCapLiq, end: '20080101'}\n")
        try:
            bad_doc = dict(load_yaml(bad))
            bad_doc["stock_candidates"] = expand_pool_ref(bad_doc.get("stock_candidates"))
            R.config_spec(bad, doc=bad_doc, **kw)
            _check("非法区间应报错", False)
        except SystemExit as e:
            _check("非法区间报错文案", "区间非法" in str(e))

        unk = os.path.join(d, "unknown.yaml")
        with open(unk, "w", encoding="utf-8") as f:
            f.write("foo: 1\n")
        try:
            R.config_spec(unk, **kw)
            _check("未知配置应报错", False)
        except SystemExit as e:
            _check("未知配置列出三种合法配置", "stock_candidates" in str(e))


def main():
    case_live_strategy()
    case_financial_strategy()
    case_timing_futures()
    case_safety_rules()
    case_empty_and_describe()
    case_lookback_years()
    case_config_spec()
    print("\n全部通过（test/data/test_requirements.py）")


if __name__ == "__main__":
    main()
