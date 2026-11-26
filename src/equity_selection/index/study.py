# -*- coding: utf-8 -*-
"""equity_selection.index.study：`method: index`（单一指数/大盘买入持有 + 可选择时）的**薄编排层**。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: equity_selection/index/study.py

## 这个模块只做三件事（2026-11-11 重构后 / 2026-11-12 补交付物）

1. **把 `train.yaml` 翻译成策略专有字段**：`from_train_spec()` 把
   `strategy_equity_selection`（`method: index`；指数标识在 `stock_candidates.collection`）/ `strategy_timings.items` /
   `stock_candidates`（时间轴）/ `backtest.cost` / `validation.split` / `report` 校验并派生成
   `IndexStudySpec`（窗口、因子实例、折几何、门槛、产物目录）。
2. **交给中立引擎跑**：`run_index_strategy()` 只做
   `SingleAssetTiming(asset=study.index, factors=study.instances, spec=study).run()`。
3. **训练收尾落交付物**：`<实验>/predict.yaml`（`index/delivery.py` 组装，统一接口
   `common.util.predict_file` 写出）；**不自动拷贝**，上线跑 `scripts/publish.py`。

**七步（s1~s7）、因子库、定权/合成/回测/报告全部在 `src/timings/`**，本模块不再有任何算法。

## 为什么这样切

* `benchmark/` 回答「指数怎么造」（Index 类 / 收益算法 / 数据源 / 注册表 / 建池口径）；
* `timings/` 回答「单个权益资产怎么择时」（七步 + `SingleAssetTiming` 门面）；
* 本模块回答「这条策略的配置长什么样、怎么映射到上面两者」——薄到只剩校验与转调。

## 配置形状（2026-11-11 起）

    strategy_equity_selection:
      method: index
      para: {}                     # index 线无方法专属字段
    strategy_timings:
      items: [...]                 # ← 原 timings.yaml 的 strategy_timings.items（多档 = 选档）
    stock_candidates: {kind: index, collection: <注册表 key>, start, end}   # 择时对象 + 时间轴
    validation: {fold_stride_months, eval_role, split}  # 两段折几何（折月步长 + 评估角色）
    backtest: {cost}               # ← 原 timings.yaml 的 backtest.cost
    report: {title}

## 循环依赖（同重构前）

`benchmark` 不 import 本模块，`timings` 也不 import 本模块（`timings.asset` 只按属性读 spec）；
本模块被根 `train.py` 显式 import。
"""
from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from benchmark import (
    benchmark_choices, canonical_timing_key, get as get_index, timing_bench_choices,
)
from equity_selection.config.hooks import MethodHooks
from equity_selection.config.train_loader import load_train_spec
from validation.experiment_folder import RunPaths, resolve_run_paths
from validation.summary import RunSummary
from timings.asset import STAGES, STEPS, MIN_TEST_DAYS, SingleAssetTiming
from timings.config import params as _gates_params
from timings.s1_candidates import candidate_pool as _pool
from timings.s5_composite.signals import build_signal
from timings.s5_composite.variants import expand_params, timing_params
from validation.backtest.cost import resolve_cost
from validation.tuning.rank_rule import DEFAULT_TIE_BREAK, parse_rank_rule


@dataclass(frozen=True)
class IndexStudySpec:
    """一份 `method: index` 配置的研究视图（由 `from_train_spec` 从 TrainSpec 派生）。"""

    yaml_path: str
    name: str
    out_dir: str
    index: str
    start: Optional[str]
    end: Optional[str]
    factor_pool: dict = field(default_factory=dict, repr=False)
    pool_source: str = "inline"
    instances: list = field(default_factory=list, repr=False)
    timings: list = field(default_factory=list, repr=False)
    select: dict = field(default_factory=dict, repr=False)
    cost_raw: Any = None
    cost_rate: float = 0.0
    #: 对照买入持有键（`backtest.benchmark_pool`，只作展示、不参与判据；模拟 ETF 与官方宽基都允许）
    bench_pool: tuple = ()
    fold: Any = None
    gates: dict = field(default_factory=dict, repr=False)
    title: str = ""
    extend_back: str = "auto"
    extend_back_start: Optional[str] = None

    # ---- 目录/文件路径：唯一真身 = `validation.experiment_folder.RunPaths` ----
    # `timings.SingleAssetTiming` 只按属性读这三个名字（`exp_dir` / `result_dir` / `doc_dir`），
    # 因此属性名必须保留；内部改为委托统一派生，不再自己拼 `join(dirname(out_dir), "doc")`。
    @property
    def paths(self) -> RunPaths:
        return resolve_run_paths(self, yaml_path=self.yaml_path, method="index")

    @property
    def exp_dir(self) -> str:
        return self.paths.exp_dir

    @property
    def doc_dir(self) -> str:
        return self.paths.doc_dir

    @property
    def result_dir(self) -> str:
        return self.paths.result_dir

    def describe(self) -> str:
        from benchmark import timing_bench_label

        win = f"{self.start or '数据起点'}~{self.end or '数据末端'}"
        split = (f"wfo 步长 {self.fold.stride_months}m "
                 f"{self.fold.train_months}m→{self.fold.eval_months}m "
                 f"{self.fold.start_month}~{self.fold.end_month}")
        norms = sorted({int(i.norm_window) for i in self.instances})
        pool_txt = (f"因子池 {self.pool_source}：{len(self.instances)} 个实例"
                    f"（分位窗口 {norms}）") if self.instances else "因子池：不适用（无因子档）"
        return (f"{self.name}｜择时对象 {timing_bench_label(self.index)}（{self.index}）"
                f"｜{win}｜{pool_txt}｜{len(self.timings)} 档方案｜成本 {self.cost_rate:.4%}"
                f"｜{split}")


def _levels_refs(item: Any) -> list:
    """`signal: levels` 的表达式里引用到的因子实例（`{factor, factor_params}` 列表）。

    为什么必须自动并入候选池：`levels` 不走筛选，但它求值时要按 `实例 label` 从分位矩阵里
    取列（`drawdown(window=250)@252`），矩阵只含池里展开的实例 → 不并入就会「引用不在数据里」。
    """
    out: list = []
    params = item.get("params") or {}
    stack = [lv.get("of") for lv in (params.get("levels") or [])]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        if node.get("op") == "factor":
            ref = {"factor": node.get("factor"),
                   "factor_params": dict(node.get("factor_params") or {})}
            if ref not in out:
                out.append(ref)
        for key in ("of", "args"):
            node_value = node.get(key)
            if isinstance(node_value, (dict, list)):
                stack.append(node_value)
    return out


def _screen_of(items: Any) -> dict:
    """档位里的 `params.screen` → 因子池配置（多档取并集；`levels` 引用的实例自动并入）。

    `{"candidates": []}` 有明确含义：**这份配置不需要因子池**（全部启用档都是价格/规则类
    信号，如 `signal: dual_ma`）。此时既不展开因子、也不算分位矩阵、更不跑七步筛选。
    """
    cands: list = []
    norm_windows: set = set()
    enabled = [dict(i) for i in (items or []) if i.get("enabled")]
    for item in enabled:
        scr = dict((item.get("params") or {}).get("screen") or {})
        for candidate_code in scr.get("candidates") or []:
            if candidate_code not in cands:
                cands.append(candidate_code)
        nw = scr.get("norm_window")
        # 注意变量名：这里**不能**复用 `item`。历史上复用过，内层循环把它改写成 None 之后，
        # 下面 `item.get("signal")` 直接 AttributeError —— 只要某个启用档没写
        # `params.screen`（例如 `signal: dual_ma` / `three_stage` 这类价格规则档）就会触发。
        for window_value in (nw if isinstance(nw, (list, tuple)) else [nw]):
            if window_value is not None:
                norm_windows.add(int(window_value))
        if item.get("signal") == "levels":
            base_nw = (item.get("params") or {}).get("norm_window")
            for ref in _levels_refs(item):
                if ref not in cands:
                    cands.append(ref)
            if base_nw is not None:
                norm_windows.add(int(base_nw))
    if not cands:
        # 没有任何档位引用因子（`params.screen` / `levels` 表达式都为空）：
        # 纯 `dual_ma` / `three_stage` 这类价格规则档不需要因子池 → 返回空清单，不再回退 `set:all`。
        # 其余情况（如 `levels` + `rule_learn`、`composite` + 手写 factors）仍走全量池：
        # 它们的因子清单在运行期才确定/或必须能在池里找到。
        # ⚠️ 2026-11-17：无启用档（整份配置只有 `enabled: false` = 买入持有基线）时也必须返回空清单。
        # 老写法 `or not enabled` 会回退 `set:all`，于是纯买入持有臂要白装 66 个因子，
        # 自建指数（无估值数据）还会在 `check_needs` 处直接报错、整臂跑不出来。
        needs_pool = any(str(i.get("signal")) in ("composite", "levels") for i in enabled)
        return {"candidates": ["set:all"] if needs_pool else []}
    out = {"candidates": cands}
    if norm_windows:
        out["norm_window"] = sorted(norm_windows)
    return out


def from_train_spec(spec: Any, yaml_path: str = "") -> IndexStudySpec:
    """`TrainSpec`（method=index）→ `IndexStudySpec`（校验 + 展开一次算清）。"""
    se = spec.strategy_equity_selection
    method = str(se.get("method") or "")
    if method != "index":
        raise SystemExit(
            f"[index] {yaml_path or spec.name} 的 method={method!r}：本入口只跑大盘方法（index）")
    # 2026-11-18：`para.index.key` 已删除——要买哪条指数只看顶层
    #   `stock_candidates: {kind: index, collection: <指数名>}`（唯一真身）。
    cand_block = dict(spec.stock_candidates or {})
    raw_key = str(cand_block.get("collection") or "").strip()
    if not raw_key:
        raise SystemExit(
            f"[index] {yaml_path or spec.name} 缺 stock_candidates.collection"
            f"（kind: index 必填；可选 {list(timing_bench_choices())}）")
    # 注册表键是 camelCase（smallFreeCap2k / smallFreeCapLiq）：走 `canonical_timing_key` 归一，
    # 不能 `.lower()` 后比白名单（会把 smallFreeCap2k 打成 smallfreecap2k，永远失配）
    index_key = canonical_timing_key(raw_key)
    if index_key not in timing_bench_choices():
        raise SystemExit(
            f"[index] {yaml_path or spec.name} 的 stock_candidates.collection={raw_key!r} 未知"
            f"（可选 {list(timing_bench_choices())}）")
    idx_obj = get_index(index_key)
    target_market = str(getattr(idx_obj, "market", "") or "")

    cand = spec.stock_candidates
    start = str(cand.get("start") or "") or None
    end = str(cand.get("end") or "") or None
    if start and end and str(end).lower() != "now" and end < start:
        raise SystemExit(f"[index] stock_candidates.end={end} 早于 start={start}")

    # ---- 择时档位（形状/信号/基准已在 parse_config_blocks 校验；这里做研究侧展开校验）----
    items = list(spec.strategy_timings.get("items") or [])
    if not items:
        raise SystemExit("[index] strategy_timings.items 不能为空（不择时写 - {enabled: false}）")
    pool_cfg = _screen_of(items)
    if pool_cfg.get("candidates"):
        try:
            instances = _pool.expand_pool(pool_cfg, where="strategy_timings.items[].params.screen",
                                          market=target_market)
        except SystemExit as e:
            raise SystemExit(f"[index] {yaml_path or spec.name} 的因子池不可用：{e}") from None
    else:
        # 空清单 = 本配置不需要因子池（全部启用档都是价格/规则类信号，如 `signal: dual_ma`）
        instances = []
        print("[index] 本配置不含因子档（启用档 "
              f"{sorted({str(i.get('signal')) for i in items if i.get('enabled')})}）："
              "不展开因子池、不算分位矩阵、不跑七步筛选", flush=True)
    pool_windows = sorted({int(i.norm_window) for i in instances})
    timings = []
    for i, item in enumerate(items):
        item = dict(item)
        signal, params = timing_params(item)
        if item.get("enabled"):
            for one in expand_params(params):
                nw = one.get("norm_window")
                if nw is not None and pool_windows and int(nw) not in pool_windows:
                    raise SystemExit(
                        f"[index] strategy_timings.items[{i}] 的 norm_window={nw} 不在因子池窗口 "
                        f"{pool_windows} 内（runner 按窗口精确匹配实例，不一致会静默丢因子）")
                probe = dict(one)
                if signal == "composite" and "screen" not in probe:
                    # 手写清单模式：用池里第一个实例做形状探针（screen 与 factors 互斥，不能塞）
                    if not instances:
                        raise SystemExit(
                            f"[index] strategy_timings.items[{i}] 是 `signal: composite`，"
                            "但因子池为空：composite 必须有因子（写 params.screen 或 params.factors，"
                            "池会自动展开）")
                    probe.setdefault("factors", [{
                        "factor": instances[0].factor,
                        "factor_params": dict(instances[0].params),
                        "weight": 1.0}])
                    probe.setdefault("weights", {instances[0].label: 1.0})
                try:
                    build_signal(signal, probe)
                except (SystemExit, ValueError) as e:
                    raise SystemExit(
                        f"[index] strategy_timings.items[{i}] 不可用：{e}") from None
        timings.append(item)

    # ---- 选档规则（公共字段 select）----
    sel = dict(se.get("select") or {})
    select_cfg = {"rank_by": sel.get("rank_by", "sharpe"),
                  "tie_break": sel.get("tie_break", list(DEFAULT_TIE_BREAK))}
    rank_by, tie_break = parse_rank_rule(select_cfg, where="strategy_equity_selection.select")

    # ---- 成本 ----
    backtest_cfg = spec.backtest
    cost_raw = backtest_cfg.get("cost")
    if cost_raw is None:
        raise SystemExit(f"[index] {yaml_path or spec.name} 缺 backtest.cost（单边成本率）")
    if isinstance(cost_raw, (list, tuple)):
        raise SystemExit("[index] backtest.cost 不能写数组：大盘方法一次只测一档成本")
    try:
        cost_rate = float(resolve_cost(cost_raw))
    except (SystemExit, ValueError) as e:
        raise SystemExit(f"[index] backtest.cost 不可用：{e}") from None

    # ---- 对照基准（`backtest.benchmark_pool`）----
    # 只作买入持有对照（模拟 ETF / 官方宽基），**不参与达标判据**（判据基准恒为 wfo.buy_hold）。
    # 显式声明、去重保序；与择时对象相同的键由 `wfo.buy_hold` 表达，这里跳过。
    _raw_bench = backtest_cfg.get("benchmark_pool")
    if _raw_bench is None:
        _raw_bench = []
    if isinstance(_raw_bench, str):
        _raw_bench = [_raw_bench]
    if not isinstance(_raw_bench, (list, tuple)):
        raise SystemExit("[index] backtest.benchmark_pool 必须是字符串数组（对照买入持有键）")
    _bench_choices = set(benchmark_choices())
    bench_pool: list = []
    for _item in _raw_bench:
        _key = str(_item).strip()
        if not _key or _key == index_key or _key in bench_pool:
            continue
        if _key not in _bench_choices:
            raise SystemExit(
                f"[index] backtest.benchmark_pool 含未知基准 {_key!r}"
                f"（可选 {sorted(_bench_choices)}）")
        bench_pool.append(_key)

    # ---- 折几何（validation）----
    from validation.wfo.window_spec import fold_spec_of_axis

    node_value = spec.validation
    split_cfg = dict(node_value.get("split") or {})
    _ty = int(split_cfg.get("train_months", 36))
    _ey = int(split_cfg.get("eval_months", 12))
    if _ty < 1 or _ey < 1:
        raise SystemExit("[index] validation.split 的 train_months/eval_months 必须 ≥1")
    _role = str(node_value.get("eval_role") or "test").strip().lower()
    _stride = int(node_value.get("fold_stride_months", 12) or 12)
    _sm = int(str(start).replace("-", "")[:6]) if start else 201001
    _em = (int(str(end).replace("-", "")[:6])
           if (end and str(end).lower() != "now") else int(_dt.date.today().strftime("%Y%m")))
    try:
        fold = fold_spec_of_axis(
            _sm, max(_em, _sm), train_months=_ty, eval_months=_ey,
            eval_role=_role, stride_months=_stride)
    except (SystemExit, ValueError) as e:
        raise SystemExit(f"[index] validation.split 折几何不可用：{e}") from None
    if not fold.resolve_months():
        raise SystemExit("[index] validation.fold_stride_months 没有可跑的折月")

    # ---- 门槛（真身 config/timings/gates.yaml）----
    try:
        gates = _gates_params.load_gates()
    except SystemExit as e:
        raise SystemExit(f"[index] 筛选门槛不可用：{e}") from None

    # ---- 样本补足：原 `target.extend_back` 字段随 timings.yaml 下线；缺省 auto ----
    # 美股指数没有 A 股补数链路 → auto 按 off 处理（与旧行为一致，打印一次说明）。
    extend_back = "auto"
    if target_market == "us":
        print("[index] ⚠️ 择时对象是美股指数（market=us）：样本补足按 `off` 处理"
              "（往前补数只接了 A 股数据源）", flush=True)
        extend_back = "off"

    _tokens = [str(item) for item in (pool_cfg.get("candidates") or []) if isinstance(item, str)]
    if not pool_cfg.get("candidates"):
        pool_source = "none"                    # 不需要因子池（纯 dual_ma / 全档不择时）
    elif _tokens:
        pool_source = "set:" + "+".join(sorted({token_text.partition(":")[2].strip().lower()
                                                for token_text in _tokens}))
    else:
        pool_source = "inline"
    return IndexStudySpec(
        yaml_path=str(yaml_path or ""), name=str(spec.name), out_dir=str(spec.out_dir),
        index=index_key, start=start, end=end, factor_pool=pool_cfg,
        instances=instances, pool_source=pool_source,
        timings=timings, select={"rank_by": rank_by, "tie_break": tie_break},
        cost_raw=cost_raw, cost_rate=cost_rate, bench_pool=tuple(bench_pool), fold=fold,
        gates=gates, title=str((spec.report or {}).get("title") or spec.name),
        extend_back=extend_back, extend_back_start=None)


def run_index_strategy(spec: Any, yaml_path: str = "") -> dict:
    """`method: index` 的完整研究链路（①→⑦）——**薄编排**，算法全在 `timings/`。

    `spec` = `TrainSpec`（`load_train_spec` 的结果）。
    开跑前把整棵根 `config/` 树快照进实验目录 `config_snapshot/`（由 `SingleAssetTiming.run`
    统一执行），收尾补 `used_files`；链路跑完再落交付物 `<实验>/predict.yaml`
    （2026-11-12 起三条线统一产出，**不自动拷贝**到 `predict/`）。
    """
    study = from_train_spec(spec, yaml_path)
    print(f"[index] {study.describe()}", flush=True)
    summary = SingleAssetTiming(asset=study.index, factors=study.instances, spec=study).run(
        snapshot_entry="index", source_yaml=study.yaml_path or None)

    from equity_selection.index import delivery as index_delivery

    path = index_delivery.save_predict_file(study, spec)
    print(f"[index] 交付物已落盘 {os.path.relpath(path, os.getcwd())}"
          f"（训练不自动拷贝；上线跑 python scripts/publish.py <实验目录>）", flush=True)

    run = build_run_summary(study, summary, spec=spec)
    from validation.summary import write_summary
    write_summary(run)
    return run


def build_run_summary(study: "IndexStudySpec", summary: dict, spec: Any=None) -> RunSummary:
    """`timings` 的 `report.json` 摘要 → **统一运行摘要**（schema=equity_selection.run/1）。

    `timings` 是中立层，不能 import `equity_selection`（`smoke` 第 19 项），因此它在
    `result/report.json` 里写自己的一份摘要；本函数只做「转写」，不重算任何数字：

    · 样本外（`wfo`）进 `metrics.wfo`，买入持有对照进 `benchmarks`（切分只有滚动折一条路）；
    · `params` 记录择时对象 / 因子池 / 权重方案 / 折几何，回答「这次到底跑了什么」。
    """
    smp = dict(summary.get("sample") or {})
    data_range = [smp.get("data_start_used"), smp.get("data_end_used")]
    wfo = summary.get("wfo") or {}
    if not wfo:
        raise SystemExit(
            "[index] report.json 缺 `wfo` 块：指数线只有滚动样本外一条路，"
            "重跑该实验（`python train.py --config <yaml>`）")
    metrics = {"wfo": wfo, "oos_timings": wfo.get("timings")}
    benchmarks = {"buy_hold": wfo.get("buy_hold")}
    # 对照买入持有（`wfo.contrasts`，来自 `backtest.benchmark_pool`）：只转写，不重算、不入判据
    contrasts = wfo.get("contrasts")
    if contrasts:
        benchmarks["contrasts"] = contrasts

    cost = dict(summary.get("cost") or {})
    params = {
        "asset": dict(summary.get("asset") or {}),
        "target": summary.get("target"),
        "factor_pool": summary.get("factor_pool"),
        "split": summary.get("split"),
        "timings": summary.get("timings"),
        "screen": summary.get("screen"),
        "gates": summary.get("gates"),
        "mechanism": "",            # 指数线没有「池 + 事件」式机制摘要；择时口径在 params.timings
    }
    return RunSummary(
        name=study.name,
        method="index",
        yaml_path=os.path.relpath(study.yaml_path, os.getcwd()) if study.yaml_path else "",
        result_dir=study.result_dir,
        doc_dir=study.doc_dir,
        report_html=str(summary.get("report_html") or ""),
        data_range=[day_text for day_text in data_range if day_text],
        cost={"single_side": cost.get("rate"), "raw": cost.get("raw"),
              "basis": cost.get("basis")},
        benchmarks=benchmarks,
        params=params,
        mechanism=f"择时对象 {summary.get('target')}；"
                  f"{len((summary.get('timings') or {}).get('entries') or [])} 档方案；"
                  f"成本 单边 {cost.get('rate')}",
        metrics=metrics,
        files=list(summary.get("files") or []) + ["report.json", "metrics.json"],
        notes=[
            "指数线结论只认滚动样本外（`metrics.wfo`）；样本内扫描只作参考",
            "择时仓位由滚动分位 + 唯一一次 shift(1) 生成（无前视）",
            "指数收益为买入持有 + 择时缩放的模拟值，未计实盘冲击成本以外的摩擦",
        ],
    )


#: 大盘线的公共 loader 适配包：只锁方法（`para.index.key` 的白名单在 `from_train_spec` 里查，
#: 因为它要拿基准注册表与标的市场的可用性）。池走通用解析（指数策略不截断、不注入默认池）。
INDEX_HOOKS = MethodHooks(expect_method="index")


def run_index_config(yaml_path: str) -> dict:
    """根 `train.py` 的转调入口：读 train.yaml → 校验 → 跑 index 研究链路（含交付物落盘）。"""
    spec = load_train_spec(yaml_path, hooks=INDEX_HOOKS)
    return run_index_strategy(spec, yaml_path)


__all__ = ["STEPS", "STAGES", "MIN_TEST_DAYS", "IndexStudySpec",
           "from_train_spec", "run_index_strategy", "run_index_config", "build_run_summary"]
