# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/requirements.py

data.requirements：**按线上策略引用推导抓数需求**（必需步骤 + 够用窗口）。

## 一段话

每日链路原来固定跑 15 步（cn），不管线上策略读不读。实测线上默认 A 股策略
`A股_低流动池_M3_三因子_周频10只` 的因子声明 `fina_indicator` / `income` / `daily_basic`、择时只声明
`needs=('close',)`，`fundamental` 进计划（fina/income 两表），`capital_flow` / `futures` / `rf`
三步一步都不读——补数日那 794s（财务四表逐票 1.4~1.6s/只）省在这几步上。

**`index` 不在裁剪范围内（2026-11-25）**：本模块推导出的 `needs` 里没有 `index`（线上策略不读指数），
但基准指数日线（含沪深300）是因子面板 `mkt_ret` / 回测基准 / 择时分母的公共依赖，被裁掉会让
指数末端静默冻结、依赖它的面板尾部只能写成整行空。因此编排层 `data/refresh.py::plan` 用
`UNCUT_STEPS={"index"}` 把它从裁剪里摘出来——**本模块仍只负责「策略读了什么」**，豁免由编排层负责。

本模块把「该抓什么」从**固定清单**改成**由交付物推导**：

```
predict.yaml ──┬─ model.factors[*].factor_id ──(factor_inputs 注入)──> input 词 ──> 步骤
                ├─ timing.enabled / timing.bench ────────────────────> ret / bench_pools
                ├─ data_dependencies.{pool,trade_cal,stock_list} ──> 步骤
                └─ data_dependencies.raw[*].path 前缀 ───────────────> 步骤
                                  ＋ 恒定收口步骤 meta/status/wide_store/verify
```

## 三条安全规则（宁多抓，不漏数）

1. `unknown` 非空（有输入词没有映射到步骤）→ **全跑**并告警；
2. 交付物缺 `data_dependencies` / 因子声明查不到 / 拿不到 `factor_inputs` → **全跑**；
3. 调用方传 `needs=None`（手工补数入口）→ **全跑**，行为与改造前完全一致。

## 与分层的关系（为什么不 import 策略线）

`src/data/` 不得 import `equity_selection.*` / `timing.*`（见 `data/refresh.py` docstring
的分层约定），因此「因子 id → 输入词」与「择时因子名 → needs」两张表由**调用方注入**：

```python
from equity_selection.multifactor.factor_library import LIBRARY
factor_inputs = {r["factor_id"]: tuple(r.get("inputs") or ()) for r in LIBRARY.rows()}
```

本模块只保留「输入词 → 抓数步骤」这一层词表（属**词汇与契约**，按红线 3 可以留代码；
是否启用裁剪、回溯年数等**参与判定的数字**在 `config/data/fetch.yaml::scope`）。

## 够用窗口（`DataWindow`）

换策略时只补「该策略用得上的区间 × 该策略池内的票」，不重抓历史全量：

- 起点 = `provenance.train_range[0]` 所在年 **减 `window_lookback_years` 年** 的 1 月 1 日
  （同比/累计口径因子需要上年同期报表，少抓一年会让训练段头部整片 NaN）；
- 终点 = 今天（具体是否已披露由 `data/freshness/probe.py` 探测，不在这里猜）；
- 票范围 = `data_dependencies.pool.spec`（补数脚本按它解析池并集，不是全市场）；
- 表范围 = 因子 `inputs` 里出现的财务表（`income` / `fina_indicator` / `balancesheet` / `cashflow`
  分别映射到 `fetch_fundamental.TASK_SPECS` 的 `income` / `fina` / `balance` / `cashflow`）。
"""
from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: 配置种类（`config_spec()` 的 `kind`；判据都是**配置结构**，不看文件名）
KIND_TRAIN = "multifactor"       # 多因子实验 train.yaml（含 stock_candidates）
KIND_EARNINGS = "earnings"          # 财报事件 train.yaml（strategy_equity_selection.para.events + stock_candidates）

#: 因子声明 `inputs` 词 → 抓数步骤（`refresh.Step.name` 的一部分）。
#:
#: 词表来源：`src/equity_selection/multifactor/factors/declarations/` 全部 235 个因子的 `inputs`
#: （2026-11-10 实测计数：kline 192 / daily_basic 114 / fina_indicator 29 / income 19 /
#: balancesheet 18 / cashflow 4 / moneyflow 3 / margin_detail 2 / index_300 1 / holder_num 1）。
#: 新增因子带来新词时**不要静默忽略**——未收录的词会进 `unknown` 并触发「保守全跑」。
INPUT_TO_STEPS: Dict[str, Tuple[str, ...]] = {
    "kline": ("kline",),
    "daily_basic": ("mv",),
    "income": ("fundamental",),
    "fina_indicator": ("fundamental",),
    "balancesheet": ("fundamental",),
    "cashflow": ("fundamental",),
    "moneyflow": ("capital_flow",),
    "margin_detail": ("capital_flow",),
    "holder_num": ("capital_flow",),
    "index_300": ("index",),
    "basis": ("futures",),
}

#: 因子 input 词 → 财务四表的表键（真身 `data/sources/tushare/fundamental.py::TASK_SPECS`）。
INPUT_TO_TABLES: Dict[str, str] = {
    "income": "income",
    "fina_indicator": "fina",
    "balancesheet": "balance",
    "cashflow": "cashflow",
}

#: **属性维度**（2026-11-13，两维抓数计划）：因子 input 词 → (属性类别, 子集)。
#:
#: 与 `INPUT_TO_STEPS`（步骤级）的分工：这一步只回答「要哪些表 / 子任务 / 指数代码」，
#: 具体落到哪个市场的哪个数据集由 `ATTR_DATASETS` 解析（market 只是参数，不是分支）。
#: 子集参数必须是目标数据集在 `data.sources.dataset_registry` 里已登记的
#: `params ∪ extra`（执行层 `guard.run_entry` 还会再校验一次）。
INPUT_TO_ATTRS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "kline": ("kline", ()),
    "daily_basic": ("valuation", ()),
    "income": ("fundamental", ("income",)),
    "fina_indicator": ("fundamental", ("fina",)),
    "balancesheet": ("fundamental", ("balance",)),
    "cashflow": ("fundamental", ("cashflow",)),
    "moneyflow": ("capital", ("moneyflow",)),
    "margin_detail": ("capital", ("margin",)),
    "holder_num": ("capital", ("holder",)),
    "index_300": ("index", ("000300.SH",)),
    "basis": ("futures", ()),
}

#: 择时 `needs` 词 → 属性类别（`nav` 是基准净值、不是数据集，故意不映射）。
_TIMING_WORD_TO_ATTR: Dict[str, str] = {
    "open": "kline", "high": "kline", "low": "kline", "close": "kline",
    "vol": "kline", "amount": "kline",
    "valuation": "valuation", "futures": "futures",
}

#: 属性类别 × 市场 → 数据集 id（台账口径）。缺项 = 该市场没有这类数据（显式跳过，不猜）。
ATTR_DATASETS: Dict[Tuple[str, str], str] = {
    ("kline", "cn"): "kline/cn_daily",
    ("kline", "us"): "kline/us_daily",
    ("kline", "hk"): "kline/hk_daily",
    ("valuation", "cn"): "valuation/cn_daily",
    ("fundamental", "cn"): "fundamental/cn_finance",
    ("fundamental", "us"): "fundamental/us_earnings",
    ("capital", "cn"): "capital/cn_flow",
    ("index", "cn"): "kline/cn_index",
    ("futures", "cn"): "futures/basis_daily",
}

#: 属性类别 → 该类别在 plan 里的「子集参数名」（执行层步骤 kwargs 的键）。
#: `()` = 整表抓取、无子集参数（如 kline / valuation / futures）。
ATTR_PARAM: Dict[str, str] = {
    "fundamental": "tasks",
    "capital": "tasks",
    "index": "codes",
}

#: 择时因子 `needs` 词 → 抓数步骤（词表真身 `src/timings/factors/factor_registry.py::NEEDS`）。
#:
#: `macro` / `breadth` / `crowding` / `credit` **故意不映射**：它们的采集入口不在
#: `refresh` 的步骤表里（宏观、市场宽度、拥挤度、信用利差各有独立模块），
#: 因此出现这些词时走 `unknown` → 保守全跑，而不是假装「不需要抓」。
NEEDS_TO_STEPS: Dict[str, Tuple[str, ...]] = {
    "open": ("kline",),
    "high": ("kline",),
    "low": ("kline",),
    "close": ("kline",),
    "vol": ("kline",),
    "amount": ("kline",),
    "nav": ("bench_pools", "ret"),
    "valuation": ("mv",),
    "futures": ("futures",),
}

#: `data_dependencies.raw[*].path` 前缀 → 步骤（路径相对 `data/`，见 `s7_report/strategy_delivery.py`）。
RAW_PREFIX_TO_STEPS: Tuple[Tuple[str, str], ...] = (
    ("kline/", "kline"),
    ("daily/valuation/", "mv"),
    ("fundamental/", "fundamental"),
    ("futures/", "futures"),
)

#: 与策略无关、每天必跑的收口步骤：行情轴 / 状态位 / 宽表自洽 / 数据体检。
ALWAYS_STEPS: Tuple[str, ...] = ("meta", "status", "wide_store", "verify")

#: **存在于步骤表、但任何因子都不会引用**的步骤：`rf`（无风险利率）只喂宏观诊断工具，
#: 不是任何选股/择时因子的输入。显式列出来，让 `describe()` 能说清「它被裁了」而不是
#: 让它在报表里静默消失。
UNREFERENCED_STEPS: Tuple[str, ...] = ("rf",)

#: `data_dependencies` 的单数键 → 步骤。
DEP_KEY_TO_STEPS: Dict[str, Tuple[str, ...]] = {
    "pool": ("pools",),
    "trade_cal": ("meta",),
    "stock_list": ("meta",),
}

#: 缺省「够用窗口」起点回溯年数（真身 `config/data/fetch.yaml::scope.window_lookback_years`；
#: 这里的值只在配置文件读不到时兜底，正常路径不会用到）。
_FALLBACK_LOOKBACK_YEARS = 1

#: 财报事件配置里的 market 名 → 数据层市场名（`a_share` 的板块池/行情目录都叫 `cn`）。
_EARNINGS_MARKET_TO_DATA: Dict[str, str] = {"us": "us", "a_share": "cn", "cn": "cn", "hk": "hk"}


# --------------------------------------------------------------------------- #
# 一、配置（只有这一个函数读盘；推导本身是纯函数）
# --------------------------------------------------------------------------- #
def load_config() -> Dict[str, Any]:
    """读 `config/data/fetch.yaml::scope`（缺失/损坏返回空字典 = 走保守缺省）。"""
    try:
        from common.util import params as params_mod

        config_dict = params_mod.load("data/fetch.yaml") or {}
    except Exception:                                   # noqa: BLE001
        return {}
    scope = config_dict.get("scope")
    return dict(scope) if isinstance(scope, dict) else {}


def scope_enabled(config_dict: Optional[Mapping[str, Any]] = None) -> bool:
    """裁剪总开关（`scope.enabled`，缺省开启；`0` = 退化为固定步骤表全跑）。"""
    config_map = dict(config_dict) if config_dict is not None else load_config()
    return bool(int(config_map.get("enabled", 1)))


def unknown_full(config_dict: Optional[Mapping[str, Any]] = None) -> bool:
    """`unknown` 非空时是否保守全跑（`scope.unknown_full`，缺省开启）。"""
    config_map = dict(config_dict) if config_dict is not None else load_config()
    return bool(int(config_map.get("unknown_full", 1)))


def lookback_years(config_dict: Optional[Mapping[str, Any]] = None) -> int:
    """够用窗口起点回溯年数（`scope.window_lookback_years`）。"""
    config_map = dict(config_dict) if config_dict is not None else load_config()
    try:
        return max(0, int(config_map.get("window_lookback_years", _FALLBACK_LOOKBACK_YEARS)))
    except (TypeError, ValueError):
        return _FALLBACK_LOOKBACK_YEARS


# --------------------------------------------------------------------------- #
# 二、结果结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DataWindow:
    """补数用的「够用窗口」：区间 × 票范围 × 需要的财务表。"""

    start: str = ""                       # YYYYMMDD（空 = 无法推导，补数脚本要求显式 --start）
    end: str = ""                         # YYYYMMDD
    pool_spec: Optional[Mapping[str, Any]] = None   # 池口径快照（补数时据此解析票范围）
    tables: Tuple[str, ...] = ()          # 需要的财务表（空 = 不需要财务数据）

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "pool_spec": (dict(self.pool_spec) if self.pool_spec else None),
            "tables": list(self.tables),
        }


@dataclass(frozen=True)
class StepScope:
    """一次推导的产物：哪些步骤要跑、为什么、够用窗口、以及有没有说不清的输入词。

    `attrs`（2026-11-13）：**属性维度**——`{数据集 id: {子集参数: 取值}}`，例如
    `{"fundamental/cn_finance": {"tasks": ("fina",)}}` 表示「只要财务表的 fina 子表」。
    键不存在 = 未声明（该数据集整包抓，宁多抓）；空映射 = 明确不需要。
    """

    steps: frozenset = frozenset()
    why: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    window: Optional[DataWindow] = None
    unknown: Tuple[str, ...] = ()
    full: bool = False                    # True = 保守全跑（不裁剪）
    reason: str = ""                      # 人读原因（日志/预览直接打印）
    attrs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def needs(self) -> Optional[frozenset]:
        """传给 `refresh.plan(needs=...)` 的值：`None` = 全跑。"""
        return None if self.full else self.steps

    def keeps(self, step: str) -> bool:
        return self.full or step in self.steps


# --------------------------------------------------------------------------- #
# 三、推导
# --------------------------------------------------------------------------- #
def _add(why: Dict[str, List[str]], step: str, source: str) -> None:
    srcs = why.setdefault(step, [])
    if source and source not in srcs:
        srcs.append(source)


def _map_input(word: str, why: Dict[str, List[str]], source: str,
               unknown: List[str]) -> bool:
    """一个因子 input 词 → 步骤。返回是否映射成功。"""
    steps = INPUT_TO_STEPS.get(word)
    if steps is None:
        if word not in unknown:
            unknown.append(word)
        return False
    for step_name in steps:
        _add(why, step_name, source)
    return True


def _market_of_strategy(strategy: Any) -> str:
    """交付物所属市场（`data_dependencies.pool.spec.market` 优先，其次池快照）。"""
    dd = strategy.data_dependencies or {}
    spec = (dd.get("pool") or {}).get("spec") if isinstance(dd.get("pool"), Mapping) else None
    for src in (spec, strategy.pool_spec_frozen):
        if isinstance(src, Mapping):
            market_key = str(src.get("market") or "").strip().lower()
            if market_key:
                return market_key
    return "cn"


def _add_attr(attrs: Dict[str, Dict[str, Any]], dataset: str, param: str,
              value: Any, source: str) -> None:
    """把一条属性需求并进 `attrs`（同数据集同参数取并集；`value=()` 表示整包）。"""
    rec = attrs.setdefault(dataset, {})
    if not param:                                  # 无子集参数的属性（整表）
        rec.setdefault("_why", [])
        if source not in rec["_why"]:
            rec["_why"].append(source)
        return
    cur = rec.get(param)
    if cur is None:
        rec[param] = tuple(value or ())
    elif value:
        rec[param] = tuple(sorted({str(element) for element in cur} | {str(element) for element in value}))
    rec.setdefault("_why", [])
    if source not in rec["_why"]:
        rec["_why"].append(source)


def _attr_of_input(word: str, market: str) -> Optional[Tuple[str, str, Tuple[str, ...]]]:
    """因子 input 词 → `(数据集 id, 子集参数名, 子集值)`；该市场没有这类数据 → `None`。"""
    hit = INPUT_TO_ATTRS.get(str(word))
    if hit is None:
        return None
    kind, subset = hit
    dataset = ATTR_DATASETS.get((kind, market))
    if not dataset:
        return None
    return dataset, ATTR_PARAM.get(kind, ""), tuple(subset)


def _raw_prefix_step(path: str) -> Optional[str]:
    path_key = str(path or "").replace("\\", "/").lstrip("./")
    for prefix, step in RAW_PREFIX_TO_STEPS:
        if path_key.startswith(prefix):
            return step
    return None


def _window_of(strategy: Any, tables: Iterable[str], *,
               lookback: int, today: str) -> Optional[DataWindow]:
    start = ""
    raw_start = str((strategy.pool_spec or {}).get("start") or "")
    if raw_start:
        try:
            start = "%04d0101" % (int(raw_start[:4]) - max(0, lookback))
        except (TypeError, ValueError):
            start = ""
    dd = strategy.data_dependencies or {}
    pool_spec = (dd.get("pool") or {}).get("spec") if isinstance(dd.get("pool"), dict) else None
    return DataWindow(start=start, end=today, pool_spec=pool_spec,
                      tables=tuple(sorted(set(tables))))


def _timing_factor_names(tparams: Mapping) -> List[str]:
    """择时档里引用的因子名（只取名字，不判 needs）。

    形状：`params.screen.candidates` —— 每项是 `{factor, factor_params}` 或
    形如 `set:<库名>` 的令牌（令牌代表一整库因子，按「量价」处理、不报未映射）。
    """
    raw = (tparams.get("screen") or {}).get("candidates")
    out: List[str] = []
    for item in raw or ():
        if isinstance(item, Mapping):
            fid = str(item.get("factor") or "").strip()
        else:
            fid = str(item or "").strip()
        if fid and not fid.startswith("set:"):
            out.append(fid)
    return out


def required_steps(strategies: Sequence[Mapping[str, Any]], *,
                   factor_inputs: Optional[Mapping[str, Sequence[str]]] = None,
                   timing_needs: Optional[Mapping[str, Sequence[str]]] = None,
                   lookback: Optional[int] = None,
                   today: Optional[str] = None,
                   config_dict: Optional[Mapping[str, Any]] = None) -> StepScope:
    """把一批策略交付物（`predict.yaml` 的派生视图/dict）推导成「必需步骤 + 够用窗口」。

    参数
      `strategies`    交付物 dict 列表（已解析好的 JSON，**本函数不读文件**）；
      `factor_inputs` `{factor_id: inputs}`，由调用方从因子库注入（见模块 docstring）；
                      取不到时传 `None` → 因子的数据需求说不清 → 保守全跑；
      `timing_needs`  `{择时因子名: needs}`，可选；缺省按「量价」处理（只多抓 kline，
                      kline 本身是必需步骤，因此不会漏数）；
      `lookback`      够用窗口回溯年数（缺省读 `scope.window_lookback_years`）；
      `today`         窗口终点（缺省今天，`YYYYMMDD`）；
      `cfg`           `scope` 配置字典（缺省读 `config/data/fetch.yaml`）。

    返回 `StepScope`；`scope.needs()` 即 `refresh.plan(needs=...)` 的入参（`None` = 全跑）。
    """
    conf = dict(config_dict) if config_dict is not None else load_config()
    lb = lookback_years(conf) if lookback is None else max(0, int(lookback))
    end_day = today or _dt.date.today().strftime("%Y%m%d")
    strict_unknown = unknown_full(conf)

    strategy_list = [strategy_item for strategy_item in (strategies or ()) if strategy_item is not None]
    why: Dict[str, List[str]] = {}
    unknown: List[str] = []
    attrs: Dict[str, Dict[str, Any]] = {}
    steps = set(ALWAYS_STEPS)
    for step_name in ALWAYS_STEPS:
        _add(why, step_name, "恒定收口步骤")

    if not strategy_list:
        return StepScope(steps=frozenset(steps), why={k: tuple(param_value) for k, param_value in why.items()},
                         window=None, unknown=(), attrs={},
                         reason="没有线上策略 → 只跑恒定收口步骤")

    tables: List[str] = []
    windows: List[DataWindow] = []
    force_full: List[str] = []

    for strategy_item in strategy_list:
        name = str(strategy_item.name or "<未命名策略>")
        market = _market_of_strategy(strategy_item)
        dd = strategy_item.data_dependencies
        if not isinstance(dd, Mapping) or not dd:
            force_full.append(f"{name} 缺 data_dependencies")
            continue

        # 1) 数据依赖声明
        for key, target in DEP_KEY_TO_STEPS.items():
            if key in dd:
                for st in target:
                    _add(why, st, f"{name}.data_dependencies.{key}")
        for dep in (dd.get("raw") or ()):
            if not isinstance(dep, Mapping):
                continue
            step = _raw_prefix_step(dep.get("path"))
            if step:
                _add(why, step, f"{name}.raw:{dep.get('name') or dep.get('path')}")
            else:
                unknown.append(f"raw:{dep.get('path')}")

        # 2) 选股因子
        for factor_item in (strategy_item.factors or ()):
            fid = str((factor_item or {}).get("factor_id") or "")
            if not fid:
                continue
            inputs = (factor_inputs or {}).get(fid)
            if inputs is None:
                force_full.append(f"{name} 的因子 {fid} 取不到 inputs")
                continue
            for word in inputs:
                if not _map_input(str(word), why, f"{name}.{fid}", unknown):
                    tables.append("")            # 占位：未映射词已在 unknown 里
                if str(word) in INPUT_TO_TABLES:
                    tables.append(INPUT_TO_TABLES[str(word)])
                hit = _attr_of_input(str(word), market)
                if hit:
                    _add_attr(attrs, hit[0], hit[1], hit[2], f"{name}.{fid}:{word}")

        # 3) 择时
        timing = strategy_item.timings or {}
        if isinstance(timing, Mapping) and timing.get("enabled"):
            tparams = timing.get("params") or {}
            bench = str(timing.get("bench") or "")
            _add(why, "bench_pools", f"{name}.timings.bench={bench or '<缺省>'}")
            _add(why, "ret", f"{name}.timings.enabled（闸门分母）")
            for tname in _timing_factor_names(tparams):
                needs = (timing_needs or {}).get(tname)
                if needs is None:
                    # 未注入则该因子按「量价」处理：kline 本就是必需步骤，不会漏数
                    _add(why, "kline", f"{name}.timings.{tname}（按量价处理）")
                    continue
                for word in needs:
                    mapped = NEEDS_TO_STEPS.get(str(word))
                    if mapped is None:
                        unknown.append(f"timing:{word}")
                        continue
                    for st in mapped:
                        _add(why, st, f"{name}.timings.{tname}:{word}")
                    kind = _TIMING_WORD_TO_ATTR.get(str(word))
                    ds = ATTR_DATASETS.get((kind, market)) if kind else None
                    if ds:
                        _add_attr(attrs, ds, "", (), f"{name}.timings.{tname}:{word}")

        windows.append(_window_of(strategy_item, tables, lookback=lb, today=end_day) or
                       DataWindow(end=end_day, tables=tuple(sorted(set(tables)))))

    # 4) 汇总窗口（多策略取并集：起点取最早、表取并集）
    window: Optional[DataWindow] = None
    real_windows = [w for w in windows if w is not None]
    if real_windows:
        starts = [w.start for w in real_windows if w.start]
        window = DataWindow(
            start=min(starts) if starts else "",
            end=max((w.end for w in real_windows if w.end), default=end_day),
            pool_spec=next((w.pool_spec for w in real_windows if w.pool_spec), None),
            tables=tuple(sorted({table for w in real_windows for table in w.tables if table})),
        )

    steps |= set(why)
    why_clean = {k: tuple(param_value) for k, param_value in why.items()}

    # 5) 安全规则
    attrs_out = {k: dict(param_value) for k, param_value in attrs.items()}
    if force_full:
        return StepScope(steps=frozenset(), why=why_clean, window=window,
                         unknown=tuple(unknown), full=True, attrs=attrs_out,
                         reason="保守全跑：" + "；".join(force_full[:3]))
    if unknown and strict_unknown:
        return StepScope(steps=frozenset(), why=why_clean, window=window,
                         unknown=tuple(unknown), full=True, attrs=attrs_out,
                         reason=("保守全跑：无法映射的数据依赖词 %s（词表见 requirements.py）"
                                 % "、".join(sorted(set(unknown))[:5])))
    return StepScope(steps=frozenset(steps), why=why_clean, window=window,
                     unknown=tuple(unknown), full=False, attrs=attrs_out,
                     reason="按策略引用裁剪（%d 条策略）" % len(strategy_list))


# --------------------------------------------------------------------------- #
# 四、人读说明（预览/日志共用）
# --------------------------------------------------------------------------- #
def describe(scope: StepScope, all_steps: Optional[Sequence[str]] = None) -> List[str]:
    """把 `StepScope` 渲染成可直接 print 的行（被裁步骤必须显式列出原因）。

    `all_steps` 缺省用本模块已知的步骤全集（含 `UNREFERENCED_STEPS`）；调用方若有
    更权威的清单（如 `refresh.plan()` 的产物）可以传进来，输出会逐一对齐。
    """
    all_set = [str(step_name) for step_name in (all_steps if all_steps is not None else sorted(_KNOWN_STEPS))]
    out: List[str] = []
    if scope.full:
        out.append("[scope] 本次不裁剪（%s）：%d 步全跑" % (scope.reason or "保守策略", len(all_set)))
        if scope.unknown:
            out.append("[scope]   未映射的依赖词：%s" % "、".join(scope.unknown))
        return out
    kept = [step_name for step_name in all_set if step_name in scope.steps]
    dropped = [step_name for step_name in all_set if step_name not in scope.steps]
    out.append("[scope] 本次计划 %d/%d 步（%s）" % (len(kept), len(all_set), scope.reason))
    unknown_steps = [step_name for step_name in dropped if step_name not in _KNOWN_STEPS]
    for step_name in dropped:
        if step_name in unknown_steps:
            out.append("[scope]   ✂ 裁掉 %-14s（恒定/策略均未引用）" % step_name)
            continue
        out.append("[scope]   ✂ 裁掉 %-14s（策略未引用）" % step_name)
    for ds, rec in (scope.attrs or {}).items():
        subs = {k: param_value for k, param_value in rec.items() if k != "_why"}
        if subs:
            out.append("[scope] 属性 %-28s %s" % (
                ds, "；".join("%s=%s" % (k, list(param_value) if isinstance(param_value, (list, tuple)) else param_value)
                              for k, param_value in subs.items())))
        else:
            out.append("[scope] 属性 %-28s 整表" % ds)
    if scope.window and scope.window.tables:
        out.append("[scope] 财务够用窗口 %s~%s，表 %s%s"
                   % (scope.window.start or "?", scope.window.end or "?",
                      "/".join(scope.window.tables),
                      "，票范围按池快照" if scope.window.pool_spec else ""))
    return out


#: `describe()` 用来区分「恒定步骤」与「未知步骤」的集合（只影响打印措辞，不影响判定）
_KNOWN_STEPS: frozenset = frozenset(ALWAYS_STEPS) | frozenset(UNREFERENCED_STEPS) | frozenset(
    {step_name for param_value in INPUT_TO_STEPS.values() for step_name in param_value}
) | frozenset({step_name for param_value in NEEDS_TO_STEPS.values() for step_name in param_value}) | frozenset(
    {step_name for param_value in DEP_KEY_TO_STEPS.values() for step_name in param_value}
) | frozenset({step_name for _, step_name in RAW_PREFIX_TO_STEPS}) | frozenset(
    {"bench_pools", "ret", "index", "futures", "capital_flow", "fundamental"}
)


# --------------------------------------------------------------------------- #
# 五、从「策略配置」推导数据窗口（train.yaml / predict.yaml）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConfigSpec:
    """一份策略配置 → 「这次该抓/该建哪段区间、哪些市场板块、哪些表」。

    与 `StepScope` 的分工：`StepScope` 回答「跑哪些步骤」（线上 `predict.yaml` 的裁剪），
    本结构回答「区间与范围」，供 `scripts/fetch.py build` 与 `refresh.plan(window=...)` 使用。
    """

    kind: str = ""                                  # multifactor / earnings / strategy_json
    market: str = ""                                # cn / us / hk
    boards: Tuple[str, ...] = ()                    # 已归一（cn_main / us_all …）
    start: str = ""                                 # YYYYMMDD（已含回溯年数）
    end: str = ""                                   # YYYYMMDD（已截到最新已收盘交易日）
    pool_spec: Optional[Mapping[str, Any]] = None    # 池口径快照（票范围由它决定）
    tables: Tuple[str, ...] = ()                     # 需要的财务表（空 = 不需要）
    factors: Tuple[str, ...] = ()                    # 因子候选（原 token 或已展开 id）
    needs: Optional[frozenset] = None                # 给 refresh.plan(needs=...)；None = 全跑
    reason: str = ""                                 # 人读来源说明（打印用）
    #: 属性维度 `{数据集 id: {子集参数: 取值}}`（2026-11-13，由 data_scope 注入）
    attrs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: 自建指数声明（None = 未声明；() = 明确不建；非空 = 按声明建）
    benches: Optional[Tuple[str, ...]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind, "market": self.market, "boards": list(self.boards),
            "start": self.start, "end": self.end,
            "pool_spec": (dict(self.pool_spec) if self.pool_spec else None),
            "tables": list(self.tables), "factors": list(self.factors),
            "needs": (sorted(self.needs) if self.needs is not None else None),
            "attrs": {k: dict(param_value) for k, param_value in (self.attrs or {}).items()},
            "benches": (None if self.benches is None else list(self.benches)),
            "reason": self.reason,
        }


def _norm_day(param_value: Any) -> str:
    """`2010-01-04` / `20100104` / `20100104.0` / None → `YYYYMMDD`（认不出返回空串）。"""
    if param_value is None:
        return ""
    text = str(param_value).strip()
    if not text:
        return ""
    if text.lower() in ("now", "null", "none"):
        return ""
    text = text.replace("-", "").replace("/", "")[:8]
    return text if (len(text) == 8 and text.isdigit()) else ""


def latest_closed(market: str) -> str:
    """该市场最近一个已收盘交易日（口径真身 `data/freshness/session.py::latest_closed_day`）。"""
    try:
        from data.freshness import session as _session

        return str(_session.latest_closed_day(market) or "")
    except Exception:                                   # noqa: BLE001  守卫不可用不硬失败
        return ""


def _count_trade_days(market: str, lo: str, hi: str) -> int:
    """区间内交易日数（cn 走 trade_cal；us/hk 按工作日近似——只用于「区间是否为空」判定）。"""
    if market == "cn":
        try:
            from data.freshness import session as _session

            days = _session.cn_trade_days()
        except Exception:                               # noqa: BLE001
            days = []
        if days:
            return sum(1 for trade_date in days if lo <= str(trade_date) <= hi)
    try:
        d0 = _dt.date(int(lo[:4]), int(lo[4:6]), int(lo[6:8]))
        d1 = _dt.date(int(hi[:4]), int(hi[4:6]), int(hi[6:8]))
    except (TypeError, ValueError):
        return 0
    n, day_cursor = 0, d0
    while day_cursor <= d1:
        if day_cursor.weekday() < 5:
            n += 1
        day_cursor += _dt.timedelta(days=1)
    return n


def shift_back(market: str, day: str, n: int) -> str:
    """把 `day` 往前推 `n` 个交易日（因子预热用；cn 走 trade_cal，us/hk 按工作日近似）。

    为什么需要：因子面板在 `start` 之前还要读 `lookback` 个交易日的数据喂 rolling 算子；
    如果采集窗口从 `start` 开始，预热段就是空的 → 面板头部整片失真。因此**采集窗口的起点
    必须再往前扣预热天数**（`equity_selection.multifactor.data_scope.scope_of_config` 负责扣）。
    """
    k = max(0, int(n or 0))
    text = _norm_day(day)
    if not k or not text:
        return text
    if market == "cn":
        try:
            from data.freshness import session as _session

            days = _session.cn_trade_days()
        except Exception:                               # noqa: BLE001
            days = []
        if days and text in days:
            i = days.index(text)
            return str(days[max(0, i - k)])
    try:
        day_cursor = _dt.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    except (TypeError, ValueError):
        return text
    count = 0
    while count < k:
        day_cursor -= _dt.timedelta(days=1)
        if day_cursor.weekday() < 5:
            count += 1
    return day_cursor.strftime("%Y%m%d")


def _clamp_window(market: str, start: Any, end: Any, *,
                  lookback: Optional[int] = None,
                  today: Optional[str] = None) -> Tuple[str, str]:
    """声明区间 → 「够用窗口」`(start, end)`；非法输入硬报错，**禁止降级成全量**。

    · 起点 = `min(声明起点所在年 − 回溯年数 的 0101, 声明起点)`；
      回溯年数真身 `config/data/fetch.yaml::scope.window_lookback_years`；
    · 终点 = `min(声明终点, 最新已收盘交易日)`；`end` 为空 / `now` = 最新已收盘交易日。
    """
    text = _norm_day(start)
    if not text:
        raise SystemExit(
            f"[requirements] 配置缺起点（market={market}）：两侧都写 stock_candidates.start")
    declared_end = _norm_day(end)
    if declared_end and text > declared_end:
        raise SystemExit(
            f"[requirements] 区间非法：声明起点 {text} > 声明终点 {declared_end}（market={market}）；"
            f"检查配置里的起止日期")
    lb = lookback_years() if lookback is None else max(0, int(lookback))
    latest = _norm_day(today) or latest_closed(market) or _dt.date.today().strftime("%Y%m%d")
    e = declared_end or latest
    if e > latest:
        e = latest
    try:
        base = "%04d0101" % (int(text[:4]) - lb)
    except ValueError:
        base = text
    s2 = min(base, text)
    if s2 > e:
        raise SystemExit(
            f"[requirements] 区间非法：起点 {s2} > 终点 {e}（market={market}）；"
            f"检查配置里的起止日期与最新已收盘交易日")
    if _count_trade_days(market, s2, e) <= 0:
        raise SystemExit(
            f"[requirements] 区间 {s2}~{e}（market={market}）内没有交易日；"
            f"检查配置起止日期（或先跑 `python scripts/fetch.py fetch-data --task meta` 建交易日历）")
    return s2, e


def tables_of_factors(factor_ids: Iterable[str],
                      factor_inputs: Optional[Mapping[str, Sequence[str]]] = None
                      ) -> Tuple[str, ...]:
    """因子 id 列表 → 需要的财务表（去重保序；`factor_inputs` 由调用方从因子库注入）。"""
    out: List[str] = []
    for fid in factor_ids or ():
        for word in (factor_inputs or {}).get(str(fid), ()) or ():
            step_name = INPUT_TO_TABLES.get(str(word))
            if step_name and step_name not in out:
                out.append(step_name)
    return tuple(out)


def attrs_of_factors(factor_ids: Iterable[str],
                     factor_inputs: Optional[Mapping[str, Sequence[str]]] = None,
                     *, market: str = "cn") -> Dict[str, Dict[str, Any]]:
    """因子 id 列表 → **属性维度** `{数据集 id: {子集参数: 取值}}`（2026-11-13）。

    与 `tables_of_factors` 的区别：这里按**目标市场**解析数据集 id（`ATTR_DATASETS`），
    并保留子集参数（`tasks` / `codes`），供执行层原样注入步骤 kwargs。
    """
    out: Dict[str, Dict[str, Any]] = {}
    mk = str(market or "cn").strip().lower()
    for fid in factor_ids or ():
        for word in (factor_inputs or {}).get(str(fid), ()) or ():
            hit = _attr_of_input(str(word), mk)
            if hit:
                _add_attr(out, hit[0], hit[1], hit[2], f"{fid}:{word}")
    return out


def needs_of_factors(factor_ids: Iterable[str],
                     factor_inputs: Optional[Mapping[str, Sequence[str]]] = None
                     ) -> Optional[frozenset]:
    """因子 id 列表 → `refresh.plan(needs=...)` 的步骤集合。

    任一输入词映射不到步骤（`INPUT_TO_STEPS` 缺词）→ 返回 `None`（= 不裁剪、全跑），
    与 `required_steps` 的「宁多抓不漏数」同一条安全规则。
    """
    steps = set()
    for fid in factor_ids or ():
        words = (factor_inputs or {}).get(str(fid))
        if words is None:
            return None
        for word in words or ():
            mapped = INPUT_TO_STEPS.get(str(word))
            if mapped is None:
                return None
            steps.update(mapped)
    steps.update(ALWAYS_STEPS)
    return frozenset(steps)


def _spec_of_train(doc: Mapping[str, Any], cfg_path: str, *,
                      factor_inputs: Optional[Mapping[str, Sequence[str]]],
                      lookback: Optional[int], today: Optional[str]) -> ConfigSpec:
    """多因子实验 `train.yaml`：区间与板块来自 `stock_candidates`。

    市场 / 板块短名 / 起止窗口的解析**只在本层调用 `equity_candidates.parse.window_of`**
    （字段校验、`all` 展开、`now/null` 归一都在那里），本函数只做数据层的事
    （换算数据窗口、剔无成员板块、推财务表与步骤）。
    """
    # 函数内延迟 import：`data/` 只允许认识 `equity_candidates.parse`（纯解析、零 IO），
    # 不得认识 `pools/` 与 `fetch/`（抓数名单由编排层以 codes= 传入）。
    from equity_candidates.parse.window import window_of

    sc = doc.get("stock_candidates")
    if not isinstance(sc, Mapping):
        raise SystemExit(f"[requirements] {cfg_path}：stock_candidates 必须是映射")
    win = window_of(sc, where=f"{cfg_path} 的 stock_candidates", default_start="20070104")
    market, boards = win.market, win.boards
    start, end = _clamp_window(market, win.start, win.end,
                               lookback=lookback, today=today)
    # 选股四块在 strategy_equity_selection.para（本函数只认这一处；写在别处即未知字段报错）
    pre = ((doc.get("strategy_equity_selection") or {}).get("para") or {}).get("preprocess") or {}
    tokens = tuple(str(element) for element in (pre.get("candidates") or ()))
    pool_spec = dict(sc)
    return ConfigSpec(
        kind=KIND_TRAIN, market=market, boards=tuple(boards), start=start, end=end,
        pool_spec=pool_spec, tables=tables_of_factors(tokens, factor_inputs),
        factors=tokens, needs=None,
        reason=f"多因子实验 {os.path.basename(cfg_path)}（stock_candidates）",
    )


def _spec_of_earnings(doc: Mapping[str, Any], cfg_path: str, *,
                      lookback: Optional[int], today: Optional[str]) -> ConfigSpec:
    """财报事件实验 `train.yaml`：区间与市场来自 `stock_candidates`（与多因子同一块）。

    解析同样只走 `equity_candidates.parse.window_of`；本层只做「策略市场名 → 数据层市场名」
    的映射（`a_share` → `cn`）与数据窗口换算。
    """
    from equity_candidates.parse.window import window_of

    sc = doc.get("stock_candidates")
    if not isinstance(sc, Mapping):
        raise SystemExit(
            f"[requirements] {cfg_path}：财报事件配置必须含 stock_candidates 映射"
            f"（2026-11-11 起与多因子同构，旧写法 market + pool.primitives 已删除）")
    win = window_of(sc, where=f"{cfg_path} 的 stock_candidates", default_start="20100101")
    # `a_share` 在数据层就是 `cn`（板块池/行情目录都按 cn 命名）
    market = _EARNINGS_MARKET_TO_DATA.get(win.market, win.market)
    boards = win.boards
    start, end = _clamp_window(market, win.start, win.end,
                               lookback=lookback, today=today)
    # 建池清单要剔掉「登记了但清单里没有任何成员」的板块：建空板块池会直接报错，
    # 等于让一条合法配置（boards: [all]）跑不动。逐日宽表市场（cn）没有这个问题，一律保留。
    boards = _boards_with_members(market, boards)
    pool_spec = dict(sc)
    pool_spec["market"] = market                       # 归一后的数据层市场名（cn / us / hk）
    pool_spec["boards"] = list(boards)                 # 归一后的全局板块名（已剔空板块）
    return ConfigSpec(
        kind=KIND_EARNINGS, market=market, boards=tuple(boards), start=start, end=end,
        pool_spec=pool_spec, tables=(), factors=(), needs=None,
        reason=f"财报事件实验 {os.path.basename(cfg_path)}（stock_candidates）",
    )


def _boards_with_members(market: str, boards: Any) -> Tuple[str, ...]:
    """剔除「该市场登记了、但全市场清单里没有任何成员」的板块（`all` 展开后的常客）。

    为什么需要：`boards: [all]` 会展开到该市场全部板块，若某个板块在清单里没有任何成员
    （如港股 GEM 长期无成分），去建它的池会以「快照池为空」失败，把一条合法配置堵死。
    清单缺失时**不猜**，原样返回（让建池阶段报「清单缺失，先跑 us-stock-list / hk-stock-list」）。
    """
    if market not in ("us", "hk"):
        return tuple(boards)                            # cn 走逐日宽表，无清单可查
    try:
        import pandas as pd

        from data.store import paths as data_config

        path = getattr(data_config, "US_STOCK_LIST" if market == "us" else "HK_STOCK_LIST", None)
        if not path or not os.path.exists(path):
            return tuple(boards)
        board_df = pd.read_parquet(path, columns=["board"])
        have = {str(b) for b in board_df["board"].dropna().unique()}
    except Exception:                                   # noqa: BLE001 守卫不可用不硬失败
        return tuple(boards)
    keep = tuple(b for b in boards if b in have)
    dropped = [b for b in boards if b not in have]
    if dropped:
        print(f"[requirements] ⚠️ 跳过无成员的板块 {dropped}（{market} 清单里没有任何标的属于它）；"
              f"本次建池清单 = {list(keep)}", flush=True)
    return keep or tuple(boards)


def config_spec(path: str, *, factor_inputs: Optional[Mapping[str, Sequence[str]]] = None,
                timing_needs: Optional[Mapping[str, Sequence[str]]] = None,
                lookback: Optional[int] = None, today: Optional[str] = None,
                doc: Optional[Mapping[str, Any]] = None) -> ConfigSpec:
    """**策略配置 → 数据窗口与范围**（`scripts/fetch.py build` 的唯一解析入口）。

    按**内容**分派（文件名可改），两类合法配置（2026-11-11 起交付物与训练配置同构）：

    | 配置 | 判据 | 区间来源 |
    |---|---|---|
    | 多因子实验 `train.yaml` / 交付物 `predict.yaml` | `stock_candidates` | `stock_candidates.start/end` |
    | 财报事件实验 `train.yaml` | `strategy_equity_selection.para.events`（+ `stock_candidates`） | `stock_candidates.start/end`（`now` = 最新已收盘日） |

    终点统一截到「最新已收盘交易日」；起点统一回推 `window_lookback_years` 年。
    `factor_inputs` / `timing_needs` 由调用方注入（本模块不 import 任何策略包）——
    取不到时财务表与步骤集合按「保守全跑」处理。

    `doc`（2026-11-13）：调用方已展开的配置树（**A 股 `stock_candidates` 是 `{collection: <名>}`
    引用形态，必须先展开**）。默认从 `path` 读；本模块**不自己展开**——展开的唯一实现在
    `equity_selection/config/pool_ref.py`（数据层不得正向依赖 `benchmark`）。
    """
    raw = str(path or "").strip()
    if not raw:
        raise SystemExit("[requirements] config_spec 需要配置路径")
    cfg_path = os.path.abspath(raw)
    if not os.path.exists(cfg_path):
        raise SystemExit(f"[requirements] 配置不存在：{cfg_path}")

    from common.util.io import load_yaml

    doc = dict(doc) if doc is not None else load_yaml(cfg_path)
    if not isinstance(doc, Mapping):
        raise SystemExit(
            f"[requirements] {cfg_path} 顶层必须是映射，实际是 {type(doc).__name__}")

    _sc = doc.get("stock_candidates")
    if isinstance(_sc, Mapping) and "collection" in _sc and not str(_sc.get("market") or "").strip():
        raise SystemExit(
            f"[requirements] {cfg_path} 的 stock_candidates 是**未展开**的引用形态"
            f"（collection={_sc.get('collection')!r}）。\n"
            f"  请先展开再交给本函数：\n"
            f"    · 唯一实现：equity_selection.config.pool_ref.expand_pool_ref(...)\n"
            f"    · 或直接调 equity_selection.multifactor.data_scope.scope_of_config（内部会展开）\n"
            f"  分层原因：展开要读 config/benchmark/custom（中立层），数据层不得正向依赖它。")

    # 判据顺序：财报线也含 `stock_candidates`（2026-11-11 同构），必须先认选股块里的事件子块
    # （`strategy_equity_selection.para.events`；2026-11-11 起替代已删除的顶层 `screen`）
    _sel = (doc.get("strategy_equity_selection") or {}).get("para")
    if isinstance(_sel, Mapping) and "events" in _sel and "target" not in doc:
        return _spec_of_earnings(doc, cfg_path, lookback=lookback, today=today)
    if "stock_candidates" in doc:
        return _spec_of_train(doc, cfg_path, factor_inputs=factor_inputs,
                                 lookback=lookback, today=today)
    raise SystemExit(
        f"[requirements] 认不出配置种类：{cfg_path}\n"
        f"  顶层块 = {sorted(doc)}\n"
        f"  合法配置两类：\n"
        f"    · 多因子实验 / 线上交付物 train.yaml | predict.yaml：含 stock_candidates\n"
        f"    · 财报事件实验 train.yaml：strategy_equity_selection.para 含 events"
        f"（stock_candidates 与多因子同构）")


__all__ = [
    "ALWAYS_STEPS",
    "ATTR_DATASETS",
    "ATTR_PARAM",
    "ConfigSpec",
    "DEP_KEY_TO_STEPS",
    "DataWindow",
    "INPUT_TO_ATTRS",
    "INPUT_TO_STEPS",
    "INPUT_TO_TABLES",
    "KIND_EARNINGS",
    "KIND_TRAIN",
    "KIND_STRATEGY_JSON",
    "NEEDS_TO_STEPS",
    "RAW_PREFIX_TO_STEPS",
    "StepScope",
    "UNREFERENCED_STEPS",
    "attrs_of_factors",
    "config_spec",
    "describe",
    "latest_closed",
    "load_config",
    "lookback_years",
    "needs_of_factors",
    "required_steps",
    "scope_enabled",
    "tables_of_factors",
    "unknown_full",
]
