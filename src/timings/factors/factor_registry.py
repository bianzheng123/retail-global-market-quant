# -*- coding: utf-8 -*-
"""timings.factors.factor_registry：择时因子库的**契约层**（声明 + 注册 + 取数 + 描述）。

**库模块**（无可执行入口）：类别文件（`trend.py` / `momentum.py` / …）只写「纯函数 + 一行
`@register(...)`」，本模块负责把它们的声明收进一个注册表，并提供唯一的取数入口 `compute`。

## 契约（三层各管一段，互不越界）

| 层 | 文件 | 职责 |
|---|---|---|
| 契约层 | `base.py`（本文件） | `FactorSpec` 定义、`NEEDS` 词表、注册与唯一性断言、`check_params` / `compute` / `describe` / `instance_label` |
| 类别层 | `trend.py` / `momentum.py` / `volatility.py` / `position.py` / `volume.py` / `breadth.py` / `structure.py` / `crowding.py` / `futures.py` / `credit.py` / `rates.py` / `valuation.py` / `macro.py` / `seasonality.py` | 一个类别一个文件，只放纯函数 + `@register` 声明 |
| 聚合层 | `__init__.py` | 导入全部类别模块 → 冻结 `FACTOR_REGISTRY` / `FACTOR_NAMES` → 导出唯一门面 |

## 因子契约（每个因子必须满足）

1. **纯函数**：`fn(ctx, **params) -> pd.Series`，只读 `ctx`（交易日上下文），不读盘、不联网、
   不判断仓位。取数失败由 `ctx.col()` / `ctx.macro_value()` 等**当场报错**，不静默返回错误数值。
2. **点-in-time**：`value[t]` 只用 t 日收盘及之前的数据；**因子层自己不 shift**
   （位移只在 `s5_composite/signals.py::position_series` 末尾做一次，两层都 shift 会变成双重延迟）。
3. **方向统一**：`direction=±1` 把「越大越看空」的因子在 `compute` 里乘上 −1，
   于是下游的分档阈值、IC 符号、分组单调性全部按「**数值大 = 看多**」读。
4. **参数显式**：`params` 声明的键必须与调用时传入的**恰好相等**（缺键 / 多键都报错），
   代码不留默认值——缺省写在实验配置里，不藏在 Python 里。

## 数据依赖词表（`NEEDS`）

| 词 | 含义 | 来源 | 实时快照可满足 |
|---|---|---|---|
| `open` / `high` / `low` / `close` / `vol` / `amount` | 择时对象的量价列 | `ctx.col(...)`（官方指数日线 / 当日快照） | 是 |
| `nav` | 复利净值（`nav_dd` 的 proxy） | `ctx.nav_series()` | 否（由收盘价归一得到） |
| `macro` | 宏观月度/日度指标 | `ctx.macro_value(...)` | 否（按发布滞后取值） |
| `breadth` | 日频市场宽度 | `ctx.breadth_value(...)` | 否（收盘后统计） |
| `valuation` | 指数估值（PE/PB/换手） | `ctx.valuation_value(...)` | 否（收盘后发布） |

`PRICE_NEEDS` 是「一根当日 bar 就能满足」的集合，调用方据此判断某因子在盘中是否可算；
`STORE_NEEDS` 是「走各自落盘数据源」的集合，天然取最新已发布值。

## 新增因子怎么做

1. 找类别文件，写纯函数（pandas/numpy 向量化，禁止逐日循环）；
2. 在上面加 `@register(category=…, name=…, label=…, needs=…, params=…, direction=…,
   markets=…, note=…)`；
3. 在实验 YAML 的 `factors.candidates` 里写 `{factor: 新名字, factor_params: {键: 值}}`。

不需要改 `__init__.py`、不需要改筛选/合成/信号任何一层。重名、参数重名、`needs` 不在词表里
都会在 **import 阶段**直接失败（早失败优于运行期错配）。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd

#: 因子允许声明的数据依赖词表（新增词 = 同时在 `TimingContext` 加取数接口 + 文档同步）
NEEDS: Tuple[str, ...] = (
    "open", "high", "low", "close", "vol", "amount",             # 量价（一根 bar 即可满足）
    "nav", "macro", "breadth", "valuation",                      # 各自落盘数据源
    "crowding", "futures", "credit",                             # 2026-11-05 新增三类
)

#: 实时快照（当日未收盘 bar）能直接满足的依赖
PRICE_NEEDS: Tuple[str, ...] = ("open", "high", "low", "close", "vol", "amount")

#: 需要各自落盘数据源的依赖（不是「一根 bar」能替代的）
STORE_NEEDS: Tuple[str, ...] = ("nav", "macro", "breadth", "valuation",
                                "crowding", "futures", "credit")

#: 因子类别的**展示顺序**（报告/日志按这个顺序列，与注册顺序无关）
CATEGORIES: Tuple[str, ...] = (
    "trend", "momentum", "volatility", "position",
    "volume", "breadth", "structure", "crowding", "futures", "credit", "rates",
    "valuation", "macro", "seasonality",
)

#: 允许的市场码（策略代码与市场解耦：差异只体现在 `markets` 声明里）
#: 因子可声明的市场（2026-11-18 起加 `hk`：港股指数日线与 PE-TTM 已落盘，
#: `benchmark/official/index_spec.py::MARKET_DATA["hk"]`；只有 `index_pe_ttm` 实际用到它）。
MARKETS: Tuple[str, ...] = ("us", "hk")

#: 因子允许声明的**预测期**（交易日）：1 / 5（周）/ 20（月）/ 60（季）。
#: 与「执行周期」`config/timings/gates.yaml::common.rebalance_days` 是两个东西：
#: 前者是「信号本身多久兑现一次」（筛选时按它取未来收益），后者是「仓位多久动一次」。
FACTOR_PREDICT_DAYS: Tuple[int, ...] = (1, 5, 20, 60)


class FactorSpec(NamedTuple):
    """一个择时因子的声明（注册表的一行）。"""

    name: str                                   # 注册名 = train.yaml 的 factors[i].factor
    label: str                                  # 中文名（日志 / 报告 / 结果表）
    fn: Callable                                # fn(ctx, **params) -> pd.Series（原始值，不 shift）
    needs: Tuple[str, ...]                      # 依赖：量价列名 或 nav / macro / breadth / valuation
    params: Tuple[str, ...]                     # 合法参数名（缺键、多键都报错）
    direction: int                              # +1 越大越看多；-1 越大越看空（compute 内部乘上）
    markets: Tuple[str, ...]                    # 适用市场（cn / us）
    note: str                                   # 口径一句话（文档/报表复用）
    category: str = ""                          # 所属类别（= 注册时所在文件）
    predict_days: int = 5                       # 预测期（交易日）：日频 5 / 月频 20 / 季频 60

    def describe(self, params: Mapping) -> str:
        """「因子名(参数=值, …)」的人话描述（日志/报告统一用这一处）。"""
        kv = ", ".join(f"{param_name}={params[param_name]}" for param_name in sorted(self.params) if param_name in params)
        return f"{self.name}({kv})" if kv else self.name


# --------------------------------------------------------------------------- #
# 一、注册表（类别文件在 import 时写入，`__init__.py` 负责冻结）
# --------------------------------------------------------------------------- #
_REGISTRY: Dict[str, FactorSpec] = {}
_CATEGORY_OF: Dict[str, str] = {}


def register(*, category: str, name: str, label: str, needs: Sequence[str],
             params: Sequence[str], direction: int, markets: Sequence[str],
             note: str, predict_days: int = 5) -> Callable:
    """把紧随其后的纯函数登记进注册表（装饰器，返回原函数以便单测直接调用）。

    所有校验都在**注册期**做（import 阶段失败），不留到运行期：

    * `category` 必须在 `CATEGORIES` 里；
    * `name` 全局唯一（跨类别也不许重名，否则 YAML 引用会指向不确定的实现）；
    * `needs` 非空且 ⊆ `NEEDS`；量价列以外的依赖必须在 `STORE_NEEDS` 里；
    * `params` 无重复（允许为空 = 无参因子）；
    * `direction ∈ {+1, -1}`（0 会让 `compute` 静默丢方向）；
    * `markets` 非空且 ⊆ `MARKETS`；
    * `predict_days ∈ FACTOR_PREDICT_DAYS`（1 / 5 / 20 / 60；写错会让筛选用错预测期，
      且不会报错）。
    """
    cat = str(category).strip()
    if cat not in CATEGORIES:
        raise RuntimeError(f"[timings] 未知因子类别 {category!r}；只允许 {list(CATEGORIES)}")
    nm = str(name).strip()
    if nm in _REGISTRY:
        raise RuntimeError(
            f"[timings] 因子重名：{nm!r} 已注册在 `{_CATEGORY_OF.get(nm)}`，"
            f"`{cat}` 又想注册同名因子（注册名是 YAML 的唯一句柄，必须全局唯一）")
    need_list = tuple(str(n) for n in needs)
    if not need_list:
        raise RuntimeError(f"[timings] 因子 {nm} 的 needs 不能为空（至少声明一个数据依赖）")
    bad_needs = [n for n in need_list if n not in NEEDS]
    if bad_needs:
        raise RuntimeError(
            f"[timings] 因子 {nm} 声明了未知依赖 {bad_needs}；只允许 {list(NEEDS)}"
            "（新依赖要同时在 `TimingContext` 加取数接口）")
    param_list = tuple(str(param_item) for param_item in params)
    if len(set(param_list)) != len(param_list):
        raise RuntimeError(f"[timings] 因子 {nm} 的 params 有重复项：{param_list}")
    if int(direction) not in (1, -1):
        raise RuntimeError(f"[timings] 因子 {nm} 的 direction 必须是 +1 / -1（收到 {direction}）")
    mkt_list = tuple(str(market_name) for market_name in markets)
    if not mkt_list or any(market_name not in MARKETS for market_name in mkt_list):
        raise RuntimeError(f"[timings] 因子 {nm} 的 markets={mkt_list} 非法；只允许 {list(MARKETS)} 的非空子集")
    hz = int(predict_days)
    if hz not in FACTOR_PREDICT_DAYS:
        raise RuntimeError(
            f"[timings] 因子 {nm} 的 predict_days={predict_days} 非法；"
            f"只允许 {list(FACTOR_PREDICT_DAYS)}"
            "（1 极短 / 5 日频·周频 / 20 月频 / 60 季频；筛选用它取未来收益）")

    def deco(fn: Callable) -> Callable:
        spec = FactorSpec(
            name=nm, label=str(label), fn=fn, needs=need_list, params=param_list,
            direction=int(direction), markets=mkt_list, note=str(note), category=cat,
            predict_days=hz,
        )
        _REGISTRY[nm] = spec
        _CATEGORY_OF[nm] = cat
        return fn

    return deco


def freeze() -> Mapping[str, FactorSpec]:
    """冻结注册表为只读映射（`__init__.py` 在装载完配置后调用一次）。"""
    from types import MappingProxyType
    return MappingProxyType(dict(_REGISTRY))


def load_from_catalog() -> None:
    """从 `config/factor_library/**/*.py`（唯一真身）装载择时注册表。

    校验仍在**装载期**做（与原来的 `@register` 断言逐条等价）：类别合法、
    `needs` ⊆ `NEEDS`、`params` 不重复、`direction` ±1、`markets` ⊆ `MARKETS`、
    `predict_days` 合法、全局唯一。
    """
    from common.factor_operator.dual_form import catalog as _catalog

    _REGISTRY.clear()
    _CATEGORY_OF.clear()
    for fid in _catalog.timing_ids():
        entry = _catalog.entry(fid)
        decl = entry.decl
        if decl is None or decl.timing is None:
            raise SystemExit(
                f"[timings] {fid} 在因子库里没有 timing 块（择时注册表只装 timing 非空的因子）")
        timing = decl.timing
        spec = FactorSpec(
            name=decl.id, label=timing.label or decl.name, fn=decl.fn,
            needs=tuple(timing.needs), params=tuple(timing.params),
            direction=int(timing.direction), markets=tuple(timing.markets),
            note=decl.notes, category=timing.category,
            predict_days=int(timing.predict_days))
        if spec.category not in CATEGORIES:
            raise SystemExit(f"[timings] {spec.name} 的类别 {spec.category!r} 未登记：{CATEGORIES}")
        missing = [item for item in spec.needs if item not in NEEDS]
        if missing:
            raise SystemExit(f"[timings] {spec.name} 的 needs 含未登记项 {missing}：可选 {sorted(NEEDS)}")
        if len(set(spec.params)) != len(spec.params):
            raise SystemExit(f"[timings] {spec.name} 的 params 有重复：{spec.params}")
        if spec.direction not in (1, -1):
            raise SystemExit(f"[timings] {spec.name} 的 direction 只能是 ±1：{spec.direction}")
        bad_markets = [item for item in spec.markets if item not in MARKETS]
        if bad_markets:
            raise SystemExit(f"[timings] {spec.name} 的 markets 含未登记项 {bad_markets}：{MARKETS}")
        if spec.predict_days not in FACTOR_PREDICT_DAYS:
            raise SystemExit(
                f"[timings] {spec.name} 的 predict_days={spec.predict_days} 非法：{FACTOR_PREDICT_DAYS}")
        if spec.name in _REGISTRY:
            raise SystemExit(f"[timings] 择时因子 id 重复：{spec.name}")
        _REGISTRY[spec.name] = spec
        _CATEGORY_OF[spec.name] = spec.category


def category_of(name: str) -> str:
    """因子所属类别（未知名按 `get_factor` 的规则报错）。"""
    get_factor(name)
    return _CATEGORY_OF[str(name).strip()]


def by_category() -> Dict[str, List[FactorSpec]]:
    """`{类别: [spec, …]}`（按 `CATEGORIES` 顺序、类别内按注册顺序；报告/文档列清单用）。"""
    out: Dict[str, List[FactorSpec]] = {callable_item: [] for callable_item in CATEGORIES}
    for spec in _REGISTRY.values():
        out[spec.category].append(spec)
    return {callable_item: rows for callable_item, rows in out.items() if rows}


# --------------------------------------------------------------------------- #
# 二、取数与校验（下游唯一入口）
# --------------------------------------------------------------------------- #
def get_factor(name: str) -> FactorSpec:
    """按名取因子声明；未知名报错并列出全部可选（快速失败）。"""
    key = str(name).strip()
    spec = _REGISTRY.get(key)
    if spec is None:
        raise SystemExit(
            f"[timings] 未知择时因子 {name!r}（可选 {list(_REGISTRY)}）。\n"
            f"  因子真身：`src/timings/factors/{_category_hint()}`（分类注册表）；"
            "配置位置：`factors.candidates[i].factor` / `strategy_timings.items[i].params.factors[i].factor`")
    return spec


def _category_hint() -> str:
    """报错文案里的类别文件提示（`<类别>.py` 列表，避免写死某一个文件名）。"""
    return " | ".join(f"{callable_item}.py" for callable_item in CATEGORIES)


def check_params(spec: FactorSpec, params: Mapping) -> Dict[str, object]:
    """参数**恰好**等于声明（缺键 / 多键都报错，与服务端其它字段同口径）。"""
    given = dict(params or {})
    missing = [param_name for param_name in spec.params if param_name not in given]
    extra = [param_name for param_name in given if param_name not in spec.params]
    if missing or extra:
        raise SystemExit(
            f"[timings] 因子 {spec.name} 的参数不完整："
            + (f"缺 {missing}；" if missing else "")
            + (f"多了 {extra}；" if extra else "")
            + f"该因子只接受 {list(spec.params)}。\n"
            "  位置：`factors.candidates[i].factor_params`"
            "（每个键都要写全，代码不留缺省）")
    return given


def compute(name: str, ctx: Any, params: Mapping) -> pd.Series:
    """算出因子的**原始数值序列**（已按 `direction` 统一成「越大越看多」）。

    NaN 透传（样本不足 / 缺数据），由规则层落到 `default_pos`；**不做任何时间位移**
    （位移只在 `signals.position_series` 末尾做一次）。
    """
    spec = get_factor(name)
    kwargs = check_params(spec, params)
    raw = spec.fn(ctx, **kwargs)
    spec_item = pd.Series(raw, dtype="float64")
    spec_item.index = spec_item.index.astype(str)
    if not np.isfinite(spec_item.to_numpy(dtype="float64")).any():
        # 全 NaN：不是错误（线上缺基准就是这样），但要在日志里留痕，避免「仓位莫名 default_pos」
        print(f"[timings] ⚠️ 因子 {spec.name} 全为 NaN（数据缺失或预热不足）→ 仓位取 default_pos",
              flush=True)
    return spec_item.sort_index() * float(spec.direction)


def describe(name: str, params: Mapping) -> str:
    """人话描述（日志/报告统一走这里，避免多处各拼一套文案）。"""
    return get_factor(name).describe(dict(params or {}))


def instance_label(name: str, params: Mapping = None, norm_window: Any=None) -> str:
    """**候选因子实例的 label 唯一实现**：`vol(window=20)@252`。

    一个「实例」= 因子类型 + 因子参数 + 滚动分位窗口；三者任一不同就是两条不同的分位序列，
    标签必须能唯一辨认（筛选表 / 权重表 / 仓位缓存键都按它对齐）。
    `s1_candidates.FactorInstance.label` 与 `signals.CompositeTiming` 的权重键
    都调用本函数，**不许各拼一套字符串**（拼法一漂移，权重就静默错配）。
    """
    param_item = dict(params or {})
    base = str(name)
    if param_item:
        base += "(" + ",".join(f"{param_name}={param_item[param_name]}" for param_name in sorted(param_item)) + ")"
    return f"{base}@{int(norm_window)}" if norm_window is not None else base


def live_compatible(spec: FactorSpec) -> bool:
    """该因子能否只靠「一根当日 bar」算出（= 盘中实时快照可满足全部依赖）。"""
    return all(n in PRICE_NEEDS for n in spec.needs)


__all__ = [
    "CATEGORIES", "FACTOR_PREDICT_DAYS", "MARKETS", "NEEDS", "PRICE_NEEDS", "STORE_NEEDS",
    "FactorSpec", "by_category", "category_of", "check_params", "compute", "describe",
    "freeze", "get_factor", "instance_label", "live_compatible", "register",
]
