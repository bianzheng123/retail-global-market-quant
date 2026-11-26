# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md @ DOC-ANCHOR: inference/s3_strategy.py

s3_strategy：**【第 3 步 · 调策略】**

## 一句话

加载策略模块（`registry.load`），把第 2 步的 `DataContext` 递给它，取回
**目标持仓 + 总仓位**（`WeightResult`）。策略自带择时，本步不做任何仓位缩放。

## 它在链路里的位置

| 位置 | 谁 | 说明 |
|---|---|---|
| **输入** | `StrategyRef`（策略身份）+ `DataContext`（数字） | 第 3 步的两份入参 |
| **输出** | `WeightResult` | 目标持仓 / 股票总仓位 / 现金仓位 / 额外产物 |
| **上游** | `discover.py` 产 `StrategyRef`；`s2_data` 产 `DataContext` | |
| **下游** | 第 4 步 `s4_position.finalize` | 加状态、判新鲜度、自检 |

## 策略模块契约（策略侧 **不 import 本模块**）

策略包提供一个 `inference_api.py`，按名字暴露下列成员即可（本模块用 `importlib` 加载 +
`check_strategy_module()` 运行时校验）：

| 成员 | 必需 | 签名 | 作用 |
|---|---|---|---|
| `STRATEGY` | 是 | `dict` | `kind` / `label` / `market` / `max_stock_weight` / `replay` / `priority` |
| `fetch_request(ref)` | 是 | `-> dict` | 第 1 步的入参（`FetchRequest` 的字段） |
| `predict(data, ref, *, asof=None)` | 是 | `-> dict` | 第 3 步核心：出目标持仓 + 总仓位 |
| `prepare(data, ref, *, fetch=True)` | 否 | `-> list[str]` | 派生数据（因子面板 / 在线 IC），**不碰数据源** |
| `post_check(ref, result)` | 否 | `-> str` | 策略自己的后置检查（如宽表守卫），非空 = 降级 `stale` |
| `stale_hint(ref)` | 否 | `-> str` | 数据落后时给用户的补数命令 |
| （行情不可用） | 否 | 异常族 | 抛 `common.error.market.MarketDataUnavailable` → 该条记 `failed`（不是策略坏了） |

**为什么策略侧不 import 本模块**：`scripts/smoke.py` 第 19 项禁止策略包 import `inference`
（单向依赖，反向会成环）。因此契约以「字段表 + 运行时自检」存在，`predict` 返回普通 dict。

## `predict` 返回的 dict（= `WeightResult` 字段）

```python
{
  "asof": "20261111",                       # 必填，信号日
  "holdings": [{"rank": 1, "code": "600519.SH", "name": "贵州茅台",
                "position": 0.10, "score": 1.23, "extras": {}}],
  "stock_weight": 0.80,                     # 必填：择时后的股票总仓位
  "cash_weight": 0.20,                      # 可省，缺省 = 1 − stock_weight
  "is_rebalance": False,                    # None = 该策略无「换仓日」概念
  "rebalance": {...}, "notes": [...],
  # 可选：策略自定的机读榜（条目 free-form）。多因子线 = 池内前 n_holdings 条
  # {"rank": 1, "code": "...", "name": "...", "score": 2.23}   ← 名次是**池内**名次
  "scores_head": [...],
  "artifacts": {"live_holdings": {...}},    # 额外落盘物（可选）
  "provenance": {...},                      # 溯源（entry / pool / version…）
}
```

## 一条策略线怎么加（2026-11-13 起：没有登记表）

1. 策略包内新建 `inference_api.py`，按上表写成员；
2. `src/inference/registry.py` 的 `METHOD_IMPL` 加一行（`method` → 该模块）；
3. 训练产出交付物并发布到 `predict/<策略名>/predict.yaml`（`python scripts/publish.py <实验目录>`），
   目录一旦存在就参与推理——**不需要改任何配置**；
4. `python test/inference/test_s3_strategy.py` + `python scripts/predict_replay.py --list`。

⚠️ 策略侧**不再有** `discover` 钩子（2026-11-13 下线）：策略清单由 `discover.py` 扫 `predict/` 得到。
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Dict, List, Mapping, Optional

from .contract import StrategySignal
from .s1_fetch import FetchRequest


def _norm_day(value: Any) -> str:
    """`2026-11-11` / `20261111` → `20261111`（认不出返回空串）。"""
    day_text = str(value or "").strip().replace("-", "").replace("/", "")
    return day_text if (len(day_text) == 8 and day_text.isdigit()) else ""


# --------------------------------------------------------------------------- #
# 第 3 步的输入
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StrategyRef:
    """**第 3 步的输入**：一条待推理策略的身份（不含任何运行结果）。

    | 字段 | 含义 | 谁给 |
    |---|---|---|
    | `name` | 线上唯一标识（= `predict/` 目录名） | 发现（目录名） |
    | `impl` | 实现模块路径（`equity_selection.multifactor.strategy`） | `registry.impl_of()`（显式登记 → 约定 `equity_selection.<method>.strategy`） |
    | `market` | `cn` / `us` / `hk` | 交付物候选域探测（推不出按 `cn` 并标 `market_inferred`） |
    | `config` | 参数真身绝对路径（`predict/<名>/predict.yaml`） | 发现 |
    | `result_dir` | 产物目录绝对路径（= 交付物所在目录） | 发现 |
    | `source` | 人读溯源（相对工作区根） | 发现 |
    | `market_inferred` | True = 交付物没写 market，按 A 股推断（报告要标注） | 发现 |
    """

    name: str
    impl: str
    market: str = "cn"
    config: str = ""
    result_dir: str = ""
    source: str = ""
    market_inferred: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, impl: str = "") -> "StrategyRef":
        rec = dict(raw or {})
        name = str(rec.get("name") or "").strip()
        if not name:
            raise SystemExit("[inference.s3_strategy] StrategyRef 缺 name")
        return cls(
            name=name,
            impl=str(rec.get("impl") or impl or "").strip(),
            market=str(rec.get("market") or "cn").strip().lower(),
            config=str(rec.get("config") or "").strip(),
            result_dir=str(rec.get("result_dir") or "").strip(),
            source=str(rec.get("source") or "").strip(),
            market_inferred=bool(rec.get("market_inferred")),
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "impl": self.impl,
            "market": self.market,
            "market_inferred": self.market_inferred,
            "source": self.source,
            "config": self.config,
            "result_dir": self.result_dir,
        }


@dataclass(frozen=True)
class StrategyMeta:
    """**第 3 步的输入**：策略自报的元数据（模块级 `STRATEGY` 归一后的结果）。

    | 字段 | 用途 |
    |---|---|
    | `kind` | 写进产物 `kind` 字段（`multi_factor` / `us_earnings` …） |
    | `label` | 人读标签（报告徽章） |
    | `market` | 缺省市场（`StrategyRef.market` 为空时用） |
    | `max_stock_weight` | **杠杆上限**，第 4 步按它校验（多因子 1.0 / 美股财报 1.5） |
    | `replay` | 能否按历史日复现（`predict_replay.py` 据此报错） |
    | `priority` | 无 `--strategy` 时的默认策略选择优先级（数小优先） |
    """

    kind: str
    label: str
    market: str = "cn"
    max_stock_weight: float = 1.0
    replay: bool = True
    priority: int = 100


# --------------------------------------------------------------------------- #
# 第 3 步的输出
# --------------------------------------------------------------------------- #
def _norm_holdings(rows: Any) -> List[Dict[str, Any]]:
    """策略返回的持仓列表归一：补 `rank`、清 `position` 精度、丢弃空代码。"""
    out: List[Dict[str, Any]] = []
    for i, h in enumerate(rows or ()):
        if not isinstance(h, Mapping):
            raise SystemExit(f"[inference.s3_strategy] holdings[{i}] 必须是映射，收到 {type(h).__name__}")
        code = str(h.get("code") or "").strip()
        if not code:
            continue
        out.append({
            "rank": int(h.get("rank") or len(out) + 1),
            "code": code,
            "name": str(h.get("name") or ""),
            "position": round(float(h.get("position") or 0.0), 6),
            "score": (None if h.get("score") is None else float(h["score"])),
            "extras": dict(h.get("extras") or {}),
        })
    return out


@dataclass
class WeightResult:
    """**第 3 步的输出**：目标持仓 + 总仓位（策略自带择时后的结果）。

    口径与 `StrategySignal` 完全一致（`position` = 占总资产），第 4 步只做**装载**，
    不做任何换算——「相对权重 × 择时仓位」这类换算属于策略自己那部分，必须留在策略侧。
    """

    asof: str
    holdings: List[Dict[str, Any]] = field(default_factory=list)
    stock_weight: float = 1.0
    cash_weight: float = 0.0
    is_rebalance: Optional[bool] = None
    #: 成交时点（`next_open` / `intraday`）；打板线写 `intraday` 且必须带 `artifacts.watchlist`。
    #: 语义与校验见 `inference.contract.FILL_ATS`。
    fill_at: str = "next_open"
    rebalance: Dict[str, Any] = field(default_factory=dict)
    scores_head: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WeightResult":
        if not isinstance(raw, Mapping):
            raise SystemExit(
                f"[inference.s3_strategy] predict() 必须返回 dict，收到 {type(raw).__name__}")
        asof = _norm_day(raw.get("asof"))
        if not asof:
            raise SystemExit("[inference.s3_strategy] predict() 必须返回 8 位 asof（YYYYMMDD）")
        sw = float(raw.get("stock_weight") if raw.get("stock_weight") is not None else 1.0)
        cw_raw = raw.get("cash_weight")
        cw = (1.0 - sw) if cw_raw is None else float(cw_raw)
        return cls(
            asof=asof,
            holdings=_norm_holdings(raw.get("holdings")),
            stock_weight=round(sw, 6),
            cash_weight=round(cw, 6),
            is_rebalance=(None if raw.get("is_rebalance") is None
                          else bool(raw["is_rebalance"])),
            fill_at=str(raw.get("fill_at") or "next_open"),
            rebalance=dict(raw.get("rebalance") or {}),
            scores_head=list(raw.get("scores_head") or []),
            notes=[str(n) for n in (raw.get("notes") or ()) if str(n).strip()],
            artifacts=dict(raw.get("artifacts") or {}),
            provenance=dict(raw.get("provenance") or {}),
        )


# --------------------------------------------------------------------------- #
# 策略模块自检
# --------------------------------------------------------------------------- #
#: 必需成员（缺一个就不能跑）
REQUIRED_MEMBERS = ("STRATEGY", "fetch_request", "predict")
#: 可选钩子（存在则必须是可调用对象）
OPTIONAL_MEMBERS = ("prepare", "post_check", "stale_hint")
#: 必需成员的位置参数个数（`fetch_request(ref)` / `predict(data, ref, *, asof=...)`）
_POSITIONAL_ARITY = {"fetch_request": 1, "predict": 2}


def check_strategy_module(module: ModuleType) -> List[str]:
    """策略模块自检：返回问题清单（空 = 合规）。

    在**发现阶段**就调用（`registry.load`），缺项立刻报错并指出该补什么，
    而不是等推理跑到一半抛 `AttributeError`。
    """
    bad: List[str] = []
    spec = getattr(module, "STRATEGY", None)
    if not isinstance(spec, Mapping):
        bad.append("缺模块级 `STRATEGY`（dict：kind / label / market / max_stock_weight / replay / priority）")
    else:
        for key in ("kind", "label"):
            if not str(spec.get(key) or "").strip():
                bad.append(f"`STRATEGY` 缺 `{key}`")
        try:
            float(spec.get("max_stock_weight") if spec.get("max_stock_weight") is not None else 1.0)
        except (TypeError, ValueError):
            bad.append("`STRATEGY.max_stock_weight` 必须是数字（1.0 = 不允许杠杆）")

    for fn_name in ("fetch_request", "predict"):
        fn = getattr(module, fn_name, None)
        if not callable(fn):
            bad.append(f"缺函数 `{fn_name}()`")
            continue
        want = _POSITIONAL_ARITY[fn_name]
        try:
            inspect.signature(fn).bind(*([object()] * want))
        except TypeError as e:
            bad.append(f"`{fn_name}()` 签名不符：需要至少 {want} 个位置参数（{e}）")
        except (ValueError, TypeError):                 # 内建 / 无法取签名的可调用对象 → 放行
            pass

    for name in OPTIONAL_MEMBERS:
        if hasattr(module, name) and not callable(getattr(module, name)):
            bad.append(f"可选钩子 `{name}` 存在但不可调用")

    return bad


def meta_of(module: ModuleType) -> StrategyMeta:
    """模块级 `STRATEGY` → `StrategyMeta`（缺字段用安全缺省）。"""
    spec = dict(getattr(module, "STRATEGY", None) or {})
    return StrategyMeta(
        kind=str(spec.get("kind") or "").strip(),
        label=str(spec.get("label") or spec.get("kind") or "").strip(),
        market=str(spec.get("market") or "cn").strip().lower(),
        max_stock_weight=float(spec.get("max_stock_weight")
                               if spec.get("max_stock_weight") is not None else 1.0),
        replay=bool(spec.get("replay", True)),
        priority=int(spec.get("priority") if spec.get("priority") is not None else 100),
    )


# --------------------------------------------------------------------------- #
# 三个调用面（全部经 registry 懒加载策略模块）
# --------------------------------------------------------------------------- #
def fetch_request_of(ref: StrategyRef) -> FetchRequest:
    """第 3 步 → 第 1 步：问策略「你要什么数据」。

    拿不到需求时返回空 `FetchRequest`（= 不参与本次抓数）而不是整轮失败——
    让该策略后面的 `predict` 去报「数据缺失」，错误信息更接近真因。
    """
    from . import registry

    try:
        module = registry.load(ref.impl)
        return FetchRequest.from_dict(module.fetch_request(ref))
    except (SystemExit, Exception):                     # noqa: BLE001  单项失败不拖垮整轮
        return FetchRequest()


def prepare_derived(ref: StrategyRef, derived_data: Any, *, fetch: bool = True) -> List[str]:
    """派生数据（因子面板 / 在线 IC）：**只写派生层，不碰数据源**。

    `data` 是第 2 步的 `DataContext`（策略据此知道 `asof` 与推理层通用配置）。
    没有 `prepare` 钩子的策略线直接返回空列表。
    """
    from . import registry

    module = registry.load(ref.impl)
    fn = getattr(module, "prepare", None)
    if fn is None:
        return []
    out = fn(derived_data, ref, fetch=bool(fetch)) or ()
    return [str(item) for item in out if str(item).strip()]


def run_strategy(ref: StrategyRef, derived_data: Any, *, asof: Optional[str] = None) -> WeightResult:
    """**第 3 步的核心**：调策略的 `predict()` 并归一成 `WeightResult`。

    `data`：第 2 步的 `DataContext`（策略只读它，不再自己调数据源）。
    `asof`：指定历史日（复现链路）；`None` = 用数据里最新的一天。
    """
    from . import registry

    module = registry.load(ref.impl)
    raw = module.predict(derived_data, ref, asof=(_norm_day(asof) or None))
    result = WeightResult.from_dict(raw)
    result.provenance.setdefault("entry", f"{ref.impl}.predict")
    result.provenance.setdefault("config", ref.source or ref.config)
    return result


def post_check(ref: StrategyRef, result: WeightResult) -> str:
    """策略自己的后置检查（如多因子的宽表守卫）；返回非空字符串 = 降级 `stale` 的原因。"""
    from . import registry

    fn = getattr(registry.load(ref.impl), "post_check", None)
    if fn is None:
        return ""
    return str(fn(ref, result) or "").strip()


def stale_hint(ref: StrategyRef) -> str:
    """数据落后时给用户的补数命令（策略自己知道该跑哪条命令）。"""
    from . import registry

    fn = getattr(registry.load(ref.impl), "stale_hint", None)
    if fn is None:
        return ""
    return str(fn(ref) or "").strip()


def to_signal(result: WeightResult, ref: StrategyRef, meta: StrategyMeta) -> StrategySignal:
    """`WeightResult` → `StrategySignal`（**只装载，不换算**）。

    状态先记 `ok`；新鲜度 / 后置检查 / 契约自检由 `s4_position.finalize` 继续处理。
    """
    return StrategySignal(
        strategy=ref.name,
        kind=meta.kind,
        market=(ref.market or meta.market or "cn"),
        asof=result.asof,
        latest_trade_day=result.asof,
        stock_weight=float(result.stock_weight),
        cash_weight=float(result.cash_weight),
        is_rebalance=result.is_rebalance,
        fill_at=str(result.fill_at),
        holdings=[_holding(h) for h in result.holdings],
        scores_head=list(result.scores_head),
        rebalance=dict(result.rebalance),
        notes=list(result.notes),
        provenance=dict(result.provenance),
        artifacts=dict(result.artifacts),
    )


def _holding(raw: Mapping[str, Any]) -> Any:
    from .contract import Holding

    return Holding.from_dict(dict(raw))


__all__ = [
    "REQUIRED_MEMBERS", "OPTIONAL_MEMBERS",
    "StrategyRef", "StrategyMeta", "WeightResult",
    "check_strategy_module", "meta_of", "fetch_request_of", "prepare_derived",
    "run_strategy", "post_check", "stale_hint", "to_signal",
]
