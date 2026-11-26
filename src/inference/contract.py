# -*- coding: utf-8 -*-
"""inference.contract：**统一信号契约的唯一真身**（机读字段、状态词表、序列化规则）。

## 为什么要这一层

`predict/` 下的线上策略来自三条互不相同的链路（A 股多因子 `run_live()` 返回 11 键 dict、
美股财报线只落 `advice.json` 且返回退出码、旧择时快照已被判非法），调用方式与产物结构都不一样。
一旦下游（网页 / 邮件 / 将来的 HTTP 服务 / 自动调仓程序）直接读这些原始结构，就会被迫
「按策略分支解析」——每加一条策略，下游改一次。

本模块把三条线归一成**一份扁平信号**：下游只认 `StrategySignal`，不再关心策略来自哪里。
借鉴 `reference/qlib/examples/online_srv/online_management_simulate.py`（编排层与信号表分离）
与 `reference/zvt/src/zvt/rest/trading.py`（契约/schema 与业务服务分离），但不引入 ABC——
适配用「登记表 + 函数」，与本项目 `src/benchmark/` 的取向一致。

## 两态语义（**只有两种**，不新增）

| status | 含义 | 下游该怎么做 |
|---|---|---|
| `ok` | 当日数据齐全，信号可用 | 按 `is_rebalance` / `stock_weight` / `cash_weight` / `holdings` 执行 |
| `failed` | 数据落后「最近必须有数据的交易日」（**零容忍**）/ 因子面板重算后仍追不到应到日 / 宽表守卫不过 / 契约非法 / 算法报错 | **完全不要执行**；按 `error` 里的修复提示处理后重跑 |

2026-11-13 起取消第三态 `stale`（「过期」）：数据落后与守卫不通过本质上都是「今天没有可执行信号」，
一律归入 `failed`，避免下游把「过期」误读成「今天不用动」。尺子是 `s4_position.required_day` 给出的
「最近必须有数据的交易日」——周/双周/月频策略取「最近一个已到期的信号日」，非信号日不要求当日收盘。

`failed` 是**逐策略**的，不影响其余策略（编排层负责隔离）；这正是旧择时快照
`predict/择时_4_择优与精调/`（`timings.signal="dual_ma"` 已被删除）应有的呈现方式——
旧链路会让 18:30 整条任务中止，新链路只把这一条标红。

## 仓位口径（**2026-11-07 用户决议，直接可用的资金口径**）

| 字段 | 含义 | 取值 |
|---|---|---|
| `holdings[*].position` | 该股**占总资产**的比例 | `0.10` = 该股占总资产 10%；≥ 0（不做空） |
| `stock_weight` | **股票总仓位** = Σ 个股 `position` | `1.0` = 满仓；`<1` = 留现金；`>1` = 杠杆（美股财报线上限 1.5x） |
| `cash_weight` | **现金仓位** = `1 − stock_weight` | `0.4` = 留 40% 现金；`<0` = **融资买入**（`−0.5` = 借了总资产 50%） |

恒等式（`validate_signal` 机械校验，容差 1e-3）：

```
Σ holdings[*].position ≈ stock_weight
stock_weight + cash_weight ≈ 1.0
```

旧口径（`holdings[*].weight` = 持仓内相对权重、`target_weight` = 目标总仓位）已于
`inference.signal/2` **删除**——读者不再需要「相对权重 × 目标仓位」二次换算。
`inference.signal/1` 的旧产物不兼容读（统一层只写不读，重跑即覆盖）。

其余约定：

- `scores_head` 只进机读产物（**候选池内**打分前 `n_holdings` 条 `rank/code/name/score`），
  人读页面不展示。口径由各策略自己定义，本层只透传——**名次一律是池内名次**，
  不存在也不接受「全市场名次」这类把截面扩到池外的标签（2026-11-13 用户口径）。
- `extras` 装策略特有字段（如财报线的加仓档 `level`），**公共字段不许塞策略语义**。
- `artifacts` 装「该策略额外要落盘的产物」（如多因子的 `live_holdings.json`），
  由 `output.write_artifacts` 通用写出（`{文件名: JSON 内容}`）。它**不进**
  `signal_<asof>.json`——否则会把两套口径混进同一个文件。
- 一切字段必须 JSON 可序列化：日期用 `YYYYMMDD` 字符串，数值用 float/int，禁止 pandas 对象。

## 本模块不认识任何具体策略

契约里**没有** `KIND_MULTI_FACTOR` / `KIND_US_EARNINGS` 这类常量：`kind` 的取值由各策略模块
的 `STRATEGY` 元数据自己声明，合法性由 `inference.registry` 判定。新增一条策略线不需要
修改本文件——这正是「推理层不认识具体策略」的机械保证。

## 时点纪律

`asof` 是「信号日收盘」（A 股当日 15:00 后 / 美股当日收盘后）。成交时点由 `fill_at` 声明，
**词表只有两个值**：

| `fill_at` | 含义 | 谁用 |
|---|---|---|
| `next_open`（缺省） | 下一个交易日**开盘**成交 | 多因子 / 财报 / 指数（`equity_selection.multifactor.predict.predict.assert_live_fill_at` 保证） |
| `intraday` | 次日**盘中触发**成交（触板/回封瞬间挂涨停价） | 盘中触发型策略（打板线已于 2026-11-21 下线）；必须配 `artifacts.watchlist`（每只票的触发价与条件） |

盘中触发**不许**伪装成 `next_open`：那样下游会拿开盘价去算成本，而实盘是在涨停价成交。
本契约**不承载任何未来信息**：`latest_trade_day` 只用于说明数据新鲜度，不得参与选股。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

#: 机读产物格式版本。**加字段可以不升版；改语义 / 删字段必须升版**，
#: 下游据此判断是否需要迁移（与 predict.yaml 的 version 是两件事）。
#: `/2`（2026-11-07）：`holdings[*].weight`（相对权重）→ `position`（占总资产）；
#: `target_weight` 拆成 `stock_weight` + `cash_weight`。
#: `/3`（2026-11-13）：删除 `stale` 取值（数据落后归入 `failed`）——状态词表属语义变更，必须升版。
SCHEMA_VERSION = "inference.signal/3"

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUSES = (STATUS_OK, STATUS_FAILED)

#: 成交时点词表（**只有两种**）：
#: `next_open` = 信号日次日开盘成交（多因子 / 财报 / 指数的唯一天然口径）；
#: `intraday`   = 次日**盘中触发**成交（打板：触板/回封瞬间挂涨停价），必须配 `artifacts.watchlist`。
FILL_AT_NEXT_OPEN = "next_open"
FILL_AT_INTRADAY = "intraday"
FILL_ATS = (FILL_AT_NEXT_OPEN, FILL_AT_INTRADAY)

#: 权重和容差：四舍五入到 6 位后允许的最大偏差。
_WEIGHT_TOL = 1e-3

#: 股票总仓位的契约上限（>1 = 杠杆）。3.0 只作「明显写错」的兜底闸门，
#: 真实杠杆上限由各策略自己的配置决定（财报线 `pyramid.max_gross` 缺省 1.5）。
_MAX_STOCK_WEIGHT = 3.0

#: 现金仓位下限（负数 = 融资买入）。与股票上限同源对称：3x 杠杆 → 现金 −2.0。
_MIN_CASH_WEIGHT = 1.0 - _MAX_STOCK_WEIGHT


@dataclass(frozen=True)
class Holding:
    """一条目标持仓（**占总资产**口径）。"""

    rank: int
    code: str
    name: str = ""
    #: 该股占总资产的比例（0.10 = 10%）。≥ 0：本契约只表达多头目标持仓。
    position: float = 0.0
    score: Optional[float] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "rank": int(self.rank),
            "code": str(self.code),
            "name": str(self.name or ""),
            "position": round(float(self.position), 6),
        }
        if self.score is not None:
            out["score"] = round(float(self.score), 6)
        if self.extras:
            out["extras"] = dict(self.extras)
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Holding":
        # 只认 `position`：旧产物里的 `weight`（相对权重）刻意不兼容，
        # 否则会把「和 = 1 的相对权重」静默当成「资金占比」，是最危险的一类错读。
        return cls(
            rank=int(raw.get("rank") or 0),
            code=str(raw.get("code") or ""),
            name=str(raw.get("name") or ""),
            position=float(raw.get("position") or 0.0),
            score=(None if raw.get("score") is None else float(raw["score"])),
            extras=dict(raw.get("extras") or {}),
        )


@dataclass
class StrategySignal:
    """一条线上策略的当日信号（统一契约）。"""

    strategy: str                       # predict/ 目录名，或登记表里的 name
    kind: str                           # 策略线标识（由策略模块 STRATEGY.kind 声明）
    market: str = ""                    # cn / us / hk
    status: str = STATUS_OK
    asof: str = ""                      # 信号日 YYYYMMDD
    latest_trade_day: str = ""          # 该市场已收盘的最新交易日（新鲜度对照）
    #: 股票总仓位 = Σ holdings[*].position（1.0 = 满仓，>1 = 杠杆）。
    #: `None` 只出现在 `failed` 信号上（失败时不该编造仓位）。
    stock_weight: Optional[float] = None
    #: 现金仓位 = 1 − stock_weight（<0 = 融资买入）。`None` 同上。
    cash_weight: Optional[float] = None
    is_rebalance: Optional[bool] = None     # 今日是否换仓（None = 该策略无此概念）
    #: 成交时点：`next_open`（次日开盘，其余三条线的口径）/`intraday`（次日**盘中触发**，
    #: 打板线专用）。取 `intraday` 时 `artifacts` 必须带 `watchlist`（每只票的触发条件），
    #: 否则下游只知道「要买」却不知道「什么价位买」，等于把盘中触发伪装成开盘成交。
    fill_at: str = FILL_AT_NEXT_OPEN
    holdings: List[Holding] = field(default_factory=list)
    scores_head: List[Dict[str, Any]] = field(default_factory=list)
    rebalance: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    error: str = ""
    provenance: Dict[str, Any] = field(default_factory=dict)
    #: **该策略额外要落盘的产物**：`{文件名（不含 .json）: JSON 可序列化内容}`。
    #: 例：多因子线放 `{"live_holdings": run_live() 的原始返回}`，由
    #: `output.write_artifacts` 写回 `predict/<策略>/result/live_holdings.json`。
    #: **不进 `to_dict()`**——它不属于跨策略的机读契约，也不该出现在 `signal_<asof>.json` 里
    #: （否则等于把两套口径混进同一个文件）。
    artifacts: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    # ------------------------------------------------------------------ #
    # 便捷方法
    # ------------------------------------------------------------------ #
    def add_note(self, text: str) -> None:
        """追加一条人读提示（去重保序，避免同一告警重复刷屏）。"""
        msg = str(text or "").strip()
        if msg and msg not in self.notes:
            self.notes.append(msg)

    def positions_sum(self) -> float:
        """个股仓位之和（占总资产；应 ≈ `stock_weight`）。"""
        return float(sum(h.position for h in self.holdings))

    def n_holdings(self) -> int:
        return len(self.holdings)

    def leverage(self) -> float:
        """杠杆倍数（1.0 = 无杠杆；现金为负时 = stock_weight）。"""
        return float(self.stock_weight or 0.0)

    def financing(self) -> float:
        """融资比例（现金为负时的绝对值；无杠杆返回 0.0）。"""
        cw = self.cash_weight
        return max(0.0, -float(cw)) if cw is not None else 0.0

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "strategy": str(self.strategy),
            "kind": str(self.kind),
            "market": str(self.market or ""),
            "status": str(self.status),
            "asof": str(self.asof or ""),
            "latest_trade_day": str(self.latest_trade_day or ""),
            "stock_weight": (None if self.stock_weight is None
                             else round(float(self.stock_weight), 6)),
            "cash_weight": (None if self.cash_weight is None
                            else round(float(self.cash_weight), 6)),
            "is_rebalance": self.is_rebalance,
            "fill_at": str(self.fill_at),
            "n_holdings": self.n_holdings(),
            "positions_sum": round(self.positions_sum(), 6),
            "holdings": [h.to_dict() for h in self.holdings],
            "scores_head": list(self.scores_head),
            "rebalance": dict(self.rebalance),
            "notes": list(self.notes),
            "error": str(self.error or ""),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "StrategySignal":
        return cls(
            strategy=str(raw.get("strategy") or ""),
            kind=str(raw.get("kind") or ""),
            market=str(raw.get("market") or ""),
            status=str(raw.get("status") or STATUS_OK),
            asof=str(raw.get("asof") or ""),
            latest_trade_day=str(raw.get("latest_trade_day") or ""),
            stock_weight=(None if raw.get("stock_weight") is None
                          else float(raw["stock_weight"])),
            cash_weight=(None if raw.get("cash_weight") is None
                         else float(raw["cash_weight"])),
            is_rebalance=raw.get("is_rebalance"),
            fill_at=str(raw.get("fill_at") or FILL_AT_NEXT_OPEN),
            holdings=[Holding.from_dict(h) for h in (raw.get("holdings") or [])],
            scores_head=list(raw.get("scores_head") or []),
            rebalance=dict(raw.get("rebalance") or {}),
            notes=list(raw.get("notes") or []),
            error=str(raw.get("error") or ""),
            provenance=dict(raw.get("provenance") or {}),
            artifacts=dict(raw.get("artifacts") or {}),
        )


def failed_signal(strategy: str, kind: str, *, market: str = "", error: str,
                  asof: str = "", provenance: Optional[Dict[str, Any]] = None) -> StrategySignal:
    """构造一条 `failed` 信号（契约非法 / 数据缺失 / 算法报错都走这里）。

    **不写仓位字段**（`stock_weight` / `cash_weight` 保持 `None`）：失败时没有可信的仓位，
    编造 0 或 1 会让下游以为「今天空仓」而不是「今天没信号」。
    """
    sig = StrategySignal(strategy=strategy, kind=kind, market=market,
                         status=STATUS_FAILED, asof=asof, error=str(error or "").strip())
    if provenance:
        sig.provenance.update(provenance)
    return sig


def validate_signal(sig: StrategySignal, *, known_kinds: Optional[Sequence[str]] = None,
                    max_stock_weight: Optional[float] = None) -> List[str]:
    """契约自检：返回问题列表（空 = 合规）。

    只做**结构**校验（词表 / 数值范围 / 仓位恒等式 / rank 连续），不判断信号好坏。
    编排层在落盘前调用；不合规说明策略模块写错了，应当修代码而不是放行。

    `known_kinds`：已注册的策略线 `kind` 列表（由 `inference.registry` 提供）。不传则只校验
    「非空」——本模块不认识任何具体策略，词表由注册表决定。

    只校验 `ok` 信号的仓位结构：`failed` 允许仓位字段为 `None`，但**必须**写 `error`。
    读旧归档（`inference.signal/2` 里的 `status="stale"`）不经过本函数——历史比对只取 `holdings`。
    `max_stock_weight`：该策略自己声明的杠杆上限（`StrategyMeta`）。不传用兜底闸门 3.0。
    """
    bad: List[str] = []
    if sig.status not in STATUSES:
        bad.append(f"status={sig.status!r} 非法（可选 {list(STATUSES)}）")
    if not str(sig.kind or "").strip():
        bad.append("kind 不能为空（应由策略模块 STRATEGY.kind 声明）")
    elif known_kinds is not None and sig.kind not in tuple(known_kinds):
        bad.append(f"kind={sig.kind!r} 未在 registry 注册（已注册 {sorted(known_kinds)}）")
    if not str(sig.strategy or "").strip():
        bad.append("strategy 不能为空")
    if sig.status == STATUS_FAILED and not str(sig.error or "").strip():
        bad.append("status=failed 必须写 error（否则人不知道该修什么）")
    if sig.asof and not (len(sig.asof) == 8 and sig.asof.isdigit()):
        bad.append(f"asof={sig.asof!r} 应为 8 位 YYYYMMDD")

    # ---- 成交时点：词表 + 「盘中触发必须带盯盘清单」 ----
    if str(sig.fill_at) not in FILL_ATS:
        bad.append(f"fill_at={sig.fill_at!r} 非法（可选 {list(FILL_ATS)}）")
    elif str(sig.fill_at) == FILL_AT_INTRADAY and sig.status == STATUS_OK:
        if not sig.artifacts.get("watchlist"):
            bad.append("fill_at=intraday 必须在 artifacts 里给 `watchlist`（每只票的触发条件），"
                       "否则下游只知道要买、不知道什么价位买")

    if sig.status == STATUS_OK:
        if not sig.asof:
            bad.append("status=ok 必须有 asof")

        # ---- 仓位三元组：个股 position / stock_weight / cash_weight ----
        if sig.stock_weight is None or sig.cash_weight is None:
            bad.append("status=ok 必须同时给 stock_weight 与 cash_weight"
                       "（失败信号才允许为 None）")
        else:
            sw, cw = float(sig.stock_weight), float(sig.cash_weight)
            # 上限 = 策略自己声明的（`StrategyMeta.max_stock_weight`），且不得超过兜底闸门
            cap = _MAX_STOCK_WEIGHT if max_stock_weight is None else min(
                float(max_stock_weight), _MAX_STOCK_WEIGHT)
            cap = max(0.0, cap)
            cash_floor = 1.0 - cap
            if not (0.0 <= sw <= cap):
                bad.append(f"stock_weight={sw!r} 应在 [0, {cap}]"
                           "（1.0 = 满仓，>1 = 杠杆；上限来自该策略声明的 max_stock_weight）")
            if not (cash_floor <= cw <= 1.0):
                bad.append(f"cash_weight={cw!r} 应在 [{cash_floor}, 1.0]"
                           "（负数 = 融资买入）")
            if abs(sw + cw - 1.0) > _WEIGHT_TOL:
                bad.append(f"stock_weight({sw:.6f}) + cash_weight({cw:.6f})"
                           f" = {sw + cw:.6f}，应约为 1.0")

        for i, h in enumerate(sig.holdings):
            if h.rank != i + 1:
                bad.append(f"holdings[{i}].rank={h.rank} 应为 {i + 1}（必须连续）")
                break
        if any(h.position < 0 for h in sig.holdings):
            bad.append("holdings 存在负 position（本契约只表达多头目标持仓；"
                       "负值只允许出现在 cash_weight）")
        if sig.stock_weight is not None and sig.holdings:
            total = sig.positions_sum()
            if abs(total - float(sig.stock_weight)) > _WEIGHT_TOL:
                bad.append(f"持仓 position 之和={total:.6f}，应约等于"
                           f" stock_weight={float(sig.stock_weight):.6f}")
    return bad


def status_counts(signals: Sequence[StrategySignal]) -> Dict[str, int]:
    """三态计数（报告顶部徽章与 CLI 汇总共用，避免两处各算一遍）。"""
    out = {status_name: 0 for status_name in STATUSES}
    for sig in signals:
        out[sig.status] = out.get(sig.status, 0) + 1
    return out


__all__ = [
    "SCHEMA_VERSION", "STATUSES", "STATUS_OK", "STATUS_FAILED",
    "FILL_ATS", "FILL_AT_NEXT_OPEN", "FILL_AT_INTRADAY",
    "Holding", "StrategySignal",
    "failed_signal", "validate_signal", "status_counts",
]
