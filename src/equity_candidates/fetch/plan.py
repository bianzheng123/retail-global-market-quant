# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/fetch/plan.py

plan：**抓数的两维计划**（唯一构建器，2026-11-13）。

## 为什么有它

抓数有两个正交维度，过去只有第 1 个维度是显式的、且属性维度算完就丢：

| 维度 | 决定者 | 过去的问题 |
|---|---|---|
| 一、股票候选（横截面） | 策略候选池的 `boards` | 票名单为空时会静默回退全市场 |
| 二、抓取属性（纵向） | 策略实际引用的因子 `inputs` | 只到「步骤级」：只要 ROE 也抓四张财务表、只要资金流也抓三件套 |

本模块把两维合起来，产出一份**可打印、可落盘、可 gate 的 `FetchPlan`**：

```text
FetchPlan
├── markets / boards / codes / live_codes / window   # 维度一
├── attrs   {数据集 id: {子集参数: 取值}}              # 维度二
├── benches 自建指数声明（None=未声明 / () = 明确不建 / 非空=按声明建）
├── steps   有序 Step 列表（由上面两维唯一决定）
├── sources 口径来源审计（策略字段 → 解析值）
└── degraded 降级/兜底项（线上非空 → 联网前硬失败）
```

## 三条纪律

1. **市场无关**：`markets` 只是维度一的一个字段；属性子集一律用**数据集 id**
   （`kline/cn_daily` / `kline/us_daily` / `fundamental/cn_finance` …）+ 注册表已登记的
   参数名表达。本模块不出现 `if market == "cn"` 之类的推导分支。
2. **子集必须已登记**：`attrs` 的参数名必须在 `data.sources.dataset_registry` 该条目的
   `params ∪ extra` 里，越界直接 `SystemExit`（执行层 `guard.run_entry` 还会再校验一次）。
3. **先 plan 后抓**：`build_plan()` 只读 YAML 与注册表常量（毫秒级、不联网、不写盘）；
   `ingest.plan()` = `build_plan().steps`；`ingest.refresh(plan=...)` 只执行给定 plan。

## 兼容

`data.refresh.plan()` 仍是步骤表的唯一真身（本模块只在它之上加属性参数与池步骤），
`ingest.plan/refresh` 保持原签名（转发到本模块），其余调用方无需改动。
"""
from __future__ import annotations

import datetime as _dt
import os
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data import refresh as data_refresh  # noqa: E402
from data.contract import board as board_mod  # noqa: E402
from data.sources import dataset_registry as sources_registry  # noqa: E402
from data.store import paths as config  # noqa: E402

from . import codes as codes_mod  # noqa: E402

#: 池步骤的实现（`包.模块:函数`；执行时懒 import）
F_BUILD_POOLS = "equity_candidates.boards:build_boards"

#: 每个市场「池步骤插到哪一步之前」——找不到锚点即硬失败（绝不静默丢步）
ANCHOR_BEFORE: Dict[str, str] = {"cn": "kline", "hk": "kline", "us": "kline_raw_hfq"}

#: 池步骤名（与 `data/requirements.py` 的 `INPUT_TO_STEPS` 词表一致，`needs` 裁剪按它判）
POOL_STEP_NAMES: Tuple[str, ...] = ("pools",)

#: 池步骤里**支持严格区间**的（`build_boards(start=, end=)`）
_WINDOW_OK = frozenset({"pools"})

#: 收到窗口但不支持的池步骤 → 原因（打印用；与 `data.refresh.WINDOW_UNSUPPORTED` 同风格）
WINDOW_UNSUPPORTED: Dict[str, str] = {
    "universe": "全市场名单是逐日快照（面板列定义），不按策略区间裁剪",
}


# --------------------------------------------------------------------------- #
# 一、属性维度（维度二）
# --------------------------------------------------------------------------- #
def validate_attrs(attrs: Optional[Mapping[str, Mapping[str, Any]]]) -> None:
    """校验属性子集的**参数名**都在注册表登记范围内（越界即硬失败）。

    为什么必须校验：属性维度是「绕过步骤、直接给采集函数传参」的通道，登记越界的参数
    （如给 kline 传 `tasks`）会被 `guard.run_entry` 拒绝，但那时已经在执行途中；
    在 plan 构建期就报错，才能做到「先 plan、后抓」。
    """
    if not attrs:
        return
    for ds, rec in attrs.items():
        if not isinstance(rec, Mapping):
            raise SystemExit(f"[plan] attrs[{ds!r}] 必须是映射（子集参数 → 取值）")
        try:
            e = sources_registry.entry(str(ds))
        except KeyError:
            raise SystemExit(
                f"[plan] attrs 里的数据集 {ds!r} 未在 dataset_registry 登记；\n"
                f"  已登记：{sources_registry.datasets()}") from None
        allowed = set(e.params) | set(e.extra)
        bad = sorted(k for k in rec if k != "_why" and k not in allowed)
        if bad:
            raise SystemExit(
                f"[plan] 属性子集参数未登记：{ds} 收到 {bad}，该数据集只接受 "
                f"{sorted(allowed)}（登记真身 data/sources/dataset_registry.py）\n"
                f"  修法：① 采集入口确实支持该参数 → 在该条目的 params/extra 登记；"
                f"② 写错了参数名 → 改策略侧推导（data/requirements.py::ATTR_PARAM）")


def merge_attrs(items: Iterable[Optional[Mapping[str, Mapping[str, Any]]]]
                ) -> Optional[Dict[str, Dict[str, Any]]]:
    """多份属性声明取并集（`None` 任一 → `None` = 不裁剪、全跑）。

    语义与 `requirements.required_steps` 的「宁多抓」一致：说不清就不裁。
    同数据集同参数取并集；`_why`（口径来源）合并去重。
    """
    out: Dict[str, Dict[str, Any]] = {}
    for item in items or ():
        if item is None:
            return None
        for ds, rec in item.items():
            if not isinstance(rec, Mapping):
                continue
            cur = out.setdefault(str(ds), {})
            for k, step_value in rec.items():
                if k == "_why":
                    cur.setdefault("_why", [])
                    for w in (step_value or ()):
                        if w not in cur["_why"]:
                            cur["_why"].append(w)
                    continue
                if k not in cur:
                    cur[k] = tuple(step_value or ()) if isinstance(step_value, (list, tuple, set)) else step_value
                elif isinstance(step_value, (list, tuple, set)) and step_value:
                    cur[k] = tuple(sorted({str(text_item) for text_item in (cur[k] or ())}
                                          | {str(text_item) for text_item in step_value}))
    return out


def _subset_of(attrs: Optional[Mapping[str, Mapping[str, Any]]], dataset: str,
               param: str) -> Optional[Tuple[str, ...]]:
    """取某数据集的子集（None = 未声明；空元组 = 明确为空）。"""
    rec = (attrs or {}).get(dataset)
    if not isinstance(rec, Mapping) or param not in rec:
        return None
    return tuple(rec.get(param) or ())


# --------------------------------------------------------------------------- #
# 二、计划结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FetchPlan:
    """两维抓数计划（**执行阶段的唯一凭据**）。"""

    markets: Tuple[str, ...] = ()
    boards: Tuple[str, ...] = ()
    codes: Tuple[str, ...] = ()
    live_codes: Tuple[str, ...] = ()
    window: Optional[Tuple[str, str]] = None
    attrs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    benches: Optional[Tuple[str, ...]] = None
    steps: Tuple[Any, ...] = ()
    sources: Dict[str, str] = field(default_factory=dict)
    degraded: Tuple[str, ...] = ()

    # ---- 机读 ----
    def to_dict(self) -> Dict[str, Any]:
        attrs = {ds: {k: (list(step_value) if isinstance(step_value, (list, tuple)) else step_value)
                      for k, step_value in rec.items()}
                 for ds, rec in (self.attrs or {}).items()}
        return {
            "schema_version": "fetch_plan/1",
            "markets": list(self.markets),
            "boards": list(self.boards),
            "n_codes": len(self.codes),
            "n_live_codes": len(self.live_codes),
            "codes_head": list(self.codes[:10]),
            "window": list(self.window) if self.window else None,
            "attrs": attrs,
            "benches": (None if self.benches is None else list(self.benches)),
            "sources": dict(self.sources),
            "degraded": list(self.degraded),
            "steps": data_refresh.describe(list(self.steps)),
        }

    # ---- 人读 ----
    def lines(self) -> List[str]:
        out = ["[plan] 维度一·范围：市场 %s ｜ 板块 %s ｜ 票 %d 只 ｜ 区间 %s"
               % ("、".join(self.markets) or "—",
                  "、".join(self.boards) or "—",
                  len(self.codes),
                  ("%s~%s" % self.window) if self.window else "默认（不按窗口）")]
        if self.codes:
            head = "、".join(self.codes[:5])
            out.append("[plan]   票名单：%s%s ｜ 体检口径 %d 只"
                       % (head, " …" if len(self.codes) > 5 else "", len(self.live_codes)))
        if self.attrs:
            for ds, rec in self.attrs.items():
                subs = {k: step_value for k, step_value in rec.items() if k != "_why"}
                why = rec.get("_why") or []
                detail = ("；".join("%s=%s" % (k, list(step_value) if isinstance(step_value, (list, tuple)) else step_value)
                                   for k, step_value in subs.items()) or "整表")
                out.append("[plan] 维度二·属性：%-28s %s%s"
                           % (ds, detail, ("（来自 %s）" % "、".join(why[:2]) if why else "")))
        else:
            out.append("[plan] 维度二·属性：未声明 → 各步骤按旧口径整包抓取")
        if self.benches is None:
            out.append("[plan] 自建指数：未声明（按历史缺省 smallFreeCapLiq）")
        elif not self.benches:
            out.append("[plan] 自建指数：策略明确不建")
        else:
            out.append("[plan] 自建指数：%s" % "、".join(self.benches))
        if self.sources:
            out.append("[plan] 口径来源：%s"
                       % "；".join("%s=%s" % (k, step_value) for k, step_value in self.sources.items()))
        # 步骤名用「动词 + 名词（key）」：`meta → rf → mv` 这类缩写单看没人看得懂
        out.append("[plan] 抓数链路：%d 步 ｜ %s"
                   % (len(self.steps),
                      " → ".join(data_refresh.label_of(step_item.name) for step_item in self.steps)))
        for degraded_item in self.degraded:
            out.append("[plan] ⚠️ 降级/兜底：%s" % degraded_item)
        return out

    # ---- 落盘 ----
    def save(self, path: Optional[str] = None) -> str:
        """把计划写成 JSON（审计/复现用；**不参与下一次推导**）。返回落盘路径。"""
        from common.util.io import save_json

        if not path:
            mk = "+".join(self.markets) or "na"
            stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(config.WORKSPACE, "log", "reports",
                                f"fetch_plan_{mk}_{stamp}.json")
        save_json(self.to_dict(), path)
        return path


# --------------------------------------------------------------------------- #
# 三、池步骤（股票集合阶段）
# --------------------------------------------------------------------------- #
def pool_steps(boards: Sequence[str], market: str) -> List[data_refresh.Step]:
    """该市场的池步骤（2026-11-15：只剩 `pools`——全市场名单 `universe` 已下线）。

    池 = 用户口径里的第一层（基础板块池）；它自己就是「写入范围 / 面板列轴 /
    抓数上界」的来源，不再需要一份全市场名单当名单上界。
    """
    bl = tuple(b for b in (boards or ()) if board_mod.market_of_board(b) == market)
    return [
        data_refresh.Step(market, "pools", F_BUILD_POOLS, {"boards": bl, "market": market},
                          "基础板块池（boards = 该市场实际用到的板块，market 决定数据源）"),
    ] if bl else []


def _insert_before(steps: List[data_refresh.Step], extra: Sequence[data_refresh.Step],
                   before: str) -> List[data_refresh.Step]:
    """把 `extra`（同一市场）插到该市场第一条 `before` 步骤之前；找不到即 `SystemExit`。"""
    if not extra:
        return list(steps)
    market = extra[0].market
    for i, step_item in enumerate(steps):
        # `_kline_steps` 分批时名字是 `kline#1/3`，按前缀匹配（锚点语义不变）
        if step_item.market == market and (step_item.name == before or step_item.name.startswith(before + "#")):
            return list(steps[:i]) + list(extra) + list(steps[i:])
    raise SystemExit(
        f"[plan] 找不到 {market} 的锚点步骤 {before!r}，无法插入池步骤（不静默丢步）。\n"
        f"  现有步骤：{[step_item.name for step_item in steps if step_item.market == market]}\n"
        f"  可能原因：`needs` 把 kline 裁掉了、或数据层步骤改名。\n"
        f"  修复：同步 src/equity_candidates/fetch/plan.py 的 ANCHOR_BEFORE。")


def _apply_needs(extra: Sequence[data_refresh.Step], needs: Optional[Iterable[str]]
                 ) -> List[data_refresh.Step]:
    """`needs` 裁剪（语义与 `data.refresh.plan(needs=...)` 一致：只保留集合内步骤并打印）。"""
    if needs is None:
        return list(extra)
    want = set(needs)
    keep = [step_item for step_item in extra if step_item.name in want]
    dropped = [step_item.name for step_item in extra if step_item.name not in want]
    if dropped:
        print(f"[plan] 按策略引用裁剪：池步骤再裁掉 {len(dropped)} 步"
              f"（{'、'.join(dropped)}）", flush=True)
    return keep


# --------------------------------------------------------------------------- #
# 四、唯一构建入口
# --------------------------------------------------------------------------- #
def _norm_markets(markets: Any, boards: Any,
                  codes: Any) -> Tuple[str, ...]:
    """市场集合：显式 markets > 板块反查 > 代码反查（与 `data.refresh` 同序）。"""
    if markets:
        given = {str(market_name).strip().lower() for market_name in markets}
        unknown = given - set(board_mod.MARKETS)
        if unknown:
            raise SystemExit(f"[plan] 未知市场 {sorted(unknown)}（可选 {list(board_mod.MARKETS)}）")
        return tuple(market_name for market_name in board_mod.MARKETS if market_name in given)
    by_board = data_refresh.markets_of_boards(boards or ())
    if by_board:
        return by_board
    by_code = {board_mod.market_of_code(stock_code) for stock_code in (codes or ())}
    by_code.discard(None)
    return tuple(market_name for market_name in board_mod.MARKETS if market_name in by_code)


def build_plan(markets: Any = None, boards: Any = None, codes: Any = None, *,
               live_codes: Optional[Iterable[str]] = None,
               window: Any = None,
               attrs: Optional[Mapping[str, Mapping[str, Any]]] = None,
               benches: Optional[Sequence[str]] = None,
               needs: Optional[Iterable[str]] = None,
               include_weekly: bool = False, weekly_only: bool = False,
               lazy_weekly: bool = False,
               online: bool = False,
               allow_universe: bool = False,
               use_pools: bool = True,
               sources: Optional[Mapping[str, str]] = None) -> FetchPlan:
    """**两维抓数计划的唯一构建入口**（纯函数：不联网、不写盘）。

    参数
      `markets` / `boards` / `codes`  维度一（范围）：板块决定写入列与池步骤，codes 决定
          按票路径（kline / fundamental / capital_flow / 港美日线）；`codes` 为空时按
          `codes.fetch_codes` 的规则兜底（声明板块 → 板块成员；`online=True` 时硬失败）；
      `live_codes`  体检口径的线上并集（缺省 = 调用方给的 codes，**不含**兜底部分）；
      `window`      `(start, end)` 严格区间；能否注入由注册表登记的 params 决定；
      `attrs`       维度二（属性）：`{数据集 id: {子集参数: 取值}}`；`None` = 未声明；
      `benches`     自建指数声明（None=未声明 → 缺省 smallFreeCapLiq；() = 不建；非空 = 按声明建）；
      `needs`       按策略引用裁剪的步骤名集合（None = 不裁剪）；
      `include_weekly` / `weekly_only` / `lazy_weekly`  周频步骤语义（同 `data.refresh`）；
      `online`      线上链路：名单为空 / 推导不出 → 硬失败（不静默回退全市场）；
      `use_pools`   是否注入 `universe` / `pools` 池步骤（港美无池的线可传 False）；
      `sources`     口径来源审计（策略字段 → 解析值），原样进 plan。

    返回 `FetchPlan`；`plan.steps` 即执行表，`plan.save()` 可落盘审计。
    """
    given_codes = tuple(sorted({str(stock_code).strip().upper() for stock_code in (codes or ()) if str(stock_code).strip()}))
    bl = tuple(board_mod.normalize_boards(list(boards or ())))
    declared_boards = bool(bl)
    mkts = _norm_markets(markets, bl, given_codes)
    if not mkts:
        raise SystemExit(
            "[plan] 没有可执行的市场：请显式给 markets / boards / codes 之一。\n"
            "  例：build_plan(boards=('cn_main', 'cn_gem'))")

    degraded: List[str] = []
    if not bl:
        # 只给市场 → 该市场全部板块（手工补数语义）。这不是「策略声明」，必须留痕。
        bl = tuple(b for market_name in mkts for b in board_mod.boards_of_market(market_name))
        degraded.append("未声明板块 → 按市场全部板块展开（%s）" % "、".join(bl))

    fetch_codes_ = codes_mod.fetch_codes(
        mkts, given_codes, boards=bl,
        online=bool(online),
        # 手工「只给市场」路径保持旧兜底（基准池 ∪ 线上策略 ∪ 全市场名单）；
        # 声明了板块则按板块成员兜底（新口径，不越板块）。
        allow_universe=bool(allow_universe or not declared_boards))
    if given_codes and len(fetch_codes_) == len(given_codes):
        pass                                   # 策略给了名单，原样
    elif not given_codes:
        degraded.append("按票名单为空 → 已按声明板块成员兜底（%d 只）" % len(fetch_codes_))
    live = tuple(sorted({str(stock_code).strip().upper() for stock_code in (live_codes or ()) if str(stock_code).strip()}))
    if not live:
        live = given_codes or fetch_codes_

    validate_attrs(attrs)

    # 周频步骤的语义必须与 `data.refresh.refresh()` 一致（2026-11-13）：
    # 策略真的用到财务/资金/基差因子时，**计划阶段**就要把它们放进来，否则会被
    # `not include_weekly` 提前裁掉，执行阶段再怎么传 needs 也补不回来。
    need_set = set(needs) if needs is not None else None
    need_weekly = bool(need_set and (need_set & set(data_refresh.WEEKLY_ONLY_STEPS)))
    inc = (include_weekly or lazy_weekly or need_weekly) and not weekly_only

    steps = data_refresh.plan(markets=mkts, boards=bl or None, codes=fetch_codes_,
                              include_weekly=inc, weekly_only=weekly_only,
                              needs=needs, window=window, live_codes=live,
                              attrs=attrs, benches=benches)

    if use_pools:
        for market_name in sorted({step_item.market for step_item in steps}):
            extra = _apply_needs(pool_steps(bl, market_name), needs)
            extra = data_refresh.apply_window(extra, window, supported=_WINDOW_OK,
                                              unsupported=WINDOW_UNSUPPORTED, tag="[plan]")
            steps = _insert_before(steps, extra, ANCHOR_BEFORE[market_name])

    # 注意：`needs=None`（手工入口全跑）与 `benches=None`（未声明自建指数）属**正常语义**，
    # 不进 `degraded`——它们是「没裁剪 / 用缺省」，不是「推导失败」；进了会让线上 gate 误杀。
    win = None
    if window is not None:
        pair = data_refresh._window_pair(window)          # 复用唯一归一实现
        win = tuple(pair) if pair else None

    return FetchPlan(
        markets=tuple(mkts),
        boards=tuple(bl),
        codes=tuple(fetch_codes_),
        live_codes=tuple(live),
        window=win,
        attrs={k: dict(step_value) for k, step_value in (attrs or {}).items()},
        benches=(None if benches is None else tuple(str(text_item) for text_item in benches)),
        steps=tuple(steps),
        sources=dict(sources or {}),
        degraded=tuple(degraded),
    )


def print_plan(plan: FetchPlan) -> None:
    """打印两维摘要（不执行、不联网）。"""
    for line in plan.lines():
        print(line, flush=True)


__all__ = [
    "ANCHOR_BEFORE", "F_BUILD_POOLS", "POOL_STEP_NAMES",
    "WINDOW_UNSUPPORTED", "FetchPlan", "build_plan", "merge_attrs", "pool_steps",
    "print_plan", "validate_attrs",
]
