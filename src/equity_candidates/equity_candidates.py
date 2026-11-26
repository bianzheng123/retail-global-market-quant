# -*- coding: utf-8 -*-
"""equity_candidates.equity_candidates：**股票集合的唯一入口**（三个动作）。

📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/equity_candidates.py

三个动作（唯一入口对象 `EquityCandidates`）：

| 动作 | 入口 | 做什么 |
|---|---|---|
| 声明解析 | `c.parser.parse(block, *, where, method, default_start)` | `stock_candidates` 块 → `CandidatesSpec`；`method` 给出时先做交付物「必须显式声明候选域」校验 |
| 抓数 | `c.fetch(*, plan=None, dry_run=False, **kw)` | 出两维抓数计划并执行（给 `plan` 只执行；`dry_run` 只出计划） |
| 找成分股 | `c.members(block, asof=None, *, config=None, **kw)` | `asof` 给定 → 当日成员元组；`asof=None` → `CandidatePool` 全段视图 |

**本包不做越界守卫**：「选出来的票是否都在当日候选域内」由策略自己保证——策略只拿得到
`members()` 给出的**当期**名单，看不到上一期成分股；原 `require_within_scope` /
`violations_of` 已删除，断言挪到策略层（多因子线上持仓 / 财报线上建议 / 财报每日买入）。
"今天没有新信号"仍是显式语义（`SignalBlocked`），由本包的 `members()` 在**当日成员为空**时抛出。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .parse.candidate_fields import CandidatesSpec, parse_spec

#: 非 index 线交付物必须显式写出的键（`filters` 可为 [] / null，但键必须在）
REQUIRED_DECLARED: Sequence[str] = ("market", "boards", "filters")

#: A 股「引用自建指数」形态允许的键（2026-11-13 用户定稿：池字段只在指数 yaml 里）
#: 2026-11-18 起与 `stock_candidates.KEY_FIELDS` 对齐：`kind` 是必填类型声明，
#: `start` / `end` 是实验区间（不是池字段），四者都可以出现在引用形态里。
COLLECTION_ALLOWED: Sequence[str] = ("kind", "collection", "start", "end")

#: index 线 `stock_candidates` 允许的键（只作时间轴，不选股）
INDEX_ALLOWED: Sequence[str] = ("start", "end")


def _tag(where: str) -> str:
    return str(where or "<predict>")


def _is_collection(block: Any) -> bool:
    """`{collection: <名>}` 引用形态（池字段的唯一真身在 `config/benchmark/custom/`）。

    **已展开的块不再算引用**：`expand_pool_ref()` 会把 index yaml 的池字段内联进来，
    但保留 `collection` 作为来源标记——带 `boards` / `filters` 就说明字段已齐，可直接用。
    """
    if not isinstance(block, Mapping):
        return False
    if block.get("boards") or block.get("filters"):
        return False
    return bool(str(block.get("collection") or "").strip())


def _check_collection(block: Mapping, tag: str) -> str:
    """`collection: <名>` 引用形态的**结构**校验（不展开、不读 yaml）。

    展开的唯一实现在 `equity_selection.config.pool_ref.expand_pool_ref`（编排层可依赖
    `benchmark`；股票集合层不得正向依赖中立层，见 `scripts/smoke.py` 第 19 项）。因此这里只判
    「键合法 + 名字非空」，名字是否存在 / 是否排名型由调用方的 `expand_pool_ref` 兜住。
    """
    extra = sorted(str(key_name) for key_name in block if str(key_name) not in COLLECTION_ALLOWED)
    if extra:
        raise SystemExit(
            f"[候选域] {tag} 的 stock_candidates 引用形态只允许 {list(COLLECTION_ALLOWED)}，"
            f"多了 {extra}。\n"
            f"  池字段（market / boards / exclude_* / filters / guard / label）"
            f"一律写在 config/benchmark/custom/<名>.yaml（唯一真身），不要写进交付物；"
            f"交付物只写 kind / collection（区间两端由训练期冻结）。")
    name = str(block.get("collection") or "").strip()
    if not name:
        raise SystemExit(f"[候选域] {tag} 的 stock_candidates.collection 为空"
                         f"（写自建指数名，如 smallFreeCapLiq）")
    return name


def _require_declared(block: Any, *, method: str, where: str = "") -> None:
    """交付物必须**显式**声明候选域；不合规即 `SystemExit`。

    · **A 股（多因子 / 财报）**：只准**引用自建指数** `{collection: <名>, end?: ...}`。
      池的 `market` / `boards` / `exclude_*` / `filters` / `guard` / `start` / `label` 全在
      `config/benchmark/custom/<名>.yaml`（唯一真身）；交付物里再写这些键就是第二个真身。
    · **非 A 股（us / hk，无自建指数）**：内联 `market` + `boards` + `filters` 三键必须出现
      （`filters` 允许 [] / null，但键必须在）。
    · **index 线**：只允许 `start` / `end`（该线不选股，本块仅时间轴）。
    """
    tag = _tag(where)
    method_name = str(method or "").strip()
    if not isinstance(block, Mapping) or not block:
        raise SystemExit(
            f"[候选域] {tag} 缺 stock_candidates：交付物必须显式声明候选股范围。\n"
            f"  候选域是推理侧唯一的选股域（逐日 PIT 成员），不写就无法保证「只在候选股范围内选股」。\n"
            f"  重出交付物：python train.py --config <实验>/train.yaml"
            f" → python scripts/publish.py <实验目录>")

    if method_name == "index":
        extra = sorted(str(key_name) for key_name in block if str(key_name) not in INDEX_ALLOWED)
        if extra:
            raise SystemExit(
                f"[候选域] {tag} 的 stock_candidates 对 method=index 只允许 {list(INDEX_ALLOWED)}，"
                f"多了 {extra}。\n"
                f"  index 线不选股：本块只作时间轴，不承载板块/门槛（候选域概念不适用）。")
        if not str(block.get("start") or "").strip():
            raise SystemExit(f"[候选域] {tag} 的 stock_candidates 缺 start（index 线时间轴起点）")
        return

    if "collection" in block:
        _check_collection(block, tag)     # 名字存在性由调用方的 expand_pool_ref 校验（分层约束）
        return

    missing = [key_name for key_name in REQUIRED_DECLARED if key_name not in block]
    if missing:
        raise SystemExit(
            f"[候选域] {tag} 的 stock_candidates 缺必填键 {missing}。\n"
            f"  交付物必须**显式冻结**候选域，不能靠缺省（三键全缺会被注入默认池，线上会与训练口径漂移）。\n"
            f"  A 股只准引用自建指数：`stock_candidates: {{collection: smallFreeCapLiq}}`"
            f"（池口径唯一真身 config/benchmark/custom/<名>.yaml）；\n"
            f"  非 A 股（无自建指数）才写内联块：market + boards + filters 三键必须在"
            f"（filters 允许显式 [] / null）。\n"
            f"  写法见 experiment/keep/train_template/equity_selection/<method>.yaml")
    if not block.get("boards"):
        raise SystemExit(
            f"[候选域] {tag} 的 stock_candidates.boards 为空：没有板块就没有候选股。\n"
            f"  该市场板块短名见 src/data/contract/board.py::MARKET_BOARD_SHORT")


def _as_resolvable(block: Any, tag: str) -> Any:
    """原始块 → `CandidatesSpec`；冻结视图（全局板块名 + 无 market）原样交给 `resolve_pool`。"""
    if isinstance(block, CandidatesSpec):
        return block
    # `PoolSpec`（解析后的口径：全局板块名 + 落盘单位 filters）就是 `resolve_pool` 要的冻结视图，
    # 与 `CandidatesSpec` 同级直接放行——配置层缓存的就是它，别再要求调用方退回原始映射。
    from equity_candidates.pool_spec import PoolSpec as _PoolSpec

    if isinstance(block, _PoolSpec):
        return block
    if not isinstance(block, Mapping):
        raise SystemExit(
            f"[候选域] {tag} 的候选域必须是映射（train.yaml / predict.yaml 的 stock_candidates），"
            f"得到 {type(block).__name__}")
    if _is_collection(block):   # A 股引用形态：必须先由策略层展开
        raise SystemExit(
            f"[候选域] {tag} 是**未展开**的引用形态（collection={block.get('collection')!r}）：\n"
            f"  请先用 `equity_selection.config.pool_ref.expand_pool_ref(block)` 展开成内联池块，"
            f"再交给 members()。\n"
            f"  分层原因：展开要读 benchmark.custom（中立层），股票集合层不得正向依赖它。")
    # **解析后视图**（`resolve.spec_dict()` 的产物）带 `point_in_time`：它是内部恒定值
    # （恒 `t-1`；YAML 字段已于 2026-10-28 删除），说明这张表已经解析过一遍 → 收成 `PoolSpec`
    # 交下游，**不再退回 `parse_spec`**（否则「冻结快照 → 再解析」的往返会在 SPEC_KEYS 校验处炸：
    # 实测 2026-11-15 线上第 4 步报「含未知字段 ['point_in_time']」）。
    if isinstance(block, Mapping) and "point_in_time" in block:
        from . import resolve as _pools

        _spec = dict(_pools.spec_dict(block))
        _spec.pop("market", None)          # `PoolSpec` 无 market 字段（由全局板块名反查）
        return _PoolSpec(**_spec)
    if str(block.get("market") or "").strip():
        return parse_spec(block, where=tag)      # 配置原始块：短名 + 单位词，走唯一字段解析
    return block                                  # 冻结快照：全局板块名 + 落盘单位


@dataclass
class PoolConfig:
    """建池的参数与进度（`members(..., config=...)` 的可选载体）。

    职责
    ----
    ① 参数：板块口径、市场、交易日历（`params`）
    ② 进度：两步（`boards` 基础板池、`benchmark` 基准池）各自的产物与完成状态

    输入输出
        `params` 的阈值真身在 `config/equity_candidates/*.yaml` 与 `stock_candidates` 块；
        `progress()` 返回 `{done, pending, next}`。

    谁调用它
        `EquityCandidates.members(block, config=...)`；`MultifactorManager.prepare()` /
        `EarningsManager.prepare()` 的步骤表。

    明确不做什么
        不建池、不做门槛计算、不读数据（只声明参数与进度）。
    """

    params: Mapping[str, Any] = field(default_factory=dict)
    steps: Tuple[str, ...] = ("boards", "benchmark")
    outputs: Tuple[str, ...] = ()
    done: Tuple[str, ...] = ()

    def progress(self) -> Mapping[str, Any]:
        """返回 `{done, pending, next}`；断点续跑与报告分节都读这里。"""
        done = tuple(step_item for step_item in self.steps if step_item in tuple(self.done))
        pending = tuple(step_item for step_item in self.steps if step_item not in done)
        return {"done": done, "pending": pending, "next": (pending[0] if pending else "")}


class SignalBlocked(SystemExit):
    """「今天没有新信号」的显式语义（**不是程序坏了**）。

    为什么要有这个类：失败邮件必须让人一眼分清两种语义（2026-11-13 用户口径）——

    | `kind` | 含义 | 邮件口径 |
    |---|---|---|
    | `no_signal` | 数据未推进 / 明显落后 / 当日候选成员为空 | 今天本来就不该有新建议，**上期建议仍然有效**，不要重复下单 |
    | `contract` | 交付物缺候选域 / 字段非法 | 口径被破坏，不要据此下单，按修复命令处理 |
    | `entry` | 入口级失败（参数 / 发现 / 收盘守卫 / 落盘） | 同上（入口没跑起来） |

    候选域**越界**（`kind="scope"`）不再由本包抛出：策略只能拿到当期成员，越界断言在策略层
    （多因子线上持仓 / 财报线上建议 / 财报每日买入）自行决定是否抛、抛什么。

    `prev_advice`：`{asof, sent_at}` 等上期建议证据；有就写进邮件，让「上期是否仍然有效」
    可以机械回答，而不是靠人回忆。
    """

    def __init__(self, message: Any = "", *, kind: str = "no_signal",
                 prev_advice: Optional[Mapping[str, Any]] = None) -> Any:
        super().__init__(str(message))
        self.kind = str(kind or "no_signal")
        self.prev_advice: Dict[str, Any] = dict(prev_advice or {})


class EquityCandidatesParser:
    """声明解析：`stock_candidates` 块 → 候选股声明（零 IO、零策略知识）。

    职责
    ----
    ① 解析：未知键硬报错、板块短名归一、门槛条件单位换算、截断校验（→ `parse_spec`）
    ② 交付物声明校验：`method` 给出时先判「必须显式声明候选域」（原 `require_declared`）

    输入输出
        `parse(block, method=...)` → `CandidatesSpec`；引用形态（`collection`）与 index 线
        只做声明校验、**返回 None**（前者的池字段真身在 `config/benchmark/custom/`，
        后者本块只作时间轴）。

    谁调用它
        `EquityCandidates.parser`；三条选股线的配置层与交付物校验。

    明确不做什么
        不展开 `collection` 引用（属编排层 `expand_pool_ref`）、不读盘、不建池。
    """

    def parse(self, block: Any, *, where: str = "stock_candidates",
              method: Optional[str] = None, default_start: str = "20070104",
              ) -> Optional[CandidatesSpec]:
        """把 YAML 的 `stock_candidates` 块解析成 `CandidatesSpec`。

        输入：`block` = `stock_candidates` 原始映射（或已解析的 `CandidatesSpec`）；
        `method` 非空时先做交付物声明校验（multifactor / earnings_trend / index）。
        输出：`CandidatesSpec`；`collection` 引用形态与 `method=index` 返回 `None`
        （两者都只承载「引用 / 时间轴」，不含可执行池字段）。
        禁止：在这里展开 `collection`（会引入 benchmark 依赖）、不静默补默认板块。
        """
        tag = _tag(where)
        if isinstance(block, CandidatesSpec):
            return block
        if method is not None:
            _require_declared(block, method=str(method), where=where)
            if str(method).strip() == "index" or _is_collection(block):
                return None
        if _is_collection(block):
            # 未给 method 却拿到引用形态：必须先在编排层展开（这里不猜池字段）
            return _as_resolvable(block, tag)          # 抛「未展开的引用形态」并给改法
        return parse_spec(block, where=tag, default_start=default_start)


class EquityCandidates:
    """股票集合的唯一入口：**抓数**与**找成分股**；声明解析走 `self.parser`。

    职责
    ----
    ① 抓数：需求 → 两维抓数计划 → 执行（唯一正式抓数入口）
    ② 找成分股：声明 → 当日成员（推理）或全段 `CandidatePool`（训练/回测）

    输入输出
        `fetch(plan=None, dry_run=False, **kw)` → 抓数结果 dict；`dry_run` 返回 `FetchPlan`。
        `members(block, asof)` → 当日成员元组；`members(block)` → `CandidatePool`
        （`codes` 全期并集 / `by_day` 逐日名单 / `meta` 口径）。

    谁调用它
        选股三条线、基准层、推理层、`scripts/fetch.py` 等入口。

    明确不做什么
        不做越界断言（归策略层）、不建板池落盘编排（`boards.build_boards` 留在实现模块）、
        不改阈值与算法口径。
    """

    def __init__(self) -> None:
        self.parser = EquityCandidatesParser()

    def fetch(self, *, plan: Any = None, dry_run: bool = False, **kw: Any) -> Any:
        """按需求抓数：出两维计划（范围 × 属性）并执行。

        输入：`kw` = `build_plan` 的两维参数（`markets` / `boards` / `codes` / `attrs` /
        `window` / `needs` / `benches` / `live_codes` / `online` / `allow_universe` …）；
        `plan` 给定时**只执行该计划**（不再重算，线上与 `build --dry-run` 共用同一份计划）。
        输出：`dry_run=True` → `FetchPlan`（并打印步骤表）；否则 → `data.refresh` 的结果 dict。
        禁止：在 `plan` 给定时静默重算（会与已打印/已审批的计划不一致）。
        """
        from .fetch import ingest as ingest_mod

        if plan is None:
            plan = ingest_mod.build_plan(**kw)
        if dry_run:
            ingest_mod.print_plan(plan)
            return plan
        passthrough = {key_name: kw[key_name] for key_name in
                       ("needs", "include_weekly", "weekly_only", "lazy_weekly")
                       if key_name in kw}
        return ingest_mod.refresh(plan=plan, **passthrough)

    def members(self, block: Any, asof: Optional[str] = None, *,
                config: Optional[PoolConfig] = None, **kw: Any) -> Any:
        """找成分股：`asof` 给定取当日成员，`asof=None` 取全段池视图。

        输入：`block` = `stock_candidates` 块 / `CandidatesSpec` / 冻结快照视图
        （引用形态 `collection` 必须先在编排层展开）；`asof` = 信号交易日 YYYYMMDD；
        `config` 给定时按 `progress()` 先建缺失的板池。
        输出：`asof` 给定 → 当日成员**元组**（当日为空 → `SignalBlocked(kind="no_signal")`，
        **不回退**到全期并集/全市场）；`asof=None` → `CandidatePool`。
        禁止：用全期并集或最新一期成员代替某个历史日；不接受待校验名单（越界断言归策略层）。
        """
        if asof is None:
            return self._build_pool(block, config=config, **kw)
        return _members_of_day(block, asof, **kw)

    def _build_pool(self, block: Any, *, config: Optional[PoolConfig] = None,
                    where: str = "stock_candidates", **kw: Any) -> Any:
        """声明 → `CandidatePool`（`config` 给定时先补建缺失的板池）。"""
        tag = _tag(where)
        spec = _as_resolvable(block, tag)
        if config is not None:
            params = dict(config.params or {})
            if "boards" in set(config.progress()["pending"]) and params.get("boards"):
                from . import boards as boards_mod
                boards_mod.build_boards(params.get("boards"), market=params.get("market"))
        from . import build as build_mod
        return build_mod.build_pool(spec, where=tag, **kw)

    def __str__(self) -> str:
        """一行可读摘要：三个动作 + 「越界校验归策略」。"""
        return ("EquityCandidates · 声明解析（parser.parse）/ 抓数（fetch）/ 找成分股（members）；"
                "成分股只给当期，越界校验归策略层")


def _members_of_day(block: Any, asof: str, *, where: str = "",
                    verbose: bool = False) -> Tuple[str, ...]:
    """**asof 当日**的候选股成员（逐日现算；`filters` / `topk` 取 t-1 及以前观测）。

    当日一个成员都没有 → `SignalBlocked(kind="no_signal")`（这通常意味着日期超出池区间、
    板块池未更新到该日，或候选域门槛写错；**不允许**回退到全期并集或全市场）。
    """
    tag = _tag(where)
    day = str(asof or "").strip()
    if not day:
        raise SystemExit(
            f"[候选域] {tag} 取候选成员必须给 asof（YYYYMMDD）。\n"
            f"  候选域是逐日 PIT 集合：不允许用全期并集、最新一期成员或静态名单代替某个历史日。")
    if not (len(day) == 8 and day.isdigit()):
        raise SystemExit(f"[候选域] {tag} 的 asof={asof!r} 非法（应为 YYYYMMDD）")

    spec = _as_resolvable(block, tag)
    from . import resolve as pools_mod
    by_day = pools_mod.resolve_pool(spec, days=[day])
    members: List[str] = [str(code_text) for code_text in (by_day.get(day) or ())]
    label = ""
    if not members:
        try:
            label = str(pools_mod.spec_dict(spec).get("label") or "")
        except SystemExit:                        # 口径本身非法时不要把守卫文案带偏
            label = ""
        raise SignalBlocked(
            f"[候选域] {tag} 在 {day} 的候选股为空{('（' + label + '）') if label else ''}："
            f"这一天没有任何票落在候选域内。\n"
            f"  守卫语义：当日成员为空即失败，**不回退**到全期并集/全市场。\n"
            f"  排查：① asof 是否是该市场交易日；② stock_candidates 的 start/end 是否覆盖该日；"
            f"③ 板块池/估值宽表是否已更新到该日（python scripts/fetch.py build）。",
            kind="no_signal")

    if verbose:
        print(f"[候选域] {tag} {day} 成员 {len(members)} 只{('（' + label + '）') if label else ''}",
              flush=True)
    return tuple(members)


__all__ = ["EquityCandidates", "EquityCandidatesParser", "PoolConfig", "SignalBlocked"]
