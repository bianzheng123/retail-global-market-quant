# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/parse/candidate_fields.py

equity_candidates.parse.candidate_fields：`stock_candidates` 的**唯一字段解析**（与策略无关）。

## 一段话

候选池的配置只有一块 `stock_candidates`，多因子策略、财报事件策略**写的是同一套字段、
同一套校验、同一个默认语义**。本模块只做「YAML dict → `CandidatesSpec`」：
不认识任何策略、不读任何行情/面板、不 import `equity_selection.multifactor` / `equity_selection.earnings_event` / `timings`。

## 字段（唯一清单 = `SPEC_KEYS`）

| 字段 | 必填 | 语义 |
|---|---|---|
| `market` | 是 | `cn` / `us` / `hk`。一个池只覆盖一个市场，决定板块短名的解释与 `filters` 的币种 |
| `boards` | 是 | 该市场内的**板块短名**（`main`/`gem`/… 或 `all`），解析期拼成内部全局名 `cn_main`… |
| `filters` | 否 | 范围条件列表，**逐条 AND**、阈值必须带单位；指标取 **t-1**（无前视），缺数据即不合格 |
| `exclude_st` | 否 | 剔 ST/\\*ST/退市警示；只对 A 股板块生效（非 A 股在 `equity_candidates.resolve.spec_dict` 里被置 False） |
| `exclude_new_days` | 否 | 剔上市不足 N 个交易日；缺省 `null` = 不剔 |
| `topk` | 否 | **截断**：`{field, n, order}` —— 按 `field` 的 **t-1** 值取前 N（`desc` 最大 / `asc` 最小），**逐日重算**；缺省 `null` = 不截断 |
| `guard` | 否 | **池最小成员守卫**：`{min_members, relax}` —— 成员数不足时按 `relax` 的有序阶梯逐级放宽 `filters`（第 0 级 = 原值），第一个够数的级即当日口径、命中即停；仅 A 股可用。内核 `equity_candidates/pool_guard.py` |
| `start` / `end` | 否 | 时间轴起止（`end` 可写 `now`/`null` = 数据末端，不得晚于今天） |
| `label` | 否 | 展示名（报告/邮件），不参与计算 |

## 三条纪律

1. **池 = 板块并集 × 范围条件（AND）× 可选 topk**，全部由配置声明；策略层不得再写
   「全市场 → 按交易所过滤 → 市值排序取 TopN」这类现算逻辑（红线 6）。
2. **未知键一律硬报错**（报错里给出合法字段清单），不静默忽略。
3. **不写默认池**：A 股「缺 `filters` 键 = 小市值低流动指数」是**多因子侧的策略口径**，
   由 `equity_selection.multifactor.config.adapter._apply_default_pool` 在调用本模块**之前**注入；
   本模块缺 `filters` 键就是「无门槛」，不给任何市场偷偷加条件。
"""
from __future__ import annotations
from .filters import filters_for_yaml

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from data.contract.board import (
    MARKET_BOARD_SHORT,
    market_key,
    normalize_boards_in,
)
from . import filters as pools
from .topk import parse_topk, topk_text

#: `stock_candidates` 的**唯一字段清单**（两侧策略共用；新增字段只改这里 + `grid_spec` + 模板）
SPEC_KEYS: Tuple[str, ...] = (
    # 2026-11-18：`kind` = index / pool（买一条标的 vs 选一个集合），见
    # `equity_selection/config/stock_candidates.py`
    "kind",
    "market", "boards", "filters", "exclude_st", "exclude_new_days",
    "topk", "guard", "collection", "start", "end", "label",
)


# --------------------------------------------------------------------------- #
# 一、解析结果
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CandidatesSpec:
    """一份候选池声明（YAML 解析后的规范化结果，两侧策略共用）。

    与 YAML 原值的区别：`boards` 已是**全局板块名**（`cn_main`…）、`filters` 已换算到
    **落盘单位**、`end` 已校验、`topk` 已是 `{field, n, order}` 或 None。
    """

    market: str
    boards: Tuple[str, ...]
    filters: Optional[Dict] = None
    exclude_st: bool = True
    exclude_new_days: Optional[int] = None
    topk: Optional[Dict] = None
    #: 池最小成员守卫（落盘单位）：`{min_members, relax: [{field: {op, value}}, ...]}`；None = 不启用。
    #: 阶梯第 k 项 = 第 k 级的**累计**覆盖表；第 0 级 = `filters` 原值（不写进 relax）。
    guard: Optional[Dict] = None
    #: 溯源：本池引用自哪条**自建指数**（`config/benchmark/custom/<名>.yaml`）；
    #: 空串 = 内联池（非 A 股线）。
    collection: str = ""
    start: str = "20070104"
    end: str = "now"
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """冻结快照 / `predict.yaml` 的 `pool.spec` 形态（全局板块名 + 落盘单位）。"""
        return {
            "boards": list(self.boards),
            "exclude_st": bool(self.exclude_st),
            "exclude_new_days": self.exclude_new_days,
            "filters": filters_for_yaml(self.filters),
            "topk": self.topk,
            "guard": self.guard,
            "collection": self.collection,
            "start": self.start,
            "end": self.end,
            "label": self.label,
        }


# --------------------------------------------------------------------------- #
# 二、解析
# --------------------------------------------------------------------------- #
def _reject_unknown(fields_cfg: Mapping[str, Any], where: str) -> None:
    """未知键硬报错（报错里给出合法字段清单）。"""
    unknown = [key_name for key_name in fields_cfg if str(key_name) not in SPEC_KEYS]
    if not unknown:
        return
    raise SystemExit(
        f"[equity-candidates] {where} 的 stock_candidates 含未知字段 {unknown}；"
        f"可用字段 {list(SPEC_KEYS)}")


def _positive_int(raw: Any, where: str, key: str = "topk") -> Optional[int]:
    """正整数或 None（`0` / 空 / null = 不截断；布尔与负数报错）。"""
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):                       # YAML 的 true/false 不是数量
        raise SystemExit(f"[equity-candidates] {where} 的 {key}={raw!r} 必须是正整数或 null")
    try:
        int_value = int(raw)
    except (TypeError, ValueError):
        raise SystemExit(f"[equity-candidates] {where} 的 {key}={raw!r} 必须是正整数或 null") from None
    if str(raw).strip() in ("0",) or int_value == 0:
        return None
    if int_value < 0:
        raise SystemExit(f"[equity-candidates] {where} 的 {key}={raw!r} 必须是正整数或 null")
    return int_value


def _validate_end(raw: Any, where: str) -> str:
    """`now` / `null` / YYYYMMDD（**不得晚于今天**，可提前截止）。"""
    if raw is None:
        return "now"
    text = str(raw).strip()
    if not text or text.lower() in ("now", "null", "none", "latest"):
        return "now"
    if not (len(text) == 8 and text.isdigit()):
        raise SystemExit(f"[equity-candidates] {where} 的 end 非法：{raw!r}（应为 now / null / YYYYMMDD）")
    today = time.strftime("%Y%m%d")
    if text > today:
        raise SystemExit(
            f"[equity-candidates] {where} 的 end={text} 晚于今天（{today}）："
            f"终点最晚就是今天（数据末端），可以提前截止")
    return text


def parse_spec(fields_cfg: Mapping[str, Any], *, where: str = "stock_candidates",
               default_start: str = "20070104") -> CandidatesSpec:
    """YAML 的 `stock_candidates` 块 → `CandidatesSpec`（**唯一字段解析入口**）。

    参数
      `cfg`            原始映射（一般直接给 YAML 的这一块；多因子侧已先做过默认池注入）
      `where`          报错定位串（文件名/块名，只用于文案）
      `default_start`  缺 `start` 时的缺省起点（多因子 = `20070104`，财报支线传 `20100101`）

    失败一律 `SystemExit`（快速失败，不静默降级）：字段未知 / 市场非法 / 板块缺失或跨市场 /
    条件单位写错 / `topk` 非正整数 / `end` 写成未来。
    """
    if fields_cfg is None:
        fields_cfg = {}
    if not isinstance(fields_cfg, Mapping):
        raise SystemExit(f"[equity-candidates] {where} 必须是映射，得到 {type(fields_cfg).__name__}")
    _reject_unknown(fields_cfg, where)

    # ① 市场（先市场、后板块：一个池只覆盖一个市场）
    raw_market = fields_cfg.get("market")
    if raw_market in (None, ""):
        raise SystemExit(
            f"[equity-candidates] {where} 缺少 market（必填）：先写市场，再写该市场内的板块。\n"
            f"  各市场板块短名："
            + "，".join(f"{mapping_item}={list(step_item)}" for mapping_item, step_item in MARKET_BOARD_SHORT.items()))
    try:
        mkt = market_key(raw_market)
    except SystemExit as e:
        raise SystemExit(f"[equity-candidates] {where} 的 market 非法：{e}") from None

    # ② 板块（该市场短名 → 内部全局名；`all` = 本市场全部）
    raw_boards = fields_cfg.get("boards")
    if raw_boards is None:
        raise SystemExit(
            f"[equity-candidates] {where} 缺少 boards（必填）：market={mkt} 的板块短名是 "
            f"{list(MARKET_BOARD_SHORT[mkt])}，写其中之一或其组合（all = 全部）")
    if isinstance(raw_boards, (list, tuple)) and raw_boards and all(
            isinstance(item, (list, tuple)) for item in raw_boards):
        raise SystemExit(
            f"[equity-candidates] {where} 的 boards 收到嵌套列表 {raw_boards!r}（旧「多池变体」写法，"
            f"已于 2026-11-02 删除）。一次配置只跑一套口径；要对比多个池请复制实验目录。")
    try:
        boards = normalize_boards_in(mkt, raw_boards)
    except SystemExit as e:
        raise SystemExit(f"[equity-candidates] {where}：{e}") from None

    # ③ 范围条件（单位换算 + 字段/算符校验都在 equity_candidates.resolve.normalize_filters）
    try:
        filters = pools.normalize_filters(fields_cfg.get("filters"), market=mkt, where=where) \
            if "filters" in fields_cfg else None
    except SystemExit as e:
        raise SystemExit(f"[equity-candidates] {where}：{e}") from None

    # ④ 剔除项
    exclude_st = fields_cfg.get("exclude_st", True)
    if not isinstance(exclude_st, bool):
        raise SystemExit(f"[equity-candidates] {where} 的 exclude_st 必须写裸布尔，得到 {exclude_st!r}")
    new_days = fields_cfg.get("exclude_new_days", None)
    if new_days in (None, "", 0):
        exclude_new_days: Optional[int] = None
    else:
        try:
            exclude_new_days = int(new_days)
        except (TypeError, ValueError):
            raise SystemExit(
                f"[equity-candidates] {where} 的 exclude_new_days 必须是正整数或 null，"
                f"得到 {new_days!r}") from None
        if exclude_new_days <= 0:
            exclude_new_days = None

    # ⑤ 截断 + 守卫 + 时间轴
    topk = parse_topk(fields_cfg.get("topk"), market=mkt, where=where)   # {field, n, order} 或 None
    # 池最小成员守卫（2026-11-13）：阶梯只在「纯 AND 条件」上放宽；与 topk（截断）互斥——
    # 截断型池的成员数恒等于 n，不存在塌缩，写 guard 必是理解错了。
    from ..pool_guard import normalize_guard   # noqa: PLC0415 函数内 import 破环（pool ← parse）
    guard = normalize_guard(fields_cfg.get("guard"), filters, market=mkt, where=f"{where} 的 guard")
    if guard and topk:
        raise SystemExit(
            f"[equity-candidates] {where} 同时写了 topk（截断）与 guard（成员守卫）：两者互斥。\n"
            "  截断型池的成员数恒等于 n、不会塌缩，因此不需要守卫；请删掉 guard。")
    start = str(fields_cfg.get("start") or default_start).strip()
    if not (len(start) == 8 and start.isdigit()):
        raise SystemExit(f"[equity-candidates] {where} 的 start 非法：{start!r}（应为 YYYYMMDD）")
    end = _validate_end(fields_cfg.get("end"), where)
    if end != "now" and start > end:
        raise SystemExit(
            f"[equity-candidates] {where} 区间非法：start={start} 晚于 end={end}")

    return CandidatesSpec(
        market=mkt, boards=tuple(boards), filters=filters,
        exclude_st=exclude_st, exclude_new_days=exclude_new_days, topk=topk,
        guard=guard, collection=str(fields_cfg.get("collection") or ""),
        start=start, end=end, label=str(fields_cfg.get("label") or ""),
    )


# --------------------------------------------------------------------------- #
# 三、人读摘要（日志 / 报告共用，避免各写一份）
# --------------------------------------------------------------------------- #
def describe(spec: Any) -> str:
    """一句话池口径：「板块并集 × 条件 × topk（t-1 总市值）」——日志与报告都用它。

    同时接受 `CandidatesSpec` 与冻结口径 `PoolSpec`（后者没有 `market` 字段，按 `cn` 解释单位）。
    """
    boards = "+".join(spec.boards) if spec.boards else "<无板块>"
    parts: List[str] = [f"板块 {boards}"]
    if spec.filters:
        try:
            parts.append("条件 " + " 且 ".join(
                pools.filter_report(spec.filters, getattr(spec, "market", "") or "cn")))
        except SystemExit:
            parts.append(f"条件 {len(spec.filters)} 条")
    else:
        parts.append("无门槛条件")
    if spec.topk:
        parts.append(f"截断 {topk_text(spec.topk)}（逐日重算 t-1 值）")
    else:
        parts.append("不截断")
    return "；".join(parts)


__all__ = ["CandidatesSpec", "SPEC_KEYS", "describe", "parse_spec"]
