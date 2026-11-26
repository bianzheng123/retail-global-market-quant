# -*- coding: utf-8 -*-
"""equity_candidates/pool_spec：**股票集合的配置块**（池怎么定义）。

📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/pool_spec.py

三个类的老家在
`equity_selection/config/config_contract.py`（原名同名），2026-11-15 按「池怎么定义属股票集合域」
迁到本包；`config_contract` 从本模块导入，配置侧读法不变（仍是 `SpecBlock` + 字段注解）。

| 类 | 是什么 |
|---|---|
| `PoolFilterSpec` | 一条门槛条件（YAML 原值，`value` 必须配 `unit`；条件之间恒为 AND） |
| `StockCandidatesSpec` | `stock_candidates` 块：市场 → 板块并集 → 剔除规则 → 门槛 → 时间轴 |
| `PoolSpec` | 解析后的**可执行口径**（板块全局名 + 落盘单位的 filters），`resolve_pool` 与线上池快照只认它 |

本包只依赖 `common.util.spec_base`（`SpecBlock`）与标准库；**不 import 任何策略线**。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Mapping, Optional, Tuple

from common.util.spec_base import SpecBlock, convert_nested_list
from .parse.candidate_fields import SPEC_KEYS


@dataclass(frozen=True)
class PoolFilterSpec(SpecBlock):
    """`stock_candidates.filters[i]`：一条门槛条件（**YAML 原值**，`value` 必须配 `unit`）。

    与 `PoolSpec.filters` 的区别：这里是「50 亿元」这种配置原值；解析后由
    `equity_candidates/resolve.py::normalize_filters` 换算成落盘单位（万元 / 千元）并校验。
    """

    field: Annotated[str | None, "指标名：circ_mv / total_mv / avg_amount / turnover_rate"] = None
    op: Annotated[str | None, "比较符：< / <= / > / >=（条件之间恒为 AND）"] = None
    value: Annotated[float | None, "数值（必须配 unit；量级写错会被当场拦下）"] = None
    unit: Annotated[str | None, "单位：亿元 / 万元 / 千元 / %（按 field 可选项）"] = None
    window: Annotated[int | None, "只有 avg_amount 这类「N 日均」口径需要（如 120）"] = None


@dataclass(frozen=True)
class StockCandidatesSpec(SpecBlock):
    """① `stock_candidates`：候选池定义（与财报事件支线**同一套字段**）。

    池 = 板块并集 × 剔 ST × 剔次新 × 范围条件（`filters`，AND）× 可选 `topk`
    （按 **t-1 总市值**降序取前 K，逐日重算；缺省 `None` = 不截断）。
    本块经 `config/adapter.py::parse_pool_spec` → `equity_candidates.parse.candidate_fields::parse_spec`
    解析成 `PoolSpec`（单位换算 + 板块短名归一都在那里）。
    """

    market: Annotated[str | None,
                      "**必填**市场（cn/us/hk）：先市场后板块，一个池只覆盖一个市场；"
                      "决定板块短名的解释（cn/hk 都有 main/gem）与门槛条件的币种"] = None
    boards: Annotated[list[str] | tuple[str, ...] | None,
                      "该市场内的板块短名并集（cn: main/gem/star/bj、us: all、"
                      "hk: main/gem；all=本市场全部）；解析期拼成内部全局名 cn_main…；"
                      "跨市场写法报错。集合语义：单层列表=一个并集"] = None
    exclude_st: Annotated[bool | None, "剔 ST/*ST/退市警示（只对 A 股板块生效）"] = None
    exclude_new_days: Annotated[int | None,
                                "剔上市不足 N 个交易日；缺键跟随默认池（=60），显式 null=不剔"] = None
    filters: Annotated[tuple[PoolFilterSpec, ...] | None,
                       "门槛条件（逐条 AND，阈值带单位）；缺键=A 股默认池「小市值低流动指数」，"
                       "显式 []=只按板块并集，null=无门槛"] = None
    topk: Annotated[dict | None,
                    "截断：{field, n, order} —— 按 field 的 t-1 值取前 N"
                    "（desc 最大 / asc 最小），逐日重算；缺省 null=不截断。"
                    "旧标量写法与旧名 size 均已删除"] = None
    kind: Annotated[str | None,
                    "**必填**类型：`index`（买一条标的：官方指数或自建指数）/"
                    "`pool`（选一个集合）。两者互不串通，见 "
                    "`equity_selection/config/stock_candidates.py`"] = None
    collection: Annotated[str | None,
                          "**必填**：`kind: index` 填指数名；`kind: pool` 填池名。"
                          "两条线都从这里取，不再有 `para.index.key`"
                          "池的 market/boards/filters/guard/start/label 全部由该文件提供；"
                          "写了它就不再写下面那些池字段（非 A 股线才内联）"] = None
    guard: Annotated[dict | None,
                     "池最小成员守卫 {min_members, relax}：成员数不足时按有序阶梯逐级放宽 "
                     "filters（第 0 级 = 原值），第一个够数的级即当日口径、命中即停。"
                     "真身在指数 yaml，策略侧不写"] = None
    start: Annotated[str | None, "全链路唯一时间轴起点 YYYYMMDD（面板/筛选/合成/回测/报告都跟随）"] = None
    end: Annotated[str | None, "全链路终点：now/null=数据末端（最晚今天），也可写 YYYYMMDD 提前截止"] = None
    label: Annotated[str | None, "展示名（报告/邮件）；空=按板块与条件自动生成"] = None

    _CONVERTERS: ClassVar[Mapping[str, Any]] = {"filters": convert_nested_list(PoolFilterSpec)}


@dataclass
class PoolSpec:
    """**一次股票池定义**（由 YAML 的 `stock_candidates` 块解析，实验特有、与其它实验无关）。

    池 = 板块池（boards：**全局板块名**，如 `cn_main`/`cn_gem`/`cn_star`/`cn_bj`、
    `us_all`、`hk_main`/`hk_gem`；多项即组合）× 逻辑（剔 ST / 剔次新 / 门槛条件 / 起止日）。
    **池 = 板块成员并集 × 门槛条件（`filters`，AND）× 可选 `topk`**（2026-11-11 用户裁定：
    范围条件与截断都写进池；`topk` 必须显式声明、按 **t-1 总市值**、逐日重算，缺省不截断）。
    定义一旦写定，在该策略的生命周期
    （训练、回测、部署、因子过滤）内不再变化；成分则每天按这套逻辑重算
    （基础池刷新 + 读取时施加逻辑）。

    注意：**没有 preset**；也**不存 market 字段**——`boards` 是全局名，市场由板块反查
    （`market_of_boards`）即可无损得到。YAML 侧「先 market 后板块短名」的写法只在解析期
    存在（`config/adapter.py::parse_pool_spec` 拼成全局名），因此
    `predict/*/predict.yaml` 等冻结快照（只写全局名）反序列化不受影响。
    universe（全市场名单）不是池，只作因子面板列定义，见 `src/equity_candidates/universe.py`。

    `start` 是**全链路唯一的时间轴起点**、`end` 是**唯一终点**：因子面板落盘、四步筛选、
    合成打分、回测、报告一律由它们派生（旧 `factors.start` / `screen.start` / `backtest.start`
    已删除）。`end` 取 `now`/`null`（数据末端，最晚今天）或更早的 YYYYMMDD。

    **与 `StockCandidatesSpec` 的区别**：那是 YAML 原值（`value` 带 `unit`、`boards` 写市场内短名），
    这里是解析结果（`boards` 已是全局名、`filters` 已是落盘单位、`point_in_time` 恒 `t-1`）。
    """

    boards: Tuple[str, ...] = ("cn_main", "cn_gem")  # [必填] 板块池（全局板块名，多项=并集）
    exclude_st: bool = True                       # 剔 ST/*ST/退市警示（仅 A 股板块生效）
    exclude_new_days: Optional[int] = None        # 次新：None=不剔（2026-11-01 用户决议）；N=剔上市不足 N 个交易日
    # 门槛条件（2026-11-02 用户规则）：AND 列表，形如
    #   ({"field":"circ_mv","op":"<","value":500000.0,"unit":"万元","window":0}, …)
    # **已由 `equity_candidates.resolve.normalize_filters` 换算到落盘单位**（与 YAML 原值不同层）。
    # **数据类缺省为空**（冻结快照 predict/*/predict.yaml 读回来 = 无门槛，不会让线上
    # 选股范围因缺省变化而与已训练权重错配）；A 股默认池（小市值低流动指数）由
    # `config/adapter.py::parse_pool_spec` 在 YAML 缺 `filters` 键时注入。
    filters: Tuple[dict, ...] = ()
    point_in_time: str = "t-1"                    # **恒 t-1**（无前视）；YAML 字段已删除
    start: str = "20070104"                       # 起算日 YYYYMMDD（全链路唯一时间轴起点）
    end: str = "now"                              # 终点：now/null=数据末端（最晚今天），可提前
    label: str = ""                               # 展示名（报告/邮件；空=按板块自动生成）
    #: 截断（2026-11-11）：`{field, n, order}` —— 按 `field` 的 **t-1** 值取前 N
    #: （`desc` 最大 / `asc` 最小），**逐日重算**；None = 不截断。
    #: 与紧跟在后面的 `filters` 是两件事：`filters` 是范围（成员全量），`topk` 才是截断。
    topk: Optional[dict] = None
    #: 池最小成员守卫（2026-11-13）：`{min_members, relax: [{field: {op, value}}, ...]}`，
    #: 阈值已换算到**落盘单位**。语义 = 逐日取第一个「成员数 ≥ min_members」的阶梯级，
    #: 命中即停，走完仍不足则用最宽级、成员全量（不截断）。None = 不启用。
    #: 真身 = 自建指数 yaml 的 `guard:` 块（`config/benchmark/custom/<名>.yaml`）。
    guard: Optional[dict] = None
    #: 溯源：本池解析自哪条**自建指数**（`config/benchmark/custom/<名>.yaml` 的 key）。
    #: 实验侧写 `stock_candidates: {collection: <名>, end: ...}`；空串 = 内联池（非 A 股线）。
    collection: str = ""

    @property
    def slug(self) -> str:
        """池标识：`main_gem_all` / `star_all` / `us_all`（报告与文件名用）。"""
        from .resolve import pool_slug
        return pool_slug(self)

    def to_dict(self) -> dict:
        """解析结果的**视图**（可再喂给 `resolve_pool` / `parse_spec` 之外的消费方）。

        `point_in_time` 不吐出来：它是**内部恒定值**（恒 `t-1`，无前视），YAML 字段已于
        2026-10-28 删除；留在视图里会让「冻结快照 → 再解析」的往返在 `SPEC_KEYS` 校验处炸
        （实测 2026-11-15：`含未知字段 ['point_in_time']`）。
        """
        from .parse.filters import filters_for_yaml

        raw_dict = self.__dict__.copy()
        raw_dict.pop("point_in_time", None)
        raw_dict["boards"] = list(self.boards)
        raw_dict["filters"] = filters_for_yaml(self.filters)
        return raw_dict

    @property
    def has_guard(self) -> bool:
        """是否启用池最小成员守卫（`guard.min_members > 0` 且有阶梯）。"""
        g = self.guard or {}
        return bool(g) and int(g.get("min_members") or 0) > 0 and bool(g.get("relax"))


# `StockCandidatesSpec` 是 YAML 块的可反射视图，解析层另有一份 `SPEC_KEYS` 做未知键报错；
# 两者必须逐键一致，否则新增池字段时解析器静默放行、`TrainSpec` 却看不到。导入期即校验。
_SPEC_FIELDS: Tuple[str, ...] = tuple(
    field_name for field_name in StockCandidatesSpec.__dataclass_fields__
    if not field_name.startswith("_"))
if set(_SPEC_FIELDS) != set(SPEC_KEYS):
    raise SystemExit(
        f"[equity-candidates] StockCandidatesSpec 字段与 SPEC_KEYS 不一致："
        f"仅 dataclass {sorted(set(_SPEC_FIELDS) - set(SPEC_KEYS))} / "
        f"仅 SPEC_KEYS {sorted(set(SPEC_KEYS) - set(_SPEC_FIELDS))}")
