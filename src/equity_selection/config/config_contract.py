# -*- coding: utf-8 -*-
"""config_contract：**三条策略线共用的配置契约**（`train.yaml` 的唯一类 + 池定义）。


**策略层公共子包**（`equity_selection.config`）：三条线（multifactor / earnings_event / index）
的 `train.yaml` 都是同一份 6 块结构，因此配置侧只允许一个类。本包**不得** import
任何策略线（`scripts/smoke.py` 第 19 项机械校验），方法专属语义由各线的 hook 注入
（`equity_selection.config.hooks.MethodHooks`）。

两个层次，别混：

1. **`TrainSpec`（本文件，配置侧唯一类）**——一份 `train.yaml` 的全部输入。
   它直接持有 6 个**顶层块对象**（`stock_candidates` / `strategy_equity_selection` /
   `strategy_timings` / `backtest` / `validation` / `report`），每块是
   `@dataclass(frozen=True)`，字段即属性，不再是裸 dict。
   **方法专属字段在 `strategy_equity_selection.para` 之下**（多因子是 `preprocess` /
   `single_filter` / `group_filter` / `composite`；财报是 `events` / `rank` / `confirm` /
   `cash` / `pyramid` / `vol_target`；大盘是 `index`），读法是
   `spec.strategy_equity_selection.para.composite.weight_schema`。
   块内嵌套子块（`items` / `stop_loss` / `select` / `split` / `anchor` / `optimizer` /
   `risk_parity` / `filters[i]` / `preprocess` 子配置）同样是具名 dataclass。
   **阈值没有子块**：它们只在根 `config/` 下（按阶段/步骤分块），
   train.yaml 里写 `criteria` / `confirm` 会在解析期直接报错。

2. **`PoolSpec`（本文件）**——多因子线用的股票池**规范化结果**（boards 已归一为全局板块名、
   `filters` 已换算成落盘单位、`point_in_time` 恒 `t-1`）。它不是配置容器：`data/` 层
   `resolve_pool(spec)` 与线上 `predict.yaml` 的池快照都只认它。YAML 的
   `stock_candidates` 块 →（`multifactor/config/adapter.py::parse_pool_spec`）→ `PoolSpec`，
   两者字段名相似但**形态不同**（原值带单位 vs 落盘单位）。
   财报 / 大盘线不截断、不注入默认池，用通用 `equity_candidates.parse.candidate_fields.CandidatesSpec`
   （`TrainSpec.candidates` 缓存一份，避免同一块解析两次）。

线上交付物 `predict.yaml` 的结构在 `equity_selection/multifactor/config/strategy_schema.py::StrategySpec`（另一棵树）：
配置侧只读 YAML，交付侧由最后几步回测定稿产出，两者不互相套娃。

**字段清单的真身**：`equity_selection/config/grid_spec.py` 的 `FIELDS` 注册表（哪个键可写数组、
数组是集合还是网格）+ `experiment/keep/train_template/equity_selection/`（取值/注释）。本文件的块字段名与注册表由
`scripts/check_train_template.py::check_spec_schema()` 双向校验，漏一个字段即红灯；
`python scripts/check_train_template.py --print-schema` 可打印全部字段表。

**读取兼容**：块继承 `common.util.spec_base.SpecBlock`，既有 `cfg.get("k", 缺省)` / `dict(cfg)` /
`cfg.items()` 全部照旧可用；`_present` 记录「YAML 里真的写了的键」，因此
`preprocess` 三态（不写 / null / 字典）与 `filters` 三态（缺键=默认池 / `[]` / null）语义不变。
`TrainSpec` 自身也提供同一风格的只读映射视图（`spec["backtest"]` / `spec.get("market")`），
供财报线存量读法使用；派生键（`market` / `candidates` / `strategy`）只读，**不是** YAML 键。
"""
from __future__ import annotations
from equity_candidates.parse.filters import filters_for_yaml

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Mapping, Optional, Tuple

from common.error.errors import ConfigError
from common.util.spec_base import (
    SpecBlock, convert_keyed, convert_nested, convert_nested_list,
)
from equity_candidates.pool_spec import PoolFilterSpec, PoolSpec, StockCandidatesSpec  # noqa: F401
from validation.tuning.select_spec import SelectSpec  # noqa: F401
from equity_selection.index.index import IndexParaSpec  # noqa: F401
from validation.split.split_spec import SplitSpec, ValidationSpec  # noqa: F401
from timings.timing_spec import StrategyTimingsSpec, TimingItemSpec  # noqa: F401
from equity_selection.earnings_event.earnings_config import (  # noqa: F401
    CashSpec, ConfirmSpec, ConfirmTrendSpec, EventsSpec, PubTypePolicySpec,
    PyramidSpec, RankSpec,
)
from validation.backtest.cost import resolve_cost
from validation.backtest.backtest_spec import StopLossSpec, UsCostSpec  # noqa: F401

#: 网格维：标量=固定值；列表=同质网格维（一次跑多组，在回测内部展开成 `scan_grid.csv` 多行）
type Grid[T] = T | list[T]


# --------------------------------------------------------------------------- #
# 一、块对象：转换器 + 本文件仍需定义的块类（其余块类在各自域 `*_spec.py`）
# --------------------------------------------------------------------------- #


def _convert_block(block_cls: Any) -> Any:
    """字段转换器：映射 → 子块对象；`None` → **空子块**（与旧顶层块 `dict(x or {})` 语义一致）。

    用于选股四块这类「缺块 / 写 null 都等于空块」的位置：调用方永远拿到块对象，
    不会在 `spec.strategy_equity_selection.para.preprocess.candidates` 上撞 `AttributeError`。
    """
    def _convert(value: Any) -> Any:
        if isinstance(value, Mapping):
            return block_cls.from_mapping(value)
        if value is None:
            return block_cls.from_mapping({})
        return value
    return _convert


@dataclass(frozen=True)
class ParaSpec(SpecBlock):
    """`strategy_equity_selection.para`：**方法专属字段容器**（内容随 `method` 变化）。

    | method | para 允许的键 |
    |---|---|
    | `earnings_trend` | `events` / `rank` / `confirm` / `cash` / `pyramid` / `vol_target` |
    | `multifactor` | `seed` / `preprocess` / `single_filter` / `group_filter` / `composite` |
    | `index` | **无**（空块；指数标识在顶层 `stock_candidates.collection`） |

    字段边界判定（互斥、错误文案）的唯一真身是 `common/util/strategy_method.py`；
    本类只声明全部可能的键，让注册表/模板/`--print-schema` 能看到它们。
    """

    # ---- earnings_trend ----
    events: Annotated[EventsSpec, "事件源 + 时间锚点 + 盘前盘后口径"] = field(
        default_factory=EventsSpec)
    rank: Annotated[RankSpec, "同日多信号争槽位的排序"] = field(default_factory=RankSpec)
    confirm: Annotated[ConfirmSpec, "价格确认口径（均线穿透 / 趋势因子）"] = field(
        default_factory=ConfirmSpec)
    cash: Annotated[CashSpec, "选股阶段空闲资金去向（≠ 择时总仓位）"] = field(
        default_factory=CashSpec)
    pyramid: Annotated[PyramidSpec, "金字塔加仓（只回测执行）"] = field(
        default_factory=PyramidSpec)
    vol_target: Annotated[float | None, "目标年化波动（>0 时缩放仓位；0=关闭）"] = None
    # ---- index ----
    # 2026-11-18：`para.index` **已删除**——`method: index` 要买哪条指数由顶层
    # `stock_candidates: {kind: index, collection: <指数名>}` 唯一给出（同一事实不再两处写）。
    _CONVERTERS: ClassVar[Mapping[str, Any]] = {
        "events": _convert_block(EventsSpec),
        "rank": _convert_block(RankSpec),
        "confirm": _convert_block(ConfirmSpec),
        "cash": _convert_block(CashSpec),
        "pyramid": _convert_block(PyramidSpec),
    }


@dataclass(frozen=True)
class StrategyEquitySelectionSpec(SpecBlock):
    """②~⑦ `strategy_equity_selection`：策略本身（2026-11-11 从 `strategy` 改名）。

    **公共字段**（三种 method 同名同义、固定不变）：
    `method` / `rebalance_frequency` / `n_holdings` / `holding_weight` /
    `position_cap` / `hold_buffer` / `stop_loss` / `select`。
    **方法专属字段**全部在 `para` 下（见 `ParaSpec`），由 `method` 决定允许哪些键。

    与线上交付类 `strategy_schema.StrategySpec` 同名不同物：这里是 **YAML 输入**（可写网格），
    那里是**回测定稿后冻结的交付物**。
    """

    method: Annotated[str | None,
                      "策略方法名：earnings_trend / multifactor / index（决定 para 字段与入口分派）"] = None
    rebalance_frequency: Annotated[Grid[str] | None, "调仓频率：daily / weekly / biweekly / monthly"] = None
    n_holdings: Annotated[Grid[int] | None, "持仓数（池里打分最高的前 N 只；池本身不截断）"] = None
    holding_weight: Annotated[Grid[str] | None, "持仓权重：equal / inverse_market_cap / vol_inverse"] = None
    position_cap: Annotated[Grid[float] | None, "仓位上限 (0,1]；null=不限（只在回测侧生效）"] = None
    hold_buffer: Annotated[Grid[float] | None,
                           "排名缓冲带倍数（≥1.0；1.0=关闭=每期重选前 N）。已持仓在 "
                           "前 ceil(buffer×n_holdings) 名内就不卖，用来压「换名单」的换手；"
                           "**只在回测侧生效**，线上 predict 未实现（会打印告警）"] = None
    stop_loss: Annotated[StopLossSpec | None, "个股止损（只回测执行；null=不启用）"] = None
    select: Annotated[SelectSpec | None, "定稿规则（⑧ 按它挑一行交付）；null=用代码缺省"] = None
    para: Annotated[ParaSpec, "方法专属字段（随 method 变化；公共字段不要写进这里）"] = field(
        default_factory=ParaSpec)

    _CONVERTERS: ClassVar[Mapping[str, Any]] = {
        "stop_loss": convert_nested(StopLossSpec),
        "select": convert_nested(SelectSpec),
        "para": _convert_block(ParaSpec),
    }





@dataclass(frozen=True)
class BacktestSpec(SpecBlock):
    """⑦ `backtest`：**执行口径**（成本 / 基准 / 杠杆 / 调仓带）。

    切分相关字段（`split_ratio` / `split`）已于 2026-11-07 整体迁到 `validation` 块——
    本块只描述「怎么成交与记账」，不再描述「用哪段数据」。
    """

    cost: Annotated[str | float | list | None, "单边成本（如 \"0.2%\" / 0.002）；写数组=成本敏感网格"] = None
    benchmark_pool: Annotated[list[str] | str | None,
                              "对照组：pool / smallFreeCapLiq / smallFreeCapLiqEtf / hs300 / zz500 / zz1000 / zz2000（可多选）"] = None
    primary_benchmark: Annotated[str | None,
                                 "主要比较基准（超额收益的分母）：不写 = 按市场缺省"
                                 "（A股 smallFreeCapLiqEtf / 美股 SP500）；会与 benchmark_pool 取并集"] = None
    position_mode: Annotated[str | None, "回测执行口径：rebalance（真实调仓）/ scale_returns（旧口径）"] = None
    empty_target: Annotated[str | None,
                            "空目标语义：目标权重全 0 时 noop（保持持仓，缺省）/ liquidate（全部平仓）；"
                            "只在 position_mode=rebalance 下有效"] = None
    fill_at: Annotated[str | None,
                       "成交时点：next_open（缺省，信号次日开盘）/ same_close（信号日当天收盘，"
                       "MOC 假设、禁实盘）/ breakout_close（次日收盘）/ intraday（次日盘中触发价）；"
                       "它同时决定执行日偏移与成交价，换它等于换记账口径"] = None
    timing_bench: Annotated[Grid[str] | None,
                            "择时信号绑定的周期载体：hs300 / zz500 / zz1000 / zz2000（是信号输入，不是对照组）"] = None
    us_cost: Annotated[dict | None,
                       "美股按笔成本模型：{broker: futu, slippage_bps: 2.0}（只对 market=us 生效）"] = None
    account_size: Annotated[float | None,
                            "账户规模（美元）：决定单笔金额 = account_size / n_holdings"] = None
    # `margin_rate` 于 2026-11-13 注销：融资年化利率是固定常量，真身
    # `config/validation/backtest/engine.yaml::leverage.margin_rate`（按市场分档 cn / us）。
    stop_fill: Annotated[str | None,
                         "止损成交时刻：next_open（次日开盘）/ intraday（盘中触及止损线）"] = None
    allow_leverage: Annotated[bool | None, "是否允许总仓位 >100%（false 时 max_leverage 不生效）"] = None
    # `no_trade_band` 于 2026-11-13 注销：不交易带是固定常量（0 = 关闭），真身
    # `config/validation/backtest/engine.yaml::leverage.no_trade_band`。
    # `max_leverage` 同样只在 config（`leverage.max_leverage`）——三者都不在实验配置里。





@dataclass(frozen=True)
class ReportSpec(SpecBlock):
    """⑧ `report`：交付物口径（报告恒定生成，无开关）。"""

    title: Annotated[str | None, "报告标题（唯一决定文件名）"] = None
    strategy_id: Annotated[str | None, "predict.yaml 的交付物 id（缺省由池 slug 派生）"] = None


# --------------------------------------------------------------------------- #
# 二、`TrainSpec`：一份 `train.yaml` 的全部输入（6 个顶层块对象）
# --------------------------------------------------------------------------- #
@dataclass
class TrainSpec:
    """单份 `train.yaml` 的完整参数契约（**配置侧唯一类**，6 个顶层块）。

    顶层块名 = 步骤名去掉 `sN_` 前缀；顺序即执行顺序：

    | 字段 | 步骤 | 内容 |
    |---|---|---|
    | `stock_candidates` | ① | 候选池定义（板块并集 × 剔 ST/次新 × 门槛条件） |
    | `strategy_equity_selection` | ②~⑦ | **策略**：公共字段 + `para`（方法专属字段）+ 止损/定稿规则 |
    | `strategy_timings` | 择时研究 | 档位列表 `items`（1 档=单跑，多档=滚动样本外选档） |
    | `backtest` | ⑦ | 成本/基准/杠杆/成交口径 |
    | `validation` | ⑦ | 折几何与各折测试窗年份 |
    | `report` | ⑧ | 报告标题与交付物 id |

    **`method`** 决定 `para` 允许的键（`earnings_trend` / `multifactor` / `benchmark`）；
    方法专属字段一律写在 `para` 下（多因子是
    `para.{preprocess,single_filter,group_filter,composite}`）；择时档位是顶层
    `strategy_timings.items`。字段边界真身 `common/util/strategy_method.py`，
    择时块真身 `timings/block.py`。

    每个块都是 `@dataclass(frozen=True)`（继承 `common.util.spec_base.SpecBlock`）：字段即属性
    （`spec.strategy_equity_selection.para.composite.weight_schema`），同时保留
    `cfg.get("weight_schema")` 的 dict 读取方式。

    **不要**把线上交付物放进本类：`predict.yaml` 由最后几步回测定稿产出，结构见
    `equity_selection/multifactor/config/strategy_schema.py::StrategySpec`。
    """

    name: Annotated[str, "实验名（缺省结果目录 <results>/<name>；不参与计算）"]
    out_dir: Annotated[str, "结果目录（YAML 的 out）；空=由 name 派生"] = ""
    stock_candidates: StockCandidatesSpec = field(default_factory=StockCandidatesSpec)   # ①
    strategy_equity_selection: StrategyEquitySelectionSpec = field(                       # ②~⑦
        default_factory=StrategyEquitySelectionSpec)
    strategy_timings: StrategyTimingsSpec = field(default_factory=StrategyTimingsSpec)   # 择时研究
    backtest: BacktestSpec = field(default_factory=BacktestSpec)                         # ⑦
    validation: ValidationSpec = field(default_factory=ValidationSpec)                  # ⑦ 划分
    report: ReportSpec = field(default_factory=ReportSpec)                               # ⑧

    #: 6 个**顶层**块名（= YAML 顶层块名 = `run_backtest(cfg=...)` 的键）
    BLOCKS: ClassVar[Tuple[str, ...]] = (
        "stock_candidates", "strategy_equity_selection", "strategy_timings",
        "backtest", "validation", "report",
    )
    #: 顶层两键（对应 YAML 的 `name` / `out`；`out_dir` 是 `out` 的同义字段名）
    TOP_FIELDS: ClassVar[Tuple[str, ...]] = ("name", "out_dir")

    #: 候选池解析结果的缓存（由 loader 通过 `hooks.parse_pool` 解析一次后写入）。
    #: 下划线前缀 → 不进 `field_names()`（模板字段双向校验只看 YAML 字段）。
    _candidates: Any = field(default=None, repr=False, compare=False)
    #: 共享输入缓存（`prepare_inputs()` 装配一次，多档候选复用；**不是 YAML 键**）
    _inputs: Any = field(default=None, repr=False, compare=False)
    #: 配置文件路径（loader 写入；运行期事实，**不是 YAML 键**）
    _yaml_path: str = field(default="", repr=False, compare=False)

    @classmethod
    def field_names(cls) -> Tuple[str, ...]:
        """本类声明的字段名（`name` / `out_dir` + 6 个顶层块，按声明顺序）。

        与 `SpecBlock.field_names()` 同形，供 `scripts/check_train_template.py`
        的 `@top` 块校验与 `--print-schema` 反射使用。
        下划线开头的私有缓存字段（`_candidates`）不算 YAML 字段，一律排除。
        """
        from dataclasses import fields as _fields
        return tuple(field_item.name for field_item in _fields(cls) if not field_item.name.startswith("_"))

    #: 块名 → 块类（`from_dict` 的唯一分派表；para 子块由 StrategyEquitySelectionSpec 递归解析）
    BLOCK_CLASSES: ClassVar[Mapping[str, type]] = {
        "stock_candidates": StockCandidatesSpec,
        "strategy_equity_selection": StrategyEquitySelectionSpec,
        "strategy_timings": StrategyTimingsSpec,
        "backtest": BacktestSpec,
        "validation": ValidationSpec,
        "report": ReportSpec,
    }

    @classmethod
    def from_dict(cls, blocks: Mapping[str, Any] | None, name: str = "",
                  out_dir: str = "") -> "TrainSpec":
        """已校验的 6 块 dict → `TrainSpec`（**唯一的 dict→对象转换点**）。

        调用方是 `config/train_loader.py::load_train_spec`：字段名/取值/网格语义
        已在 `grid_spec.expand_block` 校验过，这里只做「块 dict → 块对象」。
        未写的块用空块（所有字段缺省、`_present` 为空），因此 `"preprocess" in block` 仍为 False。
        方法专属块（`strategy_equity_selection.para.*`）在其 `para` 字段里递归解析。
        """
        raw = dict(blocks or {})
        kwargs = {}
        for block in cls.BLOCKS:
            block_cls = cls.BLOCK_CLASSES[block]
            kwargs[block] = block_cls.from_mapping(raw.get(block) or {})
        return cls(name=str(name or ""), out_dir=str(out_dir or ""), **kwargs)

    def blocks_dict(self) -> dict:
        """6 键字典 `{顶层块名: 块 dict}`（`run_backtest(cfg=...)` / `tuning.from_train_spec` 的入参形状）。

        返回的是**源数据里写了的键**（不补缺省）。形状**只有一种**：
        `strategy_equity_selection` 内嵌 `para`
        （`cfg["strategy_equity_selection"]["para"]["single_filter"]`），
        不提供扁平视图——同一事实两种读法必然分叉。
        """
        return {block: getattr(self, block).to_dict() for block in self.BLOCKS}

    def param_blocks(self, domain: str = "stock_selection") -> dict:
        """该域参与「参数网格判定」的块：`{完整块路径: 块参数 dict}`。

        `stock_selection` = 方法专属四块 `strategy_equity_selection.para.{preprocess,single_filter,
        group_filter,composite}`（只收源数据里写了的块，不补缺省）。键用**完整块路径**，
        因为判定侧的 `expand_block(block_cfg, block)` 要按它查字段注册表——用短名会查不到、
        整条精确判定退化成兜底。

        判定本身不在这里做——`validation.tuning.grid_detect` 只吃 dict，因此「哪些块参与判定」
        由本方法给、「是不是网格」由评估域回答，双向都不需要谁去摸对方的私有属性。

        其它域（`timing` 等）没有网格判定的消费者，直接报错而不返回空 dict：
        空 dict 会被判成「一组参数」，那是静默的错答案。
        """
        key = str(domain or "").strip().lower()
        if key != "stock_selection":
            raise ConfigError(
                f"[TrainSpec] param_blocks 只支持 stock_selection，得到 {domain!r}")
        para = (self.blocks_dict().get("strategy_equity_selection") or {}).get("para") or {}
        prefix = "strategy_equity_selection.para."
        names = ("preprocess", "single_filter", "group_filter", "composite")
        return {f"{prefix}{name}": dict(para[name]) for name in names
                if isinstance(para.get(name), Mapping)}

    def to_dict(self) -> dict:
        """整份配置的普通 dict 快照（含 name / out）；**不补缺省**。"""
        return {"name": self.name, "out_dir": self.out_dir, **self.blocks_dict()}

    def strategy_runtime_cfg(self) -> dict:
        """回测/调参消费的 `strategy` **兼容视图**（2026-11-11）。

        `strategy_timings.items` 已独立成顶层块，但回测/报告/tuning 的历史读法都是
        `strategy_cfg.get("timings")`。这里把择时列表**回填**进策略块视图，
        让消费方不必各自拼两条路径：

            {"method": ..., "n_holdings": ..., "stop_loss": {...}, "para": {...},
             "timings": [...],   # ← 来自 strategy_timings.items
             "select": {...}}

        只读视图，不回写配置；YAML 里仍是两个顶层块。
        """
        strategy_cfg = dict(self.strategy_equity_selection.to_dict())
        items = self.strategy_timings.to_dict().get("items")
        strategy_cfg["timings"] = items
        return strategy_cfg

    # ------------------------------------------------------------------ #
    # 派生只读视图（2026-11-12：三条线共用一份 spec 后，财报线存量读法用）
    # ------------------------------------------------------------------ #
    #: `_DERIVED` 里的键**不是** YAML 块，只是从块内容派生的只读视图
    DERIVED: ClassVar[Tuple[str, ...]] = ("market", "candidates", "strategy")

    def prepare_inputs(self, yaml_path: str = "", out: Any = None) -> Any:
        """装配本次运行的**共享输入**（`TrainInputs`）：多档候选复用一次，禁止在候选循环里重算。

        输入：`yaml_path` = 实验配置路径（缺省读 `self.yaml_path`）；`out` = 结果目录覆盖（缺省 `self.out_dir`）。
        输出：`TrainInputs`（缓存在 `self._inputs`，供 `inputs` 属性取）。
        禁止：每次调用重新读盘（同一份配置只装配一次）。
        """
        from common.error.errors import ConfigError

        path = str(yaml_path or self._yaml_path or "")
        if not path:
            raise ConfigError(
                "[TrainSpec] prepare_inputs 需要 yaml_path（配置路径）；"
                "或由调用方直接把 inputs 注入策略 params")
        if self._inputs is not None:
            return self._inputs
        raise ConfigError(
            "[TrainSpec] 本仓库只有 earnings_trend / index 两条线，没有 multifactor 的 inputs 阶段")

    @property
    def yaml_path(self) -> str:
        """配置文件路径（loader 写入；`prepare_inputs()` 缺省用它）。"""
        return self._yaml_path

    @yaml_path.setter
    def yaml_path(self, value: str) -> None:
        self._yaml_path = str(value or "")

    @property
    def inputs(self) -> Any:
        """共享输入缓存（`prepare_inputs()` 之后非空；未装配返回 `None`）。"""
        return self._inputs

    @property
    def candidates(self) -> Any:
        """候选池的解析结果（`hooks.parse_pool` 的返回值；loader 解析一次后缓存）。

        多因子 = `PoolSpec`（含 A 股默认池注入），财报/大盘 = `CandidatesSpec`
        （通用字段解析，无注入）。**不是** YAML 键，YAML 里仍写 `stock_candidates`。
        """
        return self._candidates

    @candidates.setter
    def candidates(self, value: Any) -> None:
        self._candidates = value

    @property
    def market(self) -> str:
        """池所属市场（`cn` / `us` / `hk`）：候选池解析结果优先，退回 YAML 的显式值。

        `market` 自 2026-11-11 起**不是**顶层 YAML 键（写在 `stock_candidates.market`），
        这里只是派生视图（`stock_candidates.market` 是唯一真身）。
        """
        cand = self._candidates
        derived = str(getattr(cand, "market", "") or "") if cand is not None else ""
        if derived:
            return derived
        explicit = str(self.stock_candidates.market or "").strip().lower()
        boards = tuple(self.stock_candidates.boards or ())
        if not boards:
            return explicit
        from data.contract.board import market_of_boards

        # 候选池未解析（手工构造的 spec）时按板块反查，避免静默返回空市场
        try:
            return market_of_boards(boards, explicit or None)
        except SystemExit:
            return explicit

    # ------------------------------------------------------------------ #
    # 只读映射视图（与 SpecBlock 的 dict 读取兼容同一风格）
    # ------------------------------------------------------------------ #
    def _view_keys(self) -> Tuple[str, ...]:
        return self.TOP_FIELDS + self.BLOCKS + self.DERIVED

    def __getitem__(self, key: str) -> Any:
        # 块键返回**plain dict**（`to_dict()` 递归转普通结构）：财报线的存量读法是
        # `spec["backtest"].get("cost")` / `isinstance(..., dict)` 这类 dict 世界写法，
        # 返回块对象会让 `isinstance` 判定失效（静默丢字段）。属性读法直接取块对象
        # （`spec.backtest.cost`），两条路各自完整、不混用。
        if key in self.BLOCKS:
            return getattr(self, key).to_dict()
        if key == "name":
            return self.name
        if key in ("out", "out_dir"):
            return self.out_dir
        if key == "strategy":
            return self.strategy_equity_selection.to_dict()
        if key in self.DERIVED:
            return getattr(self, key)
        raise KeyError(
            f"{key!r} 不是 train.yaml 配置键；顶层只有 name / out + {list(self.BLOCKS)}"
            f"（`market` / `candidates` / `strategy` 是从块内容派生的只读视图）")

    def get(self, key: str, default: Any=None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: Any) -> bool:
        return key in self._view_keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self._view_keys())

    def __len__(self) -> int:
        return len(self._view_keys())

    def keys(self) -> Any:
        return self._view_keys()

    def items(self) -> Any:
        return [(k, self[k]) for k in self._view_keys()]

    # ------------------------------------------------------------------ #
    # 解析即分派（策略对象与管理器只在这里造；入口与评估域不认识具体策略类）
    # ------------------------------------------------------------------ #
    def resolve_strategy(self, domain: str = "stock_selection", params: Any = None,
                         folder: Any = None) -> Any:
        """按 `domain` 与 `method` 造出**一个**策略对象（一组参数）。

        参数
        ----
        domain
            `stock_selection`（选股）或 `timing`（择时档位）。
        params
            该组策略参数；缺省时按配置块派生（见 `_params_of`）。
        folder
            实验目录，策略落盘与报告都基于它。

        返回
        ----
        `Strategy` 实例（选股或择时）。

        异常
        ----
        ConfigError
            `method` 未落地，或 `strategy_timings` 没有解析出档位时直接报错。
        """
        kind = str(domain or "stock_selection").strip().lower()
        if kind in ("timing", "timings"):
            timings = self.strategy_timings or None
            if timings is None:
                raise ConfigError("[TrainSpec] 配置缺 strategy_timings 块")
            resolved = timings.resolve(folder=folder)
            if not resolved:
                raise ConfigError("[TrainSpec] strategy_timings 没有解析出任何档位")
            return resolved[0]

        method = self._method()
        if params is None:
            params = self._params_of(method)
        if method == "earnings_trend":
            from equity_selection.earnings_event.earnings_event import EarningsStrategy

            return EarningsStrategy(config=self, params=dict(params or {}), folder=folder)
        if method == "index":
            from equity_selection.index.index import IndexStrategy

            return IndexStrategy(config=self, params=dict(params or {}), folder=folder)
        raise ConfigError(
            f"[TrainSpec] 未知 method={method!r}；已落地：earnings_trend / index")

    def resolve_manager(self, domain: str = "stock_selection", folder: Any = None) -> Any:
        """按 `domain` 造出多组参数的管理器（`train` 只展开候选，不拟合、不定稿）。

        参数
        ----
        domain
            目前只支持 `stock_selection`。
        folder
            实验目录。

        返回
        ----
        `StrategyManager` 实例。

        异常
        ----
        ConfigError
            给「没有候选空间」的线（如 `index`）造管理器时直接报错。
        """
        kind = str(domain or "stock_selection").strip().lower()
        if kind != "stock_selection":
            raise ConfigError(f"[TrainSpec] domain={domain!r} 暂不支持（已落地：stock_selection）")
        method = self._method()
        if method == "earnings_trend":
            from equity_selection.earnings_event.earnings_event import EarningsManager

            return EarningsManager(config=self, folder=folder)
        if method == "index":
            raise ConfigError(
                "[TrainSpec] method=index 没有候选空间（它就是「持有一条基准」），不应有管理器")
        raise ConfigError(
            f"[TrainSpec] 未知 method={method!r} 的管理器；已落地：multifactor / earnings_trend")

    def _params_of(self, method: str) -> dict:
        """单组路径的缺省参数：从配置块派生（调用方显式给 `params` 时不会走到这里）。

        参数
        ----
        method
            `multifactor` / `earnings_trend` / `index`。

        返回
        ----
        传给策略构造函数的参数字典。
        """
        block = getattr(self, "strategy_equity_selection", None)
        para = getattr(block, "para", None)
        if method == "multifactor":
            # `n_holdings` 的类型是 `Grid[int] = int | list[int]`（网格训练时写列表）。
            # 这里取**第一个值**当 `top_n`：`MultifactorStrategy` 只要一个标量持仓数，
            # 网格维度由 s6 的候选空间展开（`config_dict.top_ns`）另行处理。
            # 2026-11-21 修：旧写法直接 `getattr(...) or 10` 会把 `[10]` 原样传下去，
            # 随后 `multifactor.py` 的 `int(self._params.get("top_n"))` 抛
            # `TypeError: int() argument must be ... not 'list'` —— 即
            # **`train.py` 全链路对任何 `n_holdings` 写列表的配置都不可用**。
            _holdings = getattr(block, "n_holdings", None)
            # 递归取到标量：`Grid[int]` 可能是 `[10]`、`(10,)`，异常输入 `[[10]]` 也不许崩。
            while isinstance(_holdings, (list, tuple)):
                _holdings = _holdings[0] if _holdings else None
            if _holdings is not None and not isinstance(_holdings, (int, float, str)):
                _holdings = None
            params: dict[str, Any] = {"top_n": _holdings or 10}
            preprocess = getattr(para, "preprocess", None)
            if preprocess is not None:
                params["preprocess"] = dict(preprocess) if hasattr(preprocess, "keys") else {}
            if self._yaml_path:
                try:
                    params["inputs"] = self.prepare_inputs()
                except Exception:                    # noqa: BLE001 配置侧未就绪时留给构造期报错
                    pass
            return params
        if method == "earnings_trend":
            return {"events": getattr(para, "events", None),
                    "rank": getattr(para, "rank", None),
                    "confirm": getattr(para, "confirm", None)}
        if method == "index":
            # 2026-11-18：指数标识的唯一真身在顶层 `stock_candidates.collection`
            cand = dict(getattr(self, "stock_candidates", {}) or {})
            return {"key": str(cand.get("collection") or "") or None}
        return {}

    def _method(self) -> str:
        """配置里的策略方法名（`strategy_equity_selection.method`，小写）。"""
        block = getattr(self, "strategy_equity_selection", None)
        return str(getattr(block, "method", "") or "").strip().lower()

    def __str__(self) -> str:
        """一行可读摘要：实验名 · method · 六块是否齐备。"""
        name = str(self.name or "—")
        missing = [block for block in self.BLOCKS if getattr(self, block, None) is None]
        return (f"TrainSpec · {name} · method={self._method()}"
                f" · 块 {len(self.BLOCKS) - len(missing)}/{len(self.BLOCKS)}"
                + (f"（缺 {'、'.join(missing)}）" if missing else ""))



#: 块路径 → 块类（键 = `grid_spec.blocks()` 的块路径，含 `@top` 与各子块）
#: `scripts/check_train_template.py` 的字段双向校验与 `--print-schema` 的唯一索引。
#: 2026-11-11：`strategy` → `strategy_equity_selection`，方法专属字段收进 `para`，
#: 择时档位独立成顶层 `strategy_timings.items`。
TRAIN_BLOCK_SPECS: Mapping[str, type] = {
    "@top": TrainSpec,
    "stock_candidates": StockCandidatesSpec,
    "strategy_equity_selection": StrategyEquitySelectionSpec,
    # 方法专属字段容器（内容随 method 变化；边界真身 common/util/strategy_method.py）
    "strategy_equity_selection.para": ParaSpec,
    "strategy_equity_selection.para.events": EventsSpec,
    "strategy_equity_selection.para.events.pub_type_policy": PubTypePolicySpec,
    "strategy_equity_selection.para.rank": RankSpec,
    "strategy_equity_selection.para.confirm": ConfirmSpec,
    "strategy_equity_selection.para.confirm.trend": ConfirmTrendSpec,
    "strategy_equity_selection.para.cash": CashSpec,
    "strategy_equity_selection.para.pyramid": PyramidSpec,
    # 预处理生效值快照（2026-11-11）：交付物写回，键集与根 config 的 preprocess 相同。
    "strategy_equity_selection.stop_loss": StopLossSpec,
    "strategy_equity_selection.select": SelectSpec,
    "strategy_timings": StrategyTimingsSpec,
    "strategy_timings.items": TimingItemSpec,
    "backtest": BacktestSpec,
    "backtest.us_cost": UsCostSpec,
    "validation": ValidationSpec,
    "validation.split": SplitSpec,
    "report": ReportSpec,
}


# --------------------------------------------------------------------------- #
# 三、对外符号（池定义 `PoolSpec` 的真身在 `equity_candidates/pool_spec.py`）
# --------------------------------------------------------------------------- #
# 本包不得 import 多因子阈值：阈值真身在各线 `strategy_config.py` 与根 `config/`。
__all__ = [
    "TrainSpec", "TRAIN_BLOCK_SPECS", "PoolSpec",
    "StockCandidatesSpec", "BacktestSpec", "ReportSpec",
    "PoolFilterSpec", "TimingItemSpec",
    "StopLossSpec", "SelectSpec", "UsCostSpec",
    "SplitSpec", "ValidationSpec",
    "EventsSpec", "PubTypePolicySpec", "RankSpec", "ConfirmSpec", "ConfirmTrendSpec",
    "CashSpec", "PyramidSpec", "IndexParaSpec", "ParaSpec",
    "StrategyEquitySelectionSpec", "StrategyTimingsSpec", "UsCostSpec",
]
