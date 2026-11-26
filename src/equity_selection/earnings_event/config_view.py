# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.config_view：财报线的**配置视图**（缺省 + 方法校验 + 文本派生）。

**配置解析本身已经上提到公共包**（2026-11-12）：读 YAML / 旧写法护栏 / 字段可调性 /
择时档位 / 候选池解析全部走 `equity_selection.config.train_loader.load_train_spec`，
三条策略线共用同一份 `TrainSpec`。本模块只保留**财报线专属**的三件事：

1. **缺省树** `DEFAULTS`（配置策略数据，不是机制）：只给「块结构 + 枚举/开关」类缺省，
   通过 `MethodHooks.defaults` 交给公共 loader 深合并。**信号数值不给缺省**（2026-11-13 起）：
   `n_holdings` / `confirm.ma_window` / `confirm.observe_window` / `stop_loss.pct` /
   `stop_fixed_pct` / `margin_rate` / `beta` 的真身分别是实验 `train.yaml` 与根 `config/`，
   缺键在装配期报错（见 `signals.resolve_params()` / `validate()`）；
2. **方法级语义校验** `validate()`：市场 × 事件源、确认口径、止损、成本（美股按笔 / A 股扁平）、
   折几何、择时因子可用性——这些依赖数据可用性，只能在装配阶段做；
3. **文本派生** `mechanism_text()` / `timing_text()` / `pool_text()` / `describe()`：
   从可执行参数生成中文摘要（写进 `metrics.json` 与报告首段），**不读任何散文字段**。

**配置与多因子流程完全同构**（`experiment/keep/train_template/equity_selection/`）：

    name / out                             ← 只有这两个顶层键
    stock_candidates                       ← 候选股：market + boards 短名 + filters + topk（两支线同一块）
    strategy_equity_selection              ← 策略本身（`method: earnings_trend`）
      para:
        events / rank / confirm            ← 事件触发 + 同日排序 + 价格确认
        cash                               ← **选股阶段**的空闲资金去向（≠ 择时给出的总仓位）
      rebalance_frequency / n_holdings / holding_weight / pyramid / stop_loss
    strategy_timings                       ← 择时档位（独立顶层块）
    backtest                               ← 怎么度量：成本 + 基准
    validation / report                    ← 折几何 / 报告

选股块的读法只有一个入口：`selection_spec(spec)`。

候选股只写「市场 + 板块短名（main/gem/…/all）」，截断用 `topk`（按 **t-1 总市值**取前 K，逐日重算）；
字段解析与池构建的唯一实现在 `src/equity_candidates/`（与多因子共用）。
板块口径真身是 `data.contract.board`（短名 + `all`）；板块池 IO 真身是 `equity_candidates.resolve.load_base`。

**本模块的两条纪律**

1. **块间一致性机器校验**：均线周期只在 `strategy_equity_selection.para.confirm.ma_window` 一处声明（止损复用它）；
   `timings[].signal` / `timings[].bench` 与 `market` 白名单；`benchmark_pool` / `para.cash.park_in`
   只认基准注册表里的 key。
2. **机制说明不设配置字段**：`mechanism_text()` 从可执行参数生成中文摘要，因此永远不会与参数漂移。
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple
import datetime as _dt

from common.util import strategy_method
from data.contract import board as board_mod       # 板块口径真身（报错文案用）
from equity_candidates import EquityCandidates     # 候选股字段解析的唯一真身（与多因子共用）
from equity_selection.config.hooks import MethodHooks
from equity_selection.config.train_loader import (      # 公共 loader（三条线共用，2026-11-12）
    apply_overrides, load_train_spec, normalize_config,
)
from equity_selection.config.config_contract import TrainSpec
from timings import FACTOR_NAMES, FACTOR_REGISTRY   # 中立层：择时因子名与市场可用性（唯一真身）
from timings import SIGNAL_REGISTRY as TIMING_SIGNAL_REGISTRY   # 择时信号名（唯一真身）

#: 方法专属块（`strategy_equity_selection.para`）的合法子块——**真身是字段边界表**
#: （`common/util/strategy_method.py::METHOD_PARA_KEYS`），本支线不再手抄第二份：
#: events（事件源）/ rank（同日争槽排序）/ confirm（价格确认）/ cash（选股阶段空闲资金去向）
#: / pyramid（金字塔加仓）/ vol_target（目标波动）。后两个在 2026-11-11 已随 `para` 迁入。
SELECTION_KEYS = tuple(strategy_method.METHOD_PARA_KEYS["earnings_trend"])

MARKETS = ("us", "a_share")            # us = 美股财报日历；a_share = 定期报告公告日
REBALANCE_FREQ = ("event", "daily", "weekly", "biweekly", "monthly")
HOLDING_WEIGHTS = ("equal", "vol_inverse")   # inverse_market_cap 需历史市值，美股只有当前快照 → 拒绝
CONFIRM_RULES = ("close_above_ma", "cross_above_ma", "golden_cross", "gap_golden_cross")
CONFIRM_SIGNAL_MODES = ("ma_break", "trend")   # 买卖判定依据：均线穿透 / 趋势因子确认
STOP_MODES = ("ma_break", "fixed_pct", "ma_break_or_fixed")
FILL_AT = ("next_open", "breakout_close", "intraday")   # 成交时刻：次日开盘 / 突破日收盘 / 盘中触发价
PUB_TYPE_STARTS = ("same_day", "next_day")

# 财报公布时段筛选：all = 不筛；after = 只做盘后（次日才能反应，与观察起点一致）
#                  before = 只做盘前；after_unknown = 排除盘前（after + unknown）
PUB_G_FILTERS = ("all", "after", "before", "after_unknown")

# 择时信号名：**真身 = 中立层 `timings.SIGNAL_REGISTRY`**（2026-11-05 起不再手抄，杜绝漂移）。
# 2026-11-04 择时重构后只剩 `composite`（多因子 → 滚动分位 → 加权 → sigmoid → 分档 → 仓位）；
# 旧的 `factor`（单因子）与 `dual_ma` / `macro_liquidity` / `drawdown` / `vol_target` 全部已删除。
# **市场差异下沉到因子级**：哪个因子在哪个市场可用，真身在中立层
# `src/timings/factors/` 各类别文件的 `@register(markets=...)`（如 macro_score 依赖 A 股宏观 → 仅 cn）。
TIMING_SIGNALS = tuple(TIMING_SIGNAL_REGISTRY)

#: 财报支线的择时对象 = **策略自己的池内等权净值**（`run.py::timing_series` 注入
#: `TimingContext(bench_close=净值, nav=净值)`）→ 只有 `close` 与 `nav` 两类依赖可满足。
#: 依赖 high/low/vol 的因子（`range_pos` / `atr` / `kdj` …）会在 `TimingContext.col()` 当场报错，
#: 因此这里在**配置校验阶段**就拦下，并给出「该市场 + 该对象」真正可用的因子清单。
TIMING_OBJECT_NEEDS = ("close", "nav")

# 本支线的 market 名 → 数据层市场名（`a_share` 在数据层/板块表里就是 `cn`）
_FACTOR_MARKET = {"us": "us", "a_share": "cn", "cn": "cn"}

# --------------------------------------------------------------------------- #
# WFO 选参（2026-11-05）：只学**择时**参数，策略本体（含 observe_window=20）不动
# --------------------------------------------------------------------------- #
#: 选优口径（≡ train.yaml 的 `strategy.select`）：`rank_by` 决定训练窗内挑哪一档，
#: `tie_break` 依次比较（前项平手才看后项）。真身 `validation.tuning.rank_rule.parse_rank_rule()`。
SELECT_RANKS = ("sharpe", "calmar", "annual_return", "total_return")
SELECT_KEYS = ("rank_by", "tie_break")

#: 折几何字段（≡ 配置的 `validation.split`；真身 `validation.wfo.window_spec.FoldSpec.from_mapping`）
#: 2026-11-23 起为**两段**（train + eval），折月唯一来源 = `validation.fold_stride_months`；
#: 评估段角色 = `validation.eval_role`（`valid` / `test`）。
SPLIT_KEYS = ("train_months", "eval_months", "start_month", "end_month")

#: 择时网格硬上限：WFO 逐折逐档评估，超过这个数就不是「小网格」了（开跑前报错，不静默截断）
MAX_TIMING_VARIANTS = 60

# 市场 → 事件源（`strategy_equity_selection.para.events.source`），用于「配置写成 us 却跑 A 股」这类错配的快速失败
EVENT_SOURCES = {
    "us": ("earnings_us",),
    "a_share": ("earnings_cn", "earnings_a_share"),
}


def usable_timing_factors(market: Any="us") -> Any:
    """该市场 + 本支线择时对象（只有 close/nav）下**真正可用**的因子名。

    报错文案与文档共用这一处（不写死名单：因子库加了新的 close 类因子会自动出现在这里）。
    """
    return [n for n, factor_spec in FACTOR_REGISTRY.items()
            if str(market) in factor_spec.markets
            and all(need_item in TIMING_OBJECT_NEEDS for need_item in factor_spec.needs)]

DEFAULTS = {
    "name": "us_earnings_breakout",
    "out": None,
    # 划分与折几何（2026-11-16：单位改为自然月，折数只由步长派生，不再有折月清单）
    "validation": {"fold_stride_months": 12, "eval_role": "test",
                   "split": {"train_months": 36, "eval_months": 6}},
    # 候选股（2026-11-11 起与多因子 train.yaml 同构；`pool.primitives` 已删除）
    # 候选股：字段解析与校验的**唯一真身**是 `equity_candidates.parse.candidate_fields`（与多因子共用同一套），
    # 这里只留「缺省值」，由公共 loader 的深合并补齐；合法键清单不再抄第二份。
    "stock_candidates": {
        "market": "us",        # 必填：us / a_share（一个池只能属于一个市场）
        "boards": ["all"],     # 市场内板块短名；all = 本市场全部板块（美股写 all，不写 nyse/nasdaq）
        "topk": None,          # 按 t-1 总市值降序取前 K（逐日重算）；None = 不截断
        "filters": [],         # 范围条件（AND，带单位，t-1）；本支线缺省无门槛
        "exclude_st": True,    # 剔 ST（只对 A 股板块生效）
        "exclude_new_days": None,   # 三市场都支持：cn 交易日 / us-hk 自然日（缺省不剔）
        "label": None,
        "start": "20100101",
        "end": "now",
    },
    # 策略块（2026-11-11：`strategy` → `strategy_equity_selection`；方法专属字段收进 `para`）
    "strategy_equity_selection": {
        "method": "earnings_trend",
        # ---- 公共字段（三种方法同名同义）----
        "rebalance_frequency": "event", "holding_weight": "equal",
        # WFO 选优口径（≡ train.yaml 的 strategy_equity_selection.select）；单跑路径不使用
        "select": {"rank_by": "sharpe", "tie_break": ["calmar", "annual_return"]},
        # 止损只给开关/口径缺省；`pct` / `fixed_pct` 数值真身 = 实验 train.yaml
        "stop_loss": {"enabled": True, "mode": "ma_break"},
        # ---- 方法专属字段（earnings_trend）----
        "para": {
            "events": {"source": "earnings_us", "anchor": "earn_date",
                       "pub_type_policy": {"before": "same_day", "after": "next_day",
                                           "unknown": "next_day"}},
            "rank": {"by": "none"},     # 同日多信号争槽位的排序：none/aog/slope/ma_premium
            "confirm": {"rule": "close_above_ma", "ma_fast": 10, "vol_ratio_min": 0.0,
                        "signal_mode": "ma_break",
                        "trend": {"adx_min": 25.0, "slope_ma": 20,
                                  "slope_lookback": 10,
                                  "require_close_above_ma": False,
                                  "momentum_days": 0, "near_high_days": 0,
                                  "near_high_max": 0.10, "long_ma": 0}},
            # **选股阶段**的空闲资金去向（个股没占满的那部分钱停在哪）：
            #   none = 现金 0 收益；或官方指数 key（美股 spx）= 停泊在该指数日线收益上。
            #   与择时给出的总仓位是两个独立概念（择时管「总共几成仓」，cash 管「空出来的钱去哪」）。
            "cash": {"park_in": "none", "cost_on_switch": True},
            "pyramid": {"enabled": False, "steps": 2, "step_days": 10,
                        "step_weight": 0.5},
            "vol_target": 0.0,        # >0 时按「目标年化波动 / 持仓加权波动」缩放仓位
        },
    },
    # 择时档位独立成顶层块（2026-11-11；schema 真身 timings/block.py）
    #   bench = null → 择时对象 = 策略自己池内等权净值（本支线缺省口径）
    #   bench = 官方指数 key（美股 spx）→ 择时信号改绑该指数日线收益（仅 close）
    "strategy_timings": {"items": [{"enabled": False, "signal": None,
                                    "params": {}, "bench": None}]},
    "backtest": {"cost": None,              # 扁平单边费率（**仅 A 股**；美股口径已下线）
                 "us_cost": None,           # 美股按笔：{broker(缺省 futu), slippage_bps, price_assumption}
                 "account_size": 10000.0,   # 账户规模（决定单笔金额 → 每笔最低佣金的影响）
                 "fill_at": "next_open",    # 入场成交时刻：next_open / breakout_close / intraday
                 "stop_fill": "next_open",  # 止损成交：next_open(收盘判定→次日开盘) / intraday(盘中触发)
                 # `margin_rate` 不在这里：真身 `config/validation/backtest/engine.yaml::leverage.margin_rate`
                 # （按市场分档，2026-11-13 起实验不可覆盖）
                 # 对照基准：2026-11-13 起可选值 = config 里的指数清单（按市场过滤），
                # `pool` 已下线；缺省空 = 只出策略净值、不出对照曲线
                "benchmark_pool": []},
    # 注：折几何（`validation.split`）不在这里给缺省——块归属已迁到 `validation`
    # （2026-11-07），`backtest.split` 是已下线字段（写进配置会被 grid_spec 报未知字段）。
    # `report.compare_with`（另一份运行的 metrics.json，对照表用）不给缺省：
    #   它不进 `grid_spec` 字段表（多因子线不消费），消费方按 `(... or {}).get("compare_with") or []`
    #   读，缺省效果与「不写」一致；写进缺省树会被字段可调性校验判为未知字段。
    "report": {"title": None},
}


# --------------------------------------------------------------------------- #
# 一、读取 + 归一（机制在公共包 `equity_selection/config/`，本线只给缺省树与池口径）
# --------------------------------------------------------------------------- #
def _parse_pool(pool_cfg: Any, where: Any, method: Any) -> Any:
    """候选股块 → `CandidatesSpec`（**不注入默认池**：财报缺 `filters` = 无门槛）。

    `default_start="20100101"` 是本线的历史缺省（与多因子的 20070104 不同：财报日历在
    2010 年前覆盖不全），因此必须显式传，不能吃公共解析器的缺省。
    """
    return EquityCandidates().parser.parse(pool_cfg, where=where, default_start="20100101")


def _hooks() -> MethodHooks:
    """财报线的公共 loader 适配包（延迟构造：`DEFAULTS` 定义在本文件后半段）。"""
    return MethodHooks(
        expect_method="earnings_trend",
        defaults=DEFAULTS,
        parse_pool=_parse_pool,
    )


def load_spec(path: Any, overrides: Any=None) -> TrainSpec:
    """读 YAML → `TrainSpec`（**未做块间一致性校验**，校验在 `validate()`）。

    读文件 / 字段可调性 / 择时档位 / 候选池解析全部在公共 loader
    （`equity_selection.config.train_loader.load_train_spec`），本线只注入
    「缺省树 + 方法锁定 + 池口径」（见 `_hooks()`）。
    """
    return load_train_spec(path, overrides=overrides, hooks=_hooks())


def normalize(raw: Any, path: Any="<spec>", overrides: Any=None) -> TrainSpec:
    """内存 dict → `TrainSpec`（**`load_spec` 的无 I/O 半边**，交付物校验走这条）。

    与训练配置同一份归一键：旧键/未知键/块内形状立即报错，缺省树在这里补齐
    （`market` / `candidates` / `strategy` 三个派生视图由 `TrainSpec` 提供）。
    """
    return normalize_config(apply_overrides(dict(raw), overrides), path, hooks=_hooks())


def selection_spec(spec: Any) -> Any:
    """选股逻辑块（`strategy_equity_selection.para`）——**选股配置的唯一读法**。

    内容：`events`（事件源 + 锚点 + 盘前盘后口径）/ `rank`（同日争槽排序）/
    `confirm`（价格确认口径）/ `cash`（选股阶段空闲资金去向）。
    顶层 `screen` 与 `strategy.cash` 已于 2026-11-11 删除（`load_spec` 硬报错），
    因此下游**不许**再自己拼路径，一律经本函数取（避免两处真身）。

    缺块时返回空映射（`validate` 会因缺 `events.source` / `confirm` 报错）。
    """
    return ((spec.get("strategy_equity_selection") or {}).get("para") or {})


def candidates_spec(spec: Any) -> Any:
    """取缓存的 `CandidatesSpec`（`load_spec` 已解析一次；缺失时按当前块重新解析）。"""
    cand = spec.get("candidates")
    if cand is None:
        cand = EquityCandidates().parser.parse(
            spec.get("stock_candidates") or {}, where="stock_candidates", default_start="20100101")
        spec.candidates = cand
    return cand


def boards_full(spec: Any) -> Any:
    """候选股块 → 该市场的**全局板块名**元组（`["main","gem"]` → `("cn_main","cn_gem")`）。

    板块短名 + `all`（= 本市场全部板块）的解析在 `equity_candidates.parse.candidate_fields`（口径真身
    `data.contract.board`），策略层不另写板块判定。
    """
    return tuple(candidates_spec(spec).boards)


def uses_all(spec: Any) -> Any:
    """配置里 `boards` 是否写了 `all`（= 本市场全部板块）。

    只用于**日志/报告措辞**（「全部板块」还是「指定板块」）；能否跳过「无成员板块」由
    `equity_candidates.resolve` 按清单自动判断（见 `_load_snapshot_base`），不再需要调用方传开关。
    """
    raw = (spec.get("stock_candidates") or {}).get("boards")
    items = [raw] if isinstance(raw, str) else list(raw or [])
    return any(str(need_item).strip().lower() == "all" for need_item in items)


# --------------------------------------------------------------------------- #
# 二、块间一致性校验
# --------------------------------------------------------------------------- #
def _need(cond: Any, msg: Any) -> Any:
    if not cond:
        raise SystemExit(f"[et-spec] 配置不合法：{msg}")


def _bench_keys(market: Any, bench_avail: Any=None) -> Any:
    """该市场可用的「基准 / 停泊」key（候选池之外的**第二类引用**，与板块无关）。

    真身是基准注册表 `src/benchmark/registry.py`：**官方指数**（`family == "official"`，如美股 `spx`、
    A 股 `hs300`/`zz500`…）——它们的日线收益当基准 / 停泊资产 / 择时对象。
    （2026-11-12 起美股原语代理已删除，`SP500`/`NASDAQ` 不再可选。）

    调用方注入 `bench_avail`（实际可用的 key 集合，A 股含板块原语）时以它为准。
    """
    if bench_avail:
        return {str(key_name) for key_name in bench_avail}
    try:
        from benchmark import registry
    except Exception:                                   # noqa: BLE001 注册表不可用时不硬失败
        return set()
    mkt = _FACTOR_MARKET.get(str(market or ""), str(market or ""))
    return {key_name for key_name, index_obj in registry.INDEXES.items()
            if getattr(index_obj, "market", "") == mkt
            and getattr(index_obj, "family", "") == "official"}


def validate(spec: Any, bench_avail: Any=None) -> Any:
    """块间一致性校验；`bench_avail` = 可用的基准/停泊 key 集合（`{原语名: 可用户数}` 的键）。

    由调用方按市场注入（`et_data.bench_keys(market, prim_df)`；拿不到时传 None = 跳过该层校验）。
    任何不合法一律 `SystemExit`（快速失败），不做静默兜底。
    """
    market = str(spec.get("market") or "")
    _need(market in MARKETS, f"market={market!r} 未支持（可选 {list(MARKETS)}；"
                             f"装配层见 data.load_market）")
    # 该市场可引用的「第二类 key」（原语成员型基准）：同时供三处白名单使用 ——
    #   backtest.benchmark_pool（对照基准）/ strategy_equity_selection.para.cash.park_in（空闲资金停泊）
    #   / strategy_timings.items[].bench（择时对象覆盖）。
    bench_keys = _bench_keys(market, bench_avail)
    # 2026-11-13 起 `pool`（池内等权）已从对照基准下线：对照列表 = 该市场的指数清单
    allowed_bench = set(bench_keys)
    allowed_park = {"none"} | bench_keys

    # ---- stock_candidates：字段合法性已由 `equity_candidates.parse.candidate_fields.parse_spec` 校验 ----
    # （本函数只做**块间**一致性：市场 × 事件源 / 市场 × 择时因子 / 基准 key / 折几何 …）
    cand = candidates_spec(spec)
    _need(cand.market in _FACTOR_MARKET,
          f"stock_candidates.market={cand.market!r} 未支持（可选 {list(MARKETS)}）")
    _need(bool(cand.boards), "stock_candidates.boards 解析后为空")

    # ---- 方法专属块（strategy_equity_selection.para）：事件 + 排序 + 价格确认 + 空闲资金 ----
    ssel = selection_spec(spec)
    ev = ssel.get("events") or {}
    cf = ssel.get("confirm") or {}
    _sp = "strategy_equity_selection.para"
    src = str(ev.get("source") or "")
    _need(bool(src), f"{_sp}.events.source 不能为空（如 earnings_us）")
    _src_ok = EVENT_SOURCES.get(market, ())
    _need(src in _src_ok,
          f"{_sp}.events.source={src!r} 与 market={market} 不匹配（该市场可用 {list(_src_ok)}）")
    _need(bool(ev.get("anchor")),
          f"{_sp}.events.anchor 不能为空（事件类策略必须显式声明时间锚点）")
    _pg = str(ev.get("pub_g_filter") or "all")
    _need(_pg in PUB_G_FILTERS,
          f"{_sp}.events.pub_g_filter={_pg!r} 不合法（可选 {list(PUB_G_FILTERS)}："
          f"all = 不筛；after = 只做盘后财报；before = 只做盘前；after_unknown = 排除盘前）")
    pol = ev.get("pub_type_policy") or {}
    _need(isinstance(pol, dict) and pol,
          f"{_sp}.events.pub_type_policy 不能为空（before/after/unknown → same_day/next_day）")
    _bad_pol = [key_name for key_name in pol if str(key_name) not in ("before", "after", "unknown")]
    _need(not _bad_pol,
          f"{_sp}.events.pub_type_policy 未知键 {_bad_pol}（可选 before/after/unknown）")
    for _k, _v in (("before", pol.get("before")), ("after", pol.get("after")),
                   ("unknown", pol.get("unknown"))):
        _need(str(_v) in PUB_TYPE_STARTS,
              f"pub_type_policy[{_k}]={_v!r} 不合法（可选 {list(PUB_TYPE_STARTS)}）")
    sig_mode = str(cf.get("signal_mode") or "ma_break")
    _need(sig_mode in CONFIRM_SIGNAL_MODES,
          f"{_sp}.confirm.signal_mode={sig_mode!r} 不合法（可选 {list(CONFIRM_SIGNAL_MODES)}："
          f"ma_break = 均线穿透；trend = 趋势因子确认，ADX 强度 + MA 斜率方向）")
    if sig_mode == "trend":
        tr = cf.get("trend") or {}
        _need(isinstance(tr, dict) and bool(tr),
              f"{_sp}.confirm.signal_mode=trend 需要 {_sp}.confirm.trend 子块"
              "（adx_min / slope_ma / slope_lookback / require_close_above_ma）")
        am = tr.get("adx_min")
        _need(isinstance(am, (int, float)) and 0 <= float(am) < 100,
              f"{_sp}.confirm.trend.adx_min 必须在 [0,100)，当前 {am!r}"
              f"（0 = 不看 ADX，只用斜率方向，用于「纯斜率」对照组）")
        sm = tr.get("slope_ma", 20)
        _need(isinstance(sm, int) and sm >= 2,
              f"{_sp}.confirm.trend.slope_ma 必须是 >=2 的整数，当前 {sm!r}")
        sl_lb = tr.get("slope_lookback", 10)
        _need(isinstance(sl_lb, int) and sl_lb >= 1,
              f"{_sp}.confirm.trend.slope_lookback 必须是 >=1 的整数，当前 {sl_lb!r}")
        _need(isinstance(tr.get("require_close_above_ma", False), bool),
              f"{_sp}.confirm.trend.require_close_above_ma 必须写裸布尔")
    _need(str(cf.get("rule")) in CONFIRM_RULES,
          f"{_sp}.confirm.rule={cf.get('rule')!r} 不合法（可选 {list(CONFIRM_RULES)}）"
          + ("；注：signal_mode=trend 时该字段不参与判定，仅为兼容保留" if sig_mode == "trend" else ""))
    _need(isinstance(cf.get("ma_window"), int) and cf["ma_window"] >= 2,
          f"{_sp}.confirm.ma_window 必须是 >=2 的整数，当前 {cf.get('ma_window')!r}")
    if str(cf.get("rule")) in ("golden_cross", "gap_golden_cross"):
        _mf = cf.get("ma_fast")
        _need(isinstance(_mf, int) and _mf >= 2,
              f"{_sp}.confirm.ma_fast 必须是 >=2 的整数（快线），当前 {_mf!r}")
        _need(int(_mf) < int(cf["ma_window"]),
              f"golden_cross 要求 ma_fast < ma_window：当前 fast={_mf} / slow={cf['ma_window']}"
              f"（快线必须短于慢线，否则永远不产生金叉）")
    _vr = cf.get("vol_ratio_min", 0.0)
    _need(isinstance(_vr, (int, float)) and 0 <= float(_vr) < 50,
          f"{_sp}.confirm.vol_ratio_min 必须在 [0,50)（0 = 不看量能），当前 {_vr!r}")
    if market == "a_share" and float(_vr or 0) > 0:
        raise SystemExit(
            f"[et-spec] {_sp}.confirm.vol_ratio_min 在 market=a_share 下不可用："
            "A 股后复权目录（data/kline/ashare_daily/hfq）只保留 OHLC、没有 vol 列，"
            "量能过滤会静默失效。要启用请先让数据层在 hfq 里保留 vol（当前刻意不做）")
    _need(isinstance(cf.get("observe_window"), int) and cf["observe_window"] >= 1,
          f"{_sp}.confirm.observe_window 必须是 >=1 的整数，当前 {cf.get('observe_window')!r}")

    # ---- strategy_equity_selection（公共字段）----
    st = spec["strategy_equity_selection"]
    _need(str(st.get("rebalance_frequency")) in REBALANCE_FREQ,
          f"strategy.rebalance_frequency={st.get('rebalance_frequency')!r} 不合法（可选 {list(REBALANCE_FREQ)}）")
    _need(isinstance(st.get("n_holdings"), int) and st["n_holdings"] >= 1,
          f"strategy.n_holdings 必须是 >=1 的整数，当前 {st.get('n_holdings')!r}")
    _vt = ssel.get("vol_target", 0.0) if isinstance(ssel, dict) else 0.0
    _need(isinstance(_vt, (int, float)) and 0 <= float(_vt) <= 1,
          f"strategy_equity_selection.para.vol_target 必须在 [0,1]"
          f"（年化目标波动；0 = 关闭），当前 {_vt!r}")

    _tr3 = (cf.get("trend") or {})
    _smas = _tr3.get("slope_mas")
    if _smas:
        _need(isinstance(_smas, list) and len(_smas) >= 2
              and all(isinstance(need_item, int) and 2 <= need_item <= 500 for need_item in _smas),
              f"{_sp}.confirm.trend.slope_mas 必须是 >=2 个 2~500 整数的列表，当前 {_smas!r}")
        _sv = _tr3.get("slope_votes", len(_smas))     # 缺省 = 全票通过
        _need(isinstance(_sv, int) and 1 <= _sv <= len(_smas),
              f"{_sp}.confirm.trend.slope_votes 必须是 1~{len(_smas)} 整数，当前 {_sv!r}")
        _ev = _tr3.get("slope_exit_votes", _sv)
        _need(isinstance(_ev, int) and 1 <= _ev <= len(_smas),
              f"{_sp}.confirm.trend.slope_exit_votes 必须是 1~{len(_smas)} 整数，当前 {_ev!r}")

    _tl = (cf.get("trend") or {}).get("touch_intraday", False)
    _need(isinstance(_tl, bool),
          f"{_sp}.confirm.trend.touch_intraday 必须是布尔，当前 {_tl!r}")

    _need(int(_tr3.get("slope_weak_days", 1) or 1) >= 1,
          f"{_sp}.confirm.trend.slope_weak_days 必须 >=1（斜率连续 N 日为负才离场）")

    _rank = dict(ssel.get("rank") or {})
    _rk = str(_rank.get("by") or "none")
    _need(_rk in ("none", "aog", "slope", "ma_premium", "mid_cap"),
          f"{_sp}.rank.by={_rk!r} 不合法（none=先到先得 / aog=财报次日跳空 / "
          f"slope=MA斜率 / ma_premium=距MA50溢价（小者优先）/ "
          f"mid_cap=市值最接近 500 亿者优先）")

    _py = ssel.get("pyramid") or {}
    if isinstance(_py, dict) and _py.get("enabled"):
        _need(isinstance(_py.get("steps"), int) and 1 <= _py["steps"] <= 5,
              f"strategy.pyramid.steps 必须是 1~5 的整数，当前 {_py.get('steps')!r}")
        _need(isinstance(_py.get("step_days"), int) and _py["step_days"] >= 1,
              f"strategy.pyramid.step_days 必须是 >=1 的整数，当前 {_py.get('step_days')!r}")
        _need(isinstance(_py.get("keep_lv", False), bool),
              f"strategy.pyramid.keep_lv 必须是布尔，当前 {_py.get('keep_lv')!r}")
        _mp = _py.get("min_profit", 0)
        _need(isinstance(_mp, (int, float)) and -1 <= float(_mp) <= 5,
              f"strategy.pyramid.min_profit 必须在 [-1,5]（0 = 不要求浮盈），当前 {_mp!r}")
        _mg = _py.get("max_gross", 0)
        _need(isinstance(_mg, (int, float)) and 0 <= float(_mg) <= 5,
              f"strategy.pyramid.max_gross 必须在 [0,5]（0 = 不封顶），当前 {_mg!r}")
        _sw = _py.get("step_weight")
        if isinstance(_sw, (list, tuple)):
            _need(all(isinstance(need_item, (int, float)) and 0 < float(need_item) <= 2 for need_item in _sw)
                  and len(_sw) >= 1,
                  f"strategy.pyramid.step_weight 列表元素必须在 (0,2]，当前 {_sw!r}")
            _need(len(_sw) <= int(_py.get("steps", 2)),
                  f"strategy.pyramid.step_weight 列表长度（{len(_sw)}）不能超过 steps"
                  f"（{_py.get('steps')}）")
        else:
            _need(isinstance(_sw, (int, float)) and 0 < float(_sw) <= 2,
                  f"strategy.pyramid.step_weight 必须在 (0,2]，当前 {_sw!r}")

    _need(str(st.get("holding_weight")) in HOLDING_WEIGHTS,
          f"strategy.holding_weight={st.get('holding_weight')!r} 不合法（可选 {list(HOLDING_WEIGHTS)}；"
          f"inverse_market_cap 需历史市值，美股只有当前快照→有前视，故禁用）")
    timings = ((spec.get("strategy_timings") or {}).get("items")) or []
    _need(isinstance(timings, list) and timings,
          "strategy_timings.items 必须是档位列表（至少一档，如 [{enabled: false}]）")
    # 网格展开（2026-11-05）：`params.norm_window` / `sigmoid.k` 写数组 = 多档候选，
    # 真身是中立层 `timings.s5_composite.variants.expand_timings`（`buckets` / `factors` 不展开）。
    # 单跑路径只允许恰好一档启用；`tune` 才会用整张网格。
    from timings.s5_composite.variants import expand_timings as _expand_timings
    try:
        _variants = _expand_timings(timings)
    except SystemExit as e:
        raise SystemExit(f"[et-spec] strategy_timings.items 网格展开失败：{e}") from None
    _need(len(_variants) <= int(MAX_TIMING_VARIANTS),
          f"strategy_timings.items 展开后 {len(_variants)} 档 > 上限 {MAX_TIMING_VARIANTS}"
          "（WFO 逐折逐档跑，网格越大越慢；请减少数组取值或拆实验）")
    for variant_item in _variants:
        if not variant_item.get("enabled"):
            continue
        where = f"strategy_timings[{variant_item.get('label')}]"
        # 择时对象（该档的 `bench`）：空 = 策略自己池内等权净值（本支线缺省口径）；
        #   非空 = 该基准的**原语成员等权代理**（只有 close，与现金停泊同一实现）。
        #   注意 `expand_timings` 会把缺省的 bench 归一成空串（不是 None），两者等价。
        _bk = str(variant_item.get("bench") or "")
        _need(not _bk or _bk in bench_keys,
              f"{where}.bench={_bk!r} 不可用：空（null）= 池内等权净值；"
              f"或该市场基准 key {sorted(bench_keys)}（按原语成员等权代理计算，非真指数）")
        sig = str(variant_item.get("signal") or "")
        _need(sig in TIMING_SIGNALS,
              f"{where}.signal={sig!r} 不可用（只接受 {list(TIMING_SIGNALS)}）。\n"
              "  迁移：`signal: factor` 已删除（2026-11-04），单因子是「只有一个因子的合成」，写成\n"
              "    signal: composite\n"
              "    params: {factors: [{factor: ma_slope, factor_params: {window: 20, lag: 10},"
              " weight: 1.0}],\n"
              "             norm_window: 252, buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}],"
              " default_pos: 1.0}\n"
              "  旧 dual_ma / macro_liquidity / drawdown / vol_target 同样已删除")
        tparams = variant_item.get("params") or {}
        _need(isinstance(tparams, dict), f"{where}.params 必须是映射")
        # 参数校验的单一真身：直接构造一次择时器（覆盖 factors / norm_window / buckets /
        # default_pos / weight_scheme / 因子参数「恰好相等」/ weight 非零 等全部规则）
        from timings import build_signal as _build_signal
        try:
            _timing = _build_signal(sig, tparams)
        except SystemExit as e:
            raise SystemExit(f"[et-spec] {where} 参数不合法：{e}")
        # 财报支线没有「训练窗内学权重」的环节 → 只能等权，或把学到的权重写死进 factors[].weight
        _need(str(getattr(_timing, "weight_scheme", "equal")) == "equal",
              f"{where}.params.weight_scheme="
              f"{getattr(_timing, 'weight_scheme', None)!r} 在财报支线不可用："
              "max_icir 只能在训练窗内学权重（预研链路 `timings.py`），"
              "冻结到本支线时请把学到的权重写死进 `factors[i].weight`，并把 weight_scheme 设为 equal")
        # 因子级市场可用性 + 择时对象列白名单（择时对象 = 池内等权净值，只有 close/nav）
        fmarket = _FACTOR_MARKET.get(market, market)
        items = tparams.get("factors") or []
        _need(isinstance(items, list) and items,
              f"{where}.params.factors 不能为空"
              f"（该对象可用因子 {usable_timing_factors(fmarket)}）")
        bad_mkt, bad_need = [], []
        for j, item in enumerate(items):
            fname = str((item or {}).get("factor") or "")
            fspec = FACTOR_REGISTRY.get(fname)      # build_signal 已校验过「存在」，这里只取声明
            _need(fspec is not None,
                  f"{where}.params.factors[{j}].factor={fname!r} 未知"
                  f"（可选 {list(FACTOR_NAMES)}）")
            if fmarket not in fspec.markets:
                bad_mkt.append(f"{fname}（仅 {list(fspec.markets)} 可用）")
            miss = [n for n in fspec.needs if n not in TIMING_OBJECT_NEEDS]
            if miss:
                bad_need.append(f"{fname}（需要 {miss}）")
        _need(not bad_mkt,
              f"{where} 的因子在 market={market} 下不可用：{bad_mkt}；"
              f"该市场可用因子 {usable_timing_factors(fmarket)}")
        _need(not bad_need,
              f"{where} 的因子依赖超出择时对象能力：{bad_need}。\n"
              f"  本支线择时对象 = **close-only 序列**（bench 为空 = 策略池内等权净值；"
              f"bench=spx 等 = 该官方指数的日线收益；见 run.py::timing_object_returns），"
              f"不能用依赖 high/low/vol 的因子。\n"
              f"  该对象可用因子 {usable_timing_factors(fmarket)}")

    # ---- 选优口径（strategy.select；只在 `earnings.py tune` 的 WFO 里生效）----
    sel = st.get("select") or {}
    _need(isinstance(sel, dict), f"strategy.select 必须是映射（rank_by / tie_break），当前 {sel!r}")
    bad = sorted(key_name for key_name in sel if key_name not in SELECT_KEYS)
    _need(not bad, f"strategy.select 含未知键 {bad}；只允许 {list(SELECT_KEYS)}")
    rb = str(sel.get("rank_by") or "sharpe")
    _need(rb in SELECT_RANKS,
          f"strategy.select.rank_by={rb!r} 不合法（可选 {list(SELECT_RANKS)}）")
    tb = sel.get("tie_break") or []
    _need(isinstance(tb, list) and all(isinstance(need_item, str) for need_item in tb),
          f"strategy.select.tie_break 必须是字符串列表，当前 {tb!r}")
    bad_tb = [need_item for need_item in tb if need_item not in SELECT_RANKS]
    _need(not bad_tb,
          f"strategy.select.tie_break 含非法值 {bad_tb}（可选 {list(SELECT_RANKS)}）")
    _need(rb not in tb,
          f"strategy.select.tie_break 不能重复 rank_by={rb!r}（平手才看 tie_break，重复无意义）")

    # ---- 折几何（validation.split；None = 单跑不切分）----
    _val = spec.get("validation") or {}
    _need(isinstance(_val, dict), f"validation 必须是映射，当前 {_val!r}")
    _split = _val.get("split")
    if _split is not None:
        _need(isinstance(_split, dict) and bool(_split),
              f"validation.split 必须是映射（train_months/val_months/test_months），"
              f"当前 {_split!r}")
        bad = sorted(key_name for key_name in _split if key_name not in SPLIT_KEYS)
        _need(not bad, f"validation.split 含未知键 {bad}；只允许 {list(SPLIT_KEYS)}")
        from validation.wfo.window_spec import fold_spec_of_axis
        try:
            _p = spec.get("stock_candidates") or {}
            _start = _p.get("start") or "20100101"
            _end = _p.get("end")
            _start_month = int(str(_start).replace("-", "")[:6])
            _end_month = (int(str(_end).replace("-", "")[:6])
                          if _end and str(_end).lower() != "now"
                          else int(_dt.date.today().strftime("%Y%m")))
            _role = str(_val.get("eval_role") or "").strip().lower()
            _need(_role in ("valid", "test"),
                  f"validation.eval_role 必须是 valid / test 且必填，得到 {_val.get('eval_role')!r}")
            # 首个可跑折 = 轴起点月 + train + eval − 1（公式唯一实现在 window_spec）
            _fold = fold_spec_of_axis(
                _start_month, max(_end_month, _start_month),
                train_months=int(_split.get("train_months", 36)),
                eval_months=int(_split.get("eval_months", 6)),
                eval_role=_role,
                stride_months=int(_val.get("fold_stride_months", 12) or 12))
        except SystemExit as e:
            raise SystemExit(f"[et-spec] validation.split 不合法：{e}") from None
        _need(_fold.eval_months >= 1, "validation.split.eval_months 必须 ≥ 1")

    sl = st.get("stop_loss") or {}
    if sl.get("enabled"):
        mode = str(sl.get("mode"))
        _need(mode in STOP_MODES,
              f"strategy.stop_loss.mode={mode!r} 不合法（可选 {list(STOP_MODES)}）")
        if mode in ("ma_break", "ma_break_or_fixed"):
            pct = sl.get("pct")
            _need(isinstance(pct, (int, float)) and 0 <= float(pct) < 1,
                  f"strategy.stop_loss.pct 必须在 [0,1)（均线止损幅度；"
                  f"0 = 收盘价跌破均线本身就走，即无缓冲），当前 {pct!r}")
        if mode in ("fixed_pct", "ma_break_or_fixed"):
            fp = sl.get("fixed_pct")
            _need(isinstance(fp, (int, float)) and 0 < float(fp) < 1,
                  f"strategy.stop_loss.fixed_pct 必须在 (0,1)（成本止损幅度，如 0.10），当前 {fp!r}")

    # ---- 现金去向（**选股阶段**的空闲资金停泊；不等于择时给出的总仓位） ----
    from validation.backtest import cost as bt_cost
    cash = ssel.get("cash") or {}
    park = str(cash.get("park_in") or "none")
    _need(park in allowed_park,
          f"{_sp}.cash.park_in={park!r} 必须是 none 或基准 key"
          f"（可用 {sorted(allowed_park)}）；停泊收益按该基准的成员等权代理计算")
    _need(isinstance(cash.get("cost_on_switch", True), bool),
          f"{_sp}.cash.cost_on_switch 必须写裸布尔，当前 {cash.get('cost_on_switch')!r}")

    # ---- backtest：成本口径（A 股 = 扁平 cost；美股 = 富途按笔 us_cost） ----
    backtest_cfg = spec["backtest"]
    flat, us_cost = backtest_cfg.get("cost"), backtest_cfg.get("us_cost")
    if market == "us":
        _need(flat is None,
              "backtest.cost（扁平费率）只对 A 股生效；美股已于 2026-11-05 收敛为"
              "富途按笔唯一口径，请改用 backtest.us_cost"
              "（可省略 broker，缺省 futu；可选 slippage_bps / price_assumption）")
        try:
            bt_cost.resolve_us_cost(us_cost, backtest_cfg.get("account_size"), st.get("n_holdings"))
        except ValueError as e:
            raise SystemExit(f"[et-spec] backtest.us_cost 无法解析: {e}")
        _need(float(backtest_cfg.get("account_size") or 0) > 0,
              f"backtest.account_size 必须 > 0，当前 {backtest_cfg.get('account_size')!r}")
    else:
        _need(us_cost is None,
              "backtest.us_cost 只对 market=us 生效（富途按笔：每笔最低佣金 + SEC/TAF 规费 + 滑点）；"
              "A 股请改用 backtest.cost 扁平费率（佣金+过户费+印花税+滑点折算的单边值）")
        _need(flat is not None,
              "market=a_share 必须显式给 backtest.cost（单边费率，如 0.00086 = 佣金 4bp(单笔最低5元)"
              " + 过户费 0.1bp + 印花税卖出 5bp/2 + 滑点 2bp）；缺省值 0.2% 会让结论失真")
        try:
            bt_cost.resolve_cost(flat)
        except ValueError as e:
            raise SystemExit(f"[et-spec] backtest.cost 无法解析: {e}")

    # ---- 融资利率（杠杆加仓用）----
    # 2026-11-13 起**固定常量**：真身 `config/validation/backtest/engine.yaml::leverage.margin_rate`
    # （按市场分档 cn 8% / us 7.8%），实验 `backtest.margin_rate` 已注销 → 写了就是未知字段。
    _need(backtest_cfg.get("margin_rate") is None,
          "backtest.margin_rate 已下线（2026-11-13）：融资年化利率是固定常量，"
          "真身 config/validation/backtest/engine.yaml::leverage.margin_rate（cn 0.08 / us 0.078）")
    from validation.backtest.params import margin_rate_for
    _mr = margin_rate_for(market)
    _need(0 <= float(_mr) <= 1,
          f"config leverage.margin_rate[{market}] 必须在 [0,1]（年化融资利率），当前 {_mr!r}")

    # ---- 止损成交时刻：next_open / intraday（与入场口径解耦）----
    stop_fill = str(backtest_cfg.get("stop_fill") or "next_open")
    _need(stop_fill in ("next_open", "intraday"),
          f"backtest.stop_fill={stop_fill!r} 不合法（可选 ('next_open', 'intraday')："
          f"next_open = 收盘判定→次日开盘卖；intraday = 盘中触及止损线即卖，"
          f"成交价 = min(开盘, 止损线)）")

    # ---- 成交时刻：next_open / breakout_close / intraday ----
    fill_at = str(backtest_cfg.get("fill_at") or "next_open")
    _need(fill_at in FILL_AT,
          f"backtest.fill_at={fill_at!r} 不合法（可选 {list(FILL_AT)}："
          f"next_open = 信号次日开盘价；breakout_close = 突破日收盘价；"
          f"intraday = 盘中触发价（买 max(开盘,均线) / 卖 min(开盘,止损线)））")
    if fill_at == "intraday":
        _rule_ok = str(cf.get("rule"))
        _need(_rule_ok in ("cross_above_ma", "gap_golden_cross"),
              f"backtest.fill_at=intraday 要求 {_sp}.confirm.rule ∈ "
              "{cross_above_ma, gap_golden_cross}"
              "（盘中触发需要有明确的触发时点，不能是「收盘才成立」的日频状态）"
              "（盘中触发必须要求「真上穿」，否则价格整天在均线上方会天天触发）")

    # ---- 多基准：该市场的指数 key（真身 src/benchmark/registry.py；`pool` 已于 2026-11-13 下线）----
    # 空列表合法 = 只出策略净值、不出对照曲线（缺省值就是 `[]`）
    bench = backtest_cfg.get("benchmark_pool")
    _need(bench is None or (isinstance(bench, list) and set(bench) <= allowed_bench),
          f"backtest.benchmark_pool={bench!r} 只能是该市场的指数 key"
          f"（可用 {sorted(allowed_bench)}；空列表 = 不出对照；`pool` 已从对照基准下线）")

    # ---- report.compare_with：对照表来源（其它运行的 metrics.json，路径相对工作区根）----
    cw = (spec.get("report") or {}).get("compare_with") or []
    _need(isinstance(cw, list) and all(isinstance(need_item, str) and need_item.strip() for need_item in cw),
          f"report.compare_with 必须是字符串路径列表（如 ['<基线结果目录>/metrics.json']），"
          f"当前 {cw!r}")
    return spec


# --------------------------------------------------------------------------- #
# 三、机制摘要（由参数生成，不读任何散文字段）
# --------------------------------------------------------------------------- #
def _pubg_text(spec: Any) -> Any:
    """财报时段的自然语言（写进机制摘要）。"""
    pg = str(((selection_spec(spec).get("events") or {}).get("pub_g_filter")) or "all")
    return {"all": "全部财报（盘前/盘后/未知）",
            "after": "**只做盘后财报**（次日开盘才能反应）",
            "before": "只做盘前财报",
            "after_unknown": "盘后 + 未知时段（排除盘前）"}.get(pg, pg)


def mechanism_text(spec: Any) -> Any:
    """把可执行参数翻译成一句中文机制说明（写 metrics.json 与报告首段）。"""
    ssel = selection_spec(spec)
    cf = ssel.get("confirm") or {}
    ev = ssel.get("events") or {}
    st = spec["strategy_equity_selection"]
    sl = st.get("stop_loss") or {}
    prims = pool_text(spec)
    sig_mode = str(cf.get("signal_mode") or "ma_break")
    if sig_mode == "trend":
        _tr = cf.get("trend") or {}
        _am = float(_tr.get("adx_min", 25))
        _sm = int(_tr.get("slope_ma", 20))
        _slb = int(_tr.get("slope_lookback", 10))
        _ma_part = " 且 收盘站上均线" if _tr.get("require_close_above_ma") else ""
        _adx_part = f"ADX(14) ≥ {_am:.0f} 且 " if _am > 0 else ""
        above_txt = f"首次趋势确认（{_adx_part}MA{_sm} 斜率({_slb} 日) > 0{_ma_part}）"
    else:
        _r = "首次收盘站上" if cf["rule"] == "close_above_ma" else "首次由下向上穿越"
        above_txt = f"{_r} MA{cf['ma_window']}"
    fill_at = str((spec.get("backtest") or {}).get("fill_at") or "next_open")
    if fill_at == "breakout_close":
        buy_on, sell_on = "当日收盘价买入", "当日收盘价卖出"
    elif fill_at == "intraday":
        buy_on = "盘中上穿均线即买（成交价 = max(开盘, 均线)）"
        sell_on = "盘中跌破止损线即卖（成交价 = min(开盘, 止损线)）"
    else:
        buy_on, sell_on = "次日开盘买入", "次日开盘卖出"
    entry = (f"财报事件（{ev['anchor']}）后 {cf['observe_window']} 个交易日内**必须出现买入信号**"
             f"（{above_txt}），否则本次财报事件不操作 → {buy_on}")

    def _ma_line() -> Any:
        """均线止损阈值文案：pct=0 时不写成 ×(1−0.0%)。"""
        pct_value = float(sl["pct"])
        return (f"收盘跌破 MA{cf['ma_window']}" if p == 0
                else f"收盘跌破 MA{cf['ma_window']}×(1−{p * 100:.1f}%)")

    smode = str(sl.get("mode") or "")
    if sig_mode == "trend" and sl.get("enabled"):
        _tr2 = cf.get("trend") or {}
        _am2 = float(_tr2.get("adx_min", 25))
        _adx_exit = f"ADX(14) 跌破 {_am2:.0f} 或 " if _am2 > 0 else ""
        exit_ = (f"持仓期趋势转弱（{_adx_exit}"
                 f"MA{int(_tr2.get('slope_ma', 20))} 斜率转负） → {sell_on}")
        if sl.get("fixed_pct") and smode in ("fixed_pct", "ma_break_or_fixed"):
            exit_ += (f"，或收盘较入场价跌 {float(sl['fixed_pct']) * 100:.1f}% 无条件平仓"
                      f"（取先触发）")
    elif not sl.get("enabled"):
        exit_ = "不设个股止损"
    elif fill_at == "intraday" and smode in ("ma_break", "fixed_pct", "ma_break_or_fixed"):
        # 盘中触发：触及「更高的那条线」即成交（先触发者），成交价 = min(开盘, 触发价)
        legs = []
        if smode in ("ma_break", "ma_break_or_fixed"):
            legs.append(f"MA{cf['ma_window']}")
        if smode in ("fixed_pct", "ma_break_or_fixed"):
            legs.append(f"入场价×(1−{float(sl['fixed_pct']) * 100:.1f}%)")
        exit_ = (f"持仓期**盘中**跌破 {' 或 '.join(legs)}（取先触发者）即卖"
                 f"（成交价 = min(开盘, 触发价)）")
    elif smode == "ma_break":
        exit_ = f"持仓期{_ma_line()} → {sell_on}"
    elif smode == "fixed_pct":
        exit_ = f"持仓期收盘较入场价跌 {float(sl['fixed_pct']) * 100:.1f}% → {sell_on}"
    elif smode == "ma_break_or_fixed":
        exit_ = (f"持仓期{_ma_line()} "
                 f"**或**收盘较入场价跌 {float(sl['fixed_pct']) * 100:.1f}%（取先触发）→ {sell_on}")
    else:
        exit_ = "不设个股止损"
    park = str((ssel.get("cash") or {}).get("park_in") or "none")
    cash_txt = ("空仓资金按停泊资产的日收益计息（含切换成本）"
                if park != "none" else "空仓资金不计收益")
    return (f"池 = {prims}；{entry}；{exit_}；"
            f"最多持有 {st['n_holdings']} 只（{st['holding_weight']}），"
            f"{'不足则留现金' if park == 'none' else f'不足部分停泊 {park}'}（{cash_txt}）"
            f"{timing_text(spec)}")


def timing_object_text(bench_key: Any) -> Any:
    """择时对象的人话（由该档 `bench` 派生；空 = 策略自己的池内等权净值）。

    两档语义（2026-11-11 起 `timings[].bench` 真正生效）：
      · 空 / null → 池内等权净值：被择时的是这套成分股本身（用户口径，缺省）；
      · 官方指数 key（美股 `spx`）→ 该指数**日线收益**（收盘到收盘，只有 close）。
    """
    b = str(bench_key or "")
    return "池内等权净值" if not b else f"{b} 原语等权（非真指数）"


def timing_text(spec: Any) -> Any:
    """择时描述（**由可执行参数生成**，红线 7：不写散文字段）。

    三态（2026-11-05 起 `strategy_timings.items` 可写数组 = 网格）：
      · 无启用档 → `""`（机制摘要逐字不变）；
      · 恰好一档 → 「；择时（对象=<bench 派生>）：<describe>。」；
      · 多档（网格）→ 「；择时：候选网格 N 档（由 tune 逐折选出）」。
    """
    from timings.s5_composite.variants import expand_timings as _expand_timings

    timings = ((spec.get("strategy_timings") or {}).get("items")) or []
    try:
        active = [variant_item for variant_item in _expand_timings(timings) if variant_item.get("enabled")]
    except SystemExit:                    # validate 已拦过；这里只防御手工调用
        return ""
    if not active:
        return ""
    if len(active) > 1:
        _objs = sorted({timing_object_text(variant_item.get("bench")) for variant_item in active})
        return (f"；择时（对象={' / '.join(_objs)}，按分档缩放总仓位）："
                f"**候选网格 {len(active)} 档**"
                "（由 `python train.py` 的滚动 WFO 在训练窗逐折选出；单跑前请写死一档）。")
    from timings import build_signal as _build_signal
    variant_item = active[0]
    try:
        desc = _build_signal(str(variant_item.get("signal")), variant_item.get("params") or {}).describe()
    except SystemExit:
        return ""
    return (f"；择时（对象={timing_object_text(variant_item.get('bench'))}，按分档缩放总仓位）：{desc}。")


def pool_text(spec: Any) -> Any:
    """候选股口径的人话（板块 + 市值截断）——`mechanism_text` / `describe` 共用，参数派生。"""
    sc = spec.get("stock_candidates") or {}
    market = _FACTOR_MARKET.get(str(sc.get("market") or ""), str(sc.get("market") or ""))
    try:
        bfull = boards_full(spec)
    except SystemExit:
        return "（板块配置不合法）"
    try:
        all_boards = tuple(board_mod.boards_of_market(market))
    except SystemExit:
        all_boards = ()
    if all_boards and set(bfull) == set(all_boards):
        head = f"{board_mod.MARKET_LABELS.get(market, market)}全部板块"
    else:
        head = " ∪ ".join(board_mod.board_label(b) for b in bfull)
    from equity_candidates.parse.topk import topk_text
    return head + f"（{topk_text(sc.get('topk'), market)}）"


def describe(spec: Any) -> Any:
    """启动日志用的多行摘要（市场 / 池 / 机制）。"""
    return "\n".join([
        f"市场 market={spec['market']}",
        f"池   {spec['stock_candidates'].get('label') or pool_text(spec)}",
        f"机制 {mechanism_text(spec)}",
    ])


__all__ = ["SELECTION_KEYS", "DEFAULTS", "MARKETS", "TIMING_SIGNALS",
           "TIMING_OBJECT_NEEDS", "candidates_spec",
           "selection_spec", "load_spec", "normalize", "validate", "apply_overrides",
           "boards_full", "uses_all", "pool_text", "mechanism_text", "timing_text",
           "timing_object_text", "usable_timing_factors", "describe"]
