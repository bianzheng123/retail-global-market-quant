# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR:equity_selection/config/grid_spec.py

grid_spec：**train.yaml 字段可调性的唯一真身**（哪个字段能写数组、数组是什么语义）。

`experiment/keep/train_template/equity_selection/<method>.yaml` 里每个字段的注释都必须以三种标签之一开头，标签与本文件的
`FieldSpec.kind` 一一对应（`scripts/check_train_template.py` 机械校验）：

| kind | 模板标签 | 语义 | 写法 |
|---|---|---|---|
| `scalar` | `【可调参】` | 单值参数，可网格 | 标量=固定；列表=网格维，逐值展开 |
| `set` | `【集合】` | 值本身是集合 | 单层列表=一个集合（不展开） |
| `fixed` | `【不可调参】` | 不参与网格 | 只接受标量（`accepts_list=True` 的结构化字段除外） |

模板注释格式（`scripts/check_train_template.py` 强制）：`# <说明>。【可调性】。取值：<…>`。

三分法解决的是同一个歧义：**列表到底是「一个集合」还是「多个候选」**。
例：
  `stock_candidates: {market: cn, boards: [main, gem]}` → 一个 A 股池，主板+创业板并集（set）
  `stock_candidates.exclude_new_days: [0, 60]` → 非法（该字段不可调参，写数组直接报错）
  `strategy_equity_selection.select.tie_break: [calmar, annual_return]` → 一个有序键序列（fixed）

**块名 = 步骤名（2026-11-02 起）**：`stock_candidates`(①) / `strategy_equity_selection`(②~⑦) /
`strategy_timings`(择时研究) / `backtest`(⑦) / `validation`(⑦划分) / `report`(⑧)
—— 顺序即执行顺序，`blocks()` 按此返回。
**策略块内部分两类（2026-11-11）**：公共字段（`method` / 调仓 / 持仓 / 止损 / 定稿规则）在
`strategy_equity_selection` 直下；方法专属字段在 `strategy_equity_selection.para` 之下——
多因子是 `para.preprocess`(②) / `.single_filter`(③) / `.group_filter`(④) / `.composite`(⑤)，
财报是 `para.events` / `.confirm` / `.cash`…；大盘 `para` **必须为空**（指数标识在 `stock_candidates.collection`）。择时档位独立成顶层
`strategy_timings.items`。候选池 `stock_candidates` 仍留在顶层。

**具名契约（2026-11-03）**：块与字段的可读定义在 `config/study_types.py`（`TrainSpec` + 各块
dataclass，字段即属性）；本注册表仍是「谁能写数组、数组是什么语义」的唯一真身，两边的字段名由
`scripts/check_train_template.py::check_spec_schema()` 双向校验（`--print-schema` 可打印字段表）。
块路径可以任意层嵌套（`strategy_equity_selection.para.single_filter` 是三层），`_dims()` 按注册表前缀递归下钻。

**网格只有一种：同质网格** —— `backtest` / `strategy_equity_selection` 的数组在**折内候选网格**里展开
（每折各跑一遍全部组合，共用同一份池/筛选/合成产物）。`stock_candidates` 与
`strategy_equity_selection.para.{preprocess,single_filter,group_filter,composite}` 的**非 homo 字段
一律只写单值**（`assert_single_blocks` 在解析期报错）——一次 `train.yaml` 只跑一套口径；
要 A/B 请复制实验目录。

例外（`FieldSpec.homo`）：`strategy_equity_selection.para.composite.weight_schema` 与
`strategy_equity_selection.para.composite.risk_parity.*` 属**同质网格**——数组 = 同一条链路里建多套配权面板，
共用一份 `predict.yaml`（风险平价参数组合会进方案 id，如 `erc_m36`）；回测阶段取第一套
（`stages.step6_backtest` 的 `weight_schemas_of(...)[0]`）。
"""
from __future__ import annotations

from validation.tuning.field_spec import (  # noqa: F401
    FIXED, KIND_TAG, SCALAR, SET, TAG_FIXED, TAG_SCALAR, TAG_SET, FieldSpec,
)

import itertools
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# 一、基数常量与模板标签
# --------------------------------------------------------------------------- #

#: `stock_candidates` 与 `strategy_equity_selection.para.*` 四块的【不可调参】字段
#: 共用这一句说明（改口径只改这里）
_SINGLE_REASON = ("固定值：池块与选股四块只写单值（要 A/B 请复制实验目录）")

# 回测组合总数上限（`TrainInputs.check_plan` 在开跑前断言，防止「写完才发现要跑几小时」）
MAX_TOTAL_BACKTESTS = 2000


def _f(block: str, name: str, kind: str, note: str = "", accepts_list: bool = False,
       list_ok: bool = False, homo: bool = False) -> FieldSpec:
    return FieldSpec(block=block, name=name, kind=kind, note=note,
                     accepts_list=accepts_list, list_ok=list_ok, homo=homo)


#: 所有「判定阈值」字段共用的 fixed 理由（2026-11-03：阈值真身在根 config/，train.yaml 不许写）
_THRESHOLD_NOTE = ("阈值真身 = config/equity_selection/multifactor/train.yaml（按观测频率分档，"
                   "全项目唯一一套），train.yaml 不写阈值、也不做网格")


# --------------------------------------------------------------------------- #
# 二、字段注册表（全项目唯一「谁能写数组」真身）
# --------------------------------------------------------------------------- #
_FIELDS: List[FieldSpec] = [
    # ---- @top：实验名与产物目录（不参与计算）----
    _f("@top", "name", FIXED, "实验名只用作缺省结果目录 <results>/<name>，不参与计算"),
    _f("@top", "out", FIXED, "输出路径，不是策略参数（--out 优先级更高）"),

    # ---- stock_candidates（① 建/刷新板块基础池）：候选池定义 ----
    # 2026-11-13 用户定稿：**A 股只写 `collection`（自建指数名）+ 可选 `end`**，
    # 池的 market/boards/filters/guard/start/label 全部由 `config/benchmark/custom/<名>.yaml`
    # 提供；下面那几个内联池字段只为非 A 股线（market: us/hk，没有自建指数）保留。
    _f("stock_candidates", "kind", FIXED,
       "类型：index（买一条标的）/ pool（选一个集合）——两者互不串通，不可网格"),
    _f("stock_candidates", "collection", FIXED,
       "指数名或池名（按 kind 解释）；换它等于换标的/换池，不可网格"),
    _f("stock_candidates", "market", FIXED,
       "市场是池的根基（决定数据源与板块解释）：一个池只覆盖一个市场，不可网格"),
    _f("stock_candidates", "boards", SET),
    _f("stock_candidates", "exclude_st", FIXED, "剔 ST 开关：" + _SINGLE_REASON),
    _f("stock_candidates", "exclude_new_days", FIXED, "次新天数：" + _SINGLE_REASON),
    # 门槛条件（2026-11-02）：**整个列表是一个整体**（AND 语义），不是网格维——逐条展开会
    # 产出「各自单条件」的池变体（既不是 AND 也不可比）。要 A/B 不同条件请另起实验目录。
    # 与 `strategy_timings.items` / `strategy_equity_selection.select.tie_break` 同一范式（FIXED + accepts_list）。
    _f("stock_candidates", "filters", FIXED,
       "条件列表是 AND 语义的整体（一条条加起来的范围条件），逐条网格化会产出单条件池变体，口径不可比",
       accepts_list=True),
    # 截断（2026-11-11）：按 t-1 总市值降序取前 K，逐日重算；缺省 null = 不截断。
    # 与 filters 的分工：filters 是范围（成员全量），topk 才是截断；两者都不可网格——
    # 池口径一变，因子筛选与回测的样本就不可比。
    _f("stock_candidates", "topk", FIXED,
       "池截断（t-1 总市值前 K，逐日重算）：网格化会让产物失去可比性：" + _SINGLE_REASON),
    _f("stock_candidates", "guard", FIXED,
       "池最小成员守卫（min_members + relax 阶梯）：真身在指数 yaml，改它等于改池口径"),
    _f("stock_candidates", "start", FIXED, "时间轴锚点：网格化会让产物失去可比性，且与因子面板落盘区间耦合"),
    _f("stock_candidates", "end", FIXED, "时间轴锚点（池截止日），理由同 pool.start"),
    _f("stock_candidates", "label", FIXED, "展示名，不参与计算"),

    # ---- preprocess（② 预处理 + 建因子面板）----
    _f("strategy_equity_selection.para.preprocess", "candidates", SET),
    # 预处理是「因子数值口径」的一部分：筛选 / 合成 / 线上三处必须同源，
    # 写数组会造出「一份筛选产物对应多套因子口径」，故整块 fixed（要 A/B 就改 yaml 重跑）。
    # 子键（per_factor / missing）由
    # `preprocess.preprocess` 已于 2026-11-03 迁出模板（字段互斥）：预处理口径属**跨实验常量**，
    # 真身 `config/equity_selection/multifactor/train.yaml`（`preprocess` / `preprocess_implicit`），
    # 实验写该键即报「未知字段」。
    # 因子频率采样（2026-11-01）：同样是「因子数值口径」，三处必须同源，故整块 FIXED。
    # 子键 freq_by_factor 是逐因子映射（不是网格维），由 `factors/factor_freq.resolve_cfg` 校验。
    _f("strategy_equity_selection.para.preprocess", "freq", FIXED,
       "因子频率（daily/weekly/monthly）改变因子值的更新节奏，筛选/合成/线上必须同源；"
       "网格化会让一份产物对应多套频率口径"),
    _f("strategy_equity_selection.para.preprocess", "freq_by_factor", FIXED,
       "逐因子频率映射，语义同 factors.freq（整块不可网格）"),
    _f("strategy_equity_selection.para.preprocess", "freq_mode", FIXED,
       "非采样日处理方式（hold/sparse），是同一次采样的组成部分，不可网格"),
    # 实验级中性覆盖（2026-11-19）：逐因子口径的真身仍是 `config/factor_library`，
    # 这里只允许实验翻转「行业中性 / 市值中性」的**开关布尔**（A/B 不能靠改全局配置，
    # 否则同一时刻只能存在一种口径、实验无法自证）。整块不可网格：口径一变产物不可比。
    _f("strategy_equity_selection.para.preprocess", "neutralize", FIXED,
       "实验级中性覆盖 {industry, size}（true/false/null=沿用因子库）：只覆盖开关布尔，"
       "min_group/min_n 仍取 config/factor_library 逐因子值"),
    # 预处理生效值冻结（2026-11-11）：真身仍是 `config/equity_selection/multifactor/train.yaml::preprocess`，
    # 交付物（predict.yaml）写回本次训练实际生效的 5 个值，推理侧照此复现、不读缺省
    # （避免 config 后续调整让线上与回测不同源）。训练侧若写了，必须与本次生效值逐键一致。
    _f("strategy_equity_selection.para.preprocess", "effective", FIXED,
       "预处理生效值快照 {per_factor: {fid: 逐因子口径}, missing: zero/renormalize}；"
       "训练侧写了必须与本次生效值一致，否则报错"),
    _f("strategy_equity_selection.para.preprocess.effective", "per_factor", FIXED,
       "逐因子口径快照 {fid: {winsorize, size_neutralize, industry_neutralize}}（真身 config/factor_library）"),
    _f("strategy_equity_selection.para.preprocess.effective", "missing", FIXED,
       "合成打分缺失口径：zero / renormalize（同 s5_composite.missing）"),

    # ---- single_filter（③ 单因子：IC → 稳定性 → 分层）----
    # 阈值**不在 train.yaml**：唯一真身 = config/equity_selection/multifactor/train.yaml
    # （2026-11-03 用户决议：只有按观测频率分档的一套标准，实验不得自行改阈值）。
    _f("strategy_equity_selection.para.single_filter", "workers", FIXED,
       "并行进程数（只影响耗时）：缺省 8，写多少跑多少（不再截断）"),
    _f("strategy_equity_selection.para.single_filter", "io_workers", FIXED,
       "面板装载线程数（只影响耗时，纯 IO 不占显存）：" + _SINGLE_REASON),
    _f("strategy_equity_selection.para.single_filter", "memory_gb", FIXED,
       "内存缓存预算 GB（面板预装 + 合成面板常驻共用一个数）：" + _SINGLE_REASON),
    _f("strategy_equity_selection.para.single_filter", "predict_days", FIXED,
       "评估档（1/5/20 交易日，auto=由调仓频率推导）：档位由 train.yaml 的 "
       "by_freq.predict_days 决定"),
    _f("strategy_equity_selection.para.single_filter", "split_ratio", FIXED, "筛选窗口（训练段）占比：" + _SINGLE_REASON),
    _f("strategy_equity_selection.para.single_filter", "select_mode", FIXED, "收敛方式，唯一取值 fama_macbeth_filter：" + _SINGLE_REASON),

    # ---- group_filter（④ 多因子：因子值相关 → IC 相关 → 成组共线 → Fama–MacBeth 检验（FMB））----
    # 阈值（VIF / min_inc_t）同样在 config 的 train.yaml，不在这里。
    _f("strategy_equity_selection.para.group_filter", "max_factors", FIXED,
       "增量收敛后的因子数上限（s5 据此校验入选集）：" + _SINGLE_REASON),

    # ---- composite：合成打分（异质变体维）----
    _f("strategy_equity_selection.para.composite", "factors", SET),
    # 逐因子权重（2026-11-11）：`{因子 id: 权重}`，**带符号**（负权重 = 反向因子）。
    # 训练侧消费：`weight_schema: fixed` 时用它替代「按声明方向等权」，其余方案只作校验/追溯；
    # 交付物（predict.yaml）写回定稿权重，推理侧照此合成分——因此它是「参数」而不是产物。
    _f("strategy_equity_selection.para.composite", "factor_weights", FIXED,
       "逐因子权重（带符号）；weight_schema=fixed 时训练/推理同源消费，其余方案仅作溯源"),
    # seed 旁路（2026-11-19）：固定因子清单 → 跳过 s3/s4 判定，只算 IC/ICIR 与组合 IC/ICIR；
    # 与 composite.factors 互斥（两套旁路会给出两个因子集，必须当场拒绝）。
    _f("strategy_equity_selection.para", "seed", FIXED,
       "seed 旁路：固定因子清单（跳过筛选、仍算 IC/ICIR）；null=正常筛选；与 composite.factors 互斥"),
    # equal / fixed / ic_net / max_icir / erc / anchor / inverse_vol / experience / max_ir / bl
    # （同质网格：写数组 = 一次跑多方案，各自落 composite_{id}.parquet）
    # `fixed`（2026-11-04）= 固定因子集按声明方向等权，必须配 `factors`（2026-11-11 起不再有正交化互斥项）
    _f("strategy_equity_selection.para.composite", "weight_schema", SCALAR, homo=True),
    # WFO 折内合成方案（2026-11-20）：`composite.weight_schema` 只决定合成分面板 / 交付物，
    # 滚动样本外每折的训练-选参-评估用本字段。**不做网格**（折内只允许单一方案），
    # 缺省 `equal` = 之前写死的等权（历史实验逐位可复现）；可选 `equal` / `fixed` / `max_icir`
    # （其余方案折内缺输入：换手 / 纯因子收益 / 时变权重），非法值由 `s6_backtest/strategy.py`
    # 在解析期快速失败。
    _f("strategy_equity_selection.para.composite", "wfo_weight_schema", FIXED,
       "WFO 折内合成方案（equal / fixed / max_icir）：折内每折定权用；缺省 equal=历史口径"),
    # ---- composite.anchor：锚定配权（`weight_schema: anchor`）的参数子块 ----
    # 全部 homo=True：写数组 = 同质网格，参数组合进方案 id（如 `anchor_50` / `anchor_30_iv`）；
    # 合法性（weight ∈ (0,1)、rest 枚举、factor 是否在入选集）由
    # `s5_composite/weights.py::anchor_params` 校验。
    _f("strategy_equity_selection.para.composite.anchor", "factor", SCALAR, homo=True),   # 锚定因子 id（必填）
    _f("strategy_equity_selection.para.composite.anchor", "weight", SCALAR, homo=True),   # 锚定权重 (0,1)
    _f("strategy_equity_selection.para.composite.anchor", "rest", SCALAR, homo=True),     # 其余因子分配：equal/inverse_vol/max_ir
    # ---- composite.optimizer：优化器配权（`weight_schema: max_ir / bl`）的参数子块 ----
    # objective 由 weight_schema 决定（写 max_ir 就是 max_ir），因此**不在此注册**，避免死字段。
    _f("strategy_equity_selection.para.composite.optimizer", "ret_obs", SCALAR, homo=True),          # monthly / daily
    _f("strategy_equity_selection.para.composite.optimizer", "cov_window", SCALAR, homo=True),       # 回看窗口（期数）
    _f("strategy_equity_selection.para.composite.optimizer", "shrinkage", SCALAR, homo=True),        # ledoit_wolf / diagonal / none
    _f("strategy_equity_selection.para.composite.optimizer", "reestimate_freq", SCALAR, homo=True),  # once / monthly / daily
    _f("strategy_equity_selection.para.composite.optimizer", "tau", SCALAR, homo=True),              # BL 先验不确定性（仅 bl）
    _f("strategy_equity_selection.para.composite.optimizer", "view_window", SCALAR, homo=True),      # 因子动量观点窗口（仅 bl）
    _f("strategy_equity_selection.para.composite.optimizer", "risk_aversion", SCALAR, homo=True),    # 反向优化 λ（仅 bl）
    _f("strategy_equity_selection.para.composite.optimizer", "min_obs", SCALAR, homo=True),          # 求解所需最少观测期数
    _f("strategy_equity_selection.para.composite.optimizer", "min_names", SCALAR, homo=True),        # 因子收益截面最小有效股票数
    # 训练段 IC 符号冻结（2026-11-11）：交付物写回，推理侧**不重算**（避免符号漂移把组合方向翻掉）；
    # 训练侧若显式写了，会与本次算出的符号逐因子比对，不一致即报错（不接受静默改写）。
    _f("strategy_equity_selection.para.composite.optimizer", "signs", FIXED,
       "训练段 IC 符号 {因子 id: ±1}：交付物写回、推理不重算；训练侧写了会与实际符号比对"),
    # ---- composite.risk_parity：风险平价（`weight_schema: erc`）时变权重的参数子块 ----
    # 全部 homo=True：写数组 = 同质网格，参数组合进**方案 id**（如 `erc_m36` / `erc_d500`），
    # 一次跑完全部面板、共用一份 predict.yaml，不切 `variants/` 目录。
    # 参数合法性（cov_window ≥ min_obs、做空可行性…）由 `s5_composite/weights.py::risk_parity_params` 校验。
    _f("strategy_equity_selection.para.composite.risk_parity", "ret_source", SCALAR, homo=True),   # longshort / regression
    _f("strategy_equity_selection.para.composite.risk_parity", "n_groups", SCALAR, homo=True),     # 分位组数（longshort）
    _f("strategy_equity_selection.para.composite.risk_parity", "min_names", SCALAR, homo=True),    # 单期分组最小有效股票数
    _f("strategy_equity_selection.para.composite.risk_parity", "cov_freq", SCALAR, homo=True),     # monthly / daily
    _f("strategy_equity_selection.para.composite.risk_parity", "cov_window", SCALAR, homo=True),   # 回看窗口（期数）
    _f("strategy_equity_selection.para.composite.risk_parity", "shrinkage", SCALAR, homo=True),    # ledoit_wolf / diagonal / none
    _f("strategy_equity_selection.para.composite.risk_parity", "ewma_halflife", SCALAR, homo=True),  # None = 等权观测
    _f("strategy_equity_selection.para.composite.risk_parity", "allow_short", SCALAR, homo=True),
    _f("strategy_equity_selection.para.composite.risk_parity", "max_short", SCALAR, homo=True),    # 单因子最大做空占比（< 1）
    _f("strategy_equity_selection.para.composite.risk_parity", "min_obs", SCALAR, homo=True),      # 求解所需最少观测数
    _f("strategy_equity_selection.para.composite.risk_parity", "solver", SCALAR, homo=True),       # SLSQP / L-BFGS-B
    # 训练段 IC 符号冻结（2026-11-11）：语义同 `composite.optimizer.signs`——交付物写回，
    # 推理侧照此重算时变权重（不重算符号）；训练侧写了会与实际符号比对。
    _f("strategy_equity_selection.para.composite.risk_parity", "signs", FIXED,
       "训练段 IC 符号 {因子 id: ±1}：交付物写回、推理不重算；训练侧写了会与实际符号比对"),
    # 方案专属参数（`composite.experience` 等）已迁出模板：真身
    # `config/equity_selection/multifactor/train.yaml::s5_composite.*`（跨实验常量，仅对应方案生效）。
    _f("strategy_equity_selection.para.composite", "fit_block_mb", FIXED,
       "合成回归的分块预算 MB（计算切片，不存任何东西）：" + _SINGLE_REASON),
    _f("strategy_equity_selection.para.composite", "split_ratio", FIXED, "训练/测试切分占比：" + _SINGLE_REASON),
    _f("strategy_equity_selection.para.composite", "walk_forward", FIXED, "滚动 CV 诊断开关：" + _SINGLE_REASON),

    # ---- strategy_equity_selection：策略本身（2026-11-11 从 `strategy` 改名）----
    # 块内分两类：**公共字段**（三种 method 同名同义）+ **para**（方法专属字段，随 method 变化）。
    # 字段边界（哪个 method 允许哪些 para 键）的真身 = `util/strategy_method.py`。
    _f("strategy_equity_selection", "method", FIXED,
       "策略方法名（earnings_trend / multifactor / index）：决定 para 里允许哪些字段，也决定入口分派"),
    _f("strategy_equity_selection", "rebalance_frequency", SCALAR),   # daily / weekly / biweekly / monthly
    _f("strategy_equity_selection", "n_holdings", SCALAR),            # 持仓数（不是池规模 pool.size）
    _f("strategy_equity_selection", "holding_weight", SCALAR),        # equal / inverse_market_cap
    _f("strategy_equity_selection", "position_cap", SCALAR,
       "仓位上限（(0,1] 或 null=不限）；写数组 = 同质网格维，只作用于回测侧"),
    _f("strategy_equity_selection", "hold_buffer", SCALAR,
       "排名缓冲带倍数（≥1.0，1.0=关闭）：已持仓在前 ceil(buffer×n_holdings) 名内就不卖，"
       "压「换名单」的换手；写数组 = 网格维，只作用于回测侧"),

    # ---- strategy_equity_selection.para：**方法专属字段**（随 method 变化）----
    # earnings_trend：事件驱动（事件源 / 同日排序 / 价格确认 / 空闲资金 / 加仓 / 目标波动）
    _f("strategy_equity_selection.para", "vol_target", FIXED,
       "目标年化波动（>0 时按目标波动缩放仓位；0=关闭）；财报支线专属，不做网格"),
    _f("strategy_equity_selection.para.events", "source", FIXED,
       "事件源（earnings_us / earnings_cn）：对应落盘数据契约，不是参数"),
    _f("strategy_equity_selection.para.events", "anchor", FIXED,
       "事件时间锚点（earn_date）：所有 signal 天数以它为第 0 天"),
    _f("strategy_equity_selection.para.events", "pub_g_filter", FIXED,
       "公布时段筛选：all（不筛）/ after（只盘后）/ before（只盘前）/ after_unknown"),
    _f("strategy_equity_selection.para.events.pub_type_policy", "before", FIXED,
       "盘前公布 → same_day（当天收盘即可观察）/ next_day"),
    _f("strategy_equity_selection.para.events.pub_type_policy", "after", FIXED,
       "盘后公布 → next_day（次一交易日起观察）"),
    _f("strategy_equity_selection.para.events.pub_type_policy", "unknown", FIXED,
       "公布时段未知 → 保守取 next_day"),
    _f("strategy_equity_selection.para.rank", "by", FIXED,
       "同日多信号争槽位的排序：none / aog / slope / ma_premium / djia / mid_cap"),
    _f("strategy_equity_selection.para.confirm", "signal_mode", FIXED,
       "买卖判定依据：ma_break（均线穿透）/ trend（趋势因子确认）"),
    _f("strategy_equity_selection.para.confirm", "rule", FIXED,
       "价格确认规则：close_above_ma / cross_above_ma / golden_cross / gap_golden_cross"),
    _f("strategy_equity_selection.para.confirm", "ma_window", FIXED,
       "均线周期（交易日）；同时是 stop_loss.mode=ma_break 的均线真身"),
    _f("strategy_equity_selection.para.confirm", "ma_fast", FIXED,
       "金叉快线周期（仅 golden_cross / gap_golden_cross）"),
    _f("strategy_equity_selection.para.confirm", "observe_window", FIXED,
       "观察窗口（交易日）：财报后 N 日内必须出现买入信号，超时放弃"),
    _f("strategy_equity_selection.para.confirm", "vol_ratio_min", FIXED,
       "量能过滤下限（0 = 不看量能；A 股 hfq 无 vol 列 → 必须为 0）"),
    _f("strategy_equity_selection.para.confirm.trend", "adx_min", FIXED, "ADX(14) 阈值（0 = 不看 ADX）"),
    _f("strategy_equity_selection.para.confirm.trend", "slope_ma", FIXED, "斜率用的均线周期"),
    _f("strategy_equity_selection.para.confirm.trend", "slope_lookback", FIXED, "斜率回看天数"),
    _f("strategy_equity_selection.para.confirm.trend", "require_close_above_ma", FIXED,
       "是否再要求「收盘站上 ma_window 均线」"),
    _f("strategy_equity_selection.para.confirm.trend", "momentum_days", FIXED,
       "动量确认回看天数（0 = 关闭）"),
    _f("strategy_equity_selection.para.confirm.trend", "near_high_days", FIXED,
       "距高点确认回看天数（0 = 关闭）"),
    _f("strategy_equity_selection.para.confirm.trend", "near_high_max", FIXED,
       "距高点允许回撤上限（小数）"),
    _f("strategy_equity_selection.para.confirm.trend", "long_ma", FIXED,
       "长均线周期（0 = 关闭）"),
    _f("strategy_equity_selection.para.confirm.trend", "slope_mas", FIXED,
       "多均线斜率投票的均线周期列表（一个有序清单，不是网格）", accepts_list=True),
    _f("strategy_equity_selection.para.confirm.trend", "slope_votes", FIXED,
       "多均线斜率入场票数门槛"),
    _f("strategy_equity_selection.para.confirm.trend", "slope_exit_votes", FIXED,
       "多均线斜率离场票数门槛"),
    _f("strategy_equity_selection.para.confirm.trend", "touch_intraday", FIXED,
       "是否允许盘中触及即确认（布尔）"),
    _f("strategy_equity_selection.para.confirm.trend", "slope_weak_days", FIXED,
       "斜率连续 N 日为负才离场"),
    _f("strategy_equity_selection.para.cash", "park_in", FIXED,
       "选股阶段空闲资金停泊资产：none（现金）/ 基准原语名（该原语成员等权指数）"),
    _f("strategy_equity_selection.para.cash", "cost_on_switch", FIXED,
       "资金进出停泊资产是否计一次换手成本"),
    _f("strategy_equity_selection.para.pyramid", "enabled", FIXED,
       "金字塔加仓开关（只回测执行）；财报支线专属"),
    _f("strategy_equity_selection.para.pyramid", "steps", FIXED, "最多加几档（1~5）"),
    _f("strategy_equity_selection.para.pyramid", "step_days", FIXED,
       "每持有 N 个交易日且收盘仍在均线上方才升一档"),
    _f("strategy_equity_selection.para.pyramid", "step_weight", FIXED,
       "每档放大倍数（标量=每档等幅 / 列表=逐档不同）", accepts_list=True),
    _f("strategy_equity_selection.para.pyramid", "keep_lv", FIXED, "是否保留已升档位（不回退）"),
    _f("strategy_equity_selection.para.pyramid", "min_profit", FIXED,
       "加仓门槛：只给浮盈达到该比例的仓位加杠杆（0 = 不要求）"),
    _f("strategy_equity_selection.para.pyramid", "max_gross", FIXED,
       "总仓位硬封顶（0 = 不封顶）"),
    # index：大盘买入持有（2026-11-18 起**没有 para 子块**）——要买哪条指数由顶层
    # `stock_candidates.collection` 唯一给出；`para` 只作为「必须为空」的空块登记，
    # 让「模板里写 para: {}」与「代码不认识 para 键」两件事能对上。
    _f("strategy_equity_selection", "para", FIXED,
       "方法专属参数容器；method=index 必须为空 {}（指数标识在 stock_candidates.collection）"),

    # ---- strategy_timings：择时研究独立顶层块（2026-11-11；schema 真身 timings/block.py）----
    _f("strategy_timings", "items", FIXED,
       "择时档位列表（1 档启用=单跑；多档启用=滚动样本外选档）；档内可调参的是 params",
       accepts_list=True),
    _f("strategy_timings.items", "enabled", FIXED, "档位开关，不是策略参数"),
    _f("strategy_timings.items", "signal", SET),
    _f("strategy_timings.items", "params", FIXED, "信号参数容器；可调参的是 params 里的每个键",
       accepts_list=True),
    # 择时基准（2026-11-11）：档级覆盖 `backtest.timing_bench`。推理侧必须知道信号绑哪条指数，
    # 而交付物不含 backtest 块，因此把定稿档的基准写在档位上（缺省 = 跟 backtest.timing_bench）。
    _f("strategy_timings.items", "bench", FIXED,
       "择时基准（hs300 / zz500 / zz1000 / zz2000 / 自建指数名）；缺省跟 backtest.timing_bench"),
    _f("strategy_equity_selection.stop_loss", "enabled", SCALAR,
       "开关；写 [false, true] = 关/开两档成网格（开时按 pct 逐个展开）"),
    _f("strategy_equity_selection.stop_loss", "pct", SCALAR),
    _f("strategy_equity_selection.stop_loss", "mode", FIXED,
       "止损口径：ma_break / fixed_pct / ma_break_or_fixed（财报支线用；多因子不读）"),
    _f("strategy_equity_selection.stop_loss", "fixed_pct", FIXED,
       "强制单票止损幅度（收盘较入场价亏损达到该比例即平仓；0=fixed_pct 模式下不启用）"),
    _f("strategy_equity_selection.select", "min_excess", FIXED,
       "定稿门槛（训练段超额下限，相对 primary_benchmark）：写数组只认第一个值，不并列交付",
       list_ok=True),
    _f("strategy_equity_selection.select", "max_drawdown", FIXED, "定稿门槛（训练段回撤下限），理由同 select.min_excess", list_ok=True),
    _f("strategy_equity_selection.select", "rank_by", FIXED, "定稿排序键，理由同 select.min_excess", list_ok=True),
    _f("strategy_equity_selection.select", "tie_break", FIXED, "有序键序列（一个值），不是网格", accepts_list=True),

    # ---- backtest：回测口径（策略参数不在这里）----
    _f("backtest", "cost", SCALAR),

    # ---- validation：数据集划分与验证（2026-11-07 从 backtest 块整体迁出；2026-11-16 单位改月）----
    # `split_ratio` 已下线（与 `split.*_months` 重复，且 WFO 分支从不消费它）：
    # 两段折（2026-11-23）：`split.{train,eval}_months` + `eval_role`（valid / test）。
    # `fold_stride_months` = **折月步长**（12 = 每年同一月滚、6 = 每半年一折），折数由数据轴派生。
    # 换它等于换「验证口径」本身（结论不可横向比较）→ FIXED，不做网格。
    _f("validation", "fold_stride_months", FIXED,
       "折月步长（正整数；12 = 每年同一月滚、6 = 每半年一折）；折数由轴跨度派生，不做网格"),
    _f("validation", "eval_role", FIXED,
       "评估段角色（必填）：valid = 训练期参与选参 / test = 终测只评估；换它等于换范式"),
    _f("backtest", "benchmark_pool", SET),          # pool / smallFreeCapLiq / smallFreeCapLiqEtf / hs300 / zz500 / zz1000 / zz2000
    # 主要比较基准（2026-11-03 新增）：**超额收益的分母**，不是网格维。
    # 缺省按市场取（`src/benchmark/registry.py::PRIMARY_BENCHMARK_DEFAULTS`：A股 smallFreeCapLiqEtf / 美股 SP500）；
    # 与 `benchmark_pool` 取并集（不在列表里也会补算并落 nav_bench_<key>.csv）。
    _f("backtest", "primary_benchmark", FIXED,
       "对照基准口径（超额收益的分母），不做网格；要比较多条基准请用 benchmark_pool"),
    _f("backtest", "position_mode", FIXED,
       "回测执行口径（rebalance=真实调仓 / scale_returns=旧口径）；口径不能网格化对比"),
    # 空目标语义（2026-11-07 补注册）：目标权重全 0 时 noop=保持持仓 / liquidate=全部平仓。
    # 与 position_mode 同属记账口径（liquidate 只在 rebalance 下有效），不做网格维。
    _f("backtest", "empty_target", FIXED,
       "空目标语义（noop=保持持仓 / liquidate=全部平仓）；择时 pos=0 要真降仓才写 liquidate，不做网格"),
    # 成交时点（2026-11-07 新增，真身 src/validation/backtest/backtest_spec.py::EXEC_OFFSET）：
    # next_open（缺省）/ same_close（信号日当天收盘，MOC 假设、禁实盘）/ breakout_close / intraday。
    # 它同时决定「执行日偏移」与「成交价」，换它等于换记账口径 → FIXED（不做网格维）；
    # 要对比两种口径请另起实验目录（结论不可横向比较）。
    # 美股成本（富途按笔模型）：A 股用 `cost`，美股用本块（写在美股配置里才生效）
    _f("backtest", "us_cost", FIXED,
       "美股按笔成本模型（券商佣金含最低 + SEC/TAF + 滑点），只对 market=us 生效", ),
    _f("backtest.us_cost", "broker", FIXED, "券商模型：futu（富途，唯一实现）"),
    _f("backtest.us_cost", "slippage_bps", FIXED, "滑点（单边 bp）"),
    # `backtest.margin_rate` 于 2026-11-13 注销：融资年化利率是**固定常量**（按市场分档
    # cn 8% / us 7.8%），真身 config/validation/backtest/engine.yaml::leverage.margin_rate。
    _f("backtest", "account_size", FIXED, "账户规模（美元）：决定单笔金额 = account_size / n_holdings"),
    _f("backtest", "stop_fill", FIXED, "止损成交时刻：next_open（次日开盘）/ intraday（盘中触及止损线）"),
    _f("backtest", "fill_at", FIXED,
       "成交时点（next_open=次日开盘缺省 / same_close=信号日收盘，MOC 假设禁实盘 / breakout_close / intraday）；口径不做网格"),
    # 择时基准（2026-11-01 新增）：择时信号绑哪个周期（hs300/zz500/zz1000/zz2000，缺省 hs300）。
    # 写数组 = 同质网格维（同一份池/筛选/合成产物上，择时基准各跑一遍）。
    # 它不是「对比基准」（那是 benchmark_pool），而是**信号输入**：微盘组合必须绑小盘周期。
    _f("backtest", "timing_bench", SCALAR),
    # 注：2026-11-02 清理掉一行重复注册（旧代码把 `timing_bench` 注册了两次，字段表会重复出栏）
    # 杠杆与调仓（2026-11-02 新增，真身 src/validation/backtest/backtest_spec.py::BacktestSpec）：
    # 是否容许总仓位 >1、门限倍数、融资年化、no-trade band。
    # 四项都影响记账口径 → FIXED（不做网格维），要对比不同杠杆请另起实验目录。
    # 折几何（2026-11-02 新增；2026-11-16 单位改自然月；2026-11-23 两段）：训练窗 / 评估窗月数。
    # 折月（= 评估窗结束月）唯一来源 = `validation.fold_stride_months` 派生；`start/end_test_year` 已下线。
    _f("validation.split", "train_months", SCALAR),
    _f("validation.split", "eval_months", SCALAR),
    _f("backtest", "allow_leverage", FIXED,
       "是否允许总仓位 >100%（false 时 max_leverage 不生效）；记账口径，不做网格"),
    # `backtest.no_trade_band` 于 2026-11-13 注销：不交易带是**固定常量**（0 = 关闭），
    # 真身 config/validation/backtest/engine.yaml::leverage.no_trade_band；不再支持按实验扫网格。
    # 空目标语义（2026-11-06 新增）：择时 pos=0 时「冻结名单」还是「真空仓」。
    # 影响记账口径本身，不做网格维（并列对比请另起实验目录）。
    _f("backtest", "empty_target", FIXED,
       "空目标语义（noop=保持持仓 / liquidate=全部平仓）；记账口径，不做网格"),
    # `backtest.max_leverage` / `margin_rate` / `no_trade_band` 三键**都不在实验配置里**（2026-11-13 定稿）：
    # 真身 `config/validation/backtest/engine.yaml::leverage`（券商/监管契约常量，实验写了即未知字段）。
    # 其中 `margin_rate` 按市场分档（cn / us）；`no_trade_band` 恒 0.0（不再支持网格）。

    # ---- report：输出口径（阶段恒定执行，无开关；doc/ 与 predict.yaml 恒由 out 派生）----
    _f("report", "title", FIXED, "报告标题（唯一决定文件名）"),
    _f("report", "strategy_id", FIXED, "交付物 id"),

]

FIELDS = {fs.key: fs for fs in _FIELDS}


def spec_of(block: str, name: str) -> Optional[FieldSpec]:
    return FIELDS.get(f"{block}.{name}")


def blocks() -> Tuple[str, ...]:
    seen = []
    for fs in _FIELDS:
        if fs.block not in seen:
            seen.append(fs.block)
    return tuple(seen)


def fields_of(block: str) -> List[FieldSpec]:
    return [fs for fs in _FIELDS if fs.block == block]


def has_block(prefix: str) -> bool:
    """`prefix` 是否是已知块（`strategy_equity_selection.para.preprocess`）或子块容器前缀
    （`strategy_equity_selection.para`）——`_dims()` 靠它决定「继续下钻」还是「报未知块」。"""
    return any(fs.block == prefix or fs.block.startswith(prefix + ".") for fs in _FIELDS)


# --------------------------------------------------------------------------- #
# 三、展开：块 → 若干「全标量」配置
# --------------------------------------------------------------------------- #
def _err(msg: str) -> SystemExit:
    return SystemExit(f"[grid] {msg}")


def _expand_value(fs: FieldSpec, raw: Any) -> List[Any]:
    """一个字段值 → 候选值列表（长度 >1 即为网格维）。"""
    is_seq = isinstance(raw, (list, tuple))
    if fs.homo:
        return [raw]                                 # 同质网格：列表原样透传，不产生变体
    if fs.kind == FIXED:
        if is_seq and not (fs.accepts_list or fs.list_ok):
            raise _err(
                f"{fs.key} 不可调参（{fs.tag}），不能写数组：{raw!r}\n"
                f"  理由：{fs.note or '该字段不参与网格'}\n"
                f"  要对比多套口径请复制实验目录：cp -r experiment/keep/<主题>/<实验> <新目录>，"
                f"各改一份 train.yaml 分别跑。")
        return [raw]
    if fs.kind == SET:
        if is_seq and raw and all(isinstance(raw_item, (list, tuple)) for raw_item in raw):
            raise _err(
                f"{fs.key} 的取值必须是平铺列表（如 boards: [cn_main, cn_gem]），"
                f"不能嵌套列表：{raw!r}\n"
                f"  一次 train.yaml 只跑一套口径；要对比请复制实验目录。")
        return [raw]                                 # 单层列表 = 一个集合
    if is_seq:                                       # scalar
        return list(raw) if raw else [raw]
    return [raw]


def _dims(block_cfg: dict, block: str,
          _path: Tuple[str, ...] = ()) -> List[Tuple[Tuple[str, ...], List[Any]]]:
    """把一块配置拆成「网格维」：`[((相对路径...), [候选值...])]`。

    **按注册表前缀递归下钻**（2026-11-11）：块路径可以任意层嵌套，
    `strategy_equity_selection.para.single_filter.workers` 这类三层字段靠
    `has_block(f"{block}.{key}")` 判断「继续进子块」还是「未知块」，
    不再把「最多支持几层」写死在代码里。
    """
    dims: List[Tuple[Tuple[str, ...], List[Any]]] = []
    for key, raw in (block_cfg or {}).items():
        fs = spec_of(block, key)
        if fs is not None:
            dims.append((_path + (str(key),), _expand_value(fs, raw)))
            continue
        sub = f"{block}.{key}"
        if isinstance(raw, dict) and has_block(sub):
            dims.extend(_dims(raw, sub, _path + (str(key),)))
            continue
        if isinstance(raw, dict):
            raise _err(f"{sub} 不是已知字段块；请查 experiment/keep/train_template/equity_selection/")
        raise _err(f"未知字段 {sub}；请查 experiment/keep/train_template/equity_selection/")
    return dims


def expand_block(block_cfg: dict, block: str) -> List[dict]:
    """把一块配置展开成「每个字段都是单值/单一集合」的配置列表（笛卡尔积）。

    输出保持输入的子块嵌套形状（三层字段就是三层 dict），解析器随后按同一路径读回。
    """
    dims = _dims(block_cfg, block)
    if not dims:
        return [{}]
    out = []
    for combo in itertools.product(*[vals for _, vals in dims]):
        one: dict = {}
        for (path, _), combo_value in zip(dims, combo):
            node = one
            for path_key in path[:-1]:
                node = node.setdefault(path_key, {})
            node[path[-1]] = combo_value
        out.append(one)
    return out


#: 「本身是集合 / 有序序列」的键名：出现列表也**不是**网格维。
#:
#: 这是本注册表语义的对外投影，供 `validation/tuning/grid_detect.is_grid` 的兜底判定使用——
#: 评估域不认识 train.yaml，只认这份键名清单，避免把策略语义复制到 validation。
#: 真身仍是各字段的 `FieldSpec.kind`（`SET`）与 `accepts_list`：
#: · `candidates`（`para.preprocess.candidates`）：一个因子清单；
#: · `boards`（`stock_candidates.boards`）：一个板块并集；
#: · `benchmark_pool`（`backtest.benchmark_pool`）：一组对照基准；
#: · `tie_break`（`strategy_equity_selection.select.tie_break`）：一个有序键序列。
GRID_LIST_FIELDS: Tuple[str, ...] = ("candidates", "boards", "benchmark_pool", "tie_break")


#: 只允许单值的块路径（池 + 选股四块；2026-11-11 起选股四块挂在 strategy_equity_selection.para 下）
SINGLE_ONLY_BLOCKS: Tuple[str, ...] = (
    "stock_candidates",
    "strategy_equity_selection.para.preprocess",
    "strategy_equity_selection.para.single_filter",
    "strategy_equity_selection.para.group_filter",
    "strategy_equity_selection.para.composite",
)


def block_cfg_at(blocks: dict, path: str) -> dict:
    """按点号路径从嵌套 dict 里取块配置（`strategy_equity_selection.para.single_filter`）。"""
    node: Any = blocks or {}
    for part in path.split("."):
        if not isinstance(node, dict):
            return {}
        node = node.get(part) or {}
    return node if isinstance(node, dict) else {}


def assert_single_blocks(blocks: dict, where: str = "") -> None:
    """池块与选股四块（`strategy_equity_selection.para.*`）只允许单值。

    一次 `train.yaml` = **一套口径**（一套池 / 一套筛选阈值 / 一套配权）；写数组就意味着
    「同一份配置跑多条链路」，那需要另一套产物目录与选优逻辑，已下线。要 A/B 请复制实验目录。

    放行的三种情况（否则报错）：
      · `kind == SET` 且是**平铺**列表（如 `stock_candidates.boards: [cn_main, cn_gem]` = 一个并集、
        `strategy_equity_selection.para.composite.factors: [a, b]` = 一个清单）；嵌套列表（`[[..],[..]]`）是老的多池写法，报错；
      · `FieldSpec.homo`（`strategy_equity_selection.para.composite.weight_schema` / `composite.risk_parity.*`）——同质网格；
      · `FieldSpec.accepts_list`（`stock_candidates.filters` 这类「结构本身是列表」的字段）。
    `strategy` 的交易字段与 `backtest` 不参与本校验（它们的数组是同质网格，回测内部展开）。
    """
    for block in SINGLE_ONLY_BLOCKS:
        block_cfg = block_cfg_at(blocks, block)
        if not block_cfg:
            continue
        for key, raw in block_cfg.items():
            if not isinstance(raw, (list, tuple)):
                continue
            fs = spec_of(block, str(key))
            if fs is None:                        # 未知字段交给 expand_block 报错，这里不重复
                continue
            if fs.kind == SET and not any(isinstance(raw_item, (list, tuple)) for raw_item in raw):
                continue                          # 平铺集合 = 一个值
            if fs.homo or fs.accepts_list:
                continue
            raise SystemExit(
                f"{where or 'train.yaml'} 的 {block}.{key} 收到了数组 {raw!r}：\n"
                f"  池块与选股四块只允许单值（一次配置 = 一套口径）。\n"
                f"  要对比多套口径请复制实验目录：cp -r experiment/keep/<主题>/<实验> <新目录>，"
                f"各改一份 train.yaml 分别跑。\n"
                f"  （`strategy` 的交易字段 / `backtest` 的数组仍是同质网格：一条链路内多组回测。）")


__all__ = [
    "SCALAR", "SET", "FIXED", "KIND_TAG", "TAG_SCALAR", "TAG_SET", "TAG_FIXED",
    "MAX_TOTAL_BACKTESTS", "GRID_LIST_FIELDS", "SINGLE_ONLY_BLOCKS",
    "assert_single_blocks", "block_cfg_at",
    "FieldSpec", "FIELDS", "spec_of", "blocks", "fields_of", "has_block",
    "expand_block",
]
