# `config/` —— 参数文件（**写死数字的唯一落脚点**）

> 2026-11-03 用户决议：**参与判定的写死数字不得留在 Python 里**，一律进本目录的 YAML。
> Python 只保留合并、校验与分派逻辑；`src/` 内出现新的阈值字面量视为返工。

## 怎么查一个阈值（唯一入口）

1. **值只在 yaml 里**：`grep -rn "<键名>" config/` 定位文件与行；
2. **读该键的行内注释**：每个键都写清「含义 + 单位 + 消费方 + 依据/为什么这么定」，**只看 yaml 注释就该看懂**；
3. **只想知道某类参数在哪个文件、谁消费**：看下面的「目录与消费方」表（**表里不复制数值**，避免第二真身）；
4. 改值后按文件头「改完必跑」执行（通常是 `python scripts/check_train_template.py && python scripts/smoke.py`）。

## 命名与放置规则（2026-11-12 用户决议）

1. **目录与 `src/` 同构**：`config/<包名>/…` 对应 `src/<包名>/…`，找参数就是找代码。
2. **一个文件只做一件事，文件名必须说明它在做什么**——不再使用 `params.yaml` 这类无信息名字。
   反例：笼统的 `params.yaml` 一类名字（已拆成 `engine.yaml` 引擎常量 + `targets.yaml` 达标门槛）。
3. **一个消费方模块对应一份配置**：`validation/metrics.yaml` ↔ `src/validation/metrics.py`；
   `validation/backtest/engine.yaml` ↔ `src/validation/backtest/params.py`；
   `inference/data_ready.yaml` ↔ `src/inference/registry.py` / `src/inference/trigger.py`。
   每份文件的头部必须写三段——**用途一句话 / 唯一消费方（相对 `src/` 的模块路径）/ 改完必跑什么**。
   （**策略清单不进 config**——`predict/*/predict.yaml` 目录即登记。）
4. **同一参量只允许一处真身**（2026-11-13 用户决议）：固定常量 → 本目录；逐实验选择 →
   `experiment/**/train.yaml`（+ 三份 `train_template`）。两处同名即判红
   （`scripts/check_train_template.py::check_exclusivity`，config 侧已改为 glob 全扫）。
   财报事件线（`earnings_event`）**没有任何 config 文件**：信号数值真身 = 实验 `train.yaml`。

## 目录与消费方

| 文件 | 内容 | 真身消费方 |
|---|---|---|
| `equity_selection/multifactor/train.yaml` | **训练侧阈值表**（`params.train()`；**唯一一份**，不随 `QUANT_CONFIG_PROFILE` 切档）：按流水线阶段/步骤分块——`common`（`window_days` 训练段末尾窗口、`min_overlap_stocks` 单日每对因子共同有效股票数下限）/ `s3_single_filter.{step1_ic,step2_stability,step3_stratify}` / `s4_group_filter.{common,step1_factor_value_corr,step2_ic_corr,step3_collinearity,step4_fama_macbeth}`；训练常量区 `s5_composite`（`weight_schema_params`（`ic_net_lambda` / `max_icir_min_years`）+ `experience` 9 大类权重表 + `missing` 缺失口径；**`preprocess` 块已于 2026-11-19 删除**，预处理逐因子化到 `factor_library/**`）。代码按步读取 `ic_criteria(freq)` / `stability_criteria(freq)` / `stratify_criteria(freq)` / `factor_value_corr_criteria()` / `ic_corr_criteria()` / `collinearity_criteria()` / `fama_macbeth_criteria(freq)`。**期数下限不写**（由 `min_periods_of(freq)` = `ceil((crit_ref/icir_abs)²)` 推导，`crit_ref = t_alpha.large_n`）；`step1_ic.t_alpha`（二分块：`large_n`=大样本 t 临界值 / `small_n`=小样本自助 p 阈值）**四档共用**，`step1_ic.small_sample`（5 键：`n_cut` / `min_n` / `n_boot` / `block_len` / `seed`）决定用 NW 还是 **AR 残差块均值（MBB）**（2026-11-18；`block_len=0` 按 `max(2,⌊m^(1/3)⌋)` 现算，`m`=残差长度）；`s3_single_filter.step1_ic` 另有 `turnover_top_n`（固定只数 30）/ `turnover_pct_max`（日均双边换手上限，1.0 = 关闭）；`step1_ic.by_freq` 每档 6 键（`t_alpha` 已提出去、四档共用）；`step2_stability` 按切法分组（`regime` / `yearly` / `roll`），三处 `reverse_ratio_max` 与 `min_seg_periods` / `min_rows` **按频率档给四键映射**；`step3_stratify` 四键 `n_groups` / `judge_periods` / `stride_periods` / `mono_min`（后两者按四档给值，单位 = 该因子观测频率的期） | `src/equity_selection/multifactor/config/strategy_config.py`（`_params.train()`） |
| `equity_selection/multifactor/live_ic.yaml` | **线上 IC 衰减监控阈值**（2026-11-12 由 `predict.yaml` 改名，避免与交付物 `predict/<策略>/predict.yaml` 撞名）：`live_ic.{windows,min_periods,min_n,pct_threshold,neg_streak}`。线上选股口径来自训练期交付的 `predict.yaml` 冻结快照，**不在这里** | `src/equity_selection/multifactor/predict/ic.py`（经 `strategy_config.LIVE_IC`；装载 `params.live_ic()`） |
| `equity_selection/multifactor/factor_sets.yaml` | **具名候选集合的成员清单**（`strategy.stock_selection.preprocess.candidates: [set:<名>]`）：**2026-11-18 起为空**（唯一集合 `weekly5` 按用户指令删除，机制保留）：新增一个集合写 `<小写名>: {note, factors: [...]}` 即可；每子类上限 5、`volatility` 放宽到 6，成员一律写 base id（无 `@w`/`@m` 变体） | `src/equity_selection/multifactor/config/presets.py`（`FACTOR_SETS`） |
| `validation/metrics.yaml` | **绩效指标口径**：`risk_free_rate_annual`（年化无风险利率，夏普/索提诺用；年化与回撤不受影响）。改口径要明确「历史读数不可直接比」 | `src/validation/metrics.py` |
| `validation/backtest/engine.yaml` | **回测引擎常量**：`trading_days_per_year`（252）/ `defaults.capital`（10 万）/ `delist_recovery`（0.0）/ `leverage.{margin_rate,max_leverage,no_trade_band}` / `holding_weight.{vol_window,vol_min_periods,w_min_ratio,w_max_ratio}`。**杠杆三键都是固定常量**：`margin_rate` **按市场分档**（`cn: 0.08` / `us: 0.078`，按 `stock_candidates.market` 取）、`no_trade_band` 恒 0.0，实验不可覆盖。`top_n` / `mode` / `start` / `end` / `cost` 属实验可调量，本文件不提供缺省 | `src/validation/backtest/params.py`（唯一装载点 → `MARGIN_RATE_BY_MARKET` / `margin_rate_for()` / `MAX_LEVERAGE` / `NO_TRADE_BAND` 等）、`spec.py`、`weighting/__init__.py`、`src/benchmark/compute.py`（`defaults.capital`） |
| `validation/backtest/targets.yaml` | **达标双门槛**：`targets.min_excess`（+5pp，相对 `primary_benchmark`）/ `targets.mdd_limit`（−40%），判定段 = 整段测试段（样本外）。需求侧来源是 `docs/03_策略研究/需求与约束.md`「唯一目标」节，改这里之前先改它 | `src/validation/backtest/params.py`（→ `MIN_EXCESS` / `MDD_LIMIT`）→ `s6_backtest/stage.py` / `s7_report/wfo_report.py` |
| `validation/backtest/cost.yaml` | **A 股逐项精确口径 `a_share_itemized`（默认）**：佣金 0.025% + 单笔最低 5 元 / 印花税 0.05%（仅卖出）/ 过户费 0.001% / 经手费 0.00341% / 证管费 0.002%（后三项双向）；旧对称档位 `a_share_flat`（0.1%~0.5%）与 `a_share_structured` 保留作历史对照；**美股只保留富途按笔**（`us_brokers.futu` + `us_reg_fees` / `us_defaults`） | `src/validation/backtest/cost/`、`src/benchmark/compute.py` |
| `timings/gates.yaml` | **择时侧门槛表**（与选股 `multifactor/train.yaml` 同构的「阶段 → 步骤」两级）：一段 `common.{rebalance_days,ic_window}` + `s3_single_filter.{step1_ic（按 predict_days 分档）/step2_stability/step3_stratify/step4_tradability}` + `s4_group_filter.{step1_collinearity,step2_fama_macbeth,step3_confirm}` + `s5_rule_learn`（布尔规则学习的事件准入 / 暴露口径 `max_trigger_ratio` / 换手刹车 `min_hold_days`）；二段框架常量 `annualize` / `min_periods.{ratio,floor}`。每块键集由 `load_gates` 精确校验（缺/多都报错） | `src/timings/config/params.py`（`load_gates`）、`src/timings/s3_single_filter/*`、`s4_group_filter/*`、`s6_backtest/runner.py`、`s7_report/report.py` |
| `factor_library/<选股子类>.py`（20 份） | **统一因子库 · 选股侧唯一真身**（2026-11-19 起为 Python 模块）：每个因子一条 `FactorDecl`（11 字段：`id / category / name / lookback_days / inputs / fn / params / freq / notes / equity / timing`），计算方式是**可调用体**（不再是字符串表达式）；`equity=EquitySpec(...)` 给出去极值 / 市值中性 / 行业中性口径，`equity=None` 表示不可选股 | `src/common/factor_operator/dual_form/{decl,catalog}.py` → `equity_selection/multifactor/s2_preprocess/preprocess_core.resolve_table` |
| `factor_library/timing/<择时类别>.py`（13 份） | **统一因子库 · 独属择时**：同样是一个 `FactorDecl`，`equity=None`、`timing=TimingSpec(...)` 给出类别 / 实例参数 / 方向 / 归一窗口 / 去极值 / `needs`（列级依赖）| `dual_form/catalog.py` → `timings/config/sets.py` → `s1_candidates/pool.py::expand_pool`、`timings/factors/factor_registry.load_from_catalog()` |
| `timings/gauge.yaml` | **小微盘温度计（只读看板）的唯一阈值真身**（2026-11-17 新增）：`asset`/`peer` 双载体、`norm.{windows,main,min_periods}` 三档滚动分位（主档 756）、`lights.{cold_below,hot_above}` 红黄绿断点、`dimensions.{liquidity,odds,crowding,fragility}` 的「因子 + 参数 + `hot_when`(原始值越大越热/越冷) + 维度权重」、`relative.items`（**只允许载体私有量**，宏观/宽度/拥挤是共享列，配了会硬拒）、`calibration.{horizon,buckets,labels}` 三个标签（照抄 `变盘点_指标解剖_结案.md` 的 R1/R2/R3，不新造阈值）、`bsadf.enabled`。**不产生仓位** | `src/timings/gauge/gauge.py`（`load_spec` 唯一装载点）→ `scripts/gauge.py` |
| `inference/data_ready.yaml` | **推理层唯一的跨策略运行事实**：① `markets.{cn,us}.data_ready_at`（北京时间，该市场当天最新行情最早可获得的时刻；语义 = **定时器起跑不得早于它**）；② `retry.{attempts,wait_seconds}`（**「数据未到」类失败**才重试：等 N 秒**重新抓数 + 重算**一次，仍失败才发失败邮件，每次运行只发一封）。**只放这两项**：数据新鲜度零容忍、面板重算窗口、报告条数都各有归属（前者是代码不变量，后两者是策略交付物字段）；策略清单也不在这里（`predict/` 目录即登记） | `src/inference/registry.py`（`DATA_READY_FILE` / `load_params`）、根 `predict.py::_retry_data_not_ready`（`retry` 段）、`src/inference/trigger.py::check_units`（smoke 第 22 项）、`s2_data.py`（`options` 快照） |
| `benchmark/official_index.yaml` | **官方指数清单**（2026-11-12 从 `index/pool.yaml` 与代码内表迁入，2026-11-13 精简）：`indices[]` 每条**只有四个键** `key` / `label` / `market` / `codes`。**`codes` = 指数日线文件的代码，不是成分股**（`hs300 → 399300.SZ` 是本机 tushare 的深交所镜像；多写按序探测）。当前 hs300 / zz500 / zz1000 / zz2000 / spx。落盘目录 / 文件名模板 / 取数接口 / 补数命令按 `market` 在 `src/benchmark/official/index_spec.py::MARKET_DATA` 派生（配置里不再写 `path_const` / `path_template` / `interface` / `note` / `fetch_cmd`）；逐指数口径备注在 `::NOTES`。**参与规则写死**：每条自动进 `backtest.benchmark_pool` 与 `backtest.timing_bench` 的可选值（按 `market` 过滤、顺序 = 列表序）。**只抓指数日线，不落成分股** | `src/benchmark/official/index_spec.py`（`load_specs` / `make_index`）→ `registry.py::INDEXES` |
| `equity_candidates/<池名>.yaml` | **每条股票候选池一个文件 = 池口径唯一真身**（2026-11-13 从指数 yaml 拆出）：`key` / `market` / `boards`(短名) / `exclude_st` / `exclude_new_days` / `filters`(带单位) / `guard`(`min_members` + 有序 `relax` 阶梯) / `topk`(排名型，如 smallCap500 / smallFreeCap{500,1k,2k}) / `start` / `label` / `description`。**禁写** `end`（区间末端属实验）与 `weighting` / `etf`（指数层）。策略侧 `stock_candidates: {collection: <池名>, end: ...}` 与基准侧 `benchmark/custom/*.yaml::collection` 都指向它；**`topk` 池两侧都可用**（2026-11-18 起策略侧也允许，代价见手册 §3 / 红线 §6） | 装载 `src/benchmark/custom/pool_rules.py` → 解析 `src/equity_candidates/parse/candidate_fields.py` → 算子 `src/equity_candidates/{resolve,guard}.py` |
| `benchmark/custom/<指数名>.yaml` | **每条自建指数一个文件 = 池 + 加权**：`key` / `label` / `collection`（引用池名）/ `weighting`（`equal`）/ `description` + `etf:` 子块（`key` / `label` / `top_n` / `sort` / `weight` / `description`）。**禁写池字段**（market/boards/exclude_*/filters/guard/topk/start）与 `end`（写了直接报错）。参与规则写死：每条指数自动进对照与择时列表，`etf:` 产物只进对照、不可择时。文件名升序 = 自建部分顺序，文件内指数先于其 ETF。`description` 是构造口径人话（报告 §1.1 原样注入） | `src/benchmark/custom/index_spec.py`（`load_specs` / `make_index` / `make_etf_index`）→ `custom/rules.py`（合并池规则 + 校验 `weighting`）、`custom/{members,build}.py`；加权算子 `src/benchmark/returns.py::pool_compute` / `etf_compute` |
| `data/fetch.yaml` | **数据层每日抓数链路的运行时参数**（2026-11-12 由 `params.yaml` 改名；分节顺序 = 范围裁剪 ①`scope` → ②`probe` → ③`gap` → ④并行 `parallel`/`fundamental`/`capital_flow` → ④.1b 横切 `guard`（`lock`/`session_guard`/`fail_cooling`/`security_filter`）→ ④.1c 门面 `modes`（`lazy_daily_budget`）→ ⑤`fetch_fail`/`security` → ⑦数据源 `cn_kline.baostock_verify`（`enabled`/`sample`/`tol_close`/`tol_amount`/`timeout_sec`）/`us_kline`（含 `force_refresh`）） | `src/data/requirements.py`、`freshness/{probe,gaps}.py`、`store/{fail_state,security}.py`、`refresh.py`、`sources/{guard,modes}.py`、`sources/{tushare/fundamental,tushare/capital_flow,baostock/daily_kline,us_kline_router}.py`、`equity_candidates/universe.py`、`equity_selection/earnings_event/daily_data.py` |
| `data/session.yaml` | **交易时段守卫**（数据只允许在收盘后抓取）：`markets.{cn,hk,us}.{tz,open,close,calendar}`；语义 = `[open, close)` 且当天是交易日才拦、`now >= close` 即放行。例外只走环境变量 `QUANT_ALLOW_INTRADAY_FETCH=1` | `src/data/contract/session.py` → `data/refresh.py`、`scripts/fetch.py`、根 `predict.py`、财报线 `daily_data.py` |

## 装载方式（唯一通道）

`src/common/util/params.py`：

```python
from common.util import params
crit    = params.train()                                  # → equity_selection/multifactor/train.yaml（唯一一份）
live    = params.live_ic()                                # → equity_selection/multifactor/live_ic.yaml
official = params.load("benchmark/official_index.yaml")    # 官方指数清单
smallFreeCapLiq  = params.load("benchmark/custom/smallFreeCapLiq.yaml")      # 某条自建指数（文件名 = 指数名）
```

- **不依赖 cwd**：仓库根由 `src/common/util/params.py` 上溯四层得到；worktree 副本自动读副本内的 `config/`。
- `QUANT_CONFIG_DIR` 可整体改指向；`QUANT_CONFIG_PROFILE=dev` **不切换配置文件**，只让 `strategy_config.is_dev_profile()` 把「小样本切不出期数」降级为告警。
- 缓存键 = `(绝对路径, mtime_ns)`：同进程重复读零成本，改文件后自动失效；fork 的子进程继承已装载的纯 dict。
- 缺文件 / 顶层不是映射 / `extends` 自引用 → 立即报错（带路径与修复提示），**不静默回落**。
- **一份配置只允许一处读**：`validation/backtest/params.py` 与 `inference/registry.py` 都是各自目录的**唯一装载点**，其余模块 import 它们导出的常量 / 合并后的 dict，不各自 `load()`。

## 备份：每次开跑自动快照整棵树（2026-11-05）

阈值不在实验 `train.yaml` / `predict.yaml` 里，所以**每次运行都会把本目录整棵树**
（`config_root()` 解析出的那份；`QUANT_CONFIG_DIR` 指向别处时备的就是那一刻真正生效的那棵）
拷到实验目录 `config_snapshot/config/`，并写 `config_snapshot/manifest.json`
（`entry` / 实验 yaml 路径 / `config_root` / `profile` / 文件清单含 sha256 / `used_files` / `legacy_files`）。

- **四条线共用**：选股与合体（`run_stages`，`entry=train`）、择时（`run_timing`，`entry=timings`）、
  财报回测（`equity_selection/earnings_event/run.py::backtest`，`entry=earnings`）；财报 `daily` 不备（线上每日信号无实验目录）。
- **开跑第一步写**：跑一次几小时，收尾再拷会把中途改过的门槛误记成本次口径；内容未变则不重写，
  有变则旧整树归档到 `config_snapshot/history/config_<mtime>/`。
- 实现 `src/common/util/config_snapshot.py`；自检 `python test/config/test_config_snapshot.py`。
  口径细节见 `docs/03_策略研究/训练_配置与执行链路.md`「开跑前的配置快照」。

## 字段归属：config ⟷ `experiment/keep/train_template/equity_selection/`（**互斥**）

2026-11-03 用户决议：**同一字段只允许一处真身**，且「代码里不留默认值」。

| 类别 | 存放位置 | 代码行为 |
|---|---|---|
| **不可调常量**（筛选阈值、投资目标、监管/券商契约、默认池口径、预处理口径、经验权重先验） | `config/<包名>/*.yaml` | 只读 config；`.py` 内不得出现同名字面缺省；模板不列该字段（实验写即报未知字段） |
| **可调参量**（实验选择、可网格） | `experiment/keep/train_template/equity_selection/` → 各实验 `train.yaml` | 解析期必填（缺键报错），不回退代码常量 |

- 机械校验：`scripts/check_train_template.py` 的 `check_exclusivity()` 把模板与
  **`config/**/*.yaml` 全树**（glob 全扫；benchmark 是「指数定义」域，仍豁免）展平后按
  **同名叶子键**比对，重复即失败（语义不同者登记在 `EXCLUSIVE_ALLOW`，每条必须写理由）。
- **归实验 `train.yaml`（config 侧不写）**：`strategy.stock_selection.group_filter.max_factors`、
  `composite.{anchor,optimizer,risk_parity,weight_schema}`、`strategy.holding_weight` / `position_cap`、
  `split_ratio`、`backtest.cost`、`strategy.{n_holdings,rebalance_frequency}`、
  `stock_candidates.{start,end,filters,exclude_st,exclude_new_days}`、择时参数 `strategy.timings[i].params`、
  财报线信号 5 键（`n_holdings` / `confirm.ma_window` / `confirm.observe_window` / `stop_loss.pct` / `stop_loss.fixed_pct`）。
- **归 config（实验写了即未知字段）**：`s5_composite.experience` / `weight_schema_params.*`、
  因子预处理口径（写在因子库每条 `FactorDecl` 的 `equity=EquitySpec(...)`）、
  `backtest.{max_leverage,margin_rate,no_trade_band}`、`strategy.select.{min_excess,max_drawdown}`、
  `group_filter` 的 `min_inc_t`（联合模型 λ 门槛）与固定多元控制。

## 什么**不**进这里

| 类别 | 留在哪 | 原因 |
|---|---|---|
| 枚举 / 词表（`MODES`、`ORTHO_METHODS`、`FREQS`、`WEIGHT_SCHEMAS`、`STOP_MODES`…） | 代码 | 是「词汇」不是「阈值」，改了要同步分派逻辑 |
| 路径常量 | `src/data/store/config.py` | 数据契约的一部分 |
| 单位换算系数 | `src/data/contract/adapter.py` | 跨源契约 |
| 市场规则（涨跌幅 / 新股无限制窗口，带生效日期） | `src/validation/backtest/limits/` | 监管事实，不是可调参数 |
| 实验选择（池范围、候选因子、持仓数、调仓频率网格） | `experiment/*/train.yaml` | 逐实验变化，不是全局标准 |
| **因子公式内部口径 / 因子定义**（如 F-Score 的 9 项构成与「全齐才出分」、股息率 NaN 是否当 0 分红） | **`config/factor_library/**/*.py`**：每条因子的 `fn` 就是计算方式，与名字/方向/依赖/预处理写在同一条声明里 | 2026-11-19 用户决议（**修订** 2026-11-13 的旧条款）：因子计算方式**必须**登记在因子库里，代码侧只保留装载器（`dual_form/{decl,catalog}.py`）、解释层与共享算子（`common/factor_operator/factors/`）；改 `fn` 等于换了一个因子，必须另开实验重跑七步筛选 |

## 改完必跑

```bash
python scripts/check_train_template.py   # 阈值表 vs 字段注册表/模板一致
python scripts/smoke.py                     # 锚点 + 结构体检
python scripts/dev_check.py --level 0       # 快速导入/解析回归
```
