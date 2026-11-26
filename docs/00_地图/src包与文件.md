# 地图 · `src/` 分层与逐包逐文件清单（入口）

> **用途**：`src/` 的分层树 + 包 → 子篇索引表。逐包逐文件清单已按 `src/` 一级目录拆到 `docs/00_地图/src/` 下的 13 篇，一篇只讲一个包。
> **何时读**：先在本页分层树 / 索引表定位到包，再进 `src/<包>.md` 查逐文件意图；判断某能力属于哪一层也先看本页。
> **不要在这里找**：分层**规则**（允许 / 禁止、依赖方向、命名与性能约定、类契约）→ `02_开发infra/源码架构与契约.md`；锚点写法 → `docs/公共_锚点协议.md`；阈值 → 根 `config/*.yaml`。

## 一、分层树与依赖方向

`src/` 内部（四类一目了然）：

```text
src/
├── common/                 # 基础层：只依赖标准库与三方库
│   ├── util/               # 参数装载 / IO / CUDA / 并行 / 邮件 / 快照 / 缓存签名 / 方法名边界 / monitor（旁路事件发射）
│   ├── vocab.py            # 因子库词表唯一真身（纯标准库叶子：数据集 / 频率 / 子类）
│   ├── error/              # 全仓异常族（业务失败 / 行情不可用）
│   └── factor_operator/    # 因子筛选算子（按链路步骤组织）+ dual_form/（统一因子库装载/能力判定/单标的适配）+ factors/（双形态因子公式唯一实现）：s3_single_filter/（ic·stability·turnover·coverage）· s4_group_filter/（collinearity·incremental·folds）+ 跨步基础件 ic_engine.py · hac.py · mbb.py · criteria.py · kernels/（rank·stability 热核）
├── benchmark/              # 中立层：**指数定义在 config、包内只放算子**
│                       #   official/（官方指数：只取日线、不提供成分）/ custom/（自建指数：建池/守卫/落盘/ETF）
│                       #   + index/returns/data_source/auto_fetch/registry/runtime_pool/scope/benchmark
├── timings/                # 中立层：**单个权益资产怎么择时**（s1~s7 共享阶段 + strategies/{multifactor,simple,three_stage} 六档策略
│                       #   + registry.py 唯一登记表 + SingleAssetTiming 门面类；策略之间零 import）
├── structs/                # 契约层：Strategy / StockSelectionStrategy / View / Selection（只依赖标准库）
├── equity_selection/       # 策略层：三条线并列，两两零 import
│   ├── guard.py            #   候选域断言（三条线共用）
│   ├── collect/            #   原始数据采集（按 stock_candidates 抓齐）
│   ├── config/             #   三条线共用配置契约（TrainSpec）
│   ├── multifactor/        #   多因子截面选股
│   ├── earnings_event/     #   财报事件后价格确认
│   └── index/              #   method: index 薄编排（配置 → SingleAssetTiming）
├── data/                   # 数据层：下载 / 存储 / 新鲜度与一致性
├── equity_candidates/      # 股票集合：板池 / 实验池 / 全市场名单 / 抓数名单 / 池步骤
├── inference/              # 编排层：线上推理四步流程
├── rendering/              # 渲染层：html/ + email/，只吃纯数据
└── validation/             # 验证域：回测引擎 + 划分 + WFO + 调参 + 形态判定
```


## 二、包 → 子篇索引表

> 一个包只在一篇子文档里描述一次；下方「子篇」即逐文件清单所在。三个策略线并列、`equity_selection` 的共用层单独成篇。

| 包 | 层次 | 一句话职责 | 逐文件清单 | 篇内主要小节 |
|---|---|---|---|---|
| `common/` | 基础 | 跨业务基础设施 `util/` + 因子筛选算子 `factor_operator/` + 词表 `vocab.py` + 异常族 `error/` | [`src/common.md`](src/common.md) | `vocab.py`、`util/`（含 `util/io/`）、`factor_operator/`、`error/` |
| `benchmark/` | 中立 | 对照基准怎么造：官方指数只取日线、自建指数逐日建池；定义在 `config/benchmark/*.yaml` | [`src/benchmark.md`](src/benchmark.md) | `custom/`、`official/` |
| `timings/` | 中立 | 单个权益资产怎么择时：s1~s7 共享阶段 + 六档策略 + `SingleAssetTiming` 门面 | [`src/timings.md`](src/timings.md) | `config/`、`expr/`、`factors/`、`gauge/`、`s1`~`s7`、`strategies/` |
| `structs/` | 契约 | `Strategy` / `StockSelectionStrategy` / `View` / `Selection` 的定义处（只依赖标准库） | [`src/structs.md`](src/structs.md) | — |
| `equity_selection/` | 策略 | 三条选股线并列 + 共用配置契约 + 候选域守卫 + 原始数据采集 | [`src/equity_selection.md`](src/equity_selection.md) | `collect/`、`config/` |
| `equity_selection/multifactor/` | 策略 | 多因子截面选股：7 阶段链路 + `s2`~`s7` + 因子库 + 监控台 + 线上推理 | [`src/equity_selection_multifactor.md`](src/equity_selection_multifactor.md) | `s2_preprocess/`、`s3_single_filter/`、`s4_group_filter/`、`s5_composite/`、`s6_backtest/`、`s7_report/`、`config/`、`factors/`（含 `panels/`、`runtime/`）、`monitor/`、`predict/` |
| `equity_selection/earnings_event/` | 策略 | 财报事件后的价格确认时机策略：信号 / 进出场 / 回测 / 每日信号 / 报告 | [`src/equity_selection_earnings_event.md`](src/equity_selection_earnings_event.md) | — |
| `equity_selection/index/` | 策略 | `method: index` 薄编排：配置 → `SingleAssetTiming` | [`src/equity_selection_index.md`](src/equity_selection_index.md) | — |
| `data/` | 数据 | 原始数据的下载 / 归一 / 存储 / 新鲜度与一致性；数据集唯一来源 | [`src/data.md`](src/data.md) | `contract/`、`store/`、`freshness/`、`sources/`（含 7 个源子包） |
| `equity_candidates/` | 集合 | 股票集合的唯一实现：基础板块池 / 实验池 / 全市场名单 / 抓数名单 / 池步骤 | [`src/equity_candidates.md`](src/equity_candidates.md) | `parse/`、`fetch/` |
| `inference/` | 编排 | 跨策略线的统一推理层（抓数 → 给数字 → 调策略 → 收仓位）与产物落盘 | [`src/inference.md`](src/inference.md) | — |
| `rendering/` | 渲染 | HTML 报告与邮件正文渲染，只吃调用方拍平的纯数据 | [`src/rendering.md`](src/rendering.md) | `html/`、`email/` |
| `validation/` | 验证 | 所有实验共用的尺子：回测记账内核 + 数据集切分 + WFO + 调参选优 + 参数网格判定 | [`src/validation.md`](src/validation.md) | `backtest/`、`eval_unit/`、`split/`、`tuning/`、`wfo/` |

## 三、读法约定

- 每篇子文档的包小节固定五栏：**职责 / 可以做什么 / 不许做什么 / 文件树 / 下级包**。
- **文件树**：每行一个 `.py`，行尾注释即该文件意图。`__init__.py` 仅在承担聚合导出或契约声明时列出，其余省略。
- 意图取该文件 docstring 首行并压缩，不改语义；有疑问的文件只写其在链路中的位置，不猜功能。
- 取数源（`data/sources/*`）只给一句意图；数据集条目、命令、增量方式见 `src/data/sources/` 各模块 docstring 与 `01_运维/数据_*.md`。
- 子节编号（`1.1` / `1.2`）在各自篇内独立，篇间不复用；篇内 `↳ 1.x` 指同篇小节，`↳ 见 <篇名>.md` 指同目录兄弟篇。
- 层级判据只有一句：**上层可以 import 下层，下层不得 import 上层**（完整表见 `02_开发infra/源码架构与契约.md` §三）。
- 事实来源：`src/` 磁盘实况 + 各文件首行 docstring（2026-11-23 全量核对，2026-11-24 拆篇，2026-11-25 结构变更复核）。
