# 地图 · `equity_selection/multifactor/`（多因子线） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：多因子线根级 13 个文件与 `s2_preprocess/`、`s3_single_filter/`、`s4_group_filter/`、`s5_composite/`、`s6_backtest/`、`s7_report/`、`config/`、`factors/`（含 `panels/`、`runtime/`）、`monitor/`、`predict/`。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`equity_selection/multifactor/`（多因子线根级）

- **职责**：多因子选股的 7 阶段链路编排 + 策略实现 + 数据访问组件；阶段实现分别在 `s1~s7` 子包。
- **可以做什么**：import `factors` / `s2~s7` / `config` / `predict` / `timings` / `validation` / `benchmark` / `data`。
- **不许做什么**：import 另外两条策略线；在根级文件里重写阶段算法（阶段实现归 `sN_*`）。
- **文件树**：
```
multifactor/
├── stages.py            # 7 阶段函数表 + 直线执行入口
├── strategy.py          # 策略实现（回测/线上共用）
├── multifactor.py       # 策略与管理器
├── multifactor_spec.py  # para 下九个配置块
├── source.py            # FactorSource 数据访问
├── factor_library.py    # 因子库注册/查询/校验
├── data_scope.py        # 交付物 → 抓数需求
├── composite_stage.py   # 步骤 ⑤ 过程入口
├── group_filter_stage.py# 步骤 ④ 过程入口
├── panel_stage.py       # 面板构建与对齐
├── preprocess_stage.py  # 去极值 → 中性化 → 标准化
├── single_filter_stage.py # 步骤 ③ 过程入口
├── s2_preprocess/       # 预处理与面板        ↳ 1.1
├── s3_single_filter/    # 单因子筛查          ↳ 1.2
├── s4_group_filter/     # 多因子筛查          ↳ 1.3
├── s5_composite/        # 定权与合成          ↳ 1.4
├── s6_backtest/         # 滚动样本外回测      ↳ 1.5
├── s7_report/           # 定稿与报告          ↳ 1.6
├── config/              # 产物路径/参数/交付物 ↳ 1.7
├── factors/             # 因子库与面板        ↳ 1.8
├── monitor/             # 训练监控看板        ↳ 1.11
└── predict/             # 线上推理            ↳ 1.12
```

### 1.1 `multifactor/s2_preprocess/`

- **职责**：预处理（去极值 / 中性化 / 标准化）+ 因子面板构建。
- **可以做什么**：调 `common.factor_operator.s2_preprocess`；读因子面板与上下文。
- **不许做什么**：定义阈值（配置是唯一真身）；在这里筛因子。
- **文件树**：
```
s2_preprocess/
├── panels.py            # 阶段主文件：预处理 + 建面板
├── preprocess_context.py# 预处理上下文装配
├── preprocess_core.py   # 去极值 / 行业 / 市值中性
├── processor.py         # learn / infer Processor 抽象
└── zscore.py            # 截面标准化
```

### 1.2 `multifactor/s3_single_filter/`

- **职责**：单因子筛查（IC / 稳定性 / 分层 / 换手）+ 覆盖率缺口与筛选缓存支撑。
- **可以做什么**：调 `common.factor_operator.s3_single_filter`；读面板、写筛选缓存。
- **不许做什么**：自己实现 IC 数学（中立层唯一）；做多因子取舍（s4）。
- **文件树**：
```
s3_single_filter/
├── screening.py         # 单因子筛查实现库
├── ic_screen.py         # 第 1 步 IC 粗筛入口
├── ic_engine.py         # IC 检验选股侧入口
├── stratify.py          # 第 3 步分层回测
├── turnover.py          # 可交易性门槛
├── fwd_panels.py        # 前向收益面板
├── evidence.py          # 分段 IC 独立证据
├── freq_grid.py         # 混频网格上下文
├── coverage_gap.py      # 覆盖率缺口归因
├── coverage_fix.py      # 覆盖率补抓编排
├── panel_io.py          # 面板读取 / 预处理 / 缓存
├── payload.py           # 筛选缓存签名与序列化
├── state.py             # 只读上下文与耗时账
└── workers.py           # 并行 / 批处理提交目标
```

### 1.3 `multifactor/s4_group_filter/`

- **职责**：多因子取舍（IC 相关 + FMB 收敛）。
- **可以做什么**：调 `common.factor_operator.s4_group_filter`；复用 s3 基础设施。
- **不许做什么**：重写共线 / FMB 数学；在这里定权（s5）。
- **文件树**：
```
s4_group_filter/
├── group_filtering.py   # 阶段主文件
├── ic_corr.py           # 因子 IC 相关
└── converge.py          # 最终因子集收敛（FMB）
```

### 1.4 `multifactor/s5_composite/`

- **职责**：定权与合成打分（含折内训练 `fit`）。
- **可以做什么**：调 `common.factor_operator.s5_composite`；读训练窗 IC / 面板。
- **不许做什么**：回测 / 选参；改因子值。
- **文件树**：
```
s5_composite/
├── fit.py               # 折内训练组合唯一入口
├── compose.py           # 合成阶段实现
├── score_panels.py      # 合成面板与定权编排
├── scoring.py           # 加权合成打分（训练/线上同源）
├── weights.py           # 定权方案
├── combo_ic.py          # 组合 IC / ICIR / NW-t
├── factor_stats.py      # 单因子收益风险画像
├── optimizer.py         # 配权优化器内核
└── risk_parity.py       # 风险平价（ERC）
```

### 1.5 `multifactor/s6_backtest/`

- **职责**：滚动样本外回测阶段（折几何 + 三段行为 + 行情装配 + 折外汇总）+ **终测链路**（2026-11-23）。
- **可以做什么**：调 `validation.backtest` / `validation.wfo` / `validation.tuning`；import `benchmark` / `data`。
- **不许做什么**：重写回测记账 / 折循环 / 成交口径；在策略层装择时对象行情（见 `02_开发infra/源码架构与契约.md` §8.6 G1）；
  在 `holdout.py` 里选参或改折几何（选参在 `select_valid`，折几何由 `common.yaml::holdout` 派生）。
- **文件树**：
```
s6_backtest/
├── run_backtest.py      # 训练侧阶段唯一入口（折几何 + 编排）
├── strategy.py          # 三段行为实现（现状）
├── market.py            # 行情装配（全轴一次 / 按折切片）
├── single.py            # 折内单次回测参数摆放
├── report.py            # 折外汇总（无测试段时改出 valid_summary / picks_consistency）
├── aggregate.py         # 样本外拼接 + 主基准（无折外曲线时只写参数卡）
├── holdout.py           # 终测链路：2 折滚动、每折完整重训、三条件判定、集合批量
├── benchmark.py         # 择时对象行情装配（现状，见 G1）
├── combos.py            # 组合数护栏
├── strategy_metrics.py  # 策略专属指标（MetricProvider）
└── artifact_schema.py   # 折产物 schema + 曲线列名
```

### 1.6 `multifactor/s7_report/`

- **职责**：定稿交付物（`predict.yaml` + 因子面板）+ 训练侧 HTML 报告 + **终测报告**（2026-11-23）。
- **可以做什么**：调 `rendering.html`；读 `result/s6_backtest/` 与 `result/holdout/`。
- **不许做什么**：重算指标；改策略参数（定稿来自 s6 折产物）；手改 HTML。
- **文件树**：
```
s7_report/
├── strategy_delivery.py # 生成 predict.yaml + 预生成面板
├── wfo_report.py        # 训练侧报告（judge_basis=wfo_oos / train_valid_only 两分支）
└── holdout_report.py    # 终测报告（单策略 + 集合横向；只读产物、不重算）
```

### 1.7 `multifactor/config/`

- **职责**：多因子专属配置与产物契约（产物路径 / 参数真身 / 表头 / 交付物校验）。
- **可以做什么**：读根 `config/`；被多因子各阶段 import。
- **不许做什么**：import 另两条策略线；把阈值写死在 `.py`。
- **文件树**：
```
config/
├── adapter.py           # 池口径 + 四块校验 hook
├── artifacts.py         # 产物路径唯一真身
├── field_labels.py      # CSV 表头中英映射
├── inputs.py            # TrainInputs（跑一次的输入）
├── presets.py           # 因子面板目录契约
├── result_tables.py     # 因子表按频率分片
├── strategy_config.py   # 策略参数唯一真身
└── strategy_schema.py   # predict.yaml 方法级校验
```

### 1.8 `multifactor/factors/`

- **职责**：因子库（声明 / 注册 / 面板 / 运行时）。
- **可以做什么**：调 `common.factor_operator.dual_form` 与 `factors`；读写因子面板。
- **不许做什么**：写筛选 / 定权逻辑；在这里实现双形态公式（公式在 `common/factor_operator/factors/`）。
- **文件树**：
```
factors/
├── declaration.py       # 因子声明契约
├── enums.py             # 词表（re-export `common.vocab` + 选股专属表）
├── factor.py            # 唯一具体因子实现
├── factor_base.py       # 因子抽象基类
├── warmup.py            # 逐因子预热天数
├── panels/              # 面板取数与缓存      ↳ 1.9
└── runtime/             # 面板计算运行时      ↳ 1.10
```

### 1.9 `multifactor/factors/panels/`

- **职责**：因子面板的构建、读取、缓存、健康度。
- **可以做什么**：读写 `presets` 面板路径；调 `runtime` 算子。
- **不许做什么**：在读取时改口径（预处理归 s2）；跳过新鲜度校验。
- **文件树**：
```
panels/
├── board.py             # FactorBoard（取数与缓存入口）
├── health.py            # 面板健康度判据
├── panel_builder.py     # 声明式构建面板
└── updater.py           # 全市场口径面板生成
```

### 1.10 `multifactor/factors/runtime/`

- **职责**：因子计算的运行时（上下文 / 算子 / 频率 / 掩码 / 预热 / 库算子）。
- **可以做什么**：读宽表与财务面板；纯计算。
- **不许做什么**：写因子面板文件（归 `panels`）；做筛选判定。
- **文件树**：
```
runtime/
├── behavior_engine.py   # 行为因子引擎
├── capital.py           # 资金行为面板
├── factor_context.py    # 因子上下文装配
├── factories.py         # 共享扫描类因子工厂
├── freq.py              # 频率采样唯一实现
├── index_close.py       # 沪深300 收盘单点加载
├── library_ops.py       # 因子库算子出口
├── lookback.py          # 逐因子预热窗口
├── mask.py              # 点时池掩码
├── operators.py         # 价量算子库
└── shared_formulas.py   # 跨子类复用公式
```

### 1.11 `multifactor/monitor/`

- **职责**：多因子监控台**服务端**（只读：事件聚合 / 进程扫描 / FastAPI 路由 / 前端静态资源）。
- **可以做什么**：只读事件、进程与 `data/cache`；前端 Vue 3 免构建单页，顶部三个一级栏目
  「运行概览 / 因子看板 / 因子组合看板」，栏目内再按 `line` 分「选股多因子 / 择时多因子」。
  **「因子看板」与运行无关**：数据来自 `config/factor_library`（声明）+ `data/cache/factors`（面板）+
  `data/cache/screen/ic`（IC 序列），实现全在 `src/data/store/factor_inspect.py`。
- **不许做什么**：影响训练主链路；写 `result/`；写任何缓存文件；**不负责发射**（发射器在
  `src/common/util/monitor.py`，因为择时线 `timings/` 是中立层，不能 import 本包）。
- **文件树**：
```
monitor/
├── store.py             # 事件流读取与聚合（run.line / combo_table；不再聚合因子表）
├── proc_scan.py         # 本机进程 / systemd 单元 / 生产日志扫描
├── server.py            # FastAPI create_app()（路由 + /static；因子三条只读路由转发 factor_inspect）
└── static/              # 单页外壳 + 样式 + Vue 运行时 + 应用模块
    ├── index.html       # #app 挂载点 + vendor/vue.global.prod.js + js/main.js(module)
    ├── css/style.css    # 深色终端风（自包含）
    ├── vendor/vue.global.prod.js  # Vue 3 运行时（含模板编译器，离线内置）
    └── js/              # main.js / store.js / api.js / columns.js / cells.js / format.js / sort.js
        └── components/  # TopNav / LineSwitch / OverviewView / FactorBoard / FactorTable
                         # YearlyTable / YearBoard / ComboBoard
```

### 1.12 `multifactor/predict/`

- **职责**：多因子线上推理（每日选股 / IC 监控 / 策略登记表读取）。
- **可以做什么**：读 `predict/*/predict.yaml` 与预生成面板；只读。
- **不许做什么**：训练、改面板、写回交付物。
- **文件树**：
```
predict/
├── predict.py           # 每日上线选股引擎
├── ic.py                # 因子 IC 在线衰减监控
└── registry.py          # predict/ 目录 → 并集
```
