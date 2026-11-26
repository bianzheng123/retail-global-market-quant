# 地图 · `src/validation/`（验证域：尺子） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/validation/` 根级指标件与 `backtest/`、`eval_unit/`、`split/`、`tuning/`、`wfo/`。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`validation/`（验证域：尺子）

- **职责**：回测记账内核 + 数据集切分 + WFO + 调参选优；**所有实验共用的尺子**。
- **可以做什么**：import `common` / `structs`；被策略层、`train.py` 调用。
- **不许做什么**：import 策略包 / `equity_selection.*` / `data` / `timings` / `index`；认识因子、池、择时。
- **文件树**：
```
validation/
├── metrics.py           # 绩效唯一实现
├── summary.py           # 运行摘要（metrics.json）
├── experiment_folder.py # 实验目录 + 配置快照
├── backtest/            # 记账内核              ↳ 1.1
├── eval_unit/           # 评估单元与样本册      ↳ 1.2
├── split/               # 数据集切分            ↳ 1.3
├── tuning/              # 折循环与选参          ↳ 1.4
└── wfo/                 # 折几何与折产物契约    ↳ 1.5
```

### 1.1 `validation/backtest/`

- **职责**：回测唯一入口与记账（成交 / 成本 / 涨跌停 / 调仓 / 择时仓位）。
- **可以做什么**：import `common` / `structs` / `validation.metrics`；`MetricProvider` 钩子接策略指标。
- **不许做什么**：认识因子 / IC / 池 / 策略名；自己决定权重；乘两次择时仓位。
- **文件树**：
```
backtest/
├── engine.py            # BacktestEngine（唯一入口）
├── backtest.py          # 回测门面（持仓 → 净值）
├── backtest_spec.py     # 回测配置 + EXEC_OFFSET
├── calendar.py          # 迭代单位 → 步序列
├── account.py           # 账户 / 簿记 / 台账
├── simulator.py         # SimulationLoop 记账
├── execution_model.py   # 成交口径
├── panel.py             # 行情张量化上卡
├── market_data.py       # 两段收益 / 价格宽表
├── rebalance.py         # 调仓规划器
├── portfolio.py         # 选股链唯一表达（六段）
├── selection_bridge.py  # Selection → BacktestInput（唯一乘法点）
├── timing.py            # 择时仓位承载对象
├── metrics_api.py       # 策略指标扩展点
├── params.py            # 常量唯一真身
├── delist.py            # 退市日表
├── view.py              # 回测侧 View 构造
├── facade.py            # 门面 + 批量入口
├── cost.py              # 税费成本（唯一实现）
├── fills.py             # 成交口径（类 + 工厂）
├── limits.py            # 涨跌停（开盘封板）判定
└── weighting.py         # 持仓权重方案 + 截面选股
```

### 1.2 `validation/eval_unit/`

- **职责**：评估单元（`EvalUnit`）与样本册（`EvalUnitSet`）。
- **可以做什么**：纯日期区间 + 折窗口转换。
- **不许做什么**：执行策略；落盘。
- **文件树**：
```
eval_unit/
└── eval_unit.py         # 评估单元与样本册
```

### 1.3 `validation/split/`

- **职责**：把一次训练切成若干评估单元并逐个执行（训练流程第 ② 段）。
- **可以做什么**：调 `tuning.split_plan` / `wfo.protocol`；逐样本 `strategy.fit/inference`。
- **不许做什么**：重写切分算法；新建并行层；替策略算指标。
- **文件树**：
```
split/
├── splitter.py          # DataSplitter 执行器
├── core.py              # 底层日期切分
└── split_spec.py        # validation 配置块
```

### 1.4 `validation/tuning/`

- **职责**：折循环、三段行为契约、选参、字段可调性、划分唯一入口、参数网格判定。
- **可以做什么**：调 `wfo` / `select`；纯协调；网格判定只吃调用方给的参数字典。
- **不许做什么**：import 任何策略域；写因子 / 择时逻辑；自己造策略对象。
- **文件树**：
```
tuning/
├── loop.py              # 折循环唯一实现
├── method.py            # 三段行为契约
├── split_plan.py        # 划分唯一对外入口
├── select.py            # 选参唯一实现
├── select_spec.py       # 定稿规则块
├── rank_rule.py         # 排序键取值域真身
├── field_spec.py        # 字段可调性三分法
├── grid_detect.py       # 参数网格判定（参数字典 → 是否出现数组）
└── tuning.py            # 定稿（候选组里挑一组）
```

### 1.5 `validation/wfo/`

- **职责**：折几何、折划分、折产物契约、折串行、样本外汇总。
- **可以做什么**：调 `validation.metrics`；纯函数 + 落盘契约。
- **不许做什么**：import 策略 / 数据 / `timings`。
- **文件树**：
```
wfo/
├── window_spec.py       # 折窗口参数契约
├── windows.py           # 折划分唯一实现
├── protocol.py          # 方法接口 + 折产物契约
├── runner.py            # 折串行执行器
├── report.py            # 样本外汇总
├── metrics.py           # 绩效窗口工具
└── wfo.py               # 滚动验证门面
```
- **下级包**：无。
