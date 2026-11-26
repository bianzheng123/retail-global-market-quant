# 地图 · `src/timings/`（择时中立层） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/timings/` 共享层（`s1`~`s7`）与 `config/`、`expr/`、`factors/`、`gauge/`、`strategies/`（六档策略层三包）。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`timings/`（择时中立层）

- **职责**：单资产择时框架（s1~s7 共享步骤 + 六档策略包装 + 门面 `SingleAssetTiming`），与选股正交。
- **可以做什么**：import `benchmark` / `validation` / `data` / `common` / `rendering.html`；策略层 `strategies/*` 之间零 import。
- **不许做什么**：import 任何选股策略包（尤其 `equity_selection.index`，会成环）；共享层 import `strategies/**`。
- **文件树**：
```
timings/
├── asset.py             # SingleAssetTiming 唯一门面
├── block.py             # strategy_timings 唯一契约
├── registry.py          # 策略唯一登记表（字符串表）
├── timing_signal.py     # 择时单组策略基类
├── timing_spec.py       # 择时配置块 + 解析分派
├── timings.py           # 多档择时管理器
├── config/              # 阈值 / 因子库 / 研究类型    ↳ 1.1
├── expr/                # signal: expr 表达式引擎      ↳ 1.2
├── factors/             # 择时因子契约与取数表        ↳ 1.3
├── gauge/               # 小微盘温度计                ↳ 1.4
├── s1_candidates/       # 因子候选池                  ↳ 1.5
├── s2_preprocess/       # 对象装配与分位矩阵          ↳ 1.6
├── s3_single_filter/    # 单因子筛选                  ↳ 1.7
├── s4_group_filter/     # 组合筛选                    ↳ 1.8
├── s5_composite/        # 信号与仓位                  ↳ 1.9
├── s6_backtest/         # 回测辅助与分段绩效          ↳ 1.10
├── s7_report/           # HTML 报告                   ↳ 1.11
└── strategies/          # 六档策略层（三包）                  ↳ 1.12
```

### 1.1 `timings/config/`

- **职责**：择时阈值、框架常量、因子库视图、研究 spec 类型。
- **可以做什么**：纯标准库 + YAML；被 `factors` / 各阶段 import。
- **不许做什么**：import 阶段实现（避免倒挂）；在 `.py` 写死阈值。
- **文件树**：
```
config/
├── params.py            # 阈值 + ANNUALIZE + 小工具
├── sets.py              # 因子库的择时视图
└── study_types.py       # 研究 spec 类型与常量
```

### 1.2 `timings/expr/`

- **职责**：`signal: expr` 的受限表达式引擎（解析 / 原语 / 求值）。
- **可以做什么**：纯计算；被 `strategies/simple` 调用。
- **不许做什么**：执行任意 Python；读盘。
- **文件树**：
```
expr/
├── parser.py            # 语法边界（唯一）
├── primitives.py        # 五个原语
└── evaluate.py          # vars → derived → expr 求值
```

### 1.3 `timings/factors/`

- **职责**：择时因子的契约层（声明 / 注册 / 取数 / 描述）+ 两张取数小表。
- **可以做什么**：调 `common.factor_operator.dual_form`；只读数据。
- **不许做什么**：实现双形态公式（在 `common/factor_operator/factors/`）；写筛选逻辑。
- **文件树**：
```
factors/
├── factor_registry.py   # 因子声明 / 注册 / 取数
└── tables.py            # 取数用两张小表
```

### 1.4 `timings/gauge/`

- **职责**：小微盘温度计（只读看板，不产生仓位）。
- **可以做什么**：读市场状态量；纯计算 0~100 刻度。
- **不许做什么**：下单 / 改仓位；写策略参数。
- **文件树**：
```
gauge/
└── gauge.py             # 温度计计算
```

### 1.5 `timings/s1_candidates/`

- **职责**：择时因子候选池展开（对应选股 s1 的建池）。
- **可以做什么**：读 `config/sets.py`；纯展开。
- **不许做什么**：筛因子（s3）。
- **文件树**：
```
s1_candidates/
└── candidate_pool.py    # 候选池展开
```

### 1.6 `timings/s2_preprocess/`

- **职责**：择时对象装配、样本补足、滚动分位矩阵、PIT 上下文。
- **可以做什么**：调 `benchmark` 取对象；读本地数据。
- **不许做什么**：筛因子；出仓位。
- **文件树**：
```
s2_preprocess/
├── asset_series.py      # 择时对象装配
├── timing_context.py    # PIT 上下文 + 实时 bar
├── matrix.py            # 候选 × 交易日分位矩阵
├── normalize.py         # 原始值 → 滚动分位
├── sufficiency.py       # 样本充足性预检
└── backfill.py          # 往前补抓（子进程）
```

### 1.7 `timings/s3_single_filter/`

- **职责**：择时单因子筛查 ①IC ②稳定性 ③分层 ④换手。
- **可以做什么**：调 `common.factor_operator.s3_single_filter`。
- **不许做什么**：自己写 IC / 稳定性数学；出仓位。
- **文件树**：
```
s3_single_filter/
├── screening.py         # 单因子筛查编排
├── ic.py                # 第 1 步 IC 粗筛
├── stability.py         # 第 2 步稳定性
├── stratify.py          # 第 3 步分层单调性
├── turnover.py          # 第 4 步换手
├── stats.py             # 单因子基础统计
├── evaluate.py          # 研究用评价
└── extreme.py           # 极端分位事件统计
```

### 1.8 `timings/s4_group_filter/`

- **职责**：择时组合筛选（⑤共线 ⑥FMB）+ 六步漏斗汇总。
- **可以做什么**：调 `common.factor_operator.s4_group_filter`。
- **不许做什么**：重写共线 / FMB；定权（s5）。
- **文件树**：
```
s4_group_filter/
├── group_filtering.py   # 阶段编排 + 漏斗汇总
├── collinearity.py      # 第 1 步共线
└── fama_macbeth_filter.py # 第 2 步 FMB
```

### 1.9 `timings/s5_composite/`

- **职责**：择时信号落地——定权、合成、规则、多档位、仓位（唯一 `shift(1)`）。
- **可以做什么**：调 `common.factor_operator.s5_composite`；读训练窗 IC。
- **不许做什么**：回测 / 选参；再位移一次。
- **文件树**：
```
s5_composite/
├── signals.py           # CompositeTiming / LevelsTiming
├── weights.py           # 等权 / 固定 / 最大化 ICIR
├── variants.py          # 档位展开与仓位序列
├── position_plan.py     # 方案 → 仓位（唯一 shift(1)）
├── rules.py             # 信号 → 仓位映射
├── levels.py            # 多档位仓位表
├── expr.py              # 布尔表达式内核
├── rule_learn.py        # 布尔规则学习器
└── pool_screen.py       # 因子池七步筛选 → 等权冻结
```

### 1.10 `timings/s6_backtest/`

- **职责**：择时回测辅助件与分段绩效（训练段 / 测试段）。
- **可以做什么**：调 `validation.metrics` / `validation.backtest`。
- **不许做什么**：重写绩效公式；改仓位。
- **文件树**：
```
s6_backtest/
├── metrics.py           # 分段绩效 11 列
└── scan.py              # 扫描表 / 逐折循环
```

### 1.11 `timings/s7_report/`

- **职责**：择时研究 HTML 报告与产物命名。
- **可以做什么**：调 `rendering.html`；读研究结果。
- **不许做什么**：重算指标；改策略。
- **文件树**：
```
s7_report/
├── artifacts.py         # 产物命名与落盘助手
├── family.py            # 族级汇总报告
└── report.py            # 单研究 HTML 报告
```

### 1.12 `timings/strategies/`（六档策略层，三包）

- **职责**：六档择时策略的 `TimingStrategy` 薄包装；三档算法在共享信号层。
- **可以做什么**：import `timings` 共享层（s1~s7 / `timing_signal`）；调 `registry.py` 注册。
- **不许做什么**：策略目录之间互相 import；共享层 import 本层。
- **文件树**：
```
strategies/
├── multifactor/         # 因子合成档（③④⑤ 过程入口）
│   ├── multifactor.py
│   ├── single_filter_stage.py
│   ├── group_filter_stage.py
│   └── composite_stage.py
├── simple/              # 四档简单策略
│   ├── dual_ma.py       # 双均线择时
│   ├── levels.py        # 多档布尔择时
│   ├── none.py          # 不择时（满仓对照）
│   └── rules.py         # 表达式择时（signal: expr）
└── three_stage/         # 三段式择时
    └── three_stage.py
```
- **下级包**：无。
