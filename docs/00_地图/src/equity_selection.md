# 地图 · `src/equity_selection/`（三条策略线：总述与共用层） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：三条策略线的并列关系与 `guard.py`、`collect/`（原始数据采集）、`config/`（共用配置契约）；三条线各自的逐文件清单见同目录 `equity_selection_multifactor.md` / `equity_selection_earnings_event.md` / `equity_selection_index.md`。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`equity_selection/`（三条策略线）

- **职责**：三条选股线并列（`multifactor` 多因子 / `earnings_event` 财报事件 / `index` 指数择时薄编排）+ 共用配置契约 + 候选域守卫 + 原始数据采集。
- **可以做什么**：import 中立层（`benchmark` / `timings`）、数据层、`validation`、`rendering`、`common`、`structs`。
- **不许做什么**：三条线**两两 import**；策略包 import `inference`；策略侧写折几何 / 成交 / 成本口径（归 `validation`）。
- **文件树**：
```
equity_selection/
├── guard.py             # 策略层候选域断言
├── collect/             # 原始数据采集        ↳ 1.1
├── config/              # 三条线共用配置契约  ↳ 1.2
├── multifactor/         # 多因子线            ↳ 见 `equity_selection_multifactor.md`
├── earnings_event/      # 财报事件线          ↳ 见 `equity_selection_earnings_event.md`
└── index/               # 指数择时薄编排      ↳ 见 `equity_selection_index.md`
```

### 1.1 `equity_selection/collect/`

- **职责**：按 `stock_candidates` 声明的市场 / 板块 / 区间抓齐原始数据（不建因子面板）。
- **可以做什么**：import `data` / `equity_candidates` / `benchmark` / `common`；调 `equity_candidates.fetch.*`。
- **不许做什么**：import 三条策略线；接受策略侧「少抓点」的提示（`needs=None` 保守全跑）；因抓数失败中断。
- **文件树**：
```
collect/
└── raw_data_collector.py  # RawDataCollector（parse / collect / calendar）
```

### 1.2 `equity_selection/config/`

- **职责**：三条线共用的配置契约（`TrainSpec` 六块 + 解析入口 + 字段可调性 + hook）。
- **可以做什么**：import `common` / `equity_candidates` / `timings.block`；方法语义由 hook 注入。
- **不许做什么**：import 三条策略线；在这里写任何策略的阈值。
- **文件树**：
```
config/
├── config_contract.py   # TrainSpec + 池定义
├── grid_spec.py         # 字段可调性唯一真身
├── hooks.py             # 方法专属校验注入点
├── pool_ref.py          # stock_candidates 引用解析
├── stock_candidates.py  # 池块类型分派
└── train_loader.py      # train.yaml 唯一解析入口
```

## 二、三条策略线

子篇路由表见上级索引 [`src包与文件.md`](../src包与文件.md) §二；三条策略线两两零 import，由 `scripts/smoke.py` 第 19 项机械校验；边界判据见 `docs/02_开发infra/源码架构与契约.md` §三。
