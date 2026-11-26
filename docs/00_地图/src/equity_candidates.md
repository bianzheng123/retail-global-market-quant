# 地图 · `src/equity_candidates/`（股票集合） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/equity_candidates/` 根级（板池 / 实验池 / universe / 池步骤）与 `parse/`、`fetch/`。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`equity_candidates/`（股票集合）

- **职责**：股票集合的唯一实现——基础板块池、实验池、全市场名单、抓数名单、池步骤；策略无关、两条策略线共用。
- **可以做什么**：import `data` / `common`；`benchmark` 只允许 `resolve.py` 函数内延迟；`equity_selection` 只允许 `fetch/codes.py` 函数内延迟。
- **不许做什么**：import 策略包 / `timings` / `inference` / `validation` / `equity_selection`；做越界守卫（归 `equity_selection/guard.py`）。
- **文件树**：
```
equity_candidates/
├── equity_candidates.py # 唯一入口（parse / fetch / members）
├── boards.py            # 基础板块池构建
├── build.py             # 候选池构建入口
├── pool_core.py         # PIT 池纯计算核心
├── pool_guard.py        # 池最小成员守卫内核
├── pool_spec.py         # 股票集合配置块
├── pool_types.py        # CandidatePool 不透明门面
├── resolve.py           # 逐日解析 + 门槛 + universe
├── universe.py          # 板块成员并集
├── parse/               # 声明解析                ↳ 1.1
└── fetch/               # 抓数计划与执行          ↳ 1.2
```

### 1.1 `equity_candidates/parse/`

- **职责**：`stock_candidates` 块到结构化 spec 的唯一解析与投影（零 IO）。
- **可以做什么**：纯函数；被 `equity_candidates.py` / `config/` 调用。
- **不许做什么**：读盘 / 决定池成员 / 抓数。
- **文件树**：
```
parse/
├── candidate_fields.py  # 字段解析
├── emit.py              # spec → 可写回 YAML 的块
├── filters.py           # 门槛归一
├── topk.py              # topk 截断解析
└── window.py            # 市场 / 板块 / 起止窗口
```

### 1.2 `equity_candidates/fetch/`

- **职责**：抓数名单（按市场取哪些票）+ 两维计划 + 执行薄壳。
- **可以做什么**：读 `data` 元数据；调 `data.sources` 门面。
- **不许做什么**：自己下载（下载在 `data/sources`）；决定因子 / 字段口径。
- **文件树**：
```
fetch/
├── codes.py             # 按市场取抓数名单
├── plan.py              # 两维抓数计划（唯一构建器）
└── ingest.py            # 计划 → 执行（薄壳）
```
