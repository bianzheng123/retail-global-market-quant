# 地图 · `src/benchmark/`（基准中立层） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/benchmark/` 根级算子与 `custom/`（自建指数）、`official/`（官方指数）。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`benchmark/`（基准中立层）

- **职责**：对照基准的造法与取数——官方指数 / 自建指数 / 运行时池；**定义在 `config/benchmark/*.yaml`，包内只放算子**。
- **可以做什么**：import `equity_candidates`、`data.store.paths`、`common`；补数只走 subprocess 调既有入口。
- **不许做什么**：import 策略 / `timings` / `validation` / `inference`；写指数字面量；自己实现下载。
- **文件树**：
```
benchmark/
├── __init__.py
├── auto_fetch.py        # 自动补数执行器（唯一 subprocess 出口）
├── benchmark.py         # 取对照序列 + 造自建指数
├── data_source.py       # 数据源声明 + loader + 能力矩阵
├── index.py             # 唯一类 Index + IndexContext
├── registry.py          # 装配 + 派生表 + 查询
├── returns.py           # 基准日收益算子（纯计算）
├── runtime_pool.py      # 运行时实验池 pool
├── scope.py             # 配置 → 需要的基准
├── custom/              # 自建指数（逐日建池）      ↳ 1.1
└── official/            # 官方指数（只取日线）      ↳ 1.2
```

### 1.1 `benchmark/custom/`

- **职责**：自建指数（按 YAML 规则逐日建池、算收益、落盘）及模拟 ETF 持仓。
- **可以做什么**：import `equity_candidates`（复用 `resolve_pool` / `st_matrix`）；读 `data.store.paths` 常量。
- **不许做什么**：import 策略 / `validation`；在代码里写死成分或门槛（配置是唯一真身）。
- **文件树**：
```
custom/
├── build.py               # 落盘与重跑入口
├── fetch.py               # 补数入口（subprocess）
├── guard.py               # 池最小成员守卫 + 口径对账
├── index_instances.py     # Index 实例（配置生成）
├── index_spec.py          # 规格读取与工厂
├── members.py             # 成分构建（t-1 无前视）+ ETF 持仓
├── panel_columns.py       # 建池所需宽表常量
├── pool_rules.py          # 候选池规则装载与投影
└── rules.py               # 自建指数规则字典
```

### 1.2 `benchmark/official/`

- **职责**：官方指数（按代码抓指数日线；**不提供成分**）。
- **可以做什么**：读配置造实例；补数走 subprocess。
- **不许做什么**：返回成分（`members()` 恒为空）；在代码里写指数代码。
- **文件树**：
```
official/
├── fetch.py               # 补数入口（subprocess）
├── index_instances.py     # Index 实例（配置生成）
└── index_spec.py          # 规格读取与工厂
```
- **下级包**：无。
