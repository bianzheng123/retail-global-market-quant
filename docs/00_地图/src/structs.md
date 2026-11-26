# 地图 · `src/structs/`（结构契约层） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/structs/` 的 `strategy/` 四文件（`Strategy` / `StrategyManager` / `StrategySpec` / `View`）。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`structs/`（结构契约层）

- **职责**：策略抽象层——`Strategy` / `StockSelectionStrategy` / `View` / `Selection` 的定义处。
- **可以做什么**：被策略线、`validation`、`inference` import；只依赖标准库。
- **不许做什么**：import 任何策略包 / 回测 / 切分；在契约里加业务字段（因子、持仓数、成本都不许）。
- **文件树**：
```
structs/
├── __init__.py
└── strategy/
    ├── strategy.py          # 单组参数策略 + Selection 契约
    ├── strategy_manager.py  # 多组参数的管理者
    ├── strategy_spec.py     # 策略公共块
    └── view.py              # 策略唯一输入契约
```
- **下级包**：无（类级契约见 `02_开发infra/源码架构与契约.md` §8.4）。
