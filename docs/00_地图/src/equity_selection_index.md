# 地图 · `equity_selection/index/`（指数择时薄编排） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`method: index` 的薄编排（4 个文件）：配置 → `SingleAssetTiming`。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`equity_selection/index/`（指数择时薄编排）

- **职责**：`method: index`——单一指数 / 大盘买入持有 + 可选择时，转调 `SingleAssetTiming`。
- **可以做什么**：import `benchmark` / `timings` / `validation` / `common` / `equity_selection.config`。
- **不许做什么**：写择时算法；import 多因子 / 财报线。
- **文件树**：
```
index/
├── study.py             # 配置 → IndexStudySpec → SingleAssetTiming
├── index.py             # 指数线（买入持有）
├── strategy.py          # 策略实现（唯一一份）
└── delivery.py          # 交付物组装与校验
```
- **下级包**：无。
