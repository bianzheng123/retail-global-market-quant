# 地图 · `src/inference/`（线上推理编排） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：线上推理四步（抓数 → 给数字 → 调策略 → 收仓位）与产物落盘 / 报告适配（15 个文件）。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`inference/`（线上推理编排）

- **职责**：跨策略线的统一推理层（四步：抓数 → 给数字 → 调策略 → 收仓位）与产物落盘 / 报告适配。
- **可以做什么**：import 三条策略线、`data`、`common`、`rendering`、`structs`（**唯一允许同时看见三条线的地方**）。
- **不许做什么**：被策略包 / 中立层 import（会成环）；含选股 / 择时数学；落盘之外的副作用（发信在根入口）。
- **文件树**：
```
inference/
├── orchestrator.py      # 四步串联 + 失败隔离
├── discover.py          # 今天要跑哪几条策略
├── registry.py          # method → 策略模块加载器
├── s1_fetch.py          # 第 1 步 增量抓数
├── s2_data.py           # 第 2 步 给数字（DataContext）
├── s3_strategy.py       # 第 3 步 调策略（含模块自检）
├── s4_position.py       # 第 4 步 收最终仓位
├── contract.py          # 信号契约唯一真身
├── inference.py         # 单策略三步门面
├── view.py              # DataContext → View
├── output.py            # 机读 JSON + HTML 落盘
├── report.py            # 人读呈现适配
├── history.py           # 只读历史产物
├── progress.py          # 进度打印
└── trigger.py           # 定时触发声明读取
```
