# retail-ashare-quant

个人零售 **A 股量化交易模型**：主板 + 创业板的多因子模型，机械自动执行、不引入主观判断。

- 达标目标：**整段测试段几何超额 ≥ +5pp 且 整段 MDD ≥ −40% 且 逐年每年超额 ≥ +5pp**（三条并列，定义见 `docs/03_策略研究/需求与约束.md`「唯一目标」）。
- 本金 10 万 + 月供 2000 元/月，**不使用杠杆**。
- 交易成本：多档位费率 + 单笔最低佣金，参数真身 `config/validation/backtest/cost.yaml` / `src/validation/backtest/cost/`（默认单边 0.2%）。

> **需求唯一权威**：`docs/03_策略研究/需求与约束.md`（定位 / 目标 / 资金 / 优化目标 / 成本口径 / 研究方法）。本 README 只做项目门面，不重复需求细节。

## 入口

全部入口共四类，**`src/` 内没有任何命令行**（2026-11-02 起，`smoke.py` 第 16 项机械守卫）：

```bash
# ① 训练（唯一入口；只有 --config，运维动作见下方其它入口）
python train.py --config experiment/<实验名>/train.yaml   # 建池→因子→筛选→合成→回测→predict.yaml→报告
python test/stages.py <yaml> s3                              # 只跑某一步（s1~s8）
python test/report.py <yaml>                                 # 只重出 HTML 报告
python test/macro_diagnostics.py <yaml>                      # 宏观敏感度诊断（不属 s1~s8）

# ② 推理（唯一入口；只有 --strategy / --no-mail）
python predict.py                                            # 抓数→面板→当日选股→落盘→IC 监控→邮件

# ③ 测试与自检 / 调试入口
python test/run_all.py                                        # 全部自检；单步调试 python test/stages.py <yaml> s3
python test/predict_ic.py --strategy <predict.yaml>          # 只补跑因子 IC 监控（不抓数、不选股、不发信）

# ④ 长期运维（scripts/，白名单在 smoke.py）
python scripts/fetch.py build --config <策略配置>              # 唯一数据入口：建池 + 抓数 + 因子面板（按策略区间）
python scripts/fetch.py build --benchmark smallFreeCapLiq               # 只重跑小市值低流动指数（含模拟 ETF）
python scripts/fetch.py --help                                # 手工取数 / 数据层运维（补数、缓存、锁状态）
python train.py --config <配置>                               # 策略回测唯一入口（多因子 / 财报事件按配置结构分派）
python predict.py --strategy <策略名>                          # 线上每日推理（唯一入口）
python scripts/smoke.py                                       # 集成体检（提交前必跑）
```

## 目录

```
├── CODEBUDDY.md        # 索引入口（一屏速览：硬约束速览 + 任务三分流 + src 分层 + 已否证路径 + 按任务找文档）
├── train.py / predict.py
├── docs/               # 规范与手册（唯一导航 docs/README.md；三册互不引用）
│   ├── 公共_术语与口径.md / 公共_锚点协议.md
│   ├── docs篇目.md     # 全 docs 篇目总表 + 代码域 → 该读哪篇
│   ├── 00_地图/      # 导航层（目录类事实）：仓库顶层 / src 逐文件 / data 目录
│   ├── 01_运维/        # 运维与运行手册 + 数据_*.md（台账/采集/阈值/审计）+ 硬约束·运维册
│   ├── 02_开发infra/   # 源码架构 / 模块_*.md / 工程与目录 / 可读性 / 工作流 / 汇报 + 硬约束·infra 册
│   └── 03_策略研究/    # 需求与约束 / 自动研究要求 / 训练_*.md（8 篇）/ 参数依据 / 温度计 + 硬约束·研究册
├── src/                # 公共可复用能力（数据源 / 因子库 / 回测 / 择时）
├── experiment/         # 实验专属参数（train.yaml）+ 报告 + 结果；唯一入库子目录 keep/
├── research/           # 探索研究：允许研究专属脚本 + 报告；唯一入库子目录 keep/
├── scripts/            # 长期运维代码（手工取数 / 财报支线 / smoke / 校验 / 定时任务，只 import src/）
├── data/               # 全部数据文件（不入库）
└── log/                # 定时任务日志（不入库）
```

## 数据与结果

`data/`（原始数据）、`experiment/`（除 `experiment/keep/` 外）与 `research/`（除 `research/keep/` 外）
体积大、可再生成，已被 `.gitignore` 排除。
实验结论去 `experiment/[实验名]/README.md`，研究结论去 `research/[研究名]/README.md`；数据从哪来、怎么重建去 `docs/01_运维/数据_数据集清单_目录级.md` 与 `数据_重建与盘点.md`。

## 先读什么

- 想跑起来 → `docs/03_策略研究/训练_配置与执行链路.md` 的「四种跑法」+ `experiment/keep/train_template/equity_selection/`（字段字典）。
- 想动数据 / 换源 → `docs/01_运维/数据_数据集清单_目录级.md` / `数据_采集手册_*.md`；口径见 `docs/公共_术语与口径.md`。
- 想加实验 / 放代码 → `docs/02_开发infra/工程与目录约定.md`（实验零脚本，只写 YAML）。
- 想探究某个变量为什么有效 → `research/[研究名]/` + `docs/02_开发infra/工程与目录约定.md`「任务三类分流」（研究允许自带脚本，但优先 `import src/`）。
- 要提交 / 多 session 并行 → `docs/02_开发infra/开发工作流.md` + `.agents/skills/git-workflow/SKILL.md`。
