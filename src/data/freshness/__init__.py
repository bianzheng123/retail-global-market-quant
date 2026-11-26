# -*- coding: utf-8 -*-
"""freshness 新鲜度与一致性层（2026-11-11 按用户决议新增）。

`src/data/` 只负责三件事：**下载更新**（`sources/` + `refresh.py`）、
**存储位置与读写**（`store/`）、**新鲜度与一致性**（本层）。股票集合不在这里
（板块池 / 实验池 / 全市场名单 / 抓数名单并集 → `src/equity_candidates/`），
本层也**不得 import `equity_candidates`**。

| 模块 | 回答什么问题 | 是否写盘 |
|---|---|---|
| `session.py` | 「现在能不能抓」——交易时段守卫（盘中不写半根 bar）、最近已收盘交易日 | 否（口径真身 `config/data/session.yaml`） |
| `probe.py` | 「源上到底有没有新数据」——低频数据集只读探测（每集 ≤2 次接口） | 否 |
| `lazy.py` | 「这一步今天要不要跑」——懒抓水位 + 最小间隔 + 每日额度 | 写水位 `meta/watermark_lazy.json` |
| `gaps.py` | 「本地缺什么」——票级 / 报告期级 / 字段级缺口扫描 | 否（只读） |
| `verify.py` | 「抓对了没有」——名单覆盖、日线覆盖、OHLC、停牌缺失、复权因子连续性 | 写 `log/data/reports/verify_report.json` |

**分工边界**：本层只判断「新不新、全不全、对不对」，不判断「该抓哪些票」
（名单由 `equity_candidates.fetch.codes` 给出、由编排层传入），也不实现任何池口径。
`gaps.py` / `verify.py` 需要「全市场活跃票」时只读数据层自身上界
（`config.UNION_CODES ∪ 交易所清单代码`；全市场名单已于 2026-11-15 下线），不认识股票集合包。
"""
