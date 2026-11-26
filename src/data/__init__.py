
# -*- coding: utf-8 -*-
"""data 采集层：**只管三件事**——下载更新、存储位置、新鲜度与一致性（2026-11-11 用户决议）。

| 职责 | 落点 | 说明 |
|---|---|---|
| **下载 / 更新** | `sources/` + `refresh.py` | 多数据源取数（落盘前统一归一为 tushare 契约）+ 按市场按需的增量编排；`refresh.py` 只有「下载 / 派生 / 校验」步骤 |
| **存储位置与读写** | `store/` | `config.py` 是全仓数据路径常量与采集参数的**唯一真身**；宽表 / 状态位 / 收益宽表 / 估值 / 并发锁 / 失败状态都在这层 |
| **新鲜度与一致性** | `freshness/` | 收盘时段守卫 `session`、源上有没有新数据 `probe`、懒抓水位 `lazy`、本地缺什么 `gaps`、抓对了没有 `verify` |

其余两个模块：`requirements.py`（从策略配置推导「该抓什么 / 够用窗口」）、
`scope.py`（数据层自身的抓数范围上界 = `union_codes ∪ universe_<market>`，只在调用方
没传 `codes` 时兜底并打印口径）。

**不属于本层的：股票集合（2026-11-11 迁出）**
板块池 / 实验池解析 / 全市场名单 / 基础板块池构建 / 抓数名单并集，全部在
`src/equity_candidates/`（`core / resolve / boards / universe / codes / ingest`）。
本层**不得 import `equity_candidates`**——包括 `refresh.py` 步骤表里的模块字符串；
抓数名单由 `equity_candidates.fetch.ingest` 算好后以 `codes=` 参数传进来。
（`scripts/smoke.py` 第 19 项机械校验这条边界。）

分层细节：

  contract/   跨源契约层（零 IO、纯常量/纯函数）
              · adapter.py  源格式 → tushare 契约的**唯一转换点**（vol 手 / amount 千元）
              · board.py    多市场「ts_code → 市场 → 板块」口径的唯一真身
  store/      落盘与读取层（**唯一持有路径常量**）
              · config.py       全仓数据路径常量与采集参数的唯一真身
              · valuation.py    估值 6 列属性（写进日线文件，不是独立数据集）
              · wide_store.py   单票/按日 parquet → 「日期 × 股票」宽表派生缓存
              · universe.py     「每个年片存哪些列」的存储契约（年度候选股 = 列集合）
              · _data_lock.py   data/ 写并发锁（同一时刻只允许一个进程取数）
  freshness/  新鲜度与一致性（见上表）
  sources/    数据源（每个源放**可 import 的取数能力**：`client.py` 取数与限流重试、`fetch_*.py`）
              · tushare/   主力数据源（日线 / 财务 / 估值 / 宏观 / 分钟线）
              · baostock/  分钟 K 线库件（freq=5/15/30/60）
              · futu/      1min K 线、美股/港股名单与 K 线、美股财报（需本机 FutuOpenD）
              · sina/      美股日线（直连新浪 HTTP）
              · akshare/   信用利差 / 美债 / 美股日线等补充源

**分层硬约束**：`sources/` 只依赖 `contract/` + `store/`；`contract/` 不依赖任何其它层；
`store/` 不依赖 `sources/`（token 读取已上提为 `store/config.read_env_token()`）；
**任何层都不 import `equity_candidates`**。禁止把 contract/store 的模块下沉进某个数据源
——那会让其余源反向依赖该源，并破坏「转换点唯一」。

长跑批量编排（抓哪些票、起止日期、跑几轮）属实验侧：放 `experiment/[实验名]/`，
只填参数调这里的函数，不要在本目录下为「换个标的范围/频率」再复制一份脚本。

⚠️ 注意同名区分：本目录 `src/data/` 是**采集代码**；工作区根的 `data/` 是**数据文件**（parquet）。

规范要点（详见 `docs/公共_术语与口径.md`「存储契约与单位口径」章）：
  - 源可以多样，落盘格式只能有一种（tushare 契约）
  - 转换点唯一：`src/data/contract/format_adapter.py`，取数脚本不做格式转换
  - vol 手 / amount 千元；baostock、富途为股 / 元，须在适配层换算
"""
