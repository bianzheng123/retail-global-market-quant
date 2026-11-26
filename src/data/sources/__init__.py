
# -*- coding: utf-8 -*-
"""sources 数据源层：**一个源一个目录，一个数据集一个文件**（2026-11-12 重构后的定式）。

## 目录结构

| 位置 | 放什么 |
|---|---|
| `tushare/` | 主力数据源（清单 / 估值 / 日线 / 财务 / 资金 / 期货 / 宏观 / 宽度）；**契约基准源**，其落盘格式即存储契约 |
| `baostock/` | 分钟 K 线库件（`minute_kline.py`）+ 只读第二源校验件（`daily_kline.py`，不落数据集） |
| `futu/` | 1min / 港美日线 / 港美清单 / 美股财报 / 美股成分池 / 指数快照（需本机 FutuOpenD） |
| `sina/` | 美股日线主源（直连 HTTP，含成交额）+ 美股指数日线 |
| `akshare/` | 信用利差 / 美债 10Y + 东财美股日线备源实现 |
| `us_kline_router.py` | **跨源门面**（不属任何单源）：美股日线探针选源 → 等发布 → 委派落盘器 |
| `us_shard.py` | **存储派生**（不联网）：美股按票目录 → `us_daily` 分片归并 |
| `api.py` | **取数契约**：`FetchResult` / `CANONICAL_PARAMS` / `norm_codes` / `norm_window` / `acquire_lock` / `release_lock` |
| `registry.py` | **数据集注册表**：数据集 → 源 / 模块 / 入口 / 参数 / 市场 / 文档锚点（唯一真身） |
| `guard.py` | **横切检查层**：取数锁 / 交易时段守卫 / 退市与失败冷却过滤 / 成功解除冷却；`run_entry()` 是「查注册表 → 包 guard → 调入口 → 归一 `FetchResult`」的唯一执行器 |
| `modes.py` | **三接口门面**：`incremental()` / `full()` / `lazy()`（模式到入口参数的映射只此一处；懒抓走 `freshness.lazy` + `freshness.probe` 并写水位） |

## 命名与接口约定

1. **文件名 = 数据集**（不再有 `fetch_` 动词前缀）：`tushare/fundamental.py` → `fundamental.py`、
   `tushare/index_valuation.py` → `index_valuation.py`。
   `fetch_*` 只保留为**函数名**（`fetch_kline` / `fetch_fundamental`），因为一个模块可能
   覆盖同一数据集的多个动作（`capital_flow` 的 margin/moneyflow/holder、`fundamental` 的四张表）。
2. **入口形态统一**（`api.py`，由 `registry.validate()` 与 `scripts/smoke.py` 机械校验）：
   keyword-only 参数、只声明自己支持的规范参数族、返回 `FetchResult`；
   调用方**不再**先构造 `(pro, limiter)` 再传进来（入口内部自建）。
3. **新增源/数据集只改一处**：加一条 `registry.SourceEntry`，`data/refresh.py` 的步骤表与
   `scripts/fetch.py` 的分派自动跟上；漏登记 → `registry.validate()` 与 smoke 直接红。

⚠️ 非契约基准源（baostock / futu / sina）落盘前**必须**经 `contract/adapter.py` 归一
   （vol 股 → 手、amount 元 → 千元；美股例外 vol=股 / amount=美元），禁止源特有格式透传。

⚠️ 包名陷阱：`tushare` 与第三方库同名，**不要把 `src/data/sources` 加进 sys.path**
   （否则 `import tushare` 会解析到本包）。脚本只把 `src` 加入路径，按
   `from data.sources.tushare import kline` 访问。

依赖方向：本层可 import `data.contract` / `data.store`，反之禁止；
`api.py` / `registry.py` **不 import 任何源模块**（源模块反过来依赖它们），
`api.py` 也不 import `registry.py`（纯契约零依赖，门面在 `modes.py`/`guard.py`）；
`guard.py` 可 import `{api, registry, store}`，并对 `data.freshness.session` 做**延迟 import**
（收盘守卫是抓数前置条件，与 `futu/index_quote.py` 同例）。
"""
