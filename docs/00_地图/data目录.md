# 地图 · `data/` 目录与采集分层

> **用途**：`data/` 一级/二级目录怎么分、每个目录装什么、采集层目录怎么分层、`cache/` 放什么、运行产物落哪。
> **何时读**：找数据、加数据集、判断某个 parquet 该落哪个目录、判断某个目录是抓取件还是派生件。
> **不要在这里找**：数据集条目与 `DATA-ANCHOR`（数据台账）→ `01_运维/数据_数据集清单_目录级.md` / `数据_数据集清单_文件级.md`；采集脚本小节 → `01_运维/数据_采集手册_*.md`；存储契约与单位 → `docs/公共_术语与口径.md` §三；`src/data/` 逐文件意图 → 同目录 [`src/data.md`](./src/data.md)。

## 一、一级目录 = 功能域（二级 = 市场 + 频率）

判据只有一条：**只能由外部数据源抓取的**进 `kline` / `fundamental` / `macroeconomic` / `sentiment` / `capital` / `futures` / `credit` / `rates` / `realtime` / `meta`；**凡能由上述数据算出来的**（因子面板、预处理面板、筛选统计、择时信号、温度计）一律进 `cache`。

| 一级 | 内容 |
|---|---|
| `kline/` | 行情：A 股日线宽表 `ashare_daily/`、美股日线宽表 `us_daily/`、港股日线 `hk_daily/`（尚未采集）；指数 `ashare_daily_index/`、`ashare_daily_index_basic/`、`us_daily_index/`、`hk_index_daily/`、`hk_index_valuation/`；分钟线 `ashare_5min/` |
| `fundamental/` | 基本面：`ashare_finance/`（财务四表，一票一文件）、`us_earnings/{calendar,by_code}/` + `events.parquet`（美股财报事件） |
| `macroeconomic/` | 宏观 8 个序列：`cn_m` / `cn_cpi` / `cn_ppi` / `cn_pmi` / `cn_gdp` / `sf_month` / `shibor` / `risk_free` |
| `sentiment/` | 情绪：`breadth/`（周度宽度 + 日频宽度 + 日频拥挤度 + 断点缓存）、`qvix/`（50ETF / 300ETF 期权波指）、`limit_up_pool/`（涨停 / 炸板 / 强势 / 跌停四池当日快照） |
| `capital/` | 资金面：`margin.parquet`（两融余额）、`margin_detail/`（个股两融明细）、`moneyflow/`（个股资金流）、`holder_num/`（股东户数）、`southbound/daily.parquet`（南向日频净买入） |
| `futures/` | 股指期货：`basis_daily.parquet`（当月合约基差，含基差率与年化）、`holding_daily.parquet`（当月合约会员净持仓）、`contracts/` 与 `holding/`（单合约缓存，存在即跳过） |
| `credit/` | 信用利差：`credit_spread.parquet`（AAA 中短票 5Y − 国债 5Y）+ `raw/`（中债收益率曲线按年分片） |
| `rates/` | 海外利率：`us_treasury.parquet`（美债收益率曲线） |
| `realtime/` | 实时快照：`index_quote.parquet`（收盘后指数当日 bar，供推理链路补「当日未收盘 bar」） |
| `meta/` | 名单、口径与元信息：板块池 `board_pools/`、证券状态 `security_status/`、年度候选集合 `universe_by_year*/`、回购 `repurchase/`、各类名单与映射、自建风格指数池、体检水位与报告 |
| `cache/` | 可派生中间产物：`factors/`（因子面板）、`prep/`（预处理面板）、`screen/`（四步筛选统计）、`limit_up/`（日频涨停图谱）、`gauge/`（小微盘温度计）、`sec/`（SEC 全量包缓存）、`timing/`（择时信号） |

运行产物（抓取失败清单、断点进度、体检报告、迁移 manifest）落 `log/data/`，不进 `data/`。
落点真身：`src/data/store/paths.py`（路径常量唯一真身；市场根映射 `MARKET_DAILY_DIRS = {"cn": ashare_daily, "us": us_daily, "hk": hk_daily}`）。

## 二、目录结构（数据集视角）

### 2.1 目录结构总览

```
data/
├── kline/
│   ├── ashare_daily/                 A 股日线宽表（cn 市场根，一字段一目录，**唯一存储形态**）
│   │   ├── raw_open/ raw_close/ raw_pre_close/ raw_vol/ raw_amount/   不复权 OHLCV（5 张）
│   │   ├── hfq_open/ hfq_high/ hfq_low/ hfq_close/                    后复权（4 张，本地 raw × adj_factor）
│   │   ├── adj_factor/                                                复权因子（只含字段分片，无按票文件）
│   │   ├── mv_total_mv/ mv_circ_mv/ mv_turnover_rate/ mv_total_share/ pb/ dv_ttm/   估值 6 张
│   │   ├── status/                                                    状态位掩码（LISTED / TRADED / ST / ZERO_VOL）
│   │   └── _meta.json                                                 市场级索引（字段清单 / 末交易日 / 增量年份）
│   │       每个字段目录 = `<年>.parquet`（冻结，444）+ `incremental/<年>.parquet` + sidecar + `_index.json`
│   ├── ashare_daily_index/           指数日线（{ts_code}.parquet，一指数一文件）+ index_300.parquet（Fama Rm / 因子面板 mkt_ret）
│   ├── ashare_daily_index_basic/     指数每日估值（trade_date / pe / pe_ttm / pb / turnover_rate，一指数一文件）
│   ├── ashare_5min/                  5 分钟线（一票一文件，baostock）
│   ├── us_daily/                     美股日线宽表（us 市场根）：raw_*/ hfq_*/ adj_factor 字段分片 + 按票 raw/ hfq/ adj_factor/ 暂存
│   ├── us_daily_index/spx.parquet    美股指数日线（标普500，择时训练对象）
│   ├── hk_index_daily/               港股指数日线（{HSI,HSTECH}.parquet，东财，无量列）
│   ├── hk_index_valuation/           港股指数估值（hsi / hstech 周频 PE-TTM + hsi_monthly_static 月度静态 PE）
│   └── hk_daily/                     港股日线（hk 市场根；**尚未采集**，目录不存在）
├── fundamental/
│   ├── ashare_finance/               A 股财务四表（一票一文件）
│   └── us_earnings/                  美股财报事件：calendar/<year>（全市场日历）、by_code/<ts_code>（个股财期与公布时刻）、events.parquet（每股每财期一行）
├── macroeconomic/                    宏观 8 个序列单文件：cn_m / cn_cpi / cn_ppi / cn_pmi / cn_gdp / sf_month / shibor / risk_free
├── sentiment/
│   ├── breadth/                      周度宽度 breadth + 断点缓存 breadth_ckpt + 日频宽度 breadth_daily + 日频拥挤度 crowding_daily
│   ├── qvix/                         期权隐含波动率指数（{50ETF,300ETF}.parquet）
│   └── limit_up_pool/                东财涨停 / 炸板 / 强势 / 跌停四池当日快照（{kind}_{YYYYMMDD}.parquet）
├── capital/                          资金面
│   ├── margin.parquet                两融余额
│   ├── margin_detail/                个股融资融券明细（按年切片）
│   ├── moneyflow/                    个股资金流（按年切片）
│   ├── holder_num/                   股东户数（按票）
│   └── southbound/daily.parquet      南向日频净买入（亿元）
├── futures/                          股指期货
│   ├── basis_daily.parquet           当月合约 vs 现货，含基差率与年化基差率
│   ├── holding_daily.parquet         当月合约会员净持仓
│   ├── contracts/                    单合约日线缓存（{ts_code}.parquet，存在即跳过）
│   └── holding/                      单合约持仓缓存（{ts_code}.parquet）
├── credit/                           信用利差
│   ├── credit_spread.parquet         AAA 中短票 5Y − 国债 5Y
│   └── raw/                          中债收益率曲线按年分片（<year>.parquet）
├── rates/us_treasury.parquet         美债收益率曲线
├── realtime/index_quote.parquet      指数当日快照（一快照一行，按抓取时间追加）
├── meta/                             名单、口径与元信息（primitive）
│   ├── board_pools/                  基础板块池（cn_main / cn_gem / us_all，各带 *_report）
│   ├── security_status/              证券状态表（cn / us / hk，上市与退市日期）
│   ├── universe_by_year/             年度候选集合物化缓存（<year>.json + universe_by_year.parquet）
│   ├── universe_by_year_us/          美股年度候选集合（市场隔离副本）
│   ├── repurchase/detail.parquet     A 股回购明细
│   ├── stock_list / market_codes / trade_cal / st_flags / namechange_raw        名单与日历（含退市、PIT 名称）
│   ├── industry_map / sw_industry_member                                        行业映射（自定义细分）/ 申万一级 PIT 归属
│   ├── index_map / etf_index_map                                                指数元信息 / ETF → 指数映射
│   ├── us_stock_list / hk_stock_list / us_pool_codes / us_shares / us_mv_panel  美股与港股清单、美股抓数名单、历史股本、逐日总市值宽表
│   ├── union_codes.parquet                                                      抓数范围（全部自建指数池的全时段并集）
│   ├── smallFreeCapLiq_* / smallCap_* / smallCap500_* / smallFreeCap{500,1k,2k}_*  自建风格指数池、ETF 持仓名单与池报告
│   ├── market_meta.parquet / board_pool_report.parquet                          全市场清单元信息 / 板块池报告
│   ├── watermark_lazy[.json] / watermark_full_check[.json]                      懒抓水位 / 全量体检水位
│   ├── ret_clean_report                                                         收益面板清洗统计（JSON）
│   └── wide_verify_report                                                       宽表收口报告（JSON）
├── cache/                            可派生中间产物（可删可重建）
│   ├── factors/                      因子面板：按大类 9 个目录（size / value / quality / growth / momentum / reversal / liquidity / volatility / behavior）+ _shared/
│   ├── prep/                         预处理后的因子面板（去极值 + 市值中性；一配置一签名目录 <base_sig>/）
│   ├── screen/                       四步筛选中间结果（ic / stab / strat / corr 四类）
│   ├── limit_up/                     日频涨停图谱（board_state / market_state / industry_daily 三张表）
│   ├── gauge/                        小微盘温度计（逐日温度、四维温度、校准表 + html/ 看板）
│   ├── sec/                          SEC EDGAR 全量包缓存（companyfacts.zip）
│   └── timing/signals.parquet        择时信号面板
log/data/                             运行产物（不是数据资产，但在这里登记）
├── fetch_5min_market.log             分钟线常驻服务日志
├── minute/                           _progress / _coverage / _fetch_fail / _universe / union_year
├── reports/                          抓取失败清单、体检报告、孤儿报告
└── migrations/                       目录迁移 manifest
```

### 2.2 行情宽表分片形态（`kline/<market>_daily/`）

- **分片**：`<field>/<year>.parquet`（冻结片，write-once）+ `<field>/incremental/<year>.parquet`（当年增量片，每天只重写这一个文件）。
- **形状**：行 = 交易日、列 = 股票代码；每年列集合固定为「该年至少有一天有行情的票」，历史片不扩列。
- **索引**：市场级 `_meta.json`（字段清单 / 末交易日 / 增量年份 / 各表摘要）、字段级 `<field>/_index.json`、分片 sidecar `<field>/[incremental/]<year>.meta.json`、写入流水 `<field>/incremental/<year>.writes.jsonl`。
- **读取入口**：`src/data/store/wide_store.py`；单票视角用 `wide_store.stock_frame()`（内存转置，不落盘）。
- **A 股没有按票层**：`kline/ashare_daily/` 只有 17 个字段目录的分片（2026-11-25 起按票文件全部删除，抓数与读取都走 `wide_store`）。按票暂存只存在于**美股** `us_daily/{raw,hfq,adj_factor}/`，由 `us_shard.sync_us_shards` 归并进分片。
- **缺失语义**：空值 = 这天没有 bar（存储层不做 ffill）；是否停牌 / 退市 / ST / 零成交看 `status/`。

### 2.3 一级目录职责表

| 一级目录 | 装什么 | 判据示例 |
|---|---|---|
| `kline` | 行情序列（含当日成交衍生的估值属性） | 日线 / 分钟线 / 指数线；`total_mv` 随股价变，是日线的列 |
| `fundamental` | 财报与财报事件 | 财务四表、财报公布日 |
| `macroeconomic` | 宏观利率与经济指标 | CPI / PPI / PMI / GDP / Shibor / 无风险利率 |
| `sentiment` | 市场情绪 | 市场宽度与拥挤度（由日线算出，但对外部复刻支线是原始输入，按用户口径归情绪）、波指、涨停四池快照 |
| `capital` | 资金面 | 两融余额与明细、资金流、股东户数、南向净买入 |
| `futures` | 股指期货基差与持仓 | 当月合约基差、会员净持仓 |
| `credit` | 信用利差 | 信用债与国债利差、收益率曲线原料 |
| `rates` | 海外利率 | 美债收益率曲线 |
| `realtime` | 实时快照 | 指数当日 bar |
| `meta` | 名单、口径、元信息 | 交易日历、股票列表、ST 标记、板块池、行业映射、自建指数池、水位 |
| `cache` | 能由上面算出的 | 因子面板、预处理面板、筛选统计、择时信号、温度计 |

## 三、采集层（`src/data/`）

`src/data/` 只做三件事：**下载更新** / **存储位置与读写** / **新鲜度与一致性**；股票集合（板块池 / 实验池 / 全市场名单 / 抓数名单）在 `src/equity_candidates/`，本层不持有也不 import。
分层为 `contract/`（跨源契约，零 IO）、`store/`（路径常量与读写层）、`freshness/`（新鲜度与一致性）、`sources/`（各源取数：`tushare` / `baostock` / `futu` / `sina` / `akshare` / `sec` / `cross`），依赖单向 `sources / freshness → {contract, store}`、`store → contract`。
抓数编排只有两处：数据步骤在 `refresh.py`，池步骤在 `equity_candidates.fetch.ingest`。
逐文件职责与入口形态见 [`src/data.md`](./src/data.md)。
