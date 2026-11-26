# 地图 · `src/data/`（数据层） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/data/` 根级编排与 `contract/`、`store/`、`freshness/`、`sources/`（含 `sources/tushare/` 等 7 个源子包）。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`data/`（数据层）

- **职责**：原始数据的下载、归一、存储、新鲜度与一致性；数据集的唯一来源。
- **可以做什么**：import `common`；层内单向 `sources / freshness → {contract, store}`、`store → contract`；被 `equity_candidates`、策略线、回测、推理 import。
- **不许做什么**：import `equity_candidates` / 任何策略包 / `timings` / `inference` / `validation`；决定「抓哪些票」（`codes` 由调用方传入）。
- **文件树**：
```
data/
├── refresh.py           # 增量抓数编排（数据层唯一编排点）
├── requirements.py      # 策略引用 → 抓数需求
├── scope.py             # 数据层自身上界
├── contract/            # 存储契约与板块口径          ↳ 1.1
├── store/               # 路径常量 / 宽表 / 缓存      ↳ 1.2
├── freshness/           # 新鲜度 / 守卫 / 体检        ↳ 1.3
└── sources/             # 各源取数                   ↳ 1.4
```

### 1.1 `data/contract/`

- **职责**：跨源契约（源格式归一、板块口径、完整性自检），零 IO。
- **可以做什么**：被 `sources` / `store` / `freshness` import；纯函数与纯常量。
- **不许做什么**：读盘 / 写盘 / 联网；按策略改字段含义。
- **文件树**：
```
contract/
├── board.py             # 多市场板块口径唯一真身
├── contract.py          # 存储契约（归一 + 自检）
├── format_adapter.py    # 源格式 → tushare 契约唯一转换点
└── integrity_check.py   # 自检报告统一结构
```

### 1.2 `data/store/`

- **职责**：路径常量的唯一真身 + 宽表 / 面板缓存 / 状态表的读写层。
- **可以做什么**：import `contract` / `common`；被 `sources`、策略线、回测 import。
- **不许做什么**：import `sources`（会反向依赖）；自己抓数；决定池口径。
- **文件树**：
```
store/
├── _data_lock.py        # 取数并发锁（唯一实现）
├── dataset_status.py    # 行情状态位掩码
├── factor_inspect.py    # 因子看板只读检视（声明 / 面板 footer 与抽样截面 / IC 缓存现算）
├── fail_state.py        # 抓数失败冷却
├── market_feed.py       # 行情 / 事件装配（财报线）
├── panel_cache.py       # 预处理后面板磁盘缓存
├── paths.py             # 路径与采集参数唯一真身
├── ret_panel.py         # A 股收益宽表构建
├── screen_cache.py      # 筛选结果缓存
├── securities.py        # 上市 / 退市状态表
├── store.py             # 单票 parquet ↔ 宽表
├── universe_panel.py    # 年度候选股票集合
├── valuation.py         # 日度估值字段契约 + 读切片（写盘在取数侧）
├── wide_meta.py         # 宽表分片元数据
├── wide_store.py        # 宽表读写唯一门面
└── wide_verify.py       # 宽表每日增量校验
```

### 1.3 `data/freshness/`

- **职责**：数据能不能跑、够不够新、缺在哪、抓完对不对。
- **可以做什么**：import `contract` / `store` / `common`；只读探测与判定。
- **不许做什么**：抓数（归 `sources`）；改数据；认识策略。
- **文件树**：
```
freshness/
├── freshness.py         # 新鲜度检查
├── gaps.py              # 本地缺口扫描（票/报告期/字段）
├── lazy.py              # 懒抓到期判定
├── lazy_policy.py       # 懒抓策略
├── probe.py             # 源上新数据只读探测
├── session.py           # 收盘时段守卫
└── verify.py            # 数据体检（报告 + 摘要）
```

### 1.4 `data/sources/`（根级）

> 取数源的数据集口径、命令、增量方式统一见 `src/data/sources/` 各模块 docstring 与数据册；本篇只给文件意图。

- **职责**：取数统一入口——登记表、模式门面、横切守卫、源对象。
- **可以做什么**：import `contract` / `store` / `freshness` / `common`；调各源子包。
- **不许做什么**：import `equity_candidates` / 策略；决定池口径；在登记表之外另立清单。
- **文件树**：
```
sources/
├── dataset_registry.py  # 数据集注册表（唯一答案）
├── fetch_contract.py    # 取数入口契约（入参 + 返回）
├── guard.py             # 横切检查唯一实现（锁/时段/退市/冷却）
├── fetch_guard.py       # 把四项检查收成对象
├── modes.py             # incremental / full / lazy 门面
├── source_base.py       # 数据源抽象（一个源一个对象）
├── source_registry.py   # 源注册表与多源择优
├── sources.py           # 取数统一入口
├── us_kline_router.py   # 美股日线路由（新浪主 / 东财备）
├── us_mv.py             # 美股逐日总市值宽表
├── us_shard.py          # 美股分片 → 宽表归属
├── tushare/             # A 股主力源              ↳ 1.5
├── akshare/             # 补充源                  ↳ 1.6
├── futu/                # 港美日线与名单          ↳ 1.7
├── baostock/            # A 股日线备源 / 交叉校验  ↳ 1.8
├── sina/                # 美股日线备源            ↳ 1.9
├── sec/                 # 美股流通股本            ↳ 1.10
└── cross/               # 本地派生（不联网）      ↳ 1.11
```

### 1.5 `data/sources/tushare/`

- **职责**：A 股主力源（行情 / 元数据 / 财务 / 宽度 / 资金 / 宏观 / 期货）。
- **可以做什么**：只经 `sources` 门面被调用；返回 `FetchResult`。
- **不许做什么**：绕过 `guard` 直写文件；在入口里判断「该抓哪些票」。
- **文件树**：
```
tushare/
├── client.py            # tushare 客户端封装
├── fields.py            # 返回字段归一
├── source.py            # 源对象（数据集清单）
├── kline.py             # A 股日线（raw/hfq/qfq + 复权因子）
├── meta.py              # 股票清单 / 日历 / 更名 / ST
├── valuation.py         # 6 张估值宽表写入（append_valuation）
├── valuation_sync.py    # daily_basic 写穿进日线
├── fundamental.py       # 财务四表
├── index_daily.py       # 指数日线（ETF 基准反查）
├── index_valuation.py   # 指数每日估值
├── breadth_daily.py     # 日频宽度与微观结构
├── breadth_industry.py  # 行业宽度补拉
├── capital_flow.py      # 资金行为三件套
├── futures_basis.py     # 股指期货基差
├── futures_holding.py   # 期货会员持仓
├── macro.py             # 宏观指标序列
├── sw_industry.py       # 申万一级行业（PIT）
├── fama.py              # Fama 三因子补数
└── fund_sentiment.py    # ETF 数据集 status=offline（脚本保留）
```

### 1.6 `data/sources/akshare/`

- **职责**：补充源（信用利差 / 美债 / QVIX / 港股与美股补充 / 涨停池 / 回购）。
- **可以做什么**：只经 `sources` 门面调用；返回 `FetchResult`。
- **不许做什么**：替代 `contract/format_adapter.py` 做归一；绕过 `guard`。
- **文件树**：
```
akshare/
├── source.py            # 源对象
├── credit.py            # 信用利差 + 利率曲线
├── us_treasury.py       # 美 10 年期国债收益率
├── qvix.py              # 期权隐含波动率指数
├── hk_index.py          # 港股指数日线
├── danjuan_pe.py        # 港股指数 PE-TTM（周频）
├── legulegu_pe.py       # 恒指月度 PE / 股息率
├── southbound.py        # 南向资金日频净买入
├── limit_up_pool.py     # 东财四池当日快照
├── repurchase.py        # A 股回购明细
└── us_kline.py          # 美股日线「按票取行」
```

### 1.7 `data/sources/futu/`

- **职责**：港股 / 美股日线与名单、财报日、指数快照、微盘 1 分钟线。
- **可以做什么**：只经 `sources` 门面调用；OpenD 连接由源对象管理。
- **不许做什么**：在入口内做退市过滤 / 加锁（归 `guard`）。
- **文件树**：
```
futu/
├── source.py            # 源对象
├── hk_kline.py          # 港股日线三口径
├── hk_stock_list.py     # 港股正股清单
├── us_kline.py          # 美股复权因子
├── us_pool.py           # 美股抓数名单（市值前 N）
├── us_stock_list.py     # 美股正股清单
├── us_earnings.py       # 美股财报公布日
├── index_quote.py       # A 股指数当日快照
```

### 1.8 `data/sources/baostock/`

- **职责**：A 股分钟线 + 日线第二源交叉校验。
- **可以做什么**：只经 `sources` 门面调用；返回 `FetchResult`。
- **不许做什么**：替代 tushare 成为主源；自己写落盘。
- **文件树**：
```
baostock/
├── source.py            # 源对象
├── daily_kline.py       # 日线交叉校验
└── minute_kline.py      # 分钟线取数库件
```

### 1.9 `data/sources/sina/`

- **职责**：美股日线备源 + 美股指数。
- **可以做什么**：只经 `sources` 门面调用。
- **不许做什么**：与 `futu/us_kline.py` 重复实现选源（选源在 `us_kline_router.py`）。
- **文件树**：
```
sina/
├── source.py            # 源对象
├── us_kline.py          # 美股日线
└── us_index.py          # 美股指数日线
```

### 1.10 `data/sources/sec/`

- **职责**：美股流通股本（SEC EDGAR）+ 退市缺口披露件。
- **可以做什么**：只经 `sources` 门面调用。
- **不许做什么**：把披露件当数据集落盘（`delisted.py` 产物是报告）。
- **文件树**：
```
sec/
├── source.py            # 源对象
├── shares.py            # 历史股本（XBRL）
└── delisted.py          # 退市股缺口调查（报告）
```

### 1.11 `data/sources/cross/`

- **职责**：不联网的本地派生数据集（由宽表重算）。
- **可以做什么**：只读 `store` 宽表；可全历史重算。
- **不许做什么**：联网；写其它数据集。
- **文件树**：
```
cross/
└── limit_up_state.py    # 日频涨停图谱（本地重建）
```

- **下级包**：无。
