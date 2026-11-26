# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/paths.py

采集层全局配置：全仓库数据路径常量与采集参数的**唯一真身**。

位置：`src/data/store/paths.py`（2026-11-01 由 `src/data/store/paths.py` 迁入 store 层）。
本模块是 `data` 包的**最底层**：只依赖标准库与 `util.io`，**不 import 任何数据源**
（token 的 .env 解析 `read_env_token` 已从 `sources/tushare/client.py` 上提到此处），
因此下游一律走 `from data.store import paths as config`，不会触发数据源包导入。

历史沿革：原 `src/equity_selection/multifactor/config.py`（日线路径 + 建池参数）与 `src/minute/config.py`
（分钟线路径 + 富途参数）合并而来。

命名冲突的处理（合并时两处同名不同义，必须拆开）：
  - start/end         : 日线建池口径（2007 起）；分钟线抓取起点另用 `minute_start`（baostock 5min+）
  - rate_limit        : tushare 日线接口限流（150/分钟）
  - DATA              : 数据根目录 `data/`；分钟线数据另用 `MINUTE_5MIN_DIR`（`data/kline/ashare_5min`），
                        运行状态另用 `MINUTE_STATE_DIR`（`log/data/minute`）

token 读取优先级（从高到低）：
  1. 环境变量 TUSHARE_TOKEN
  2. 工作区根 .env 文件中的 TUSHARE_TOKEN=...
  3. 下方 CFG["TUSHARE_TOKEN"] 常量（默认空）
"""
import os
from typing import Any
import sys

# 脚本位于 src/data/store/
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src/data
SRC = os.path.dirname(BASE)                                          # src
WORKSPACE = os.path.dirname(SRC)                                     # 工作区根

if SRC not in sys.path:
    sys.path.insert(0, SRC)

from common.util.io import d2c, c2d  # noqa: E402,F401


def read_env_token(env_file: Any) -> Any:
    """读取 .env 文件中的 TUSHARE_TOKEN；文件不存在/读取失败返回空串。

    纯文本解析，不依赖 tushare：放在 store 层是为了让「配置」不反向依赖任何数据源。
    """
    if not env_file or not os.path.exists(env_file):
        return ""
    try:
        with open(env_file, encoding="utf-8") as file_handle:
            for line in file_handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value_text = line.partition("=")
                if key.strip() == "TUSHARE_TOKEN" and value_text.strip():
                    return value_text.strip().strip('"').strip("'")
    except Exception:  # noqa: BLE001
        return ""
    return ""

# ---- 数据根（按功能分类，2026-10-29 重构）----
# 一级目录 = 数据功能域；二级目录 = 「市场 + 频率」（如 ashare_daily / us_daily）。
# 判据：**只能由外部数据源抓取的**落 kline / fundamental / macroeconomic / sentiment /
# capital / meta；凡能由上述数据算出的（因子面板、宽表缓存、择时信号）一律落 cache。
DATA = os.path.join(WORKSPACE, "data")                     # 数据根
KLINE = os.path.join(DATA, "kline")                        # 行情
FUNDAMENTAL = os.path.join(DATA, "fundamental")            # 基本面
MACROECONOMIC = os.path.join(DATA, "macroeconomic")        # 宏观
SENTIMENT = os.path.join(DATA, "sentiment")                # 情绪
CAPITAL = os.path.join(DATA, "capital")                    # 资金面
META = os.path.join(DATA, "meta")                          # 元数据与名单
CACHE = os.path.join(DATA, "cache")                        # 可派生中间产物

# ---- 日志与运行产物（不在 data/ 下）----
# 抓取日志、断点状态、失败清单、体检报告、迁移 manifest 全在这里；data/ 内不允许出现 .log
LOG = os.path.join(WORKSPACE, "log")
LOG_DATA = os.path.join(LOG, "data")
MINUTE_STATE_DIR = os.path.join(LOG_DATA, "minute")        # 分钟线 _progress/_coverage/_universe
LOG_REPORTS = os.path.join(LOG_DATA, "reports")            # 失败清单 / 体检报告 / 孤儿报告


# ---- A 股日线 ----
# `kline/ashare_daily/`（沪深主板 + 创业板，含退市，ts_code 命名，2010-01-04 起）。
# 三个子目录 = 三种复权口径（**目录即口径**，禁止合并成单文件加 adjust 列）：
#   raw/         不复权 OHLCV + **6 列估值属性**（total_mv / circ_mv / turnover_rate /
#                total_share / pb / dv_ttm，
#                契约见 src/data/store/valuation.py）
#   hfq/         后复权（raw × adj_factor，本地算）
#   adj_factor/  复权因子本身
ASHARE_DAILY = os.path.join(KLINE, "ashare_daily")
KLINE_DIR = ASHARE_DAILY
# ⚠️ A 股行情的**唯一存储形态**是宽表分片（`market_daily_dir/field_dir/incremental_dir`）。
# `RAW_DIR` / `HFQ_DIR` 是**已退役的按票目录**（数据已删、运行期任何读写都不得使用）；
# 常量只为冻结区（`validation/backtest/{market_data,limits}.py`、`s6_backtest/market.py`）
# 的存量兜底形参保留，避免 AttributeError——那两处在 `use_cache=True`（缺省）下并不读盘。
RAW_DIR = os.path.join(ASHARE_DAILY, "raw")
HFQ_DIR = os.path.join(ASHARE_DAILY, "hfq")


# ---- 美股日线（独立数据集，不参与 A 股主线）----
# 口径：代码用 tushare 美股格式（`AAPL`，无后缀）；vol = **股**、amount = **美元**，
# 与 A 股「手 / 千元」不同，禁止套用 adapter 的 VOL_SCALE / AMOUNT_SCALE。
# 复权同样靠落盘路径表达：raw / hfq / adj_factor，不单独存前复权。
US_KLINE_DIR = os.path.join(KLINE, "us_daily")
US_RAW_DIR = os.path.join(US_KLINE_DIR, "raw")
US_HFQ_DIR = os.path.join(US_KLINE_DIR, "hfq")
US_ADJ_DIR = os.path.join(US_KLINE_DIR, "adj_factor")
US_KLINE_FAIL = os.path.join(LOG_REPORTS, "us_kline_fail.parquet")   # 运行产物 -> log/

# ---- 美股**指数**日线（2026-11-05 新增：择时训练对象 `spx`）----
# 与个股日线同一份契约（`trade_date/open/high/low/close/vol/amount`），差异只有两点：
#   1. **amount 只到 2021**：新浪指数接口 2021-06 之后 `a` 恒为 "0" → 归一为 None
#      （禁止用 vol×close 估算）；择时因子不用 amount，不影响；
#   2. **无复权**：指数本身不除权除息，只有一份，不设 raw/hfq/adj_factor 三兄弟。
# 键名 = 项目内规范 key（`spx` / 将来 `.ixic` → `ixic`），新浪 symbol 在
# `CFG["sina_us_index_symbols"]` 里映射（`{"spx": ".inx"}`，实测 `.inx` 是唯一可用的标普500 代码）。
US_INDEX_DIR = os.path.join(KLINE, "us_daily_index")

# ---- A 股分钟线 ----
MINUTE_5MIN_DIR = os.path.join(KLINE, "ashare_5min")       # {ts_code}.parquet

# ---- 美股财报事件（富途 get_earnings_calendar / get_financials_earnings_price_history）----
# calendar/{year}：全市场财报日历（单次接口最多 7 天窗口，按年聚合）
# by_code/{ts_code}：池内个股财期 + 精确公布时刻（该接口约只回溯 20 个财期）
# events：两者合并后「每股每财期一行」的事件表，供事件研究直接 join 日线
US_EARNINGS_DIR = os.path.join(FUNDAMENTAL, "us_earnings")
US_EARN_CAL_DIR = os.path.join(US_EARNINGS_DIR, "calendar")
US_EARN_BY_CODE_DIR = os.path.join(US_EARNINGS_DIR, "by_code")
US_EVENTS = os.path.join(US_EARNINGS_DIR, "events.parquet")
US_EARN_FAIL = os.path.join(LOG_REPORTS, "us_earnings_fail.parquet")

# ---- 美股**抓数名单**（市值前 N，2026-11-12 取代旧的「指数成分池 / 原语成员表」）----
# 由 `data/sources/futu/us_pool.py::build_pool_codes` 从 `us_stock_list` 的市值快照派生，
# 是美股日线（raw/hfq/adj）与财报事件的**默认取数范围**。
# 列：ts_code / name / exchange / market_cap / snapshot_date
# ⚠️ 市值是单行快照 → 「以快照日市值排名选股」，回测起点更早时**含市值前视**，报告须披露。
# 旧 `us_index_members.parquet` / `us_index_primitives.parquet` 已于 2026-11-12 下线（台账 status=offline）。
US_POOL_CODES = os.path.join(META, "us_pool_codes.parquet")
#: 美股**历史股本**（SEC EDGAR XBRL，2026-11-12 新增）：ts_code / cik / tag / end_date / filed_date / form / shares
#: 由 `data/sources/sec/shares.py::build_shares` 抓取；`filed_date` = 公告日（PIT 可用日）。
US_SHARES = os.path.join(META, "us_shares.parquet")
#: 美股**逐日总市值宽表**（index=交易日 × columns=ts_code，单位美元）：股本(按公告日对齐) × 不复权收盘。
#: 由 `data/sources/us_mv.py::build_us_mv` 派生；是美股板块池与 `topk` 的唯一排序面板。
US_MV_PANEL = os.path.join(META, "us_mv_panel.parquet")
US_MV_REPORT = US_MV_PANEL.replace(".parquet", "_report.json")
#: SEC 抓取失败清单
US_SHARES_FAIL = os.path.join(LOG_REPORTS, "us_shares_fail.parquet")
#: SEC **批量包**缓存（`companyfacts.zip`，约 1.4 GB，全市场所有公司的全部 XBRL 科目）。
#: 逐票 `companyconcept` 会因 SEC 单请求 1.2~1.5s 而慢到 4 小时/6500 只；批量包一次下载约 7 分钟，
#: 是 `us-shares --bulk` 的原料。属可派生中间产物 → 放 `data/cache/`，可随时删掉重下。
SEC_CACHE = os.path.join(CACHE, "sec")
#: 批量包落盘路径
SEC_FACTS_ZIP = os.path.join(SEC_CACHE, "companyfacts.zip")

# ---- cache：可由上游算出的中间产物 ----
FACTORS_DIR = os.path.join(CACHE, "factors")               # 因子面板（含 board/alpha101/extended/microcap）
#: 全市场收盘价宽表（index=交易日 × columns=ts_code），日频市场宽度的原料。
#: 由 `src/data/sources/tushare/breadth_daily.py` 增量维护（只补缺口，不重抓）。
TIMING_DIR = os.path.join(CACHE, "timing")                 # 择时信号
#: A 股全市场日收益宽表（`_shared/ret_panel.parquet`，index=交易日 × columns=ts_code）。
#: 2026-11-04 从选股包 `config/presets.py::RET_PANEL_PATH` 上提到这里：自建指数（smallFreeCapLiq /
#: smallCap / *_etf）只有成分名单 + 收益，中立层 `src/benchmark/` 与 `timing` 都要读它，
#: 路径真身不能挂在某个策略包里。`presets.RET_PANEL_PATH` 仍指向同一路径（向后兼容）。
RET_PANEL = os.path.join(FACTORS_DIR, "_shared", "ret_panel.parquet")

# ---- fundamental：A 股财务三表 ----
FIN_DATA_DIR = os.path.join(FUNDAMENTAL, "ashare_finance")

# ---- capital：资金面 ----
CAPITAL_DIR = CAPITAL
HK_HOLD_DIR = os.path.join(CAPITAL, "hk_hold")             # 北向持股（源 2024-08 停更）
FUND_SHARE_DIR = os.path.join(CAPITAL, "fund_share")       # offline：ETF 份额（需 5000 积分）
FUND_BASIC_DIR = os.path.join(CAPITAL, "fund_basic")       # offline：基金列表
#: 2026-11-07 补登记（`session/因子补充_财务质量成长` 的分支代码引用了这三个常量，
#: 但定义从未提交过，导致 `runtime/capital.py` 与 `tushare/capital_flow.py` 双双 AttributeError）：
#: 个股融资融券明细（按年切片，tushare `margin_detail`）/
#: 个股资金流（按年切片，tushare `moneyflow`）/ 股东户数（按股票，tushare `stk_holdernumber`）。
MARGIN_DETAIL_DIR = os.path.join(CAPITAL, "margin_detail")
MONEYFLOW_DIR = os.path.join(CAPITAL, "moneyflow")
HOLDER_NUM_DIR = os.path.join(CAPITAL, "holder_num")

#: 2026-11-18 新增（「底部区域概率」研究）：南向资金日频净买入（akshare `stock_hsgt_hist_em`）。
#: 单位亿元；与 `HK_HOLD_DIR`（个股级持股、2024-08 停更）分工不同，不可互相替代。
SOUTHBOUND_DIR = os.path.join(CAPITAL, "southbound")
SOUTHBOUND_FILE = os.path.join(SOUTHBOUND_DIR, "daily.parquet")

# ---- futures：股指期货基差（2026-11-05 新增，tushare fut_basic + fut_daily）----
#: 单合约日线缓存 `contracts/{ts_code}.parquet`（存在即跳过：已到期合约不再变）。
#: 基差宽表 `basis_daily.parquet`：当月合约 vs 现货指数，含基差率与年化基差率。
#: 消费方：`timing.factors.futures`（`basis_pct` / `basis_mom`）与 `TimingContext.futures_value`。
FUTURES_DIR = os.path.join(DATA, "futures")
FUTURES_CONTRACT_DIR = os.path.join(FUTURES_DIR, "contracts")
BASIS_DAILY = os.path.join(FUTURES_DIR, "basis_daily.parquet")
#: 会员持仓（2026-11-05 新增，tushare `fut_holding`）：单合约缓存 `holding/{ts_code}.parquet`
#: （存在即跳过）+ 当月合约的净持仓宽表 `holding_daily.parquet`。
#: 消费方：`timing.factors.futures`（`fut_net_pos`）与 `TimingContext.futures_value`。
FUTURES_HOLDING_DIR = os.path.join(FUTURES_DIR, "holding")
HOLDING_DAILY = os.path.join(FUTURES_DIR, "holding_daily.parquet")

# ---- credit：信用利差 + 利率曲线（2026-11-05 新增，akshare 中债收益率曲线）----
CREDIT_DIR = os.path.join(DATA, "credit")
CREDIT_SPREAD = os.path.join(CREDIT_DIR, "credit_spread.parquet")

# ---- rates：海外利率（2026-11-05 新增，akshare 美债收益率曲线）----
RATES_DIR = os.path.join(DATA, "rates")
US_TREASURY = os.path.join(RATES_DIR, "us_treasury.parquet")

# ---- kline：指数日线 ----
# index_300.parquet 是 Fama Rm 与 5 个下游脚本的依赖，保留独立文件名（结构与按 ts_code 的不同）
ASHARE_INDEX_DIR = os.path.join(KLINE, "ashare_daily_index")
INDEX_DAILY_DIR = ASHARE_INDEX_DIR                            # 每只指数一个文件 {ts_code}.parquet
#: 2026-11-18 新增：A 股回购明细（akshare `stock_repurchase_em`，2006 起）。
#: 研究侧只做「月度回购金额 / 家数」聚合，按月前向填充到日频（低频背景量）。
REPURCHASE_DIR = os.path.join(META, "repurchase")
REPURCHASE_FILE = os.path.join(REPURCHASE_DIR, "detail.parquet")
INDEX_MAP = os.path.join(META, "index_map.parquet")           # 指数元信息（含被 ETF 跟踪数）
ETF_INDEX_MAP = os.path.join(META, "etf_index_map.parquet")   # ETF ts_code -> 指数 ts_code

# ---- 指数每日估值（2026-11-04 新增，tushare index_dailybasic）----
# 个股估值是 `kline/ashare_daily/raw/` 的 6 列；**指数层面**的 PE/PB/换手单独一个数据集，
# 每只指数一个文件 {ts_code}.parquet（trade_date / pe / pe_ttm / pb / turnover_rate）。
# 消费方：`timing.factors.valuation`（index_pe_ttm / index_pb / index_turnover）。
ASHARE_INDEX_BASIC_DIR = os.path.join(KLINE, "ashare_daily_index_basic")
INDEX_BASIC_DIR = ASHARE_INDEX_BASIC_DIR

# ---- 港股指数日线 / 估值（2026-11-18 新增：港 A 九档指数择时并入项目）----
# 日线：东财 `akshare.stock_hk_index_daily_em`，每只指数一个文件 `{code}.parquet`
#       （code = HSI / HSTECH）；列 date/open/high/low/close/amount，**无量列**。
# 估值：蛋卷 `index_eva/pe_history/{HKHSI,HKHSTECH}`（PE-TTM，**周频**，保留观测日）
#       + 乐咕 `api/stockdata/hs`（HSI 月度静态 PE 与 dy，1973-05 起）。
# 消费方：`benchmark/official/index_spec.py::MARKET_DATA["hk"]`（日线）、
#         `timings/s2_preprocess/timing_context.py::valuation_path`（估值）。
# ⚠️ 与 A 股 `ashare_daily_index*` **不同源不同频率**，周频 PE 必须先按观测数算分位再 as-of 到交易日。
HK_INDEX_DIR = os.path.join(KLINE, "hk_index_daily")
HK_INDEX_VALUATION_DIR = os.path.join(KLINE, "hk_index_valuation")

# ---- 实时快照（2026-11-04 新增，富途 OpenD `get_market_snapshot`）----
# 一笔快照 = 一行（ts_code + snapshot_time + 当日 OHLCV/amount），多次抓取按时间追加。
# 消费方：`predict` 推理链路补「当日未收盘 bar」（`TimingContext(live_bar=...)`）。
REALTIME_DIR = os.path.join(DATA, "realtime")
INDEX_QUOTE = os.path.join(REALTIME_DIR, "index_quote.parquet")

# ---- 其余功能域 ----
INDUSTRY_MAP = os.path.join(META, "industry_map.parquet")     # tushare 自定义细分行业（110 类，静态快照，**非申万一级**）
#: **申万一级行业归属（point-in-time）**：一行 = 一段 `[in_date, out_date)` 归属区间，
#: 列 `ts_code / l1_code / l1_name / l2_code / l2_name / l3_code / l3_name / in_date / out_date / is_new`。
#: 源 tushare `index_classify` + `index_member_all`（仅 A 股，SW2021 体系），覆盖写，一次 62 次请求。
#: 消费方：`s2_preprocess/preprocess_context.py::industry_code_panel`（逐日行业码面板 → 行业中性）。
#: ⚠️ 「半 PIT」：按 SW2021 体系回填的历史轨迹，2014 年前的 SW2014 分类不可得。
SW_INDUSTRY_MEMBER = os.path.join(META, "sw_industry_member.parquet")
MACRO_DIR = MACROECONOMIC                                     # 宏观序列
BREADTH_DIR = os.path.join(SENTIMENT, "breadth")              # 市场宽度
#: 2026-11-18 新增：期权隐含波动率指数 QVIX（50ETF / 300ETF，akshare 上交所序列）。
#: 每载体一个文件 `{50ETF,300ETF}.parquet`；港股无对应波指（研究侧记「不可得」）。
QVIX_DIR = os.path.join(SENTIMENT, "qvix")
#: 周频宽度（`tushare/breadth_industry.py --task breadth`，每个周五一个点）
BREADTH = os.path.join(BREADTH_DIR, "breadth.parquet")
#: **日频**宽度 + 微观结构（2026-11-04 新增，2026-11-06 换原料并扩列）：涨跌家数占比 /
#: 站上均线比例 / 新高新低差值 / **跌停·涨停家数占比 / 中位换手 / 成交额水平**，index=YYYYMMDD；
#: 原料是 `wide_store/{raw_close,raw_pre_close,mv_turnover_rate,raw_amount}`（4815 日全历史）。
#: 消费方 `timing.factors.breadth` 与 `timing.factors.structure`。
BREADTH_DAILY = os.path.join(BREADTH_DIR, "breadth_daily.parquet")
#: **日频拥挤度**（2026-11-05 新增）：成交额集中度（前 5%）/ 小盘成交额占比（流通市值 t-1
#: 最低 30%）/ 赫芬达尔，**全历史**（原料 `wide_store/raw_amount` + `mv_circ_mv`，2007 起）。
#: 与 `BREADTH_DAILY` **分开存**：两者口径不同（集中度 vs 宽度/微观结构），
#: 2026-11-06 起原料同源、都是 4815 天全历史（此前宽度只有 442 天，已修）。
CROWDING_DAILY = os.path.join(BREADTH_DIR, "crowding_daily.parquet")

# ---- 小盘温度计（只读看板，2026-11-17 新增）----
#: 产物目录（**派生**，可再生成；按台账 2.0 的判据「能由抓取数据算出的进 cache」放这里）：
#: `temperature_daily.parquet`（逐指标长表）/ `temperature_dims.parquet`（逐日四维温度 +
#: 总分 + 相对温度）/ `calibration.parquet`（温度档 × 未来标签的条件概率与 lift）/
#: `html/温度计_<asof>.html`（人读看板）。生成脚本 `scripts/gauge.py`，
#: 口径 `config/timings/gauge.yaml`，**不参与任何策略与推理**。
GAUGE_DIR = os.path.join(CACHE, "gauge")

# ---- 涨停板图谱（日频上涨停/炸板明细与情绪序列，2026-11-18 新增）----
#: **抓取侧**：akshare 当日四池快照（涨停 / 炸板 / 强势 / 跌停），一日一文件
#: `{kind}_{YYYYMMDD}.parquet`。接口只回溯约 2 周，历史靠每日增量积累；
#: 它独有的字段是「封板资金 / 首次封板时间 / 炸板次数 / 连板数」，历史不可得（见台账）。
LIMIT_UP_POOL_DIR = os.path.join(SENTIMENT, "limit_up_pool")
#: **派生侧**：由本地日线宽表重建的日频涨停图谱（不联网，2020 起全市场可覆盖）
#: 产出三张表：`board_state.parquet`（触板明细长表）/ `market_state.parquet`（情绪日序列）/
#: `industry_daily.parquet`（申万二级行业当日涨停家数与等权涨幅，供「板块共振」判定）。
#: 判板口径唯一真身是 `validation/backtest/limits::LimitRule`，本目录只做聚合与落盘。
LIMIT_UP_DIR = os.path.join(CACHE, "limit_up")
LIMIT_UP_BOARD_STATE = os.path.join(LIMIT_UP_DIR, "board_state.parquet")
LIMIT_UP_MARKET_STATE = os.path.join(LIMIT_UP_DIR, "market_state.parquet")
LIMIT_UP_INDUSTRY = os.path.join(LIMIT_UP_DIR, "industry_daily.parquet")

# ---- 具体文件 ----
TRADE_CAL = os.path.join(META, "trade_cal.parquet")

# ---- 2026-11-15：`UNIVERSE_CN/US/HK` 与 `UNIVERSE_PATHS` 随全市场名单整层下线 ----
# 上界改由「基础板块池」给出（`meta/board_pools/<board>.parquet` 的列与 index），
# 见 `equity_candidates.resolve.board_union_codes / board_pool_days`。
# ---- 美股/港股全市场清单（板块归属的唯一数据真身：board 列 = 全局板块名）----
US_STOCK_LIST = os.path.join(META, "us_stock_list.parquet")   # ts_code/name/exchange/board/market_cap
HK_STOCK_LIST = os.path.join(META, "hk_stock_list.parquet")   # ts_code/name/board/market_cap

# ---- 港股日线（独立数据集，口径同美股：raw / hfq / adj_factor 三目录）----
HK_KLINE_DIR = os.path.join(KLINE, "hk_daily")
HK_RAW_DIR = os.path.join(HK_KLINE_DIR, "raw")
HK_HFQ_DIR = os.path.join(HK_KLINE_DIR, "hfq")
HK_ADJ_DIR = os.path.join(HK_KLINE_DIR, "adj_factor")

# 基础板块池（可选池的唯一落盘层，每日刷新）：board_pools/{全局板块名}.parquet
# 结构：cn 板块 = 宽表 index=YYYYMMDD、columns=ts_code、values=total_mv；
#       us/hk 板块 = 单行快照宽表 index=[snapshot_date]、values=market_cap。
# 只做「板块归属」这一层；剔 ST / 剔次新 是「池逻辑」，由各实验 train.yaml 的 pool 块声明，
# 读取时由 src/equity_candidates/equity_candidates/resolve.py 施加。池 = 板块并集，**不按市值排序、不截断**（2026-10-31 起）。
BOARD_POOL_DIR = os.path.join(META, "board_pools")

# 对照基准池（2026-11-02 用户指定；2026-11-04 收紧为 25 亿 / 60 日）：**小市值低流动指数** ——
# 主板∪创业板内流通市值 < 25 亿且 60 日均成交额 < 5000 万、剔 ST、剔上市不足 60 个交易日的成分，
# 每日重选、等权。⚠️ 本文件只服务「对照基准」（回测/报告曲线），不参与每日刷新；
# **同一口径同时是 A 股默认候选池**（`pool.filters` 缺键时由读取层施加，不读这个文件）。
# 口径真身：`config/benchmark/custom/smallFreeCapLiq.yaml` → `src/benchmark/custom/rules.py::SMALLFREECAPLIQ_RULE`（2026-11-03 迁入 benchmark，2026-11-12 配置拆文件）；
# 池文件登记在 `src/benchmark/registry.py::BENCHMARK_POOLS`。
SMALLFREECAPLIQ_POOLS = os.path.join(META, "smallFreeCapLiq_pools.parquet")
SMALLFREECAPLIQ_POOL_REPORT = os.path.join(META, "smallFreeCapLiq_pool_report.parquet")
# 小市值低流动ETF（模拟）的**持仓名单**（2026-11-03 用户改口径）：上面这个指数的成分内，
# 按流通市值（t-1）升序取前 `config/benchmark/custom/smallFreeCapLiq.yaml::etf.top_n`（=20）只，每周最后交易日
# 换名单、等权持有到下次调仓。逐日登记（区间内名单不变），供 `index.registry.SMALLFREECAPLIQ_ETF_INDEX`
# 直接当 `{日期: [ts_code]}` 用；同样只服务对照基准，不参与每日刷新。
SMALLFREECAPLIQ_ETF_POOLS = os.path.join(META, "smallFreeCapLiq_etf_pools.parquet")
SMALLFREECAPLIQ_ETF_REPORT = os.path.join(META, "smallFreeCapLiq_etf_report.parquet")
# 自建风格指数之二（2026-11-04 用户指定）：**小市值指数** —— 主板∪创业板内流通市值 ≤ 25 亿、
# 剔 ST、剔上市不足 60 个交易日，**不设成交额门槛**；每日重选、等权。口径真身
# `config/benchmark/custom/smallCap.yaml` → `src/benchmark/custom/rules.py::SMALLCAP_RULE`；
# 同名的 ETF 持仓（成分内流通市值最小的 top_n 只、周换名单、等权）落 `SMALLCAP_ETF_POOLS`。
# 只服务对照基准，不参与每日刷新；**不是** A 股默认候选池（默认池仍是 smallFreeCapLiq）。
SMALLCAP_POOLS = os.path.join(META, "smallCap_pools.parquet")
SMALLCAP_POOL_REPORT = os.path.join(META, "smallCap_pool_report.parquet")
SMALLCAP_ETF_POOLS = os.path.join(META, "smallCap_etf_pools.parquet")
SMALLCAP_ETF_REPORT = os.path.join(META, "smallCap_etf_report.parquet")
# 自建风格指数之三（2026-11-04 用户指定）：**小市值500指数** —— 主板∪创业板内按**总市值
# （`total_mv`）t-1 升序取前 500 只**、剔 ST、剔上市不足 60 个交易日；每日重选、等权。
# 它是**排名型**（排序截断）指数，`pool.filters` 无法表达，因此**不是**、也不会成为默认候选池。
# 口径真身 `config/benchmark/custom/smallCap500.yaml` → `src/benchmark/custom/rules.py::SMALLCAP500_RULE`；
# 同名的 ETF 持仓（成分内总市值最小的 top_n 只、周换名单、等权）落 `SMALLCAP500_ETF_POOLS`。
# 只服务对照基准，不参与每日刷新。
SMALLCAP500_POOLS = os.path.join(META, "smallCap500_pools.parquet")
SMALLCAP500_POOL_REPORT = os.path.join(META, "smallCap500_pool_report.parquet")
SMALLCAP500_ETF_POOLS = os.path.join(META, "smallCap500_etf_pools.parquet")
SMALLCAP500_ETF_REPORT = os.path.join(META, "smallCap500_etf_report.parquet")
# 自建风格指数之四~六（2026-11-18 用户指定）：**自由流通小市值 500 / 1000 / 2000 指数** ——
# 主板∪创业板内按**流通市值**（`circ_mv`）t-1 升序取前 500 / 1000 / 2000 只、剔 ST、剔上市不足
# 60 个交易日；起点 20100104；每日重选、等权。三档互相嵌套（500 ⊂ 1k ⊂ 2k），合格成员不足 N 时
# 按实际数量取（因此 2010-2016 的 1k/2k 近似「全部合格成员」）。
# 它们也是**排名型**（排序截断）指数——与 smallCap500 同一种 `mode: rank`，只是排序字段是流通市值。
# 口径真身 `config/benchmark/custom/smallFreeCap{500,1k,2k}.yaml`；同名 ETF 持仓（指数成分内
# 流通市值最小的 top_n=30 只、周换名单、等权）落各自 `*_ETF_POOLS`。只服务对照基准，不参与每日刷新。
SMALLFREECAP500_POOLS = os.path.join(META, "smallFreeCap500_pools.parquet")
SMALLFREECAP500_POOL_REPORT = os.path.join(META, "smallFreeCap500_pool_report.parquet")
SMALLFREECAP500_ETF_POOLS = os.path.join(META, "smallFreeCap500_etf_pools.parquet")
SMALLFREECAP500_ETF_REPORT = os.path.join(META, "smallFreeCap500_etf_report.parquet")
SMALLFREECAP1K_POOLS = os.path.join(META, "smallFreeCap1k_pools.parquet")
SMALLFREECAP1K_POOL_REPORT = os.path.join(META, "smallFreeCap1k_pool_report.parquet")
SMALLFREECAP1K_ETF_POOLS = os.path.join(META, "smallFreeCap1k_etf_pools.parquet")
SMALLFREECAP1K_ETF_REPORT = os.path.join(META, "smallFreeCap1k_etf_report.parquet")
SMALLFREECAP2K_POOLS = os.path.join(META, "smallFreeCap2k_pools.parquet")
SMALLFREECAP2K_POOL_REPORT = os.path.join(META, "smallFreeCap2k_pool_report.parquet")
SMALLFREECAP2K_ETF_POOLS = os.path.join(META, "smallFreeCap2k_etf_pools.parquet")
SMALLFREECAP2K_ETF_REPORT = os.path.join(META, "smallFreeCap2k_etf_report.parquet")
# 抓数范围 = **全部自建指数池的全时段并集**（`fetch_data` 日线补抓、`fetch_fundamental`、
# 分钟线并集都读它）。2026-11-03 起由 `src/benchmark/custom/build.py::build_benchmark` 重写；
# 2026-11-04 起改为「读所有 `*_pools` 文件取并集」——各指数成员不同向（smallCap 无成交额
# 门槛、smallCap500 是排序截断），单指数覆盖会挤掉其他基准的代码。
UNION_CODES = os.path.join(META, "union_codes.parquet")
STOCK_LIST = os.path.join(META, "stock_list.parquet")
ST_FLAGS = os.path.join(META, "st_flags.parquet")

# ---- 具体文件：跨域单文件 ----
INDEX_300 = os.path.join(ASHARE_INDEX_DIR, "index_300.parquet")   # 沪深300 日线（Fama Rm）
NAMECHANGE_RAW = os.path.join(META, "namechange_raw.parquet")     # 点-in-time ST 的原料
RISK_FREE = os.path.join(MACROECONOMIC, "risk_free.parquet")      # 无风险利率 Rf
MARKET_CODES = os.path.join(META, "market_codes.parquet")         # 全市场清单（含退市）

# ---- 运行产物：统一落 log/data/reports/（不是数据资产）----
VERIFY_REPORT = os.path.join(LOG_REPORTS, "verify_report.parquet")
KLINE_FAIL = os.path.join(LOG_REPORTS, "kline_fail.parquet")
MARKET_FAIL = os.path.join(LOG_REPORTS, "market_kline_fail.parquet")
MARKET_EMPTY = os.path.join(LOG_REPORTS, "market_kline_empty.parquet")

# ---- 输出目录 ----
RESULTS_DIR = os.path.join(WORKSPACE, "experiment", "主线基线")
# 操作指南/运维规范目录；实验报告已迁至各 experiment/<实验名>/（脚本用 __file__ dirname 落盘），勿再用此常量写报告
DOCS_DIR = os.path.join(WORKSPACE, "docs")

CFG = dict(
    # ---- token（建议放 .env，勿提交到版本库）----
    TUSHARE_TOKEN="",

    # ---- 时间范围（日线建池口径）----
    start="2007-01-01",          # 建池起点（含），YYYY-MM-DD（股权分置改革完成后，覆盖约20年）
    end=None,                     # None = 运行日当天

    # ---- 建池相关采集口径 ----
    # 建池规则真身不在这里：微盘 400 只 / 月频切换 / 次新天数见
    # src/equity_selection/multifactor/config/strategy_config.py 的 MICROCAP 块（避免双写）。
    st_keywords=("ST", "退"),     # 名称含任一关键字即视为 ST/退市警示（fetch_data meta 任务判定用）
    markets=("SH", "SZ"),         # 沪深两市（万得样本空间）

    # ---- 中证2000 成分股构建 ----
    n_meta=2000,          # 中证2000 成分股数量
    index_code="000852.SH",       # 中证2000 指数代码

    # ---- 限流（tushare daily_basic 为 200 次/分钟，留足余量）----
    rate_limit=150,               # 每分钟最多调用次数
    rate_window=60.0,             # 窗口秒数
    retry_times=5,                # 限流重试次数
    retry_base_sleep=1.0,         # 退避基础秒数

    # ---- A 股分钟线（baostock 5/15/30/60；microcap 组件的回溯起点）----
    minute_start="2025-10-24",    # 抓取起点（含），YYYY-MM-DD

    # ---- 指数日线 ----
    # 与 kline_market 同一口径（2010-01-04 起），不要复用上面的 start（2007，是建池口径）
    index_start="2010-01-01",

    # ---- 收益面板清洗（`data/store/ret_panel.py::clean_returns` 的唯一阈值真身）----
    # 判据：|ret| > band × tol → NaN，band = 该股该日涨跌幅上限（主板 10% / 创业板 2020-08-24
    # 起 20% / ST 5% / 科创板 20% / 北交所 30%，真身 `validation/backtest/limits`）。
    # 1.5 = 留 50% 余量吃掉「涨停价四舍五入 + 复权精度」误差；<=0 或 None 即关闭清洗。
    # 为什么必须清：停牌复牌首日把整段停牌涨幅并到一天（002506.SZ 2015-08-12 = +986%），
    # 池内只剩个位数成员时一格就能把「指数」净值拉高一个数量级。
    ret_clean_tol=1.5,

    # ---- 富途 OpenAPI（FutuOpenD，分钟线备选数据源）----
    futu_host="127.0.0.1",        # FutuOpenD 监听地址
    futu_port=11111,              # FutuOpenD 端口（默认 11111）
    futu_rate_limit=55,           # 历史K线限频 60 次/30 秒，留余量取 55
    futu_rate_window=30.0,        # 限频窗口秒数

    # ---- 美股（财报日事件研究数据集，与 A 股主线隔离）----
    # us_start：日线/复权抓取起点。新浪美股日线实测可回溯到 1984（AAPL 10062 行），
    #           本项目从 2010 起（与 A 股 kline_market / 指数日线同起点口径）。
    us_start="2007-03-19",
    us_earn_start="2010-01-01",   # 财报日历扫描起点（实测 2010 年窗口有数据：2010-01-20 窗口 190 行）
    # 财报公布时刻接口（get_financials_earnings_price_history）实测限频「每30秒最多30次」，
    # 与历史K线的 60 次/30 秒不同，留余量取 28；日历接口（get_earnings_calendar）同窗口
    futu_earn_rate_limit=28,
    us_top_n=600,                 # 富途市值兜底池上限（--source futu 时用）
    earn_window_days=7,           # 财报日历单次窗口天数上限，接口硬限制「不超过7天」

    # ---- 港股（独立数据集，与 A 股主线隔离；板块 = 主板 / GEM）----
    # hk_start：港股日线抓取起点。与美股/A 股日线同口径（2010 起），便于跨市场对比。
    hk_start="2010-01-01",

    # ---- 新浪财经（美股日线唯一主源，无额度限制）----
    # 接口返回全历史不复权日线 [{d,o,h,l,c,v,a}]：v=股、a=美元但部分标的/年份为 "0"（源缺）。
    # 实测 AAPL 10062 行（1984-09-07~2026-10-27）、BRK.B 带点代码可用、5 只连发 9.18s 无失败。
    # 反例（已排除）：东财 push2his 全部镜像 2026-10-28 实测 HTTP 000 不可达。
    # ⚠️ 必须用 jsonp 版：json_v2 只返最近 ~5000 根（2007 起），
    #    jsonp 版返全历史（AAPL 1984-09-07 起 10064 根）——2005-2009 回测依赖这个
    sina_us_kline_url=("https://stock.finance.sina.com.cn/usstock/api/jsonp.php/"
                       "var%20_{symbol}=/US_MinKService.getDailyK?symbol={symbol}"),
    sina_pause=0.3,               # 单只请求后的休眠秒数（实测每只约 0.4s，保守加间隔）
    # 覆盖起点断言：raw 首行 trade_date 必须 <= 该值才算「已覆盖 2010 起」，否则重抓
    us_first_trade_date="20070319",

    # ---- 美股**指数**日线（2026-11-05）----
    # 项目内规范 key -> 新浪 symbol。实测 2026-11-05：
    #   `.inx` 标普500（5750 行 / 2004-01-02~2026-11-04 / 含 OHLCV，`a` 恒 "0"）✅
    #   `$inx` / `.SPX` / `SPX` / `^GSPC` 一律返回 null ❌；`.ixic`（纳指）、`.dji`（道指）同样可用。
    # 落盘：`US_INDEX_DIR/{key}.parquet`（key 不带点，避免生成隐藏文件）。
    sina_us_index_symbols={"spx": ".inx"},
)


# --------------------------------------------------------------------------- #
# 宽表分片根（2026-11-09 起行情唯一存储形态）
# --------------------------------------------------------------------------- #
# 目录语义（**与旧按票目录同名但含义不同**，迁移期两者并存）：
#   data/kline/<market>_daily/<field>/<year>.parquet          冻结片（write-once，只读）
#   data/kline/<market>_daily/<field>/incremental/<year>.parquet  当年增量片（每日重写）
#   data/kline/<market>_daily/<field>/_index.json              字段索引
#   data/kline/<market>_daily/_meta.json                       市场级索引
# `RAW_DIR` / `HFQ_DIR` / `US_RAW_DIR` 等旧常量在迁移期仍指向按票目录（抓数写入兜底用），
# **不得**作为宽表读写入口；宽表一律经 `market_daily_dir/field_dir/incremental_dir`。
MARKET_DAILY_DIRS = {"cn": ASHARE_DAILY, "us": US_KLINE_DIR, "hk": HK_KLINE_DIR}


def market_daily_dir(market: str = "cn") -> str:
    """市场级宽表根目录（`data/kline/<market>_daily`）。"""
    key = str(market or "cn").strip().lower()
    if key not in MARKET_DAILY_DIRS:
        raise KeyError(f"未知市场 {market!r}（可选 {sorted(MARKET_DAILY_DIRS)}）")
    return MARKET_DAILY_DIRS[key]


def field_dir(market: str, field: str) -> str:
    """某字段的分片目录（`<市场根>/<字段>`）：内含 `<年>.parquet` 与 `incremental/`。"""
    return os.path.join(market_daily_dir(market), str(field))


def incremental_dir(market: str, field: str) -> str:
    """当年增量片目录（`<市场根>/<字段>/incremental`）——唯一可写位置。"""
    return os.path.join(field_dir(market, field), "incremental")


def get_token() -> Any:
    """按优先级返回 token 字符串（可能为空）。"""
    env = os.environ.get("TUSHARE_TOKEN", "").strip()
    if env:
        return env
    tok = read_env_token(os.path.join(WORKSPACE, ".env"))
    if tok:
        return tok
    return CFG["TUSHARE_TOKEN"].strip()
