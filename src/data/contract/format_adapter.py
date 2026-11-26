# -*- coding: utf-8 -*-
"""
源格式 → tushare 契约的**唯一转换点**。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/contract/format_adapter.py

为什么单独一层：取数脚本只管取数与限流重试，格式归一只在这里。
新增数据源（akshare 等）只需在下面加一个 `from_xxx_*()`，取数脚本零改动。

三层契约（详见 `docs/公共_术语与口径.md`「存储契约与单位口径」章）：
  - 核心层（必填）：ts_code 命名、trade_date/trade_time、OHLCV、**vol 手 / amount 千元**
  - 扩展层（可选）：pct_chg / pre_close / turnover_rate / adj_factor
      源不提供时输出**整列 None**，让同一类文件 schema 稳定；下游按可空处理
  - 元数据层：ts_code / source / fetched_at / adjust，写 parquet schema metadata，不参与计算

单位换算（这是最容易静默算错的地方，实测过）：
  baostock、富途的 vol 是**股**、amount 是**元**；tushare 是**手**、**千元**。
  实测 000007.SZ 2025-10-24：5min 日聚合 5261200 股 / 38951968 元，
  日线 52612 手 / 38951.969 千元 —— 恰好差 100 / 1000 倍。

⚠️ 美股例外（`from_futu_us_*`）：美股无「手」概念，`vol = 股`、`amount = 美元`，
   **禁止套用 VOL_SCALE / AMOUNT_SCALE**（富途 volume=股、turnover=美元，
   与 tushare `us_daily` 口径一致，实测 AAPL 2026-10-26/27 收盘价逐笔相同）。
   美股代码用 tushare 格式 `AAPL`（无后缀），富途 `US.AAPL` 在转换时去前缀。
"""
import datetime as dt
import re
from typing import Any, Mapping, Sequence

# ---- 契约字段 ----
CORE_MIN = ("trade_time", "open", "high", "low", "close", "vol", "amount")
CORE_DAILY = ("trade_date", "open", "high", "low", "close", "vol", "amount")
# 扩展层：源不提供时整列填 None，保证同类文件 schema 一致
EXT_MIN = ("pct_chg", "pre_close")
EXT_DAILY = ("pct_chg", "pre_close", "turnover_rate", "adj_factor")

# 美股财报事件表列（「每股每财期一行」，下游事件研究 join 日线用，不可随意改名）
US_EARN_COLS = (
    "ts_code", "name", "fiscal_year", "financial_type", "period_text",
    "earn_date", "pub_type", "pub_time",
    "eps_actual", "eps_predict", "revenue_actual", "revenue_predict",
    "market_cap", "has_precise_time",
)

# baostock query_history_k_data_plus 的默认字段顺序
FIELDS_BAOSTOCK = "date,time,code,open,high,low,close,volume,amount"

#: baostock **日线**字段（2026-11-10 第二源）：日线没有 `time`，多了 preclose/turn/pctChg。
#: `tradestatus`（1=正常交易、0=停牌）与 `isST` 不进契约——停牌由 `vol==0` 表达，
#: ST 由 `data/store/dataset_status.py` 的名称判定维护，避免同一事实两个来源。
FIELDS_BAOSTOCK_DAILY = "date,open,high,low,close,preclose,volume,amount,turn,pctChg"

_TRADE_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
_TRADE_DATE_RE = re.compile(r"^\d{8}$")
_WESTOCK_RE = re.compile(r"^(sh|sz|bj)\d{6}$", re.IGNORECASE)

# 单位换算系数：源单位 -> tushare 单位
VOL_SCALE = {"share": 1.0 / 100.0}     # 股 -> 手
AMOUNT_SCALE = {"yuan": 1.0 / 1000.0}  # 元 -> 千元


# --------------------------------------------------------------------------- #
# 元数据
# --------------------------------------------------------------------------- #
def meta_for(ts_code: str, source: str, adjust: str = "raw",
             fetched_at: str | None = None) -> dict[str, Any]:
    """生成溯源元数据（写进 parquet schema metadata，不占数据列）。"""
    return {
        "ts_code": ts_code,
        "source": source,
        "adjust": adjust,           # raw / hfq / adj_factor，需与落盘目录一致
        "fetched_at": fetched_at or dt.datetime.now().isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _f(value: Any) -> float | None:
    """字符串 -> float；空/非法 -> None。"""
    try:
        text = str(value).strip()
        return float(text) if text else None
    except (TypeError, ValueError):
        return None


def _scaled(value: Any, scale: float) -> float | None:
    item = _f(value)
    return None if item is None else item * scale


def _f_na(value: Any) -> float | None:
    """`_f` 的 NaN 安全版：pandas 源的 NaN/NaT 统一归 None（美股 DataFrame 常见）。

    不改 `_f` 本身，避免影响既有 A 股转换路径的行为。
    """
    item = _f(value)
    return None if (isinstance(item, float) and item != item) else item


def _f_num(value: Any) -> float:
    """`_f` 的「缺值即 NaN」版：源不提供（None / 空串 / 非法）→ `float('nan')`。

    用于 `vol` / `amount` 这类**整列可能缺失**的量纲字段：中证/国证的基金类指数
    （`H11023.CSI` 中证债券基金、`CN6072.CNI` 中国债基、`930897.CSI` 非纯债基）
    在 tushare `index_daily` 里整列不返回这两列（源给 None），而契约校验要求非负数值列
    不得含 None。落成 NaN 与 `H11001.CSI` 的现状一致（该指数 amount 亦整列为 NaN），
    且回测/报告只消费 close，不会把 NaN 当 0 成交额使用。
    """
    item = _f(value)
    return float("nan") if item is None else item


def _s(value: Any) -> str | None:
    """字符串清洗：NaN/空串/字面量 'nan'/'None'/'N/A' -> None。"""
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    text = str(value).strip()
    return None if text in ("", "nan", "NaN", "NaT", "None", "N/A") else text


def _parse_bs_time(raw_time: Any) -> str | None:
    """baostock 17 位 time '20251024093500000' -> '2025-10-24 09:35:00'。"""
    raw_time = str(raw_time or "")
    if len(raw_time) < 14:
        return None
    return f"{raw_time[0:4]}-{raw_time[4:6]}-{raw_time[6:8]} {raw_time[8:10]}:{raw_time[10:12]}:{raw_time[12:14]}"


def _pad_none(rec: dict[str, list[Any]], fields: Sequence[str],
              n: int) -> dict[str, list[Any]]:
    """把 rec 里缺失的扩展字段补成整列 None，保证 schema 稳定。"""
    for field_name in fields:
        if field_name not in rec:
            rec[field_name] = [None] * n
    return rec


# --------------------------------------------------------------------------- #
# baostock 5min
# --------------------------------------------------------------------------- #
def from_baostock_min(ts_code: str, rows: Sequence[Sequence[str]],
                      fields: str = FIELDS_BAOSTOCK) -> dict[str, list[Any]]:
    """baostock 5min 行 -> tushare 契约（列式 dict）。

    rows:  `rs.data`，list[list[str]]，顺序由 `fields` 决定（默认 FIELDS_BAOSTOCK）
    换算:  volume 股 / 100 -> 手；amount 元 / 1000 -> 千元
    扩展:  baostock 无 pct_chg / pre_close，整列填 None
    """
    col = {name: i for i, name in enumerate(fields.split(","))}
    n = len(rows)
    rec = {
        "trade_time": [_parse_bs_time(row[col["time"]]) for row in rows],
        "open": [_f(row[col["open"]]) for row in rows],
        "high": [_f(row[col["high"]]) for row in rows],
        "low": [_f(row[col["low"]]) for row in rows],
        "close": [_f(row[col["close"]]) for row in rows],
        # 股 -> 手、元 -> 千元
        "vol": [_scaled(row[col["volume"]], VOL_SCALE["share"]) for row in rows],
        "amount": [_scaled(row[col["amount"]], AMOUNT_SCALE["yuan"]) for row in rows],
    }
    return _pad_none(rec, EXT_MIN, n)


# --------------------------------------------------------------------------- #
# baostock 日线（A 股第二源，2026-11-10）
# --------------------------------------------------------------------------- #
def from_baostock_daily(ts_code: str, rows: Sequence[Sequence[str]],
                        fields: str = FIELDS_BAOSTOCK_DAILY) -> dict[str, list[Any]]:
    """baostock 日线行 -> tushare 契约（列式 dict，列名与 `pro_bar(adj=None)` 对齐）。

    rows:  `rs.data`，list[list[str]]，顺序由 `fields` 决定。
    换算:  volume **股** / 100 -> 手；amount **元** / 1000 -> 千元（与 `from_baostock_min` 同口径）。
    扩展层: preclose -> pre_close；pctChg -> pct_chg（百分数，源已是 %）；turn -> turnover_rate；
           `change` / `adj_factor` 源不提供 → 整列 None（复权因子仍由 tushare 提供，
           见 `fetch_data._store_one_kline` 用 `hfq/raw` 反推）。

    ⚠️ **只用于 raw（不复权，adjustflag=3）**：baostock 的后复权基准与 tushare `adj_factor`
    起点不同，混进去会破坏 `hfq = raw × adj_factor` 恒等式与 `wide_verify` 的连续性断言。
    """
    col = {name: i for i, name in enumerate(fields.split(","))}

    def _at(row: Sequence[Any], name: str) -> Any:
        i = col.get(name)
        return None if i is None or i >= len(row) else row[i]

    n = len(rows)
    rec = {
        "trade_date": [_date8(_s(_at(row, "date"))) for row in rows],
        "open": [_f_na(_at(row, "open")) for row in rows],
        "high": [_f_na(_at(row, "high")) for row in rows],
        "low": [_f_na(_at(row, "low")) for row in rows],
        "close": [_f_na(_at(row, "close")) for row in rows],
        "vol": [_scaled(_at(row, "volume"), VOL_SCALE["share"]) for row in rows],
        "amount": [_scaled(_at(row, "amount"), AMOUNT_SCALE["yuan"]) for row in rows],
        "pre_close": [_f_na(_at(row, "preclose")) for row in rows],
        "pct_chg": [_f_na(_at(row, "pctChg")) for row in rows],
        "turnover_rate": [_f_na(_at(row, "turn")) for row in rows],
        "change": [None] * n,
        "adj_factor": [None] * n,
    }
    # 日期缺失的行直接丢弃（源偶发空行），否则下游按 trade_date 索引会炸
    keep = [i for i, trade_date in enumerate(rec["trade_date"]) if trade_date]
    if len(keep) != n:
        rec = {column_name: [value[i] for i in keep] for column_name, value in rec.items()}
    return rec


# --------------------------------------------------------------------------- #
# 富途 1min
# --------------------------------------------------------------------------- #
def from_futu_min(ts_code: str, rows: Any) -> dict[str, list[Any]]:
    """富途 request_history_kline 结果 -> tushare 契约（列式 dict）。

    rows:  list[dict]（或 pandas DataFrame，内部转 records）。
           关键字段：time_key / open / high / low / close / volume / turnover / last_close
    换算:  volume 股 -> 手；turnover 元 -> 千元
    """
    if hasattr(rows, "to_dict"):  # DataFrame
        rows = rows.to_dict("records")
    n = len(rows)
    get = lambda row, column_name: row.get(column_name) if isinstance(row, dict) else None  # noqa: E731
    rec = {
        "trade_time": [str(get(row, "time_key")) if get(row, "time_key") else None for row in rows],
        "open": [_f(get(row, "open")) for row in rows],
        "high": [_f(get(row, "high")) for row in rows],
        "low": [_f(get(row, "low")) for row in rows],
        "close": [_f(get(row, "close")) for row in rows],
        "vol": [_scaled(get(row, "volume"), VOL_SCALE["share"]) for row in rows],
        "amount": [_scaled(get(row, "turnover"), AMOUNT_SCALE["yuan"]) for row in rows],
    }
    # 富途给 last_close（前收盘），可填进扩展层；pct_chg 无源，整列 None
    rec["pre_close"] = [_f(get(row, "last_close")) for row in rows]
    return _pad_none(rec, EXT_MIN, n)


# --------------------------------------------------------------------------- #
# tushare index_daily（指数日线）
# --------------------------------------------------------------------------- #
def from_index_daily(ts_code: str, rows: Any) -> dict[str, list[Any]]:
    """tushare index_daily 结果 -> tushare 契约（列式 dict）。

    rows: index_daily 返回的 DataFrame 或 list[dict]，字段为
          ts_code/trade_date/open/high/low/close/pre_close/change/pct_chg/vol/amount

    单位口径（实测 2026-10-26，无需换算）：vol 已是**手**、amount 已是**千元**，
    与股票契约一致。交叉验证方式：amount/vol*10 反推成交均价是否落在合理区间——
      000300.SH 17.84 元 / 000905.SH 11.36 / 399006.SZ 32.67 /
      000852.SH 12.03 / 931643.CSI 71.99 元，与「蓝筹价低、创业板与科创芯片价高」相符。
    基金类指数（中证 `H11023`、国证 `CN6072`、`930897` 等）源**整列不提供** vol/amount，
    按 `_f_num` 落成 NaN（2026-11-17；与 `H11001.CSI` amount 整列 NaN 同口径），不填 0。
    扩展层（change / pct_chg / pre_close）：源不提供时整列填 None，保证 schema 稳定。
    """
    if hasattr(rows, "to_dict"):  # DataFrame
        rows = rows.to_dict("records")
    rows = sorted(rows, key=lambda row: str(row.get("trade_date")))  # 交易日升序，与 kline 一致
    get = lambda row, column_name: row.get(column_name)  # noqa: E731
    n = len(rows)
    rec = {
        "trade_date": [str(get(row, "trade_date")) if get(row, "trade_date") is not None else None for row in rows],
        "open": [_f(get(row, "open")) for row in rows],
        "high": [_f(get(row, "high")) for row in rows],
        "low": [_f(get(row, "low")) for row in rows],
        "close": [_f(get(row, "close")) for row in rows],
        "vol": [_f_num(get(row, "vol")) for row in rows],
        "amount": [_f_num(get(row, "amount")) for row in rows],
    }
    # 扩展层（指数源有 pre_close/change/pct_chg）：源缺则整列填 None，保证 schema 稳定
    for field_name in ("pre_close", "change", "pct_chg"):
        if rows and field_name in rows[0]:
            rec[field_name] = [_f(get(row, field_name)) for row in rows]
    return _pad_none(rec, EXT_MIN, n)


# --------------------------------------------------------------------------- #
# tushare index_dailybasic（指数每日估值，2026-11-04 新增）
# --------------------------------------------------------------------------- #
#: `index_dailybasic` 的列（契约：只保留这四列 + trade_date；其余列不进落盘文件）
INDEX_BASIC_FIELDS = ("pe", "pe_ttm", "pb", "turnover_rate")


def from_index_dailybasic(ts_code: str, rows: Any) -> dict[str, list[Any]]:
    """tushare `index_dailybasic` 结果 -> 指数估值契约（列式 dict）。

    rows: `index_dailybasic` 的 DataFrame / list[dict]，字段含
          ts_code / trade_date / pe / pe_ttm / pb / turnover_rate（+ 其他无关列）
    口径：**原样保留**（PE/PB 是无量纲倍数、turnover_rate 是百分数），没有单位换算；
    按 trade_date 升序，与 `kline/ashare_daily_index/{ts_code}.parquet` 对齐。
    """
    if hasattr(rows, "to_dict"):  # DataFrame
        rows = rows.to_dict("records")
    rows = sorted(rows, key=lambda row: str(row.get("trade_date")))
    n = len(rows)
    rec = {"trade_date": [str(row.get("trade_date")) if row.get("trade_date") is not None else None
                          for row in rows]}
    for field_name in INDEX_BASIC_FIELDS:
        rec[field_name] = [_f_na(row.get(field_name)) for row in rows]
    return _pad_none(rec, INDEX_BASIC_FIELDS, n)


# --------------------------------------------------------------------------- #
# 富途实时快照（指数当日未收盘 bar，2026-11-04 新增）
# --------------------------------------------------------------------------- #
def futu_to_ts_code(code: Any) -> str:
    """富途代码 'SH.000300' -> tushare '000300.SH'；已是 tushare 格式则原样返回。"""
    text = str(code or "").strip().upper()
    if "." not in text:
        return text
    head, tail = text.split(".", 1)
    return f"{tail}.{head}" if head in ("SH", "SZ", "BJ", "HK", "US") else text


def from_futu_snapshot(rows: Any) -> dict[str, list[Any]]:
    """富途 `get_market_snapshot` -> 快照契约（列式 dict，一行 = 一只指数的一笔快照）。

    rows: DataFrame / list[dict]，关键字段
          code / update_time / open_price / high_price / low_price / last_price /
          prev_close_price / volume / turnover
    单位换算（与 A 股契约一致）：`volume` 股 → **手**（/100）、`turnover` 元 → **千元**（/1000）。
    输出列：ts_code / snapshot_time / trade_date / open / high / low / close / vol /
            amount / pre_close
    """
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    # 停牌 / 无报价行（last_price 为 N/A）直接跳过：宁可少一行，也不落一个「价格为空」的当日 bar
    rows = [row for row in rows if _f(row.get("last_price")) is not None]
    n = len(rows)
    rec = {
        "ts_code": [futu_to_ts_code(row.get("code")) for row in rows],
        "snapshot_time": [_s(row.get("update_time")) for row in rows],
        "trade_date": [_date8(row.get("update_time")) for row in rows],
        "open": [_f(row.get("open_price")) for row in rows],
        "high": [_f(row.get("high_price")) for row in rows],
        "low": [_f(row.get("low_price")) for row in rows],
        "close": [_f(row.get("last_price")) for row in rows],
        "vol": [_scaled(row.get("volume"), VOL_SCALE["share"]) for row in rows],
        "amount": [_scaled(row.get("turnover"), AMOUNT_SCALE["yuan"]) for row in rows],
        "pre_close": [_f(row.get("prev_close_price")) for row in rows],
    }
    return _pad_none(rec, ("pre_close",), n)


# --------------------------------------------------------------------------- #
# 富途美股日线（raw / hfq）
# --------------------------------------------------------------------------- #
def us_code(security: Any) -> str:
    """富途美股代码 'US.AAPL' -> tushare 美股格式 'AAPL'（已无前缀则原样返回）。"""
    text = str(security or "").strip().upper()
    return text[3:] if text.startswith("US.") else text


def _date8(value: Any) -> str | None:
    """任意日期表示 -> 'YYYYMMDD'：'2026-10-28' / '2026/10/28' / '20261028' / 秒级时间戳。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 8 and digits[:4].isdigit():
        # '2026-10-28 00:00:00' -> 20261028（只取前 8 位年月日）
        year_value = int(digits[:4])
        if 1900 <= year_value <= 2200:
            return digits[:8]
    if digits.isdigit() and len(digits) == 10:
        # 富途部分字段给 10 位秒级时间戳（如 pub_trading_day），按本地时区还原日期
        return dt.datetime.fromtimestamp(int(digits)).strftime("%Y%m%d")
    return None


def _norm_period(period_text: Any) -> str | None:
    """财期文本归一为 'YYYYQn' / 'YYYYFY'：'2022/Q1' -> '2022Q1'，'2026Q3' 原样。"""
    text = str(period_text or "").strip().upper().replace("/", "").replace(" ", "")
    return text or None


def _fiscal_year(period_text: Any) -> int | None:
    """从归一后的财期取财年：'2026Q3' -> 2026；取不到返回 None。"""
    match = re.match(r"^(\d{4})", _norm_period(period_text) or "")
    return int(match.group(1)) if match else None


def _fiscal_type(period_text: Any) -> str | None:
    """从归一后的财期取财期类型：'2026Q3' -> 'Q3'；取不到返回 None。"""
    text = _norm_period(period_text)
    if not text:
        return None
    match = re.match(r"^\d{4}([A-Z]+\d*)$", text)
    return match.group(1) if match else None


def norm_pub_type(value: Any) -> str | None:
    """盘前/盘后归一。

    富途两套枚举混用（实测）：
      财报日历 get_earnings_calendar   -> BEFORE / AFTER / REGULAR / N/A
      个股时刻 get_financials_earnings_price_history -> PRE_MARKET / AFTER_MARKET / REGULAR
    统一为 BEFORE（盘前）/ AFTER（盘后）/ REGULAR（盘中或未识别出时段）。
    """
    text = str(value or "").strip().upper()
    if not text or text in ("N/A", "NONE", "UNKNOWN"):
        return None
    if "AFTER" in text:
        return "AFTER"
    if "BEFORE" in text or text.startswith("PRE"):
        return "BEFORE"
    if text == "REGULAR":
        return "REGULAR"
    return text


def from_futu_us_daily(ts_code: str, rows: Any) -> dict[str, list[Any]]:
    """富途 request_history_kline（美股 K_DAY）-> 美股日线契约（列式 dict）。

    rows: list[dict] 或 DataFrame。关键字段：
          time_key / open / high / low / close / volume / turnover / last_close /
          change_rate / turnover_rate

    单位口径（与 A 股不同，**不做换算**）：
          volume（股）   -> vol
          turnover（美元）-> amount
    扩展层：last_close -> pre_close；change_rate -> pct_chg；turnover_rate 直取；
          adj_factor 整列 None（复权因子由独立的 adj_factor/ 目录承载）。
    时间：time_key '2026-10-27 00:00:00' -> trade_date '20261027'，按日期升序去重。
    """
    if hasattr(rows, "to_dict"):  # DataFrame
        rows = rows.to_dict("records")
    rows = [row for row in rows if _s(row.get("time_key")) is not None]
    rows.sort(key=lambda row: str(row.get("time_key")))
    seen, uniq = set(), []
    for row in rows:
        trade_date = _date8(row.get("time_key"))
        if trade_date is None or trade_date in seen:      # 同一交易日只留一条
            continue
        seen.add(trade_date)
        uniq.append(row)
    rec = {
        "trade_date": [_date8(row.get("time_key")) for row in uniq],
        "open": [_f_na(row.get("open")) for row in uniq],
        "high": [_f_na(row.get("high")) for row in uniq],
        "low": [_f_na(row.get("low")) for row in uniq],
        "close": [_f_na(row.get("close")) for row in uniq],
        # 美股：vol=股、amount=美元，不换算（禁止套 VOL_SCALE / AMOUNT_SCALE）
        "vol": [_f_na(row.get("volume")) for row in uniq],
        "amount": [_f_na(row.get("turnover")) for row in uniq],
        "pre_close": [_f_na(row.get("last_close")) for row in uniq],
        "pct_chg": [_f_na(row.get("change_rate")) for row in uniq],
        "turnover_rate": [_f_na(row.get("turnover_rate")) for row in uniq],
    }
    rec["adj_factor"] = [None] * len(uniq)
    return rec


# --------------------------------------------------------------------------- #
# 新浪美股日线（唯一主源，无额度限制）
# --------------------------------------------------------------------------- #
def from_sina_us_daily(ts_code: str, rows: Any) -> dict[str, list[Any]]:
    """新浪 `US_MinKService.getDailyK` -> 美股日线契约（列式 dict）。

    rows: list[dict]，源字段 `{d, o, h, l, c, v, a}`：
          d 日期 'YYYY-MM-DD'；o/h/l/c 美元；v 成交量（**股**）；a 成交额（**美元**）

    单位（与 A 股不同，**不做换算**）：
          v（股）-> vol；a（美元）-> amount
          ⚠️ 源在部分标的/年份把成交额返回成 `"0"`（实测 AAPL 2015 年 252 天全 0、
             2020 年 253/253 有值；BRK.B 2015 年全有），这是**源缺**而非真实零成交额
             -> 归一为 None，**禁止用 vol×close 估算填充**。
    扩展层：pre_close 由上一条 close 推导、pct_chg 用 close/pre_close 算百分数、
          turnover_rate / adj_factor 整列 None（复权因子由 adj_factor/ 目录承载）。
    时间：按 d 升序去重。
    """
    if hasattr(rows, "to_dict"):  # DataFrame
        rows = rows.to_dict("records")
    rows = sorted(rows, key=lambda row: str(row.get("d") or ""))
    rec = {column_name: [] for column_name in ("trade_date", "open", "high", "low", "close", "vol", "amount",
                           "pre_close", "pct_chg", "turnover_rate", "adj_factor")}
    seen, prev = set(), None
    for row in rows:
        trade_date = _date8(_s(row.get("d")))
        if trade_date is None or trade_date in seen:
            continue
        seen.add(trade_date)
        close_value = _f_na(row.get("c"))
        a = _f_na(row.get("a"))
        rec["trade_date"].append(trade_date)
        rec["open"].append(_f_na(row.get("o")))
        rec["high"].append(_f_na(row.get("h")))
        rec["low"].append(_f_na(row.get("l")))
        rec["close"].append(close_value)
        rec["vol"].append(_f_na(row.get("v")))
        rec["amount"].append(None if (a is None or a == 0) else a)
        rec["pre_close"].append(prev)
        rec["pct_chg"].append(None if (prev in (None, 0) or close_value is None) else (close_value / prev - 1.0) * 100.0)
        rec["turnover_rate"].append(None)
        rec["adj_factor"].append(None)
        prev = close_value
    return rec


def hfq_from_raw_adj(raw_rec: Mapping[str, Sequence[Any]],
                     adj_rec: Mapping[str, Sequence[Any]]
                     ) -> dict[str, list[Any]]:
    """后复权纯函数：不复权序列 + 富途除权因子 -> 后复权序列（列式 dict）。

    口径（与富途 `request_history_kline(autype=HFQ)` 对齐，实测校准：AAPL 2026-10-27
    raw close 347.1 × 累计因子 230.8 = 80118.0 = 富途 HFQ 序列值）：

        hfq_factor(t) = ∏_{e: ex_div_date(e) <= t} (1 / forward_adj_factorA(e))
        hfq_price(t)  = raw_price(t) × hfq_factor(t)

    因子取 `1/forward_adj_factorA`（**不是** backward）：实测富途 rehab 里
      · 拆股 2:1 -> forward 0.5   -> 1/0.5   = 2.0（放大 2 倍）
      · 拆股 7:1 -> forward 0.14286 -> 7.0；4:1 -> 0.25 -> 4.0
      · 分红 0.27 美元 -> forward 0.99913 -> 1.00087（而 backward_adj_factorA 对分红恒为 1.0，
        真实信息在 forward 里；backward_adj_factorB 存的是每股分红金额，不是倍数）
    forward 缺失或为 0 时才退回 `backward_adj_factorA`；两者都不可用则跳过该事件。

    vol / amount **不复权**，原样带出；pre_close / pct_chg 用复权价重算；
    adj_factor 列写逐累计因子（便于回溯）。不修改入参。
    """
    dates = list(raw_rec.get("trade_date") or [])
    n = len(dates)
    if n == 0:
        return {column_name: [] for column_name in ("trade_date", "open", "high", "low", "close", "vol", "amount",
                               "pre_close", "pct_chg", "turnover_rate", "adj_factor")}

    ex = adj_rec.get("ex_div_date") or []
    back = adj_rec.get("backward_adj_factorA") or []
    fwd = adj_rec.get("forward_adj_factorA") or []
    events = []
    for i, trade_date in enumerate(ex):
        b = back[i] if i < len(back) else None
        field_name = fwd[i] if i < len(fwd) else None
        if field_name not in (None, 0):
            b = 1.0 / field_name          # 首选：1/forward（拆股与分红都正确）
        if b is None or b <= 0:
            continue
        events.append((str(trade_date), float(b)))
    events.sort()

    # 契约要求 trade_date 升序；上游若未排序则先按日期重排 OHLC 等列
    if any(dates[i] > dates[i + 1] for i in range(n - 1)):
        order = sorted(range(n), key=lambda i: dates[i])

        def _pick(col: str) -> list[Any]:
            column_values = raw_rec.get(col)
            return [column_values[i] for i in order] if column_values and len(column_values) == n else [None] * n
        dates = _pick("trade_date")
        cols = {column: _pick(column) for column in ("open", "high", "low", "close", "vol", "amount", "turnover_rate")}
    else:
        cols = {column: (raw_rec.get(column) or [None] * n) for column in
                ("open", "high", "low", "close", "vol", "amount", "turnover_rate")}

    rec = {column_name: [] for column_name in ("trade_date", "open", "high", "low", "close", "vol", "amount",
                           "pre_close", "pct_chg", "turnover_rate", "adj_factor")}
    column_name, factor, prev = 0, 1.0, None
    for i, trade_date in enumerate(dates):
        while column_name < len(events) and events[column_name][0] <= trade_date:   # 除权日 <= 当日 -> 计入累计因子
            factor *= events[column_name][1]
            column_name += 1
        open_value, h, low, close_value = (cols["open"][i], cols["high"][i], cols["low"][i], cols["close"][i])
        co = None if open_value is None else open_value * factor
        ch = None if h is None else h * factor
        cl = None if low is None else low * factor
        cc = None if close_value is None else close_value * factor
        rec["trade_date"].append(trade_date)
        rec["open"].append(co)
        rec["high"].append(ch)
        rec["low"].append(cl)
        rec["close"].append(cc)
        rec["vol"].append(cols["vol"][i])
        rec["amount"].append(cols["amount"][i])
        rec["pre_close"].append(prev)
        rec["pct_chg"].append(None if (prev in (None, 0) or cc is None) else (cc / prev - 1.0) * 100.0)
        rec["turnover_rate"].append(cols["turnover_rate"][i])
        rec["adj_factor"].append(factor)
        prev = cc
    return rec


# --------------------------------------------------------------------------- #
# 富途美股复权因子（get_rehab）
# --------------------------------------------------------------------------- #
US_ADJ_COLS = ("ex_div_date", "split_ratio", "per_cash_div", "special_dividend",
               "forward_adj_factorA", "forward_adj_factorB",
               "backward_adj_factorA", "backward_adj_factorB")


def from_futu_us_adj(ts_code: str, rows: Any) -> dict[str, list[Any]]:
    """富途 get_rehab（除权除息）-> 美股复权因子表（列式 dict）。

    与 A 股 `adj_factor/` 同语义：只存因子本身，不存前复权序列。
    ex_div_date 统一 'YYYYMMDD'，按日期升序去重。
    字段缺失（富途只填实际发生的那一类）整列填 None，保证 schema 稳定。
    """
    if hasattr(rows, "to_dict"):  # DataFrame
        rows = rows.to_dict("records")
    rows = sorted(rows, key=lambda row: str(row.get("ex_div_date") or ""))
    seen, uniq = set(), []
    for row in rows:
        trade_date = _date8(row.get("ex_div_date"))
        if trade_date is None or trade_date in seen:
            continue
        seen.add(trade_date)
        uniq.append(row)
    rec = {"ex_div_date": [_date8(row.get("ex_div_date")) for row in uniq]}
    for field_name in US_ADJ_COLS[1:]:
        rec[field_name] = [_f_na(row.get(field_name)) for row in uniq]
    return rec


# --------------------------------------------------------------------------- #
# 富途美股财报事件（日历 / 个股财报日）
# --------------------------------------------------------------------------- #
def from_futu_us_earnings(rows: Any, source: str = "calendar"
                          ) -> dict[str, list[Any]]:
    """富途财报数据 -> 事件表（US_EARN_COLS 列式 dict）。

    source="calendar"：get_earnings_calendar(Market.US, begin, end) 的 DataFrame。
        含 name / earnings_date / pub_type(BEFORE|AFTER) / period_text('2026Q3') /
        eps_actual / eps_predict / revenue_actual / revenue_predict / market_cap。
        无精确公布时刻 -> pub_time 整列 None、has_precise_time=False。
        注意：日历是**事后快照**，eps_actual/revenue_actual 在历史窗口属未来信息，
        不可当日可得信号使用（台账「已知坑」有记）。

    source="by_code"：get_financials_earnings_price_history(code) 的 DataFrame。
        每财期被展开成「财报日前后约 29 行」，这里按财期去重取最新公布时刻。
        有 pub_time_str（精确到分）与 pub_type(AFTER_MARKET)，但**无** eps/revenue/market_cap
        -> 这些列整列 None。该接口约只回溯 20 个财期（2022+）。
    """
    if hasattr(rows, "to_dict"):  # DataFrame
        rows = rows.to_dict("records")

    if source == "calendar":
        rec_cols = {column: [] for column in US_EARN_COLS}
        seen = set()
        for row in sorted(rows, key=lambda item: str(item.get("earnings_date") or "")):
            code = us_code(row.get("security"))
            ptext = _norm_period(row.get("period_text"))
            edate = _date8(row.get("earnings_date"))
            if not code or not edate:
                continue
            key = (code, ptext, edate)
            if key in seen:          # 同股同日同财期去重（日历偶有重复）
                continue
            seen.add(key)
            rec_cols["ts_code"].append(code)
            rec_cols["name"].append(_s(row.get("name")))
            rec_cols["fiscal_year"].append(_fiscal_year(ptext))
            rec_cols["financial_type"].append(_fiscal_type(ptext))
            rec_cols["period_text"].append(ptext)
            rec_cols["earn_date"].append(edate)
            rec_cols["pub_type"].append(norm_pub_type(row.get("pub_type")))
            rec_cols["pub_time"].append(None)
            rec_cols["eps_actual"].append(_f_na(row.get("eps_actual")))
            rec_cols["eps_predict"].append(_f_na(row.get("eps_predict")))
            rec_cols["revenue_actual"].append(_f_na(row.get("revenue_actual")))
            rec_cols["revenue_predict"].append(_f_na(row.get("revenue_predict")))
            rec_cols["market_cap"].append(_f_na(row.get("market_cap")))
            rec_cols["has_precise_time"].append(False)
        return rec_cols

    if source == "by_code":
        # 按财期去重：同一财期的多行只是「财报日前后交易日」，保留 pub_time 最新的一条
        best = {}
        for row in rows:
            ptext = _norm_period(row.get("period_text"))
            if not ptext:
                continue
            pub_time = _s(row.get("pub_time_str"))
            earn_date = _date8(_s(row.get("pub_trading_day_str")) or row.get("pub_trading_day"))
            cur = best.get(ptext)
            if cur is None or (pub_time or "") > (cur.get("pub_time") or ""):
                best[ptext] = {"pub_time": pub_time, "earn_date": earn_date,
                               "pub_type": row.get("pub_type")}
        rec_cols = {column: [] for column in US_EARN_COLS}
        for ptext in sorted(best):
            value = best[ptext]
            if not value["earn_date"]:
                continue
            rec_cols["ts_code"].append(None)      # 单只文件由脚本写入 ts_code 元数据，此处留空待填
            rec_cols["name"].append(None)
            rec_cols["fiscal_year"].append(_fiscal_year(ptext))
            rec_cols["financial_type"].append(_fiscal_type(ptext))
            rec_cols["period_text"].append(ptext)
            rec_cols["earn_date"].append(value["earn_date"])
            rec_cols["pub_type"].append(norm_pub_type(value["pub_type"]))
            rec_cols["pub_time"].append(value["pub_time"])
            rec_cols["eps_actual"].append(None)
            rec_cols["eps_predict"].append(None)
            rec_cols["revenue_actual"].append(None)
            rec_cols["revenue_predict"].append(None)
            rec_cols["market_cap"].append(None)
            rec_cols["has_precise_time"].append(bool(value["pub_time"]))
        return rec_cols

    raise ValueError(f"source 只支持 calendar / by_code，收到: {source}")


# --------------------------------------------------------------------------- #
# 落盘前自检
# --------------------------------------------------------------------------- #
def validate(rec: Any, meta: Mapping[str, Any] | None = None,
             kind: str = "min") -> list[str]:
    """落盘前自检，返回违规项列表（空列表 = 通过）。

    kind: "min"（分钟线）/ "daily"（A 股日线）/ "us_daily"（美股日线）

    us_daily 与 daily 的唯一差异：**amount 允许为 None**——新浪美股源在部分标的/年份
    把成交额返回成 "0"（实测 AAPL 2015 年 252 天全缺、2020 年全有），归一时留 None 而非估算；
    vol 仍必须非 None 非负（成交量从无缺失）。
    """
    errs = []
    core = CORE_MIN if kind == "min" else CORE_DAILY

    if not isinstance(rec, dict):
        return [f"结构不是 dict: {type(rec).__name__}"]

    # 1) 核心字段齐全
    missing = [field_name for field_name in core if field_name not in rec]
    if missing:
        errs.append(f"缺核心字段: {missing}")

    # 2) 各列等长
    lens = {column_name: len(value) for column_name, value in rec.items() if isinstance(value, list)}
    if len(set(lens.values())) > 1:
        errs.append(f"各列长度不一致: {lens}")

    # 3) 时间格式
    n = len(rec.get(core[0], []))
    if kind == "min":
        bad = [trade_time_value for trade_time_value in rec.get("trade_time", [])
               if trade_time_value is not None and not _TRADE_TIME_RE.match(str(trade_time_value))]
        if bad:
            errs.append(f"trade_time 格式不符 YYYY-MM-DD HH:MM:SS，例: {bad[:3]}")
    else:
        bad = [trade_date for trade_date in rec.get("trade_date", [])
               if trade_date is not None and not _TRADE_DATE_RE.match(str(trade_date))]
        if bad:
            errs.append(f"trade_date 格式不符 YYYYMMDD，例: {bad[:3]}")

    # 4) 单位量级：vol/amount 不得为 None 且非负（美股 amount 例外，见 docstring）
    for field_name in ("vol", "amount"):
        vals = rec.get(field_name, [])
        if len(vals) != n:
            continue
        if not (kind == "us_daily" and field_name == "amount"):
            if any(value is None for value in vals):
                errs.append(f"{field_name} 含 None（源字段缺失或解析失败）")
        if any(isinstance(value, (int, float)) and value < 0 for value in vals):
            errs.append(f"{field_name} 含负值")

    # 5) 代码合规：元数据里不得出现 westock 形式
    if meta:
        code = str(meta.get("ts_code", ""))
        if _WESTOCK_RE.match(code):
            errs.append(f"ts_code 仍是 westock 形式: {code}")
        if not meta.get("source"):
            errs.append("meta 缺 source（无法溯源）")
    return errs
