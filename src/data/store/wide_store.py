# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/store/wide_store.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：宽表分片 hfq_*、raw_*、adj_factor、mv_total_mv、pb）

wide_store：**行情宽表的唯一读写门面**（数据本体 = `data/kline/<market>_daily/<field>/<year>.parquet`）。

**宽表即唯一存储形态**：不存在任何按票文件，也没有「从按票目录重建」的路径。
读 = `load(name, days, codes)`（按年拼片 + 列裁剪 + reindex）；写 = `append_wide` /
`append_valuation`（当日截面直写当年增量片，历史年份写冻结片）。元数据真身是
`data/store/wide_meta.py`（三层索引 + 写流水 + 年度翻篇）。

为什么要有它：因子上下文、收益面板、回测价格、涨跌停判定、建池市值原来都逐股读小文件
（实测单次 ctx 约 1.9 万次读盘 / 324 秒）；宽表把同一批行情拼成一张表，消费方「读一次 + 切片」。

写盘两道闸门：**缩轴**（新日轴 < 现表 90% → 拒绝，小样本须换临时市场目录）与
**全空表**（已有分片时新表非空占比 < 5% → 拒绝）。数值必须与抓数源逐值一致
（校验见 `scripts/check_wide_store.py`）。

表清单（name → 源字段 → dtype；index=YYYYMMDD，columns=ts_code）：

| 表 | 源 | dtype |
|---|---|---|
| `raw_open` / `raw_pre_close` | `daily` 的 `open` / `pre_close` | float64（涨跌停判板要原精度） |
| `raw_close` / `raw_vol` / `raw_amount` | `daily` 的 `close` / `vol` / `amount` | float32 |
| `adj_factor` | `adj_factor` 接口 | float32 |
| `hfq_open` / `hfq_high` / `hfq_low` | `raw × adj_factor` | float32 |
| `hfq_close` | `raw_close × adj_factor` | float64（收益率与 alpha101 要原精度） |
| `mv_*` / `pb` / `dv_ttm` | `daily_basic` 的 6 个估值字段 | 见 `TABLES` |
| `status` | `dataset_status` 回算（不在 `ensure` 里建） | int8 |

`ensure` 是**校验入口**，不再「缺表就重建」：分片缺失 / 落后 / 尾行整行为空时直接
`RuntimeError` 并给出补数命令——宽表不可自我生成，只能由抓数写。

用法：
  from data.store import wide_store
  wide_store.ensure(["hfq_close", "raw_pre_close"], days, codes)   # 校验齐全（缺则报错）
  df = wide_store.load("hfq_close", days, codes)                   # 纯读切片
  wide_store.append_wide("raw_close", day_by_code)                 # 当日截面直写增量片

运维：
  python scripts/fetch.py cache                       # 看统计
  python scripts/check_wide_store.py --fast           # 体检
"""
import contextlib
import os
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import sys
import time
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

from data.store import paths as config, wide_meta  # noqa: E402
from common.util.io import load_json, read_panel, save_panel  # noqa: E402

#: 本访问层默认市场（A 股）。美股/港股通过 `market=` 参数显式指定（阶段 4 打通）。
MARKET = "cn"

# 2026-11-09：旧单文件缓存（`data/宽表分片 *.parquet` + 其 `_meta.json`）**已退役**。
# 宽表的唯一形态是 `data/kline/<market>_daily/<field>/<year>.parquet` + `incremental/`，
# 元数据真身是 `data/store/wide_meta.py`（三层索引 + 写流水）。本模块不再持有任何缓存目录常量。
# 并行读单票文件的线程数：**唯一真身是 `util.parallel.IO_WORKERS`**（不要在别处再写死一份）。

# --------------------------------------------------------------------------- #
# 表定义：name -> TableSpec(kind, field, dtype)
#   kind = "kline"（行情/估值，抓数写入）/ "status"（`dataset_status` 回算，`ensure` 跳过）
#   field = 该表在源里的列名（估值 6 列即 `daily_basic` 的字段名）
#   dtype：只有三张表是 float64，其余 float32（与各消费方原实现的建框 dtype 对齐）：
#   · `hfq_close` —— 收益面板 `ret = close.pct_change()` 与 alpha101 的 returns 要用原精度；
#   · `raw_open` / `raw_pre_close` —— 涨跌停判板（`validation/backtest/limits.py` 用
#     `_PRICE_EPS=1e-6` 比较涨跌停价，float32 在百元价位绝对误差可达 4e-6 > 1e-6，会翻转边界判定）。
# --------------------------------------------------------------------------- #
class TableSpec(NamedTuple):
    kind: str
    field: str
    dtype: str


TABLES: Dict[str, TableSpec] = {
    "hfq_open":          TableSpec("kline", "open", "float32"),
    "hfq_high":          TableSpec("kline", "high", "float32"),
    "hfq_low":           TableSpec("kline", "low", "float32"),
    "hfq_close":         TableSpec("kline", "close", "float64"),
    "raw_open":          TableSpec("kline", "open", "float64"),
    "raw_close":         TableSpec("kline", "close", "float32"),
    "raw_pre_close":     TableSpec("kline", "pre_close", "float64"),
    "raw_vol":           TableSpec("kline", "vol", "float32"),
    "raw_amount":        TableSpec("kline", "amount", "float32"),
    "adj_factor":        TableSpec("kline", "factor", "float32"),
    # 估值 6 列（2026-11-15 删 3 张表：pe_ttm / ps_ttm / mv_float_share，全仓零公式消费）
    "mv_total_mv":       TableSpec("kline", "total_mv", "float32"),
    "mv_circ_mv":        TableSpec("kline", "circ_mv", "float32"),
    "mv_turnover_rate":  TableSpec("kline", "turnover_rate", "float64"),
    "mv_total_share":    TableSpec("kline", "total_share", "float64"),
    "pb":                TableSpec("kline", "pb", "float32"),
    "dv_ttm":            TableSpec("kline", "dv_ttm", "float32"),
    # 状态位掩码（2026-11-09）：由 `data/store/dataset_status.py` 回算，`ensure` 永不碰它
    "status":            TableSpec("status", "status", "int8"),
}


def _dtype_of(name: str) -> str:
    return TABLES[name].dtype


# --------------------------------------------------------------------------- #
# 一、全市场代码（「按日类」宽表的列）
# --------------------------------------------------------------------------- #
def all_market_codes() -> List[str]:
    """全市场代码（stock_list 的键，含已退市），用于「按日类」宽表的列。

    按日类表（mv_total_mv / mv_turnover_rate / pb）必须用**全市场列**：建池
    （`equity_candidates.resolve.build_base`）要的是「各板块全部票」，用某个池/宇宙名单建列会让池变小、
    口径漂移。读取侧仍按需 `reindex(columns=codes)` 切片。
    """
    sl = load_json(config.STOCK_LIST, {}) or {}
    return sorted(str(code) for code in sl.keys())


def _tail_row_empty(name: str, day: str) -> bool:
    """实测「该表 `day` 这一行是否整行为空」——**不看索引，直接读分片**。

    为什么需要（2026-11-24 用户口径：抓数不要完全相信落盘元数据）：`_index.json` 说
    `last_day` 已到，不等于那一行真有值（写盘中断、全空表守卫生效前的历史空洞）。只靠
    索引会把「没数据」当成「已最新」而跳过重建，后面每天都带着空洞跑。
    读不到分片 / 异常 → 返回 False（不据此改变既有判定，避免误触发全量重建）。
    """
    try:
        panel_df = load(name, [str(day)])
    except Exception:                                   # noqa: BLE001  读不到不改变判定
        return False
    if panel_df is None or not len(panel_df) or str(day) not in panel_df.index:
        return False
    try:
        return not bool(panel_df.loc[str(day)].notna().any())
    except (KeyError, ValueError):
        return False


def _stale_reason(name: str, days: List[str]) -> str:
    """该表「落后 / 缺片 / 尾行整行为空」的原因（空串 = 齐全）。

    基准取「行情已到货末日」（`raw_vol` 的字段索引），不取交易日历末日：
    盘中/休市/源未发布时日历已前进而行情没到，按 `days[-1]` 判会每天误报落后。
    """
    field_index = wide_meta.read_field_index(MARKET, name) or {}
    if not (field_index.get("frozen") or field_index.get("incremental")):
        return "没有任何分片"
    last = str(field_index.get("last_day") or "")
    frontier = str(wide_meta.read_field_index(MARKET, "raw_vol").get("last_day") or "")
    want = min(str(days[-1]), frontier) if frontier else str(days[-1])
    if last < want:
        return f"末交易日 {last or '(空)'} 落后 {want}"
    if last == want and _tail_row_empty(name, last):
        return f"{last} 行整行为空（数据未落）"
    return ""


def ensure(names: Optional[Iterable[str]] = None, days: Optional[List[str]] = None,
           codes: Optional[List[str]] = None, *,
           verbose: bool = True) -> Dict[str, str]:
    """**校验**宽表齐全（缺片 / 落后 / 尾行整行为空 → 直接报错），返回 `{name: hit|error}`。

    宽表不可自我生成：数据只能由抓数写（`append_wide` / `append_valuation`）。
    发现落后时抛 `RuntimeError` 并给出补数命令，不再有「读按票文件重建」这条退路。

    `days`：要覆盖的交易日轴（缺省 = trade_cal 全量）。
    `codes`：**保留形参**——`validation/backtest/limits.py`（冻结区）按位置传；
    本函数不再按代码集合判定新鲜度（列集合由 `append_wide` 自动扩列，扩列失败由写路径报错）。
    """
    names = list(names or TABLES.keys())
    days = [str(trade_date) for trade_date in (days or load_json(config.TRADE_CAL, []) or [])]
    if not days:
        raise RuntimeError("[wide-store] 无可用的交易日轴（trade_cal 缺失）："
                           "先跑 python scripts/fetch.py fetch-data --task meta")
    result: Dict[str, str] = {}
    problems = []
    for name in names:
        if name not in TABLES:
            raise KeyError(f"[wide-store] 未知宽表 {name!r}，可选 {sorted(TABLES)}")
        if TABLES[name].kind == "status":
            # 状态表由 `dataset_status.refresh_daily()` 回算写入，`ensure` 永不校验它
            result[name] = "hit"
            continue
        why = _stale_reason(name, days)
        if why:
            problems.append((name, why))
            result[name] = "error"
        else:
            result[name] = "hit"
    if problems:
        detail = "；".join(f"{table}: {why}" for table, why in problems)
        raise RuntimeError(
            f"[wide-store] 宽表落后或缺失（{detail}）。宽表不能自我重建，补数后重跑：\n"
            f"  python scripts/fetch.py fetch-data --task kline   # 行情 10 张表\n"
            f"  python scripts/fetch.py fetch-data --task mv      # 估值 6 张表\n"
            f"  体检：python scripts/check_wide_store.py --fast")
    if verbose:
        print(f"[wide-store] 校验通过：{len(result)} 张表", flush=True)
    return result


# --------------------------------------------------------------------------- #
# 五、读
# --------------------------------------------------------------------------- #
#: 自建指数「保形代理量价」（`open/high/low/close/vol/amount`）所需的六张宽表
#: （逻辑名 → `TABLES` 键）。价格类用**后复权**（与 `ret_panel` 同口径，跨日比率 = 真实收益），
#: 成交量额用**不复权**原值（无复权概念；单位沿用 tushare 契约：`vol` 手 / `amount` 千元）。
#: 消费方：`IndexContext.panels`（`index/core.py::_proxy_ohlcv` 把它们按当日成分聚合成代理量价）。
OHLCV_PANELS: Dict[str, str] = {
    "open": "hfq_open", "high": "hfq_high", "low": "hfq_low",
    "close": "hfq_close", "vol": "raw_vol", "amount": "raw_amount",
}


def ohlcv_panels(days: Optional[List[str]] = None, codes: Optional[List[str]] = None, *,
                 strict: bool = False) -> Optional[Dict[str, pd.DataFrame]]:
    """装载 `OHLCV_PANELS` 六张宽表 → `{逻辑名: DataFrame}`，供 `IndexContext.panels`。

    **只读不建**：缺表时 `strict=True` 抛异常、否则跳过（返回已拿到的部分；全缺 → None，
    调用方据此退化为 close-only）。`codes` 给了会下推到 parquet 列裁剪。
    """
    out: Dict[str, pd.DataFrame] = {}
    for logical, table in OHLCV_PANELS.items():
        panel_df = load(table, days, codes, strict=strict)
        if panel_df is not None and len(panel_df):
            out[logical] = panel_df
    return out or None


def _load_sharded(name: str, days: Optional[List[str]],
                  codes: Optional[List[str]]) -> Optional[pd.DataFrame]:
    """从分片读：按 `days` 覆盖的年份拼 1~3 个文件，列裁剪下推，最后 reindex 补 NaN。

    年份缺失（该年没有分片）不报错——保留 NaN 行，语义等于「那年还没有这只票的数据」。
    """
    field_index = wide_meta.read_field_index(MARKET, name) or {}
    if days is None:
        first = str(field_index.get("first_day") or "")
        last = str(field_index.get("last_day") or "")
        if not first or not last:
            return None
        # 轴 = 本地 `trade_cal`（A 股日历）。港美股历史读数均在该轴下产出，
        # 换成原生日历会改变回测交易日集合 → 读数漂移，故保持一致（已知局限，见 README）。
        days = [str(trade_date) for trade_date in (load_json(config.TRADE_CAL, []) or []) if first <= str(trade_date) <= last]
        if not days:
            return None
    want_days = [str(trade_date) for trade_date in days]
    years = sorted({trade_date[:4] for trade_date in want_days})
    pieces = []
    for year in years:
        path = wide_meta.shard_exists(MARKET, name, year)
        if not path:
            continue
        try:
            piece = read_panel(path, columns=codes)
        except Exception as e:  # noqa: BLE001
            print(f"[wide-store] ⚠️ 读 {name}/{year} 失败（{e}），该段按缺失处理", flush=True)
            continue
        if piece is not None and len(piece):
            piece.index = piece.index.astype(str)
            piece.columns = piece.columns.astype(str)
            pieces.append(piece)
    if not pieces:
        return None
    panel_df = pieces[0] if len(pieces) == 1 else pd.concat(pieces, axis=0)
    panel_df = panel_df[~panel_df.index.duplicated(keep="last")].sort_index()
    panel_df = panel_df.reindex(index=want_days)
    if codes is not None:
        panel_df = panel_df.reindex(columns=[str(code) for code in codes])
    if _dtype_of(name) == "int8":
        # 状态位掩码：reindex 补出来的空格必须回到 UNKNOWN(-1)，不能变成 NaN 后再被当成 0
        panel_df = panel_df.fillna(-1).astype("int8")
    return panel_df


@contextlib.contextmanager
def use_market(market: str) -> Iterator[None]:
    """临时切换访问层的市场（`cn` / `us` / `hk`），退出时恢复。

    为什么需要：`MARKET` 是模块级状态（绝大多数调用方只读 A 股），而美股财报线要在同一进程里
    读 `us_daily` 分片；用上下文管理器而不是 `wide_store.MARKET = ...`，避免异常路径下把
    全局状态留在错的市场（那会让后续 A 股读成美股数据，静默错）。
    """
    global MARKET
    prev = MARKET
    MARKET = str(market)
    try:
        yield MARKET
    finally:
        MARKET = prev


def load(name: str, days: Optional[List[str]] = None, codes: Optional[List[str]] = None,
         strict: bool = False, market: Optional[str] = None) -> Optional[pd.DataFrame]:
    """读宽表并按需切片；表不存在返回 None（`strict=True` 时抛异常，供校验脚本用）。

    **2026-11-09 起分片优先**：先按年拼 `data/kline/<market>_daily/<field>/<year>.parquet`
    （当年取 `incremental/<year>.parquet`）；分片不存在时回退旧单文件 `宽表分片 <name>.parquet`
    （迁移期兼容，一个发布周期后删除）。

    `codes` 给了就**下推到 parquet 读层**（只解压这几列）；`codes=None` 整表读。
    切片语义不变：`days`/`codes` 缺的位在结果里补 NaN。
    """
    if name not in TABLES:
        raise KeyError(f"未知宽表 {name!r}，可选 {sorted(TABLES)}")
    if market and str(market) != MARKET:
        with use_market(market):
            return load(name, days, codes, strict=strict)
    try:
        sharded = _load_sharded(name, days, codes)
    except Exception as e:  # noqa: BLE001
        if strict:
            raise
        print(f"[wide-store] ⚠️ 分片读 {name} 失败（{e}），回退旧单文件", flush=True)
        sharded = None
    if sharded is not None:
        return sharded
    if strict:
        raise FileNotFoundError(
            f"宽表分片不存在：{name}（宽表只能由抓数写，先补数："
            f"python scripts/fetch.py fetch-data --task kline|mv）")
    return None


def get(name: str, days: List[str], codes: List[str]) -> Optional[pd.DataFrame]:
    """ensure + load 的组合（消费方主入口）：拿到就返回宽表切片，拿不到返回 None。"""
    ensure([name], days, verbose=False)
    return load(name, days, codes)


# --------------------------------------------------------------------------- #
# 六、写穿与增量写（宽表即真相后的主写入口；fetch_data 补段后调用）
# --------------------------------------------------------------------------- #
_VAL_SRC = {"total_mv", "circ_mv", "turnover_rate", "total_share", "pb", "dv_ttm"}
VAL_TABLES: Dict[str, str] = {spec.field: n for n, spec in TABLES.items()
                              if spec.kind == "kline" and spec.field in _VAL_SRC}


def append_wide(name: str, frame: pd.DataFrame, *, reason: str = "",
                verbose: bool = True, keep_codes: Optional[Iterable[str]] = None,
                boards: Optional[Iterable[str]] = None) -> str:
    """把一天的截面（index=交易日、columns=股票）追加进**当年增量片**，返回 `append|skip|shrink_rejected`。

    这是宽表升格为真相后的**唯一日常写入口**（`kline` 补段、`mv` 估值写穿、`status` 刷新都走它）：
      · 只写 `incremental/<year>.parquet`，历史冻结片一行都不动；
      · 新股票自动扩列（列并集），旧片里没有的列补 NaN；
      · 合并结果与现有片**逐值全等**时跳过写盘（稳态零写），但仍记一行写流水（`result=skip`）；
      · 行数变少（缩轴）直接拒绝并记 `shrink_rejected`，不写盘。

    列轴优先级（2026-11-15）：`keep_codes` > `column_axis(year, 市场, boards)` > `universe_year`。
    `boards` = 策略候选池声明的板块：宽度只写这些板块的列（板块外丢值属预期，不再告警）。
    """
    if name not in TABLES:
        raise KeyError(f"未知宽表 {name!r}，可选 {sorted(TABLES)}")
    if frame is None or not len(frame):
        return "skip"
    year = str(frame.index[0])[:4]
    if len({str(trade_date)[:4] for trade_date in frame.index}) > 1:
        raise ValueError(f"append_wide({name}) 一次只能写同一年：{sorted({str(trade_date)[:4] for trade_date in frame.index})}")
    frame = frame.astype(_dtype_of(name))
    frame.index = [str(trade_date) for trade_date in frame.index]
    frame.columns = [str(column) for column in frame.columns]
    frame = frame.sort_index()
    # 2026-11-09：历史年份（< 当年）的补写要落**冻结片**而不是 incremental/，
    # 否则 `incremental/` 里会同时出现 2025、2026 两个年份，违反「增量目录年份唯一」不变量
    # （实测：美股回填跨年窗口时触发）。
    is_current = year >= _current_year()
    path = (wide_meta.incremental_path(MARKET, name, year) if is_current
            else wide_meta.shard_path(MARKET, name, year))
    comp = (wide_meta.INCREMENTAL_COMPRESSION if is_current
            else wide_meta.FROZEN_COMPRESSION)
    old = None
    if os.path.exists(path):
        old = read_panel(path)
        if old is not None and len(old):
            old.index = old.index.astype(str)
            old.columns = old.columns.astype(str)
    # **列集合 = 当年候选股票集合**（2026-11-09 口径）：先有候选、再有其属性。
    # 缺数据的票补 NaN（而不是整列消失），多余列丢弃（若含真值则告警，防误配置丢数）。
    keep = None
    if keep_codes is not None:
        keep = sorted({str(code) for code in keep_codes})
    else:
        from data.store import universe_panel as _universe

        keep = _universe.column_axis(year, MARKET, boards)
    if old is not None and len(old):
        merged = pd.concat([old, frame], axis=0)
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        if not keep:                        # 首建库/新年份尚无候选 → 自举为本次列集合
            keep = sorted(set(old.columns) | set(frame.columns))
            try:
                from data.store import universe_panel as _universe

                _universe.rebuild(MARKET, [year])
            except Exception:               # noqa: BLE001  自举失败不阻断写盘
                pass
        dropped = [column for column in set(merged.columns) - set(keep)]
        if dropped:
            real = [column for column in dropped if merged[column].notna().any()]
            if real:
                if boards:
                    # 板块外（科创/北交等）有值列被裁 = 预期（2026-11-15 用户口径），
                    # 只留一行汇总，避免每天刷 900+ 列告警淹没真正的异常
                    print(f"  [wide-store] {name} {year} 板块外 {len(real)} 个有值列不写"
                          f"（{'∪'.join(str(b) for b in boards)}；样例 {real[:3]}）", flush=True)
                else:
                    print(f"  [wide-store] ⚠️ {name} {year} 裁剪丢弃 {len(real)} 个有值的列"
                          f"（样例 {real[:3]}）——检查候选集合是否漏票", flush=True)
        # 硬闸门（2026-11-10）：候选集合与本次截面**完全无交集** = 市场/候选集错配，
        # 继续写会把「有值的列」整片裁掉且只留一行警告（实测美股分片被 A 股代码表覆盖，
        # 1637 列有值数据全丢）。宁可报错让调用方失败，也不允许静默毁数据。
        have = {column for column in frame.columns if frame[column].notna().any()}
        if have and not (have & set(keep)):
            raise RuntimeError(
                f"append_wide({name}, {year}) 列集合与本次截面无交集：候选 {len(keep)} 只、"
                f"本次有值 {len(have)} 只（样例 {sorted(have)[:3]}）——多为 MARKET/候选集错配，"
                f"拒绝写盘（检查 data/store/universe_panel.py 的按市场缓存与 use_market 上下文）")
        merged = merged.reindex(columns=keep)
        a, b = old.reindex(columns=keep), merged
        if a.equals(b):
            wide_meta.append_write_log(MARKET, name, year, {
                "days": [str(trade_date) for trade_date in frame.index], "reason": reason or "append",
                "rows_before": int(old.shape[0]), "rows_after": int(old.shape[0]),
                "cols_before": int(old.shape[1]), "cols_after": int(merged.shape[1]),
                "result": "skip"})
            if verbose:
                print(f"  [wide-store] {name} {year} 内容未变 → 跳过写盘", flush=True)
            return "skip"
        if merged.shape[0] < old.shape[0]:
            wide_meta.append_write_log(MARKET, name, year, {
                "days": [str(trade_date) for trade_date in frame.index], "reason": reason or "append",
                "rows_before": int(old.shape[0]), "rows_after": int(merged.shape[0]),
                "cols_before": int(old.shape[1]), "cols_after": int(merged.shape[1]),
                "result": "shrink_rejected"})
            print(f"  [wide-store] ⚠️ {name} {year} 拒绝缩轴写入"
                  f"（{old.shape[0]} 行 → {merged.shape[0]} 行）", flush=True)
            return "shrink_rejected"
    else:
        merged = frame
        if keep:
            merged = merged.reindex(columns=keep)
    sha_before = wide_meta.file_sha256(path)
    save_panel(merged, path, compression=comp)
    if not is_current:
        try:
            os.chmod(path, wide_meta.FROZEN_MODE)
        except OSError:
            pass
    sha_after = wide_meta.file_sha256(path)
    wide_meta.write_shard_meta(MARKET, name, year, "incremental" if is_current else "frozen",
                               merged, days=list(merged.index), compression=comp,
                               sha256=sha_after,
                               file_bytes=os.path.getsize(path) if os.path.exists(path) else 0)
    wide_meta.append_write_log(MARKET, name, year if is_current else _current_year(), {
        "days": [str(trade_date) for trade_date in frame.index], "reason": reason or "append",
        "rows_before": int(old.shape[0]) if old is not None else 0,
        "rows_after": int(merged.shape[0]),
        "cols_before": int(old.shape[1]) if old is not None else 0,
        "cols_after": int(merged.shape[1]),
        "sha_before": sha_before, "sha_after": sha_after, "result": "append"})
    wide_meta.refresh_field_index(MARKET, name, dtype=_dtype_of(name))
    # 市场级索引必须跟着刷新（2026-11-22 修）：`refresh_field_index` 只重写
    # `<field>/_index.json`，而 `_meta.json::tables[<field>].last_day` 是**另一份副本**。
    # 只刷前者会让同一事实出现两个互相矛盾的读数（实测 `_meta.json` 停在 20261119、
    # 字段索引已到 20261120、真实 parquet 也是 20261120），下游各读一边就越修越乱：
    #   · `updater._universe_and_days` 读 `market_last_day()`（字段级）→ 日轴到 20261120；
    #   · `panel_builder._check_freshness` 读 `_meta.json`（市场级）→ 目标 20261120 判「落后 1 天」→ 硬失败。
    # 现在写入端把两份一起推进，读取端就不存在「谁是真相」的分歧。
    # 只重算本表（`rebuild=`）：其余字段读现有索引，避免每次追加都全量重建 20 个字段。
    wide_meta.refresh_market_meta(MARKET, [name], rebuild=[name])
    if verbose:
        print(f"  [wide-store] {name} {year} 追加 {len(frame)} 行 → "
              f"{merged.shape[0]}×{merged.shape[1]}", flush=True)
    return "append"


def append_valuation(frames: Dict[str, pd.DataFrame], *, verbose: bool = False,
                     boards: Optional[Iterable[str]] = None) -> Dict[str, str]:
    """一次写全部估值增量片。`frames` = `{宽表名: 日×票截面}`（键由 `VAL_TABLES` 反推）。

    `boards`：写入列轴（候选池声明的板块；空 = 全市场）——估值与行情按同一口径裁列。
    """
    out: Dict[str, str] = {}
    for name, panel_df in (frames or {}).items():
        if name not in TABLES:
            continue
        out[name] = append_wide(name, panel_df, reason="mv", verbose=verbose, boards=boards)
    return out


def codes_of_year(field: str, year: str) -> List[str]:
    """该年分片的列清单（读 parquet schema，不读数据）；不存在返回空列表。"""
    return wide_meta.codes_of_shard(MARKET, field, str(year))


def prune_columns(*, boards: Iterable[str], fields: Optional[Iterable[str]] = None,
                  market: Optional[str] = None,
                  verbose: bool = True) -> Dict[str, Dict[str, int]]:
    """**一次性真实缩列**：把各年分片（含冻结片）的列裁到「板块成员 ∩ 现有列」。

    为什么日常追加做不到（2026-11-15）：`append_wide` 结尾 `reindex(columns=keep)`，只要旧列
    还在片里就会被补回 NaN —— 列集合只能靠这个显式剪列收敛。剪列**只裁列、不改数值**：
    写盘前断言「保留列上的非空格数与裁前逐位相同」，违者硬失败（宁可报错也不悄悄毁数）。

    `boards`：必填（空 = 不裁，调用无意义）；板块判定走 `universe_panel.column_axis`
    （纯代码规则，`src/data/` 不认识策略包）。
    `fields`：只处理这些宽表（缺省 = 全部）；`market` 缺省 `cn`。

    剪列后必须 `universe_panel.rebuild`（本函数末尾自动做）——`universe_by_year` 缓存、
    `wide_verify` 的「列一致」、`dataset_status` 三处都读它，不刷新就会立刻判红。

    返回 `{表名: {年: 裁后列数}}`（只列真正动过的表）。
    """
    if not boards:
        raise SystemExit("[wide-store] prune_columns 必须给 boards（空 = 不裁，没有意义）")
    mkt = str(market or MARKET).strip().lower()
    from data.store import universe_panel as _universe

    names = [n for n in (fields or list(TABLES)) if n in TABLES]
    out: Dict[str, Dict[str, int]] = {}
    for name in names:
        years = sorted(set(wide_meta.frozen_years(mkt, name)))
        inc = wide_meta.incremental_year(mkt, name)
        if inc:
            years = sorted(set(years) | {inc})
        per: Dict[str, int] = {}
        changed = False
        for year in years:
            path = wide_meta.shard_exists(mkt, name, year)
            if not path:
                continue
            axis = set(_universe.column_axis(year, mkt, boards))
            panel_df = read_panel(path)
            if panel_df is None or not len(panel_df):
                continue
            panel_df.index = panel_df.index.astype(str)
            panel_df.columns = panel_df.columns.astype(str)
            keep = [column for column in panel_df.columns if column in axis]
            if len(keep) == panel_df.shape[1]:
                per[year] = int(panel_df.shape[1])
                continue
            if not keep:
                print(f"  [prune] ⚠️ {name}/{year} 在板块 {'∪'.join(str(b) for b in boards)} 内无列 "
                      f"→ 跳过（不写空表）", flush=True)
                per[year] = 0
                continue
            before = int(panel_df.loc[:, keep].notna().to_numpy().sum())
            cut = panel_df.loc[:, keep]
            after = int(cut.notna().to_numpy().sum())
            if before != after:
                raise RuntimeError(
                    f"[prune] {name}/{year} 剪列前后非空格数不一致（{before} → {after}）："
                    f"剪列只允许裁列、不允许改数值，已中止")
            kind = wide_meta.shard_kind(mkt, name, year) or "frozen"
            comp = (wide_meta.INCREMENTAL_COMPRESSION if kind == "incremental"
                    else wide_meta.FROZEN_COMPRESSION)
            try:                                # 冻结片 444：写完恢复
                os.chmod(path, 0o644)
            except OSError:
                pass
            save_panel(cut, path, compression=comp)
            if kind != "incremental":
                try:
                    os.chmod(path, wide_meta.FROZEN_MODE)
                except OSError:
                    pass
            wide_meta.write_shard_meta(
                mkt, name, year, kind, cut, days=list(cut.index), compression=comp,
                sha256=wide_meta.file_sha256(path),
                file_bytes=os.path.getsize(path) if os.path.exists(path) else 0)
            per[year] = int(cut.shape[1])
            changed = True
            if verbose:
                print(f"  [prune] {name}/{year}: {panel_df.shape[1]} → {cut.shape[1]} 列"
                      f"（保留非空 {after} 格）", flush=True)
        if per:
            if changed:
                wide_meta.refresh_field_index(mkt, name, dtype=_dtype_of(name))
                out[name] = per
            elif verbose:
                print(f"  [prune] {name}: 已在目标列轴内（{len(per)} 年片，无需改）", flush=True)
    if out:
        wide_meta.refresh_market_meta(mkt, list(out))
    counts = _universe.rebuild(mkt)
    if verbose:
        print(f"  [prune] 候选缓存已重建：{len(counts)} 年，"
              f"{sum(counts.values())} 条（{mkt}）", flush=True)
    return out


#: `stock_frame` 缺省只回看最近 N 年。单票全历史要打开「字段数 × 全部年份片」个列块
#: （实测 3 字段 × 20 片 = 1654ms），而 99% 的单票诊断/画图只关心最近几年。
STOCK_FRAME_YEARS = 10


def _current_year() -> str:
    """当前自然年（判定「该写增量片还是冻结片」）。"""
    import time as _t

    return _t.strftime("%Y")


#: pandas 落盘时交易日索引的列名（`util.io.parquet_codec` 约定）。
IDX_COL = "__index_level_0__"


def _shard_column(field: str, year: str, code: str) -> pd.Series | None:
    """从单年分片里取**一列**；不含该票返回 None。

    性能要点（实测 2026-11-09）：单年片有 4700+ 列，**打开 footer 就要 18ms**，
    而真正读一列只要 1ms。所以这里：
      · 一个文件只打开一次，列存在性直接从 footer 的 schema 判断（不再读 sidecar JSON，
        那条路每次要 13ms 解析 4700 个代码）；
      · 返回 `pd.Series`，由调用方拼接。
    """
    path = wide_meta.shard_exists(MARKET, field, year)
    if not path:
        return None
    try:
        pf = pq.ParquetFile(path)
        names = set(pf.schema.names)
    except Exception:                       # noqa: BLE001  单片坏掉不影响其它年份
        return None
    if code not in names:
        return None
    # 交易日索引在 parquet 里是一列 `__index_level_0__`（pandas 落盘的约定），
    # 只读目标列会把索引丢掉（→ RangeIndex，跨年拼接时互相覆盖）。必须一起读。
    cols = [code] + (["__index_level_0__"] if IDX_COL in names else [])
    try:
        tb = pf.read(columns=cols)
    except Exception:                       # noqa: BLE001
        return None
    if tb.num_rows == 0:
        return None
    panel_df = tb.to_pandas()
    if code not in panel_df.columns:
        return None
    if IDX_COL in panel_df.columns:
        panel_df = panel_df.set_index(IDX_COL)
    out = panel_df[code]
    out.index = [str(trade_date) for trade_date in out.index]
    return out


@lru_cache(maxsize=256)
def _stock_series(market: str, field: str, code: str, first_year: str, last_year: str) -> tuple:
    """单票单字段序列（不可变 tuple 缓存，命中时零 IO；实测二次调用 2ms）。"""
    prev = MARKET
    try:
        globals()["MARKET"] = market
        years = [year for year in sorted(set(wide_meta.frozen_years(market, field))
                                   | ({wide_meta.incremental_year(market, field)} - {""}))
                 if first_year <= year <= last_year]
        parts = []
        for year in years:
            ser = _shard_column(field, year, code)
            if ser is not None and len(ser):
                parts.append(ser)
    finally:
        globals()["MARKET"] = prev
    if not parts:
        return (), ()
    ser = parts[0] if len(parts) == 1 else pd.concat(parts)
    ser = ser[~ser.index.duplicated(keep="last")].sort_index()
    return tuple(ser.index.tolist()), tuple(ser.tolist())


def stock_frame(code: str, fields: Optional[Iterable[str]] = None,
                days: Optional[List[str]] = None,
                years: Optional[int] = None) -> Optional[pd.DataFrame]:
    """单票视角（**内存转置、不落盘**）：返回 index=交易日、columns=字段 的 DataFrame。

    这是「按票时间序列」在宽表时代的唯一形态：逐字段从分片按列裁剪后横向拼起来，
    **不产生任何按票磁盘文件**。

    参数
    ----
    `days`   显式交易日列表；只读这些日期覆盖的年份片（优先于 `years`）。
    `years`  最近 N 年窗口，缺省 `STOCK_FRAME_YEARS`（10）；`years=0` 表示全历史。无分片时返回 `None`。
    """
    code = str(code)
    fields = [field_name for field_name in (fields or ["raw_open", "raw_high", "raw_low", "raw_close",
                                     "raw_pre_close", "raw_vol", "raw_amount"]) if field_name in TABLES]
    # 年份窗口：显式 days > years > 缺省常量
    field_index = wide_meta.read_field_index(MARKET, "raw_close") or {}
    last_day = str(field_index.get("last_day") or "")
    if days:
        want = [str(trade_date) for trade_date in days]
        ys = sorted({trade_date[:4] for trade_date in want})
        first_year, last_year = ys[0], ys[-1]
    else:
        n = STOCK_FRAME_YEARS if years is None else int(years)
        if not last_day:
            return None
        last_year = last_day[:4]
        first_year = str(int(last_year) - n + 1) if n > 0 else "0000"
        want = None
    series = {}
    # 3 个字段 × 10 年片 = 30 次 footer 打开（每次 ~18ms），并发后降到 2~3 批
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(fields)))) as ex:
        futs = {ex.submit(_stock_series, MARKET, field_name, code, first_year, last_year): field_name
                for field_name in fields}
        for fut in as_completed(futs):
            future_contract = futs[fut]
            try:
                d_tuple, v_tuple = fut.result()
            except Exception:               # noqa: BLE001
                continue
            if d_tuple:
                series[future_contract] = pd.Series(list(v_tuple), index=list(d_tuple), dtype="float64")
    if not series:
        return None
    # 按**请求顺序**列化：`as_completed` 的完成顺序不稳定，直接 `pd.DataFrame(series)`
    # 会让返回列序随线程调度变化（同一请求两次跑出不同列序）。
    out = pd.DataFrame({field_name: series[field_name] for field_name in fields
                        if field_name in series})
    out.index = [str(trade_date) for trade_date in out.index]
    out = out.sort_index()
    if want is not None:
        out = out.reindex(index=want)
    return out


# --------------------------------------------------------------------------- #
# 七、CLI
# --------------------------------------------------------------------------- #
def stats() -> dict:
    """各表现状（是否可用、行列数、末交易日、体积）——**只看分片**，无旧单文件分支。"""
    out = {}
    for name in TABLES:
        field_index = wide_meta.read_field_index(MARKET, name) or {}
        years = wide_meta.frozen_years(MARKET, name)
        inc = wide_meta.incremental_year(MARKET, name)
        size = 0.0
        for year in years:
            path = wide_meta.shard_path(MARKET, name, year)
            size += os.path.getsize(path) / 1e6 if os.path.exists(path) else 0.0
        if inc:
            path = wide_meta.incremental_path(MARKET, name, inc)
            size += os.path.getsize(path) / 1e6 if os.path.exists(path) else 0.0
        out[name] = {
            "exists": bool(years or inc),
            "layout": "sharded" if (years or inc) else "none",
            "size_mb": round(size, 1),
            "rows": field_index.get("n_rows"),
            "cols": field_index.get("n_cols"),
            "last_day": field_index.get("last_day") or "",
            "incremental_year": inc,
            "updated_at": field_index.get("consistency", {}).get("checked_at") if isinstance(field_index.get("consistency"), dict) else None,
        }
    return out


# 「股票范围」的 CLI 语义（`--codes all` / 逗号串 / 缺省=universe 并集）已随壳搬到
# `scripts/fetch.py cache`，本模块只提供 `ensure()` / `stats()` / `append_wide()`。
