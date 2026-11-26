# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/valuation.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（列级：kline/ashare_daily/raw 的 6 个估值字段）

日度估值属性的读写层：**估值与行情同粒度，落 wide_store 的 6 张宽表**（不是独立数据集，
也不落任何按票文件）。

落点（`data/kline/ashare_daily/`，与行情宽表同一分片形态 `<年>.parquet` + `incremental/`）：
`mv_total_mv` / `mv_circ_mv` / `mv_turnover_rate` / `mv_total_share` / `pb` / `dv_ttm`，
字段 → 表名映射见 `TABLE_OF`。

**2026-11-15 字段收紧（9 → 6）**：按「只存被消费的列」逐个字段终审后，删掉三列 ——
`pe_ttm` / `ps_ttm` / `float_share`（全仓零公式消费；`timings` 里的 `pe_ttm` 是**指数**估值，
另一数据集，与本模块无关）。留下的 6 列与消费方：

      total_mv      总市值（万元）   因子 small_cap_total_mv / 市值中性 / 建池排序
      circ_mv       流通市值（万元） 池 filters（circ_mv<t-1 门槛）/ smallFreeCapLiq ETF 排序 / 流通比例因子
      turnover_rate 换手率（%）      行为/流动性因子 / 池可选条件
      total_share   总股本（万股）   `eps_ann` / `sue_8q`（÷总股本）→ pe_eps / ep / sue_8q 因子
      pb            市净率（倍）     book_to_price_ln / f_pb / f_bp / Fama BM
      dv_ttm        股息率 TTM（%）  sty_dy_ttm

契约（与 `adapter.py` 的核心层同一条纪律）：
  - 6 列**允许整列为 None**（早期无 daily_basic 记录、当日停牌无估值），下游按可空处理；
  - 面板形态：index=`YYYYMMDD`、columns=`ts_code`，按年分片，与行情宽表同构；
  - 只落**不复权**口径的估值——项目口径是「估值/市值用不复权价」，与 `hfq_*` 无关；
  - 非正值口径按字段语义区分（见 `sanitize`），不要一刀切「<=0 置 None」。

读入口（消费方主入口）：
  1. `read_slice(day, fields)` —— 按日截面 `{ts_code: {字段: 值}}`，从 wide_store 宽表切一行。

写入口在取数侧（本模块不写盘）：`data/sources/tushare/valuation.py::run_mv` 与
`data/sources/tushare/valuation_sync.py`，统一经 `wide_store.append_valuation`。

为什么不做逐日扫原始文件的兜底：一个交易日要开 5000+ 个文件（实测 5 秒/次），逐日循环会
退化成分钟级。读入口因此**只依赖 wide_store**；缓存缺失时返回空 dict 并打印一次告警，
由调用方决定是否补数（`python scripts/fetch.py fetch-data --task mv`）。
"""
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src/data
_SRC = os.path.dirname(_HERE)                                         # src
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

# --------------------------------------------------------------------------- #
# 契约常量
# --------------------------------------------------------------------------- #
#: 日线文件里 6 个估值属性的列名与顺序（不可随意改名，下游按名取用）
#: ⚠️ **新列只能追加在末尾**（历史 raw 文件按位置解码，插中间会错位）。
VALUATION_COLS: Tuple[str, ...] = (
    "total_mv", "circ_mv", "turnover_rate", "total_share", "pb", "dv_ttm",
)
#: 来自 `daily_basic` 的 4 个市值类/股本类字段（显式列出，不再靠切片位置）
MV_COLS: Tuple[str, ...] = ("total_mv", "circ_mv", "turnover_rate", "total_share")

#: 估值字段 -> wide_store 宽表名（cache 层是「按日截面」的唯一快路径）
TABLE_OF: Dict[str, str] = {
    "total_mv": "mv_total_mv",
    "circ_mv": "mv_circ_mv",
    "turnover_rate": "mv_turnover_rate",
    "total_share": "mv_total_share",
    "pb": "pb",
    "dv_ttm": "dv_ttm",
}

#: 一次接口拿全 6 个字段（旧实现拆成 `--task mv` 与 `--task pb` 两次调用，浪费一半配额）
TUSHARE_FIELDS = "ts_code,trade_date," + ",".join(VALUATION_COLS)

#: 日线文件的期望列序（16 列 = 行情 10 + 估值 6）
DAILY_COLS: Tuple[str, ...] = (
    "trade_date", "open", "high", "low", "close", "pre_close", "change", "pct_chg",
    "vol", "amount",
) + VALUATION_COLS

#: 宽表里估值列的 dtype
PANEL_DTYPE: Dict[str, str] = {
    "mv_total_mv": "float32",
    "mv_circ_mv": "float32",
    "mv_turnover_rate": "float64",
    "mv_total_share": "float64",
    "pb": "float32",
    "dv_ttm": "float32",
}

#: 非正值口径：字段 -> 判据（`pos`=必须 >0；`nonzero`=只丢 0；`nonneg`=允许 0）
#:   · pb：负净资产 → 无意义，置 None
#:   · dv_ttm：0 = 不分红，保留；负值置 None
SIGN_RULE: Dict[str, str] = {
    "pb": "pos",
    "dv_ttm": "nonneg",
}


def sanitize(field: str, raw_value: Optional[float]) -> Optional[float]:
    """按字段语义过滤非法估值（返回 None 表示缺失）。采集与回填共用这一处口径。"""
    if raw_value is None or raw_value != raw_value:                     # None / NaN
        return None
    rule = SIGN_RULE.get(field)
    if rule == "pos":
        return raw_value if raw_value > 0 else None
    if rule == "nonzero":
        return raw_value if raw_value != 0 else None
    if rule == "nonneg":
        return raw_value if raw_value >= 0 else None
    return raw_value

_WARN_ONCE = set()
_PANEL_CACHE: Dict[str, Optional[pd.DataFrame]] = {}   # 宽表进程内缓存（逐日循环不重复读盘）


def _warn(key: str, msg: str) -> None:
    if key in _WARN_ONCE:
        return
    _WARN_ONCE.add(key)
    print(msg, flush=True)


def clear_wide_store() -> None:
    """清空进程内宽表缓存（宽表被重建后调用）。"""
    _PANEL_CACHE.clear()


def _num(raw_value: Any) -> Optional[float]:
    """任意标量 -> float 或 None（NaN / 非数 / 空串一律视为缺失）。"""
    if raw_value is None:
        return None
    try:
        float_value = float(raw_value)
    except (TypeError, ValueError):
        return None
    return None if float_value != float_value else float_value                       # NaN 判据


def align_from_frame(frame: pd.DataFrame,
                     dates: Sequence[str]
                     ) -> Dict[str, List[Optional[float]]]:
    """把含 `trade_date` + 估值字段的 DataFrame 对齐到给定日期轴。

    采集侧唯一的「接口返回 -> 日线列」转换点（`daily_basic` 与估值重抓共用），
    避免两处各写一份对齐逻辑（非正值口径统一走 `sanitize`：pb 非正置 None、dv_ttm 允许 0）。
    """
    out: Dict[str, List[Optional[float]]] = {field_name: [None] * len(dates) for field_name in VALUATION_COLS}
    cols = getattr(frame, "columns", None)
    if frame is None or not len(frame) or cols is None or "trade_date" not in cols:
        return out
    pos = {str(trade_date): i for i, trade_date in enumerate(dates)}
    series = {field_name: (frame[field_name].tolist() if field_name in cols else [None] * len(frame))
              for field_name in VALUATION_COLS}
    for k, trade_date in enumerate(frame["trade_date"].tolist()):
        i = pos.get(str(trade_date))
        if i is None:
            continue
        for field_name in VALUATION_COLS:
            out[field_name][i] = sanitize(field_name, _num(series[field_name][k]))
    return out


# --------------------------------------------------------------------------- #
# 一、按日截面读取（消费方主入口）
# --------------------------------------------------------------------------- #
def _table(name: str) -> Optional[pd.DataFrame]:
    """读 wide_store 宽表（进程内缓存一份；缺失返回 None 只告警一次）。"""
    if name in _PANEL_CACHE:
        return _PANEL_CACHE[name]
    from data.store import wide_store
    try:
        panel_df = wide_store.load(name)
    except Exception as e:                       # noqa: BLE001
        _warn(f"err-{name}", f"[valuation] ⚠️ 读宽表 {name} 失败：{e}")
        panel_df = None
    if panel_df is not None:
        panel_df.index = panel_df.index.astype(str)
        panel_df.columns = panel_df.columns.astype(str)
    else:
        _warn(f"missing-{name}",
              f"[valuation] ⚠️ 宽表 {name} 缺失（估值属性不可读）："
              f"`python scripts/fetch.py fetch-data --task kline`")
    _PANEL_CACHE[name] = panel_df
    return panel_df


def read_slice(day: str, fields: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, float]]:
    """按日截面 `{ts_code: {字段: 值}}`，**只从 wide_store 宽表切行**。

    与旧 `load_json(os.path.join(config.MV_DIR, f"{day}.parquet"), {})` 返回值同构，
    故调用方只需换这一行，业务算法不动。返回空 dict = 该日无数据或缓存缺失。
    """
    day = str(day)
    fields = tuple(fields or VALUATION_COLS)
    unknown = [field_name for field_name in fields if field_name not in TABLE_OF]
    if unknown:
        raise KeyError(f"未知估值字段 {unknown}，可选 {list(VALUATION_COLS)}")

    out: Dict[str, Dict[str, float]] = {}
    for field_name in fields:
        panel_df = _table(TABLE_OF[field_name])
        if panel_df is None or day not in panel_df.index:
            continue
        row = panel_df.loc[day]
        row = row[row.notna()]
        for code, cell_value in row.items():
            out.setdefault(str(code), {})[field_name] = float(cell_value)
    return out


def read_panel(field: str, days: Optional[Sequence[str]] = None,
               codes: Optional[Sequence[str]] = None) -> Optional[pd.DataFrame]:
    """取某个估值字段的整张宽表（index=YYYYMMDD、columns=ts_code），供面板类调用方使用。"""
    if field not in TABLE_OF:
        raise KeyError(f"未知估值字段 {field!r}，可选 {list(VALUATION_COLS)}")
    panel_df = _table(TABLE_OF[field])
    if panel_df is None:
        return None
    if days is not None:
        panel_df = panel_df.reindex(index=[str(trade_date) for trade_date in days])
    if codes is not None:
        panel_df = panel_df.reindex(columns=[str(stock_code) for stock_code in codes])
    return panel_df


# --------------------------------------------------------------------------- #
# 二、写入口不在本模块
# --------------------------------------------------------------------------- #
# 估值写盘只发生在取数侧（`data/sources/tushare/valuation.py::run_mv`、
# `data/sources/tushare/valuation_sync.py`），统一经 `wide_store.append_valuation`
# 落 `<年>.parquet` / `incremental/`；本模块只提供读取与字段口径。


