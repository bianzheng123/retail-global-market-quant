# -*- coding: utf-8 -*-
"""data.store.dataset_status：行情「状态位掩码」表的构建与每日刷新。

📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/dataset_status.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/ashare_daily/status

## 为什么需要一张独立的 `status`

行情宽表里「空值」只有一个含义：**这天没有 bar**。但「没有 bar」背后是三种完全不同的语义：

| 情形 | 行情值 | 下游该怎么处理 |
|---|---|---|
| 未上市 / 已退市 | 空 | 不能进池；退市要按最后价归零 |
| 停牌（仍在市） | 空 | 不可交易（买不进/卖不出），但持仓还在 |
| 零成交 / 一字板 | 有价格、`vol=0` | 可交易但成交量为零（撮合口径要区别对待） |

把三者混在空值里，建池、回测撮合、退市归零就只能「从空值反推」，实测这已经导致
`backtest` 的「买不进/卖不出/退市归零」只能事后统计；同时 `pool/core.py::st_mask` 每次建池
都要把 `st_flags` 的**区间记录**展开成日×票矩阵。所以单独落一张位掩码表：

| bit | 名称 | 含义 |
|---|---|---|
| 0 | `LISTED` | 当日在上市期内（`list_date <= d`，且 `delist_date` 为空或 `d <= delist_date`） |
| 1 | `TRADED` | 当日有成交（有 bar 且 `vol > 0`） |
| 2 | `ST` | 当日处于 ST / *ST / 退市警示区间（`st_flags` 区间逐日展开） |
| 3 | `ZERO_VOL` | 有 bar 但 `vol == 0`（零成交/一字板，**不是停牌**） |
| — | `-1` | 未知（数据缺口）；**禁止用 0 兜底**——0 表示「确定不在市」，把未知写成 0 会让早期 ST 股被当成正常股选进池 |

## 数据来源（全部是已有的落盘数据，不需要新数据源）

- `data/meta/stock_list`：`list_date` / `delist_date` / `list_status`；
- `data/meta/st_flags`：`{code: [[start, end], ...]}` 区间记录（ST / *ST / 退市警示）；
- 行情宽表 `raw_vol`：某格非空 ⇒ 当日有 bar；`>0` ⇒ 有成交。

三者都是 point-in-time 的，所以 `status` **可回算**：历史任意一天都能重建，不需要额外买数据。

## 不变量（写入后由 `wide_verify` 与 `check_wide_store.py` 校验）

1. `TRADED=1` ⇒ `close` 非空且 `vol > 0`；
2. `TRADED=0` 且 `LISTED=1` ⇒ `close` 必须为空（停牌不许留价，存储层绝不 ffill）；
3. `LISTED` 由 1 变 0 后不得再变回 1（重新上市实测不存在，出现即告警）；
4. `status` 与全部行情表同 index、同列集合；
5. `-1`（未知）占比低于阈值（超过即说明 `st_flags`/`stock_list` 有缺口）。
"""
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from data.store import paths as config
from common.util.io import load_json

#: 位定义
LISTED = 1
TRADED = 2
ST = 4
ZERO_VOL = 8
UNKNOWN = -1

#: 状态表名（与 `wide_store.TABLES` 的键一致）
TABLE = "status"

#: 未知占比告警阈值（超过就报，不是失败——早期年份 `st_flags` 本来就不全）
UNKNOWN_RATIO_WARN = 0.05


def _stock_list() -> Dict[str, dict]:
    return load_json(config.STOCK_LIST, {}) or {}


def _st_flags() -> Dict[str, list]:
    return load_json(config.ST_FLAGS, {}) or {}


def _span(days: List[str], start: str, end: str) -> slice:
    """`[start, end]` 在有序交易日列表里的位置（两端为日期字符串，YYYYMMDD 字典序即时间序）。"""
    lo = int(np.searchsorted(days, start, side="left"))
    hi = int(np.searchsorted(days, end, side="right"))
    return slice(lo, max(lo, hi))


def _in_st(code: str, days: List[str], flags: Dict[str, list]) -> np.ndarray:
    """该票在这些交易日是否处于 ST/退市警示区间（区间记录逐日展开）。

    用 `searchsorted` 定位区间端点而不是逐日比较：全历史回算时 5922 只 × 4822 天
    逐日字符串比较要几十秒，定位后整体切片是毫秒级。
    """
    out = np.zeros(len(days), dtype=bool)
    for seg in (flags.get(code) or []):
        try:
            start, end = str(seg[0]), str(seg[1])
        except (TypeError, IndexError):
            continue
        out[_span(days, start, end)] = True
    return out


def recompute(days: Sequence[str], codes: Sequence[str], *,
              vol: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """回算位掩码矩阵（index=交易日、columns=股票、int8）。

    `vol` 可直接传入当日 `raw_vol` 截面（日×票，NaN=无 bar），避免重复读宽表；
    不给则内部按需从 `wide_store` 读。
    """
    days = [str(day_text) for day_text in days]
    codes = [str(code_text) for code_text in codes]
    if not days or not codes:
        return pd.DataFrame(index=days, columns=codes, dtype="int8")
    if vol is None:
        from data.store import wide_store
        vol = wide_store.load("raw_vol", days, codes)
    if vol is None:
        vol = pd.DataFrame(np.nan, index=days, columns=codes, dtype="float32")
    vol = vol.reindex(index=days, columns=codes)

    sl = _stock_list()
    flags = _st_flags()
    status_array = np.full((len(days), len(codes)), UNKNOWN, dtype=np.int8)
    has_bar = vol.notna().to_numpy()
    traded = (vol.fillna(0.0).to_numpy() > 0)
    for j, code in enumerate(codes):
        info = sl.get(code) or {}
        ld = str(info.get("list_date") or "")
        dd = str(info.get("delist_date") or "")
        # 已知性判定：有上市/退市日期，或**这期间确实有 bar**（有成交 ⇔ 当日必在市）。
        # 2026-11-09 修：此前只看日期，`stock_list` 里 259 只缺 list_date/delist_date 的票
        # （多为 2007 年前退市或早期数据缺失）整列被判 UNKNOWN，导致
        # `wide_store` 的「状态不变量」报 4%+ 未知、建池 ST 判定退化。
        known = bool(ld) or bool(dd) or bool(has_bar[:, j].any())
        if not known:
            continue
        listed = np.zeros(len(days), dtype=bool)
        # 上市区间 = [list_date, delist_date]；缺一端则开到无穷
        lo = int(np.searchsorted(days, ld, side="left")) if ld else 0
        hi = int(np.searchsorted(days, dd, side="right")) if dd else len(days)
        if hi > lo:
            listed[lo:hi] = True
        col = np.zeros(len(days), dtype=np.int8)
        col[listed] |= LISTED
        col[traded[:, j] & has_bar[:, j]] |= TRADED
        col[has_bar[:, j] & ~traded[:, j]] |= ZERO_VOL
        col[_in_st(code, days, flags)] |= ST
        status_array[:, j] = col
    out = pd.DataFrame(status_array, index=days, columns=codes, dtype="int8")
    return out


def decode(frame: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """把位掩码拆成布尔矩阵 `{LISTED/TRADED/ST/ZERO_VOL/UNKNOWN: DataFrame}`（排障与报告用）。"""
    status_array = frame.to_numpy()
    return {
        "LISTED": pd.DataFrame((status_array & LISTED) > 0, index=frame.index, columns=frame.columns),
        "TRADED": pd.DataFrame((status_array & TRADED) > 0, index=frame.index, columns=frame.columns),
        "ST": pd.DataFrame((status_array & ST) > 0, index=frame.index, columns=frame.columns),
        "ZERO_VOL": pd.DataFrame((status_array & ZERO_VOL) > 0, index=frame.index, columns=frame.columns),
        "UNKNOWN": pd.DataFrame(status_array == UNKNOWN, index=frame.index, columns=frame.columns),
    }


def mask_stats(frame: pd.DataFrame) -> dict:
    """掩码分布（写进 status 分片 sidecar 的 `mask` 段，供体检与报告引用）。"""
    status_array = frame.to_numpy()
    total = int(status_array.size) or 1
    return {
        "LISTED": int(((status_array & LISTED) > 0).sum()),
        "TRADED": int(((status_array & TRADED) > 0).sum()),
        "ST": int(((status_array & ST) > 0).sum()),
        "ZERO_VOL": int(((status_array & ZERO_VOL) > 0).sum()),
        "UNKNOWN": int((status_array == UNKNOWN).sum()),
        "UNKNOWN_ratio": round(float((status_array == UNKNOWN).sum()) / total, 6),
    }


def invariants(frame: pd.DataFrame, *, market: str = "cn") -> dict:
    """五条不变量的当日/分段校验结果（只做能在此处判定的 1/4/5，2/3 需行情表，交给 wide_verify）。"""
    from data.store import wide_store

    days = [str(day_text) for day_text in frame.index]
    # **只校验「窗口内至少有一天状态已知」的列**：状态表按年分片后，列集合是各年并集，
    # 早期退市票（无 list_date/delist_date、当期也无 bar）在最近 N 天必然是 UNKNOWN——
    # 把它们算进「未知占比」会让不变量天天报红（实测 259 只 → 4.4%）。未知比例的语义是
    # 「在有数据的票上，状态不明的比例」，所以这里先剔除整列未知的票。
    _arr0 = frame.to_numpy()
    codes = [str(code_text) for code_text, _ in zip(frame.columns, (~(_arr0 == UNKNOWN)).any(axis=0))
             if _]
    if not codes:
        return {"unknown_ratio": {"value": 1.0, "warn": True}}
    frame = frame.loc[:, codes]
    close = wide_store.load("raw_close", days, codes)
    vol = wide_store.load("raw_vol", days, codes)
    status_map: Dict[str, dict] = {}
    if close is not None and vol is not None:
        status_array = frame.to_numpy()
        known = status_array != UNKNOWN
        # ⚠️ `-1 & TRADED == TRADED`（补码全 1）——未知格必须显式排除，否则 259 只早期退市票
        # 会在每一天都被判成「有成交却缺 close」，把不变量检查打成红（实测 1295 条假违规）。
        traded = ((status_array & TRADED) > 0) & known
        listed_only = ((status_array & LISTED) > 0) & ~traded & known
        code_text = close.reindex(index=days, columns=codes).to_numpy()
        vol_array = vol.reindex(index=days, columns=codes).to_numpy()
        status_map["traded_implies_close_vol"] = {
            "checked": int(traded.sum()),
            "violations": int((traded & ~(~np.isnan(code_text) & (np.nan_to_num(vol_array) > 0))).sum()),
        }
        status_map["suspend_hides_close"] = {
            "checked": int(listed_only.sum()),
            "violations": int((listed_only & ~np.isnan(code_text)).sum()),
        }
    stats = mask_stats(frame)
    status_map["unknown_ratio"] = {"value": stats["UNKNOWN_ratio"],
                            "warn": stats["UNKNOWN_ratio"] > UNKNOWN_RATIO_WARN}
    return status_map


def refresh_daily(days: Optional[Sequence[str]] = None, *,
                  lookback: int = 3, verbose: bool = True,
                  boards: Optional[Sequence[str]] = None) -> dict:
    """`refresh` 的 `status` 步入口：回算最近 N 天并追加进当年增量片，返回汇总。

    日常链路只算最近 `lookback` 天（停牌/退市/ST 都是低频变更，回补几天足够纠偏）；
    **ST 区间被修正后必须按受影响区间回算**（池解析优先读这张表，不重算则修复不生效）：
    `python scripts/fetch.py status --start <YYYYMMDD> --end <YYYYMMDD>`。

    `boards`：写入列轴（候选池声明的板块；空 = 全市场）——状态表的列集合与行情表同轴，
    否则「状态不变量」检查会看到一批行情表没有的列。
    """
    from data.store import wide_store

    cal = [str(day_text) for day_text in (load_json(config.TRADE_CAL, []) or [])]
    if not cal:
        raise RuntimeError("[status] 交易日历为空（先跑 meta 步）")
    from data.store import wide_meta

    # 只回算「行情已经到货」的交易日：否则今天的数据还没抓到时，全市场会被判成停牌（TRADED=0）
    data_last = str(wide_meta.read_field_index("cn", "raw_vol").get("last_day") or "")
    if days is None:
        pool = [day_text for day_text in cal if not data_last or day_text <= data_last]
        days = pool[-max(1, int(lookback)):]
    else:
        days = [day_text for day_text in days if not data_last or day_text <= data_last]
    if not days:
        print("[status] 行情宽表尚未到货，跳过（不写状态表）", flush=True)
        return {"days": [], "codes": 0, "stats": {}, "append": {}}
    days = [str(day_text) for day_text in days]
    vol = wide_store.load("raw_vol", days, None)          # 列 = 现有宽表的全部票
    codes = list(vol.columns) if vol is not None else []
    if not codes:
        raise RuntimeError("[status] raw_vol 宽表不可用（先跑 kline/mv 步）")
    frame = recompute(days, codes, vol=vol)
    stats = mask_stats(frame)
    results = {}
    # 按年切片写（跨年时拆成两片）
    from data.store import universe_panel as _universe

    for year_text in sorted({day_text[:4] for day_text in days}):
        sub = frame.loc[[day_text for day_text in frame.index if day_text[:4] == year_text]]
        keep_y = set(_universe.column_axis(year_text, "cn", boards)) or set(sub.columns)
        # **列集合 = 当年候选股票**（当年退市的票因当年有 bar 自动保留；往年退市票不出现）
        results[year_text] = wide_store.append_wide(TABLE, sub, reason="status", verbose=False,
                                             keep_codes=keep_y)
    if verbose:
        print(f"[status] 回算 {len(days)} 天 × {len(codes)} 只："
              f"上市 {stats['LISTED']} / 有成交 {stats['TRADED']} / ST {stats['ST']} / "
              f"零成交 {stats['ZERO_VOL']} / 未知 {stats['UNKNOWN']}"
              f"（{stats['UNKNOWN_ratio']:.2%}）→ {results}", flush=True)
    return {"days": days, "codes": len(codes), "stats": stats, "append": results}


def last_day(market: str = "cn") -> str:
    """状态表当前末日（体检/守卫用）。"""
    from data.store import wide_meta
    return str(wide_meta.read_field_index(market, TABLE).get("last_day") or "")


__all__ = ["LISTED", "ST", "TABLE", "TRADED", "UNKNOWN", "UNKNOWN_RATIO_WARN", "ZERO_VOL",
           "decode", "invariants", "last_day", "mask_stats", "recompute", "refresh_daily"]
