# -*- coding: utf-8 -*-
"""validation.backtest.limits：涨跌停（开盘封板）判定 —— 回测「可成交性」的唯一实现。

**设计（2026-11-02 重构）**：不为每个板块声明子类；`LimitRule` 一个类，
`LimitRule.for_code(code)` 是工厂（板块 + 新股窗口由类内参数表驱动），
`pct()` / `ipo_free_days()` / `build_map()` / `masks()` 承载全部口径。

口径（写死、不提供配置开关；回测按「下周期首个交易日开盘成交」，故判板一律看**开盘价**）：
  · 涨跌幅上限：主板 cn_main 10%（ST 5%）；创业板 cn_gem 2020-08-24 起 20%（含 ST），
    此前 10%（ST 5%）；科创板 cn_star 20%；北交所 cn_bj 30%；
    美股 us_all / 港股 hk_* **无涨跌幅限制 → 不判板**（`None` 是正确语义）。
  · 涨跌停价 = `round(pre_close × (1 ± pct), 2)`；`open >= 涨停价` → 买不进；
    `open <= 跌停价` → 卖不出。
  · 新股无涨跌幅窗口：主板 <20230217 上市 1 天、>=20230217 前 5 日；创业板 <20200824 上市 1 天、
    >=20200824 前 5 日；科创板前 5 日；北交所首日。
  · `open` / `pre_close` 缺失（停牌/数据缺口）→ 不可成交（不进 up/down 集合）。

数据来源：`data/kline/ashare_daily/raw/{ts_code}.parquet` 的 `open`/`pre_close`（不复权原始价）、
`data/meta/stock_list.parquet` 的 `list_date`、`data/meta/st_flags.parquet` 的 ST 区间。
设计边界：只依赖 numpy 与 `common.util.io`，不 import 因子层与数据源网络层。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from common.util.io import load_json

__all__ = ["LimitRule", "LIMIT_PCT_MAIN", "LIMIT_PCT_GEM", "LIMIT_PCT_ST", "LIMIT_PCT_STAR",
           "LIMIT_PCT_BJ", "GEM_20PCT_FROM", "MAIN_REG_REFORM_FROM", "MAIN_IPO_FREE_DAYS",
           "MAIN_IPO_FREE_DAYS_REG", "GEM_IPO_FREE_DAYS", "GEM_IPO_FREE_DAYS_LEGACY",
           "ipo_free_days", "limit_pct", "build_limit_flags", "flags_to_masks", "st_mask"]

# ---- 限幅常量（唯一真身；改这里等同改回测口径）----------------------------- #
LIMIT_PCT_MAIN = 0.10
LIMIT_PCT_GEM = 0.20
LIMIT_PCT_ST = 0.05
LIMIT_PCT_STAR = 0.20             # 科创板：整体 20%（含 ST；注册制）
LIMIT_PCT_BJ = 0.30               # 北交所：整体 30%
GEM_20PCT_FROM = "20200824"       # 创业板注册制改革：涨跌幅 10% → 20%
GEM_IPO_FREE_DAYS = 5             # 注册制创业板：前 5 个交易日不设涨跌幅
STAR_IPO_FREE_DAYS = 5            # 科创板：前 5 个交易日
BJ_IPO_FREE_DAYS = 1              # 北交所：上市首日
MAIN_IPO_FREE_DAYS = 1            # 主板·核准制：上市首日（当日 ±44%）
MAIN_IPO_FREE_DAYS_REG = 5        # 主板·全面注册制：前 5 个交易日
GEM_IPO_FREE_DAYS_LEGACY = 1      # 创业板·核准制：上市首日（当日 ±44%）
MAIN_REG_REFORM_FROM = "20230217"  # 全面注册制实施日

#: 板块 -> 新股无涨跌幅限制窗口（交易日数，分档前的基准值）；非 A 股板块不在表内 = 不判板
_IPO_FREE_DAYS = {
    "cn_main": MAIN_IPO_FREE_DAYS_REG,
    "cn_gem": GEM_IPO_FREE_DAYS,
    "cn_star": STAR_IPO_FREE_DAYS,
    "cn_bj": BJ_IPO_FREE_DAYS,
}

_PRICE_EPS = 1e-6                 # 价格比较容差（涨跌停价为 0.01 元粒度）


def _round2(raw_input: Any) -> Any:
    """四舍五入到 0.01 元（Python round 是银行家舍入，价格场景不适用）。"""
    return np.floor(np.asarray(raw_input, dtype=float) * 100.0 + 0.5) / 100.0


def _st_mask(dates_int: Any, spans: Any) -> Any:
    """ST 区间掩码：`spans` = [[start, end], ...]（YYYYMMDD，闭区间）。"""
    mask = np.zeros(len(dates_int), dtype=bool)
    for span in spans or []:
        try:
            start_int, end_int = int(span[0]), int(span[1])
        except (TypeError, ValueError, IndexError):
            continue
        mask |= (dates_int >= start_int) & (dates_int <= end_int)
    return mask


#: 公开别名（2026-11-06）：数据层派生「跌停家数」也要 ST 区间掩码，避免各写一套口径
#: （真身仍是上面的 `_st_mask`，本别名只做可见性升级）。
st_mask = _st_mask


def _board_of(code: Any) -> Any:
    from data.contract.board import board_of
    return board_of(code)


class LimitRule:
    """涨跌停规则（唯一类）：`for_code()` 工厂 + 规则方法。

    `board` 取值：`cn_main` / `cn_gem` / `cn_star` / `cn_bj` / `none`（美股、港股、未知）。
    """

    BOARDS = ("cn_main", "cn_gem", "cn_star", "cn_bj", "none")
    MAIN_REG_REFORM_FROM = MAIN_REG_REFORM_FROM
    GEM_20PCT_FROM = GEM_20PCT_FROM

    def __init__(self, board: str = "none") -> None:
        b = str(board or "none")
        self.board = b if b in self.BOARDS else "none"

    # ------------------------------------------------------------------ #
    @classmethod
    def for_code(cls, ts_code: str) -> "LimitRule":
        """工厂：按代码所属板块装配规则（未知/非 A 股 → `none`，不判板）。"""
        return cls(_board_of(ts_code) or "none")

    @property
    def judges(self) -> bool:
        """是否判板（非 A 股为 False）。"""
        return self.board in _IPO_FREE_DAYS

    # ------------------------------------------------------------------ #
    def pct(self, trade_date: str, is_st: bool = False) -> Optional[float]:
        """该交易日的涨跌幅上限（小数）；不判板返回 None。"""
        if not self.judges:
            return None
        day_text = str(trade_date)
        if self.board == "cn_star":
            return LIMIT_PCT_STAR
        if self.board == "cn_bj":
            return LIMIT_PCT_BJ
        if self.board == "cn_gem":
            if day_text >= GEM_20PCT_FROM:
                return LIMIT_PCT_GEM
            return LIMIT_PCT_ST if is_st else LIMIT_PCT_MAIN
        return LIMIT_PCT_ST if is_st else LIMIT_PCT_MAIN

    def ipo_free_days(self, list_date: Optional[str] = None) -> int:
        """新股「无涨跌幅限制」窗口长度（交易日数），按板块 + 上市日期分档。"""
        if self.board == "cn_main":
            day_text = str(list_date or "")
            return MAIN_IPO_FREE_DAYS_REG if day_text >= MAIN_REG_REFORM_FROM else MAIN_IPO_FREE_DAYS
        if self.board == "cn_gem":
            day_text = str(list_date or "")
            return GEM_IPO_FREE_DAYS if day_text >= GEM_20PCT_FROM else GEM_IPO_FREE_DAYS_LEGACY
        return _IPO_FREE_DAYS.get(self.board, 0)

    # ------------------------------------------------------------------ #
    def pct_vector(self, dates_int: np.ndarray, st_mask: np.ndarray) -> np.ndarray:
        """逐日涨跌幅上限向量（判板板块内使用）。"""
        n = len(dates_int)
        if self.board == "cn_star":
            return np.full(n, LIMIT_PCT_STAR, dtype=float)
        if self.board == "cn_bj":
            return np.full(n, LIMIT_PCT_BJ, dtype=float)
        if self.board == "cn_gem":
            return np.where(dates_int >= int(GEM_20PCT_FROM), LIMIT_PCT_GEM,
                            np.where(st_mask, LIMIT_PCT_ST, LIMIT_PCT_MAIN))
        return np.where(st_mask, LIMIT_PCT_ST, LIMIT_PCT_MAIN)

    def ipo_free_mask(self, dates_int: np.ndarray, list_date: Optional[str]) -> np.ndarray:
        """新股无涨跌幅限制窗口（True = 不判板）。"""
        if not list_date:
            return np.zeros(len(dates_int), dtype=bool)
        free = np.zeros(len(dates_int), dtype=bool)
        n_free = self.ipo_free_days(list_date)
        if not n_free:
            return free
        pos = int(np.searchsorted(dates_int, int(list_date), side="left"))
        if pos < len(dates_int):
            free[pos:pos + n_free] = True
        return free

    # ------------------------------------------------------------------ #
    @classmethod
    def build_map(cls, trade_days: Any, universe: Any, raw_dir: Any=None, stock_list: Any=None, st_flags: Any=None,
                  verbose: Any=True, use_cache: Any=True) -> Dict[str, dict]:
        """逐股票一次遍历，构造开盘封板映射 `{date: {"up": set, "down": set}}`。

        **2026-11-09 起默认走宽表分片（`use_cache=True`）**：旧文写「默认不走缓存」的原因是
        新股窗口按「该股自身在区间内的第 1~n 个有数据日」定位，而早期的宽表实现喂的是
        「全部交易日网格」，位置会前移（实测 9 个交易日判板翻转）。现在缓存分支**只取该票
        自己有 bar 的日**（`open/pre_close` 非空行），与按票文件的 `dates ∩ want` 语义一致，
        因此可以直接退役按票读取（约 60s/次 → 秒级）。`use_cache=False` 仍保留给对账用。
        """
        if raw_dir is None and not use_cache:
            # 2026-11-09：按票目录已退役（备份在 data/.snapshot/kline_percode_*.tar.gz）。
            # `use_cache=False` 只是对账出口，需要显式传一个存在的目录，否则明确报错，
            # 不做「悄悄读不到 → 判板全空」的降级。
            raise SystemExit(
                "[limits] 按票日线目录已退役，`use_cache=False` 需显式传 raw_dir=\n"
                "  常规调用走宽表分片（缺省 use_cache=True）；回滚见 data/.snapshot/kline_percode_*.tar.gz")
        if stock_list is None or st_flags is None:
            from data.store import paths as data_config
            if stock_list is None:
                stock_list = dict(load_json(data_config.STOCK_LIST, {}) or {})
            if st_flags is None:
                st_flags = dict(load_json(data_config.ST_FLAGS, {}) or {})

        day_str = [str(day_text) for day_text in trade_days]
        want = set(day_str)
        up_days, down_days = {}, {}
        codes = sorted(universe)

        opens_df = pres_df = None
        if use_cache:
            try:
                from data.store import wide_store
                got = wide_store.ensure(["raw_open", "raw_pre_close"], day_str, codes,
                                         verbose=False)
                if not any(status_value == "error" for status_value in got.values()):
                    opens_df = wide_store.load("raw_open", day_str, codes)
                    pres_df = wide_store.load("raw_pre_close", day_str, codes)
                    if opens_df is None or pres_df is None:
                        opens_df = pres_df = None
            except Exception:  # noqa: BLE001
                opens_df = pres_df = None

        n_tradable = 0
        for i, code in enumerate(codes):
            if opens_df is not None:
                if code not in opens_df.columns or code not in pres_df.columns:
                    continue
                # **必须只取该票自己有 bar 的日**（而不是全区间网格）：`ipo_free_mask`
                # 用「该股区间内第 n 个有数据日」定位新股无涨跌幅窗口，网格会把位置前移，
                # 实测会让 9 个交易日的判板结果翻转（2026-11-04 记录）。等价于旧按票文件
                # `dates ∩ want`：该票 open/pre_close 都非空的行。
                o_ser, p_ser = opens_df[code], pres_df[code]
                own = p_ser.notna().to_numpy()
                d_arr = np.array([int(day_text) for day_text, open_value in zip(day_str, own) if open_value], dtype="int64")
                o_arr = o_ser.to_numpy(dtype="float64")[own]
                p_arr = p_ser.to_numpy(dtype="float64")[own]
                if not len(d_arr):
                    continue
            else:
                rec = load_json(os.path.join(raw_dir, f"{code}.json"), {}) or {}
                dates = [str(day_text) for day_text in (rec.get("trade_date") or [])]
                if not dates:
                    continue
                opens = rec.get("open") or []
                pres = rec.get("pre_close") or []
                valid_index = [day_index for day_index, day_text in enumerate(dates)
                       if day_text in want and day_index < len(opens) and day_index < len(pres)]
                if not valid_index:
                    continue
                d_arr = np.array([dates[day_index] for day_index in valid_index], dtype="int64")
                o_arr = np.array([np.nan if opens[day_index] is None else float(opens[day_index]) for day_index in valid_index])
                p_arr = np.array([np.nan if pres[day_index] is None else float(pres[day_index]) for day_index in valid_index])
            ok = np.isfinite(o_arr) & np.isfinite(p_arr) & (p_arr > 0)
            if not ok.any():
                continue
            n_tradable += int(ok.sum())

            rule = cls.for_code(code)
            if not rule.judges:                  # 非 A 股（美股/港股/未知）不判板
                continue
            st_mask = _st_mask(d_arr, st_flags.get(code))
            pct = rule.pct_vector(d_arr, st_mask)
            info = stock_list.get(code) or {}
            free = rule.ipo_free_mask(d_arr, str(info.get("list_date") or ""))

            up_px = _round2(p_arr * (1.0 + pct))
            dn_px = _round2(p_arr * (1.0 - pct))
            up_hit = ok & (~free) & (o_arr >= up_px - _PRICE_EPS)
            dn_hit = ok & (~free) & (o_arr <= dn_px + _PRICE_EPS)
            for day_index in np.nonzero(up_hit)[0]:
                up_days.setdefault(str(d_arr[day_index]), set()).add(code)
            for day_index in np.nonzero(dn_hit)[0]:
                down_days.setdefault(str(d_arr[day_index]), set()).add(code)

            if verbose and (i + 1) % 1000 == 0:
                print(f"  [limits] {i+1}/{len(codes)} 只（可判板 {n_tradable} 行）", flush=True)

        flags = {}
        for day_text in set(up_days) | set(down_days):
            flags[day_text] = {"up": up_days.get(day_text, set()), "down": down_days.get(day_text, set())}
        if verbose:
            n_up = sum(len(status_value["up"]) for status_value in flags.values())
            n_down = sum(len(status_value["down"]) for status_value in flags.values())
            print(f"[limits] 开盘封板：涨停 {n_up} 个(股·日)、跌停 {n_down} 个(股·日)"
                  f"，覆盖 {len(flags)} 个交易日", flush=True)
        return flags

    # ------------------------------------------------------------------ #
    @classmethod
    def masks(cls, flags: Any, trade_days: Any, codes: Any) -> Tuple[np.ndarray, np.ndarray]:
        """`{日: {"up": set, "down": set}}` → `(up_mask, down_mask)` 两个 `(T, N)` bool 数组。

        只做索引映射，不重算涨跌停价（判板必须在原始不复权价上完成，float64 + 1e-6 容差）。
        """
        days = [str(day_text) for day_text in trade_days]
        cols = [str(stock_code) for stock_code in codes]
        shape = (len(days), len(cols))
        up = np.zeros(shape, dtype=bool)
        down = np.zeros(shape, dtype=bool)
        if not flags:
            return up, down
        dpos = {day_text: i for i, day_text in enumerate(days)}
        cpos = {stock_code: j for j, stock_code in enumerate(cols)}
        for day, rec in flags.items():
            i = dpos.get(str(day))
            if i is None:
                continue
            for code in (rec or {}).get("up") or ():
                j = cpos.get(str(code))
                if j is not None:
                    up[i, j] = True
            for code in (rec or {}).get("down") or ():
                j = cpos.get(str(code))
                if j is not None:
                    down[i, j] = True
        return up, down


# --------------------------------------------------------------------------- #
# 函数式入口（薄委托到 `LimitRule`）
# --------------------------------------------------------------------------- #
def ipo_free_days(board: Any, list_date: Any=None) -> Any:
    """某板块的新股无涨跌幅窗口长度（`LimitRule.ipo_free_days`）。"""
    return LimitRule(board).ipo_free_days(list_date)


def limit_pct(ts_code: Any, trade_date: Any, is_st: Any=False) -> Any:
    """该股票在该交易日的涨跌幅上限（`LimitRule.pct`）。"""
    return LimitRule.for_code(ts_code).pct(trade_date, is_st)


def build_limit_flags(trade_days: Any, universe: Any, raw_dir: Any=None, stock_list: Any=None, st_flags: Any=None,
                      verbose: Any=True, use_cache: Any=True) -> Any:
    """构造开盘封板映射（`LimitRule.build_map`）。"""
    return LimitRule.build_map(trade_days, universe, raw_dir=raw_dir, stock_list=stock_list,
                               st_flags=st_flags, verbose=verbose, use_cache=use_cache)


def flags_to_masks(flags: Any, trade_days: Any, codes: Any) -> Any:
    """封板映射 → `(up_mask, down_mask)`（`LimitRule.masks`）。"""
    return LimitRule.masks(flags, trade_days, codes)
