# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/futu/us_earnings.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：fundamental/us_earnings/calendar、by_code、events、us_earnings_fail）

抓取美股财报公布日，供「财报日事件研究」（财报前建仓 / 财报后跳空与波动率）使用。

数据源：富途 OpenAPI（FutuOpenD，本地 127.0.0.1:11111）。两个接口互补：

  1) `get_earnings_calendar(Market.US, begin_date, end_date)` —— 全市场财报日历
     · **单次日期范围 ≤ 7 天**（超过直接 ret=-1「日期范围不能超过7天」），故按 7 天切窗
     · 实测可回溯到 2015（2015-01-20~26 返 176 行、2015-04-20~26 返 408 行）
     · 字段：security / name / earnings_date / pub_type(BEFORE|AFTER) / period_text(2026Q3) /
             eps_actual / eps_predict / revenue_actual / revenue_predict / market_cap
     · 只支持美股（传 Market.HK / Market.SH 直接报参数错误）

  2) `get_financials_earnings_price_history(code)` —— 个股历史财报公布时刻
     · 有 pub_time_str（**精确到时分**）与 pub_type(AFTER_MARKET)，但**只回溯约 20 个财期**（2022+）
     · 原始返回把每个财期展开成「财报日前后约 29 行」，adapter 已按财期去重
     · 该接口**不消耗历史 K 线额度**，518 只逐只拉即可

落盘（`data/fundamental/us_earnings/`）：
  calendar/{year}.parquet     —— 全市场日历按年聚合（不止成分池：换池无需重抓）
  by_code/{ts_code}.parquet   —— 池内个股财期 + 精确公布时刻（每财期一行）
  events.parquet              —— 合并事件表（池内，每股每财期一行），下游直接 join 日线
  us_earnings_fail.parquet    —— {ts_code: 失败原因}

事件表列（契约，见 adapter.US_EARN_COLS）：
  ts_code / name / fiscal_year / financial_type / period_text / earn_date(YYYYMMDD) /
  pub_type(BEFORE|AFTER) / pub_time(可空，精确时刻) / eps_actual / eps_predict /
  revenue_actual / revenue_predict / market_cap / has_precise_time

增量口径：
  · calendar：历史年（year < 今年）文件存在即视为完整跳过；当年只补「文件内最大 earn_date 之后」
  · by_code：文件存在即跳过，`--refresh` 强制重抓
  · events：每次运行按现有 calendar + by_code 全量重建（秒级，无网络）

⚠️ 已知坑（下游必须知道）：日历是**事后快照**——历史窗口返回的 eps_actual / revenue_actual
   在当时尚未公布，**不能当点-in-time 信号**，只能用于「公布日 / 盘前盘后 / 财期」这类日期信息。

限频：沿用 `RateLimiter(55, 30s)`（与 fetch_1min / fetch_us_kline 一致），实测财报接口
      连续 6 次调用 0.71s 无报错，保守限速只为避免风控。

用法（本模块是库，无命令行入口；手工补数走 `scripts/fetch.py us-earnings`）：
  python scripts/fetch.py us-earnings                           # calendar + by_code + events
  python scripts/fetch.py us-earnings --start 2015-01-01 --end 2026-10-28
  python scripts/fetch.py us-earnings --limit 20                # by_code 只跑前 20 只（小样本）
  python scripts/fetch.py us-earnings --calendar-only           # 只扫日历
  python scripts/fetch.py us-earnings --events-only             # 只重建事件表（不联网）
  python scripts/fetch.py us-earnings --refresh                 # by_code 强制重抓
"""
import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src
sys.path.insert(0, _SRC)

import datetime as dt
import time

from futu import OpenQuoteContext, Market, RET_OK

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from data.contract import format_adapter as adapter
from data.sources.fetch_contract import FetchResult
from data.store import paths as config
from data.sources.ratelimit import RateLimiter
from common.util.io import (load_json, save_json, ensure_dir, exists, d2c, c2d)

MEMBERS_PATH = config.US_POOL_CODES
CAL_DIR = config.US_EARN_CAL_DIR
BY_CODE_DIR = config.US_EARN_BY_CODE_DIR
EVENTS_PATH = config.US_EVENTS
FAIL_PATH = config.US_EARN_FAIL
DEFAULT_START = config.CFG["us_earn_start"]
WINDOW_DAYS = int(config.CFG["earn_window_days"])
FUTU_HOST = config.CFG["futu_host"]
FUTU_PORT = config.CFG["futu_port"]
COLS = list(adapter.US_EARN_COLS)

_RATE_MSG = ("频率", "频繁", "太高", "30秒", "too many", "too frequent", "frequency")


def to_futu(ts_code: str) -> str:
    code_text = str(ts_code).strip().upper()
    return code_text if code_text.startswith("US.") else "US." + code_text


def is_rate_msg(msg: str) -> bool:
    msg_text = (msg or "").lower()
    return any(keyword_text in msg_text for keyword_text in _RATE_MSG)


# --------------------------------------------------------------------------- #
# cols <-> rows
# --------------------------------------------------------------------------- #
def cols_to_rows(rec: dict) -> List[dict]:
    """列式 dict -> [{列: 值}]；空/None 返回 []。"""
    if not rec:
        return []
    cols = [column for column in COLS if isinstance(rec.get(column), list)]
    n = len(rec[cols[0]]) if cols else 0
    return [{column: rec[column][i] if column in rec else None for column in COLS} for i in range(n)]


def rows_to_cols(rows: Sequence[dict]) -> Dict[str, list]:
    """[{列: 值}] -> 列式 dict（固定 COLS 顺序，缺列填 None）。"""
    return {column: [row_item.get(column) for row_item in rows] for column in COLS}


def dedup_rows(rows: Sequence[dict],
               keys: Sequence[str] = ("ts_code", "period_text", "earn_date")
               ) -> List[dict]:
    """按 keys 去重，保留首次出现（输入已排序时即「先到先得」）。"""
    out, seen = [], set()
    for row_item in rows:
        row_key = tuple(row_item.get(key_name) for key_name in keys)
        if row_key in seen:
            continue
        seen.add(row_key)
        out.append(row_item)
    return out


# --------------------------------------------------------------------------- #
# 1) 全市场财报日历（7 天窗口）
# --------------------------------------------------------------------------- #
def iter_windows(start_d: dt.date, end_d: dt.date,
                 days: int = WINDOW_DAYS) -> Iterator[Tuple[Any, Any]]:
    """按 days 天切窗（含端点跨度 days 天，接口硬限制「间隔不超过 7 天」）。"""
    cur = start_d
    step = dt.timedelta(days=days - 1)
    while cur <= end_d:
        w_end = min(cur + step, end_d)
        yield cur, w_end
        cur = w_end + dt.timedelta(days=1)


def _calendar_call(q: Any, b: dt.date, e: dt.date,
                   limiter: Any) -> Any:
    """单窗口日历请求；限频错误等 31 秒重试。"""
    while True:
        limiter.wait()
        try:
            ret_code, payload = q.get_earnings_calendar(Market.US,
                                                begin_date=b.strftime("%Y-%m-%d"),
                                                end_date=e.strftime("%Y-%m-%d"))
        except Exception as ex:  # noqa: BLE001
            raise RuntimeError(f"请求异常: {ex}")
        if ret_code == RET_OK:
            return payload
        msg = str(payload)
        if is_rate_msg(msg):
            time.sleep(31.0)
            continue
        raise RuntimeError(f"get_earnings_calendar ret={ret_code} msg={msg[:120]}")


def _year_file(year: str) -> str:
    return os.path.join(CAL_DIR, f"{year}.parquet")


def _existing_year(year: str) -> dict:
    """读已落盘年份，返回 (rows, 最大 earn_date 字符串)。"""
    rec = load_json(_year_file(year), None)
    rows = cols_to_rows(rec)
    max_d = max((row_item.get("earn_date") or "" for row_item in rows), default="")
    return rows, max_d


def fetch_calendar(q: Any, start_d: dt.date, end_d: dt.date,
                   limiter: Any) -> List[dict]:
    """扫描窗口，按年合并落盘；返回新增行数。"""
    ensure_dir(CAL_DIR)
    today = dt.date.today()
    added = 0
    for year in range(start_d.year, end_d.year + 1):
        y_start = max(start_d, dt.date(year, 1, 1))
        y_end = min(end_d, dt.date(year, 12, 31))
        old_rows, max_d = _existing_year(year)
        if old_rows and year < today.year:
            print(f"[earnings] {year} 已完整（{len(old_rows)} 行），跳过", flush=True)
            continue
        if old_rows and max_d:
            # 当年增量要区分两种情形：
            #  ① 文件已覆盖到年初 -> 只补「最大 earn_date 之后」（正常增量）
            #  ② 文件最早日期明显晚于年初 -> 说明前段窗口从未扫过（如小样本试跑留下的 10 月文件），
            #     必须从年初重扫，否则 1~9 月永远补不上（dedup 保证重扫不会产生重复行）
            min_d = min((row_item.get("earn_date") or "" for row_item in old_rows), default="")
            head_gap = (not min_d) or min_d > (y_start + dt.timedelta(days=WINDOW_DAYS)).strftime("%Y%m%d")
            if head_gap:
                print(f"[earnings] {year}: 已有数据最早 {min_d}，前段窗口未扫，从 {y_start} 重扫",
                      flush=True)
            else:
                resume = dt.datetime.strptime(max_d, "%Y%m%d").date() + dt.timedelta(days=1)
                if resume > y_start:
                    y_start = resume
        if y_start > y_end:
            print(f"[earnings] {year} 无新增窗口，跳过", flush=True)
            continue

        new_rows, n_win = [], 0
        for b, e in iter_windows(y_start, y_end):
            payload = _calendar_call(q, b, e, limiter)
            n_win += 1
            if payload is not None and len(payload):
                new_rows.extend(cols_to_rows(adapter.from_futu_us_earnings(payload, "calendar")))
        merged = dedup_rows(old_rows + new_rows)
        merged.sort(key=lambda row_item: (row_item.get("earn_date") or "", row_item.get("ts_code") or ""))
        save_json(rows_to_cols(merged), _year_file(year),
                  meta={"ts_code": f"US_EARN_CAL_{year}", "source": "futu:get_earnings_calendar",
                        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        added += len(new_rows)
        print(f"[earnings] {year}: {n_win} 个窗口，新增 {len(new_rows)} 行，累计 {len(merged)} 行",
              flush=True)
    return added


# --------------------------------------------------------------------------- #
# 2) 个股精确公布时刻
# --------------------------------------------------------------------------- #
# 这些错误是「该标的不适用」而非临时失败：落空表做已处理标记，避免每次重跑反复重试
_PERMANENT_ERR = ("仅支持正股", "无财报历史")


def _earnings_history(q: Any, ts_code: str, limiter: Any,
                      wait_rounds: int = 2) -> Tuple[Any, Any]:
    """单只财报时刻请求；限频（每 30 秒 30 次）时等 31 秒重试，最多 wait_rounds 轮。"""
    for i in range(wait_rounds + 1):
        limiter.wait()
        ret_code, payload = q.get_financials_earnings_price_history(to_futu(ts_code))
        if ret_code == RET_OK:
            return ret_code, payload
        if is_rate_msg(str(payload)) and i < wait_rounds:
            time.sleep(31.0)
            continue
        return ret_code, payload
    return ret_code, payload


def _empty_mark(ts_code: str, reason: str) -> dict:
    """落一个空事件表 + 元数据，表示「该标的已确认无可用财报时刻数据」。"""
    fp = os.path.join(BY_CODE_DIR, f"{ts_code}.parquet")
    meta = adapter.meta_for(ts_code, source="futu", adjust="earnings")
    meta["note"] = reason
    save_json({column_name: [] for column_name in COLS}, fp, meta=meta)


def fetch_by_code(q: Any, codes: Any, limiter: Any,
                  refresh: bool = False) -> dict:
    """逐只拉财报公布时刻，落 by_code/{ts_code}.parquet；返回 (处理数, 失败dict)。"""
    ensure_dir(BY_CODE_DIR)
    fails, done, skipped = {}, 0, 0
    for ts_code in codes:
        fp = os.path.join(BY_CODE_DIR, f"{ts_code}.parquet")
        if exists(fp) and not refresh:
            done += 1
            continue
        done += 1
        try:
            ret_code, payload = _earnings_history(q, ts_code, limiter)
            if ret_code != RET_OK:
                msg = str(payload)
                if any(keyword_text in msg for keyword_text in _PERMANENT_ERR):
                    _empty_mark(ts_code, msg[:120])
                    fails[ts_code] = msg[:120] + "（已标记跳过）"
                    skipped += 1
                else:
                    fails[ts_code] = f"ret={ret_code} {msg[:120]}"
                continue
            if payload is None or not len(payload):
                _empty_mark(ts_code, "无财报历史")
                fails[ts_code] = "无财报历史（已标记跳过）"
                skipped += 1
                continue
            rec = adapter.from_futu_us_earnings(payload, "by_code")
            n = len(rec["period_text"])
            if not n:
                _empty_mark(ts_code, "财期解析为空")
                fails[ts_code] = "财期解析为空（已标记跳过）"
                skipped += 1
                continue
            rec["ts_code"] = [ts_code] * n     # 单只文件补上代码列（adapter 留空待填）
            save_json(rec, fp, meta=adapter.meta_for(ts_code, source="futu", adjust="earnings"))
            fails.pop(ts_code, None)
        except Exception as e:  # noqa: BLE001
            fails[ts_code] = f"异常: {e}"
        if done % 20 == 0:
            print(f"  by_code 进度 {done}/{len(codes)}，累计失败 {len(fails)}（含不适用 {skipped}）",
                  flush=True)
    return done, fails


# --------------------------------------------------------------------------- #
# 3) 合并事件表
# --------------------------------------------------------------------------- #
def build_events(codes: Any) -> Tuple[Any, dict]:
    """calendar（限定池内）+ by_code 精确时刻 -> events.parquet；返回行数。"""
    pool = set(codes)
    cal_rows = []
    for year in sorted(os.listdir(CAL_DIR)) if os.path.isdir(CAL_DIR) else []:
        if not year.endswith(".parquet"):
            continue
        for row_item in cols_to_rows(load_json(os.path.join(CAL_DIR, year), None)):
            if row_item.get("ts_code") in pool:
                row_item["pub_type"] = adapter.norm_pub_type(row_item.get("pub_type"))
                cal_rows.append(row_item)

    precise = {}      # (ts_code, period_text) -> row（by_code 里带精确时刻）
    extra = []        # by_code 有、日历没有的财期
    for code in codes:
        rec = load_json(os.path.join(BY_CODE_DIR, f"{code}.parquet"), None)
        for row_item in cols_to_rows(rec):
            row_item["pub_type"] = adapter.norm_pub_type(row_item.get("pub_type"))
            key = (code, row_item.get("period_text"))
            precise[key] = row_item
            extra.append(row_item)

    for row_item in cal_rows:
        precise_item = precise.get((row_item.get("ts_code"), row_item.get("period_text")))
        if precise_item and precise_item.get("pub_time"):
            row_item["pub_time"] = precise_item.get("pub_time")
            row_item["pub_type"] = precise_item.get("pub_type") or row_item.get("pub_type")
            row_item["has_precise_time"] = True

    cal_keys = {(row_item.get("ts_code"), row_item.get("period_text"), row_item.get("earn_date")) for row_item in cal_rows}
    appended = [row_item for row_item in extra
                if (row_item.get("ts_code"), row_item.get("period_text"), row_item.get("earn_date")) not in cal_keys
                and not any(precise_key[0] == row_item.get("ts_code") and precise_key[1] == row_item.get("period_text") for precise_key in cal_keys)]

    rows = dedup_rows(cal_rows + appended)
    rows.sort(key=lambda row_item: (row_item.get("ts_code") or "", row_item.get("earn_date") or ""))
    ensure_dir(config.US_EARNINGS_DIR)
    save_json(rows_to_cols(rows), EVENTS_PATH,
              meta={"ts_code": "US_EVENTS", "source": "futu:calendar+price_history",
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    n_precise = sum(1 for row_item in rows if row_item.get("has_precise_time"))
    print(f"[earnings] events: {len(rows)} 行（其中精确时刻 {n_precise} 行，"
          f"补录 by_code 独有 {len(appended)} 行）-> {EVENTS_PATH}", flush=True)
    return len(rows)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def load_codes(codes_arg: Any) -> List[str]:
    """返回全池 ts_code（不截断）；`--limit` 只作用于 by_code 抓取，不影响事件表覆盖范围。"""
    if codes_arg:
        out = [column.strip().upper() for column in codes_arg.split(",") if column.strip()]
    else:
        rec = load_json(MEMBERS_PATH, None)
        if not rec:
            raise RuntimeError(f"美股抓数名单不存在，请先跑 `python scripts/fetch.py us-pool`: {MEMBERS_PATH}")
        out = list(rec.get("ts_code") or [])
    return sorted(set(out))


def fetch_earnings(*, start: Any = None, end: Any = None, codes: Any = None,
                   refresh: bool = False, calendar_only: bool = False,
                   by_code_only: bool = False) -> FetchResult:
    """抓美股财报日历 + 个股精确时刻，重建事件表。

    `calendar_only` / `by_code_only` = 只抓其中一段（两接口限频不同）；
    `--events-only`（只重建事件表）与 `--limit`（切片）属入口层，见 `scripts/fetch.py us-earnings`。
    2026-11-12 起返回 `FetchResult`（`data.sources.fetch_contract` 契约）。
    """
    start = start or DEFAULT_START
    codes_all = load_codes(codes) if not isinstance(codes, (list, tuple)) else list(codes)
    codes_fetch = codes_all
    start_d = dt.datetime.strptime(start, "%Y-%m-%d").date()
    end_d = dt.datetime.strptime(end, "%Y-%m-%d").date() if end else dt.date.today()

    q = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
    # 两个财报接口限频不同：日历宽松（实测 57 次/30 秒无报错），个股时刻接口严格
    # 「每 30 秒最多 30 次」，超了直接 ret=-1，故分开限流器。
    lim_cal = RateLimiter(config.CFG["futu_rate_limit"], config.CFG["futu_rate_window"])
    lim_hist = RateLimiter(config.CFG["futu_earn_rate_limit"], config.CFG["futu_rate_window"])
    fails_all = load_json(FAIL_PATH, {}) or {}
    try:
        if not by_code_only:
            t0 = time.time()
            added = fetch_calendar(q, start_d, end_d, lim_cal)
            print(f"[earnings] 日历完成：新增 {added} 行，耗时 {time.time() - t0:.0f}s", flush=True)
        if calendar_only:
            return FetchResult.done("fundamental/us_earnings",
                                    rows=int(added),
                                    detail={"calendar_only": True, "dir": config.US_EARN_CAL_DIR})
        t0 = time.time()
        done, fails = fetch_by_code(q, codes_fetch, lim_hist, refresh=refresh)
        fails_all.update(fails)
        save_json(fails_all, FAIL_PATH)
        print(f"[earnings] by_code 完成：{done} 只，失败 {len(fails)} 只，"
              f"耗时 {time.time() - t0:.0f}s", flush=True)
    finally:
        q.close()

    build_events(codes_all)
    return FetchResult.done("fundamental/us_earnings",
                            rows=int(done),
                            failures={str(code_key): str(fail_value) for code_key, fail_value in fails.items()},
                            detail={"codes": len(codes_all), "events": config.US_EVENTS,
                                    "fail_report": config.US_EARN_FAIL})
