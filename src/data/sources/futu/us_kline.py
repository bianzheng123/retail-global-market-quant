# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/futu/us_kline.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：kline/us_daily/raw、hfq_kline、adj_factor、us_kline_fail）

抓取美股**抓数名单**（市值前 N，见 `futu/us_pool.py`）的**复权因子**（默认）。

> 自 2026-10-28 起：**raw / hfq 由 `src/data/sources/sina/us_kline.py` 负责**（新浪无额度限制、全历史一次返回），
> 本脚本默认只跑 `--adjust adj`（`get_rehab` 不消耗历史 K 线额度，508 只可一次跑完）。
> 富途直连 raw/hfq 仍保留（`--adjust raw,hfq`）作备选，但受「300 标的 / 7 天滚动」额度约束。

数据源：富途 OpenAPI（FutuOpenD，本地 127.0.0.1:11111）
  - `request_history_kline(code, ktype=K_DAY, autype=NONE/HFQ)` 抓不复权 / 后复权
  - `get_rehab(code)` 抓除权除息因子（拆股 / 分红 / forward_adj_factor）

落盘（`data/kline/us_daily/`，代码用 tushare 美股格式 `AAPL`）：
  raw/{ts_code}.parquet   —— 不复权，vol=股、amount=美元（**不换算**）
  hfq/{ts_code}.parquet   —— 后复权，同上单位
  adj_factor/{ts_code}.parquet  —— ex_div_date / split_ratio / per_cash_div / forward_adj_factor*
  us_kline_fail.parquet         —— {ts_code: 失败原因}，供重跑定位

历史范围：起点取 `config.CFG["us_start"]`（当前 `2007-03-19`，真身 `data/store/paths.py::us_start`）。
          富途美股日线实测 2010 年起有数据，2000 年代返 0 行。

⚠️ 额度约束（实测 + 官方文档双重确认）：
  富途历史 K 线额度按「标的只数」计、滚动 7 天释放，且 A 股 / 美股共用同一额度池
  （`get_history_kl_quota()` 返回 used/remain/detailList；proto 注释：usedQuota 是
  「当前周期内已经下载过多少只股票」）。因此本脚本：
    1) 启动先查额度，**只对额度明细里没有的新标的做数量截断**（已下载过的不重复占额度）；
    2) 已落盘文件直接跳过（断点续传），额度耗尽时打印剩余可抓只数后正常退出；
    3) `--limit / --codes` 支持小样本核验。
  实测 2026-10-28：本账号 used=300 / remain=0，即当轮新标的需等 7 天后释放。

限频：历史 K 线 60 次/30 秒，用 `RateLimiter(55, 30s)`（历史 K 线接口限频）；
      触发限频错误自动等 31 秒重试。

用法（本模块是库，无命令行入口）：
  # 每日链路：`data/refresh.py` 进程内调用 run(adjust="adj")
  # 手工补数：
  python scripts/fetch.py us-kline                         # 全池（额度感知）
  python scripts/fetch.py us-kline --limit 5               # 小样本
  python scripts/fetch.py us-kline --codes AAPL,MSFT,TSLA  # 指定标的
  python scripts/fetch.py us-kline --adjust raw            # 只抓不复权
  python scripts/fetch.py us-kline --check                 # 只看额度与待抓数量
"""
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src
sys.path.insert(0, _SRC)

import time

import pandas as pd
from futu import (OpenQuoteContext, KLType, AuType, RET_OK)

from data.contract import format_adapter as adapter
from data.store import paths as config
from data.sources.fetch_contract import FetchResult, acquire_lock
from data.sources.ratelimit import RateLimiter
from common.util.io import load_json, save_json, ensure_dir, exists

MEMBERS_PATH = config.US_POOL_CODES
START = config.CFG["us_start"]
FUTU_HOST = config.CFG["futu_host"]
FUTU_PORT = config.CFG["futu_port"]
FAIL_PATH = config.US_KLINE_FAIL

# 目标序列 -> (落盘目录, 富途复权枚举)
SERIES = {
    "raw": (config.US_RAW_DIR, AuType.NONE),
    "hfq": (config.US_HFQ_DIR, AuType.HFQ),
}
ADJ_DIR = config.US_ADJ_DIR
PAGE_COUNT = 1000          # 单次请求最多 1000 根（2010→今约 4200 根，需 5 页）
ALL_ADJUST = ("raw", "hfq", "adj")
# 默认只抓复权因子：raw / hfq 自 2026-10-28 起由 `src/data/sources/sina/us_kline.py` 负责
# （新浪无额度限制、全历史一次返回）。富途直连 raw/hfq 保留为备选（`--adjust raw,hfq`），
# 但受「300 标的 / 7 天滚动」额度约束，全池 508 只要分两轮。
DEFAULT_ADJUST = "adj"

_RATE_MSG = ("频率", "频繁", "太高", "30秒", "too many", "too frequent", "frequency")


def to_futu(ts_code: str) -> str:
    """'AAPL' -> 富途 'US.AAPL'（已带前缀则原样返回）。"""
    code_text = str(ts_code).strip().upper()
    return code_text if code_text.startswith("US.") else "US." + code_text


def is_rate_msg(msg: Any) -> bool:
    msg_text = (msg or "").lower()
    return any(k in msg_text for k in _RATE_MSG)


def load_codes(codes_arg: Any) -> List[str]:
    """成分池 / --codes 覆盖 -> 排序后的 ts_code 列表。"""
    if codes_arg:
        items = (codes_arg.split(",") if isinstance(codes_arg, str)
                 else [str(code) for code in codes_arg])
        return sorted({code.strip().upper() for code in items if code.strip()})
    rec = load_json(MEMBERS_PATH, None)
    if not rec:
        raise RuntimeError(f"美股抓数名单不存在，请先跑 `python scripts/fetch.py us-pool`: {MEMBERS_PATH}")
    return sorted(set(rec.get("ts_code") or []))


def quota_state(q: Any) -> Any:
    """返回 (used, remain, 已下载过的 ts_code 集合)；查不到返回 None。"""
    ret_code, payload = q.get_history_kl_quota(get_detail=True)
    if ret_code != RET_OK:
        print(f"  [warn] 额度查询失败（不阻断）: {str(payload)[:80]}", flush=True)
        return None
    used, remain, details = payload
    known = set()
    for detail_item in details or []:
        code = str((detail_item or {}).get("code") or "")
        if code.startswith("US."):
            known.add(code[3:])
        elif code:
            known.add(code)      # A 股 / 港股额度也在这份明细里（共用额度池）
    return used, remain, known


# --------------------------------------------------------------------------- #
# 单次请求：限流 + 限频错误自动等待重试
# --------------------------------------------------------------------------- #
def _request(q: Any, fcode: str, autype: str, page_key: Any,
             limiter: Any) -> Tuple[Any, Any]:
    while True:
        limiter.wait()
        try:
            if page_key is None:
                ret_code, payload, key = q.request_history_kline(
                    fcode, start=START, end=time.strftime("%Y-%m-%d"),
                    ktype=KLType.K_DAY, autype=autype, max_count=PAGE_COUNT)
            else:
                ret_code, payload, key = q.request_history_kline(
                    fcode, ktype=KLType.K_DAY, autype=autype,
                    max_count=PAGE_COUNT, page_req_key=page_key)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"请求异常: {e}")
        if ret_code == RET_OK:
            return payload, key
        msg = str(payload)
        if is_rate_msg(msg):
            time.sleep(31.0)
            continue
        raise RuntimeError(f"request_history_kline ret={ret_code} msg={msg[:120]}")


def fetch_series(q: Any, ts_code: str, series: Sequence[str],
                 limiter: Any) -> Dict[str, Any]:
    """抓一条序列（raw / hfq），返回契约 rec；无数据返回 None。"""
    fcode = to_futu(ts_code)
    autype = SERIES[series][1]
    frames, page_key = [], None
    while True:
        payload, key = _request(q, fcode, autype, page_key, limiter)
        if payload is not None and len(payload):
            frames.append(payload)
        if key is None:
            break
        page_key = key
    if not frames:
        return None
    return adapter.from_futu_us_daily(ts_code, pd.concat(frames, ignore_index=True))


def fetch_adj(q: Any, ts_code: str, limiter: Any) -> Dict[str, Any]:
    """抓复权因子（get_rehab），返回列式 rec；无记录返回 None。"""
    limiter.wait()
    ret_code, payload = q.get_rehab(to_futu(ts_code))
    if ret_code != RET_OK:
        raise RuntimeError(f"get_rehab ret={ret_code} msg={str(payload)[:120]}")
    if payload is None or not len(payload):
        return None
    return adapter.from_futu_us_adj(ts_code, payload)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def fetch_us_kline(*, codes: Any = None, adjust: Any = None,
                   refresh: bool = False,
        skip_quota_check: bool = False, dry_run: bool = False,
        limit: Optional[int] = None) -> FetchResult:
    """抓美股日线（富途：raw / hfq / adj_factor）。

    `dry_run=True` = 只算待抓清单并打印、不连富途不落盘（原 `--check` 的功能版）。
    2026-11-12 起符合 `data.sources.fetch_contract` 契约：keyword-only、`limit` 进入口
    （不再由 CLI 先切片）、返回 `FetchResult`。
    """
    series = [adjust_name.strip() for adjust_name in str(adjust or DEFAULT_ADJUST).split(",") if adjust_name.strip()]
    bad = [adjust_name for adjust_name in series if adjust_name not in ALL_ADJUST]
    if bad:
        raise SystemExit(f"adjust 含非法值: {bad}（可选 {ALL_ADJUST}）")

    codes = load_codes(codes)
    if limit:
        codes = list(codes)[:int(limit)]

    # 已落盘的跳过（三件套都要在，缺哪条补哪条；refresh 强制重抓）
    todo = []
    for code in codes:
        need = []
        for adjust_name in series:
            if adjust_name == "adj":
                fp = os.path.join(ADJ_DIR, f"{code}.parquet")
            else:
                fp = os.path.join(SERIES[adjust_name][0], f"{code}.parquet")
            if refresh or not exists(fp):
                need.append(adjust_name)
        if need:
            todo.append((code, need))

    print(f"[us_kline] 池内 {len(codes)} 只，过滤前待抓 {len(todo)} 只，序列 {series}", flush=True)

    # 退市过滤 + 失败冷却 + 取数锁：统一由 `data/sources/guard.py` 提供（2026-11-12）。
    # 对 `--adjust adj` 尤其重要：退市票的 `get_rehab` 永远返回"未知股票"（实测 INDV）。
    from data.sources import guard

    today = time.strftime("%Y%m%d")
    with guard.scope("kline/us_daily", market="us",
                     targets=[code for code, _ in todo], target_day=today,
                     cmd="futu.us_kline") as g:
        # guard 只认字符串清单；`(code, need)` 的 need 由入口自己保留
        keep = set(g.targets)
        todo = [(code, n) for code, n in todo if code in keep]
        print(f"[us_kline] 过滤后待抓 {len(todo)} 只"
              f"（退市 {len(g.delisted)} / 冷却 {len(g.cooling)}）", flush=True)

        if dry_run:
            print(f"[us_kline] dry-run：样本 {[code for code, _ in todo[:8]]}"
                  f"（未连接富途、未落盘）", flush=True)
            return FetchResult.done("kline/us_daily", detail={"dry_run": True, "todo": len(todo)})
        if not todo:
            print("[us_kline] 全部已存在，无需抓取", flush=True)
            return FetchResult.done("kline/us_daily", skipped=len(codes))

        q = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
        limiter = RateLimiter(config.CFG["futu_rate_limit"], config.CFG["futu_rate_window"])
        try:
            # 额度截断只对**需要 request_history_kline 的序列**（raw / hfq）生效。
            # `--adjust adj` 走的是 `get_rehab`（除权除息），**不消耗历史 K 线额度**
            # （docstring 与官方 proto 注释都写明），此前无条件截断导致纯因子补数被
            # 「remain=58」莫名腰斩 —— 实测 2026-11-10：1070 只缺口只补了 58 只，
            # 按 7 天滚动要 18 天才能补完，而实际一次跑完只需约 10 分钟。
            need_kline = any(adjust_name in ("raw", "hfq") for adjust_name in series)
            if not skip_quota_check and need_kline:
                st = quota_state(q)
                if st:
                    used, remain, known = st
                    new = [code for code in todo if code[0] not in known]
                    old = [code for code in todo if code[0] in known]
                    print(f"[us_kline] 额度 used={used} remain={remain}；"
                          f"待抓中已占额度 {len(old)} 只、需新占额度 {len(new)} 只", flush=True)
                    if len(new) > remain:
                        keep = new[:max(0, remain)]
                        print(f"[us_kline] 额度不足：本轮只抓 {len(keep)}/{len(new)} 只新标的，"
                              f"其余需等 7 天额度滚动释放后重跑（已抓完的会自动跳过）", flush=True)
                        todo = old + keep
                    else:
                        todo = old + new
            elif not skip_quota_check:
                print(f"[us_kline] 纯 adj 模式（get_rehab 不消耗历史 K 线额度）："
                      f"跳过额度截断，本轮 {len(todo)} 只", flush=True)

            ensure_dir(config.US_KLINE_DIR)
            for dir_path, _ in SERIES.values():
                ensure_dir(dir_path)
            ensure_dir(ADJ_DIR)

            t0, done = time.time(), 0
            for ts_code, need in todo:
                errs = []
                for adjust_name in need:
                    try:
                        if adjust_name == "adj":
                            rec = fetch_adj(q, ts_code, limiter)
                            if rec is None:
                                # 从未分红/拆股的公司本来就没有除权记录：落空表做「已确认无记录」
                                # 标记，避免每次重跑都重抓（不计入失败）。
                                rec = {k: [] for k in adapter.US_ADJ_COLS}
                            save_json(rec, os.path.join(ADJ_DIR, f"{ts_code}.parquet"),
                                      meta=adapter.meta_for(ts_code, source="futu",
                                                            adjust="adj_factor"))
                            continue
                        rec = fetch_series(q, ts_code, adjust_name, limiter)
                        if rec is None:
                            errs.append(f"{adjust_name}: 无数据")
                            continue
                        bad = adapter.validate(rec,
                                               adapter.meta_for(ts_code, source="futu", adjust=adjust_name),
                                               kind="daily")
                        if bad:
                            errs.append(f"{adjust_name}: 契约校验失败 " + "; ".join(bad))
                            continue
                        save_json(rec, os.path.join(SERIES[adjust_name][0], f"{ts_code}.parquet"),
                                  meta=adapter.meta_for(ts_code, source="futu", adjust=adjust_name))
                    except Exception as e:  # noqa: BLE001
                        errs.append(f"{adjust_name}: 异常 {e}")
                if errs:
                    g.fail(ts_code, "; ".join(errs))     # 累加失败次数
                else:
                    g.done(ts_code)                      # 成功立刻销账
                done += 1
                if done % 10 == 0 or done == len(todo):
                    g.flush()                            # 每 10 只 checkpoint 落盘
                    elapsed = time.time() - t0
                    eta = elapsed / done * (len(todo) - done) if done else 0
                    print(f"  进度 {done}/{len(todo)}，失败 {len(g.state)}，"
                          f"耗时 {elapsed:.0f}s，预计剩余 {eta:.0f}s", flush=True)
            g.flush()
            print(f"[us_kline] 完成：处理 {done} 只，失败 {len(g.state)} 只 -> {g.fail_path}",
                  flush=True)
        finally:
            q.close()

    fails = dict(g.state)                    # guard 维护的失败清单（flush 后已含最新记录）
    return FetchResult.done("kline/us_daily", rows=done,
                            failures={str(k): str((fail_item or {}).get("reason") if isinstance(fail_item, dict) else fail_item)
                                      for k, fail_item in fails.items()},
                            detail={"fail_report": g.fail_path, "series": series})
