# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/futu/hk_kline.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：kline/hk_daily/{raw,hfq,adj_factor}、hk_kline_fail）

fetch_hk_kline：**港股日线抓取骨架**（raw / hfq / adj_factor 三口径，数据源富途 OpenAPI）。

状态（2026-10-29）：**代码已落地，尚未实际采集**。港股行情在本项目里是全新数据集，
首次运行前请先跑 `futu/hk_stock_list.py` 落 `meta/hk_stock_list.parquet`（板块归属真身），
再按需全量/小样本抓取。在日线补齐前，`hk_main` / `hk_gem` 板块**不能**进因子筛选与回测。

落盘（`data/kline/hk_daily/`，代码用 tushare 港股格式 `00700.HK`）：
  raw/{ts_code}.parquet        —— 不复权，vol=**股**、amount=**港元**（与 A 股「手/千元」不同，不换算）
  hfq/{ts_code}.parquet        —— 后复权，同上单位
  adj_factor/{ts_code}.parquet —— 除权除息因子（get_rehab）
  hk_kline_fail.parquet        —— {ts_code: 失败原因}（运行产物，落 log/，不是数据资产）

口径与限制：
  · 复权同样用「目录即口径」表达（raw/hfq/adj_factor），不存前复权；
  · 起点 `config.CFG["hk_start"]`（缺省 2010-01-01，与美股/A 股日线同起点口径）；
  · **额度**：富途历史 K 线额度按标的只数计、滚动 7 天释放，且 A 股/美股/港股共用同一池
    （见 `futu/us_kline.py` 的实测说明），因此启动先查额度、已落盘直接跳过；
  · **限频**：60 次/30 秒，用 `RateLimiter(55, 30s)`；
  · 只抓 `meta/hk_stock_list.parquet` 里 `board ∈ {hk_main, hk_gem}` 的标的，
    或用 `--codes` 显式指定。

用法（本模块是库，无命令行入口）：
  # 每日链路：`data/refresh.py` 进程内调用 run()
  # 手工补数：
  python scripts/fetch.py hk-kline                    # 全量（额度感知）
  python scripts/fetch.py hk-kline --limit 5          # 小样本
  python scripts/fetch.py hk-kline --codes 00700.HK   # 指定标的
  python scripts/fetch.py hk-kline --adjust raw       # 只抓不复权
  python scripts/fetch.py hk-kline --check            # 只看额度与待抓数量
"""
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import time

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src
sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402
from futu import AuType, KLType, OpenQuoteContext, RET_OK  # noqa: E402

from data.sources.fetch_contract import FetchResult, acquire_lock  # noqa: E402
from data.contract import format_adapter as adapter  # noqa: E402
from data.store import paths as config  # noqa: E402
from data.sources.ratelimit import RateLimiter  # noqa: E402
from common.util.io import ensure_dir, exists, load_json, save_json  # noqa: E402

STOCK_LIST = config.HK_STOCK_LIST
START = config.CFG.get("hk_start", "2010-01-01")
FUTU_HOST = config.CFG["futu_host"]
FUTU_PORT = config.CFG["futu_port"]
FAIL_PATH = os.path.join(config.LOG_REPORTS, "hk_kline_fail.parquet")

SERIES = {
    "raw": (config.HK_RAW_DIR, AuType.NONE),
    "hfq": (config.HK_HFQ_DIR, AuType.HFQ),
}
ADJ_DIR = config.HK_ADJ_DIR
PAGE_COUNT = 1000
ALL_ADJUST = ("raw", "hfq", "adj")
DEFAULT_ADJUST = "raw,hfq,adj"

_RATE_MSG = ("频率", "频繁", "太高", "30秒", "too many", "too frequent", "frequency")


def to_futu(ts_code: str) -> str:
    """'00700.HK' -> 富途 'HK.00700'（已带前缀则原样返回）。"""
    code_text = str(ts_code).strip().upper()
    if code_text.startswith("HK."):
        return code_text
    code_number = code_text.split(".")[0]
    return "HK." + code_number


def is_rate_msg(msg: Any) -> bool:
    msg_text = (msg or "").lower()
    return any(k in msg_text for k in _RATE_MSG)


def load_codes(codes_arg: Any) -> List[str]:
    """港股清单 / --codes 覆盖 -> 排序后的 ts_code 列表（只取 hk_main / hk_gem）。"""
    if codes_arg:
        items = (codes_arg.split(",") if isinstance(codes_arg, str)
                 else [str(code) for code in codes_arg])
        return sorted({code.strip().upper() for code in items if code.strip()})
    rec = load_json(STOCK_LIST, None)
    if not rec or not rec.get("ts_code"):
        raise RuntimeError(
            f"港股清单不存在或为空，请先跑 src/data/sources/futu/hk_stock_list.py：{STOCK_LIST}")
    codes, boards = [], rec.get("board") or []
    for i, code in enumerate(rec["ts_code"]):
        b = boards[i] if i < len(boards) else None
        if b in ("hk_main", "hk_gem"):
            codes.append(str(code))
    return sorted(set(codes))


def quota_state(q: Any) -> Any:
    """返回 (used, remain, 已下载过的代码集合)；查不到返回 None。"""
    ret_code, payload = q.get_history_kl_quota(get_detail=True)
    if ret_code != RET_OK:
        print(f"  [warn] 额度查询失败（不阻断）: {str(payload)[:80]}", flush=True)
        return None
    used, remain, details = payload
    known = set()
    for detail_item in details or []:
        code = str((detail_item or {}).get("code") or "")
        if code:
            known.add(code)
    return used, remain, known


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
    """抓一条序列（raw / hfq）；港股与美股字段同构，复用同一个契约转换器。"""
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
    """抓复权因子（get_rehab）；无记录返回 None。"""
    limiter.wait()
    ret_code, payload = q.get_rehab(to_futu(ts_code))
    if ret_code != RET_OK:
        raise RuntimeError(f"get_rehab ret={ret_code} msg={str(payload)[:120]}")
    if payload is None or not len(payload):
        return None
    return adapter.from_futu_us_adj(ts_code, payload)


def fetch_hk_kline(*, codes: Any = None, adjust: Any = None,
                   refresh: bool = False,
        skip_quota_check: bool = False, dry_run: bool = False,
        limit: Optional[int] = None) -> FetchResult:
    """抓港股日线（富途：raw / hfq / adj_factor）。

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

    todo = []
    for code in codes:
        need = []
        for adjust_name in series:
            fp = os.path.join(ADJ_DIR if adjust_name == "adj" else SERIES[adjust_name][0], f"{code}.parquet")
            if refresh or not exists(fp):
                need.append(adjust_name)
        if need:
            todo.append((code, need))

    print(f"[hk_kline] 清单内 {len(codes)} 只，过滤前待抓 {len(todo)} 只，序列 {series}", flush=True)

    # 退市过滤 + 失败冷却 + 取数锁：统一由 `data/sources/guard.py` 提供（2026-11-12）。
    # 状态表 / 失败报告读不到时 `guard` 自动退化为「不过滤」（与改造前同一判据）。
    from data.sources import guard

    today = time.strftime("%Y%m%d")
    with guard.scope("kline/hk_daily", market="hk",
                     targets=[code for code, _ in todo], target_day=today,
                     cmd="futu.hk_kline") as g:
        # guard 只认字符串清单；`(code, need)` 的 need 由入口自己保留
        keep = set(g.targets)
        todo = [(code, n) for code, n in todo if code in keep]
        print(f"[hk_kline] 过滤后待抓 {len(todo)} 只"
              f"（退市 {len(g.delisted)} / 冷却 {len(g.cooling)}）", flush=True)

        if dry_run:
            print(f"[hk_kline] dry-run：样本 {[code for code, _ in todo[:8]]}"
                  f"（未连接富途、未落盘）", flush=True)
            return FetchResult.done("kline/hk_daily", detail={"dry_run": True, "todo": len(todo)})
        if not todo:
            print("[hk_kline] 全部已存在，无需抓取", flush=True)
            return FetchResult.done("kline/hk_daily", skipped=len(codes))

        q = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
        limiter = RateLimiter(config.CFG["futu_rate_limit"], config.CFG["futu_rate_window"])
        try:
            if not skip_quota_check:
                st = quota_state(q)
                if st:
                    used, remain, known = st
                    new = [code for code in todo if to_futu(code[0]) not in known]
                    old = [code for code in todo if to_futu(code[0]) in known]
                    print(f"[hk_kline] 额度 used={used} remain={remain}；"
                          f"待抓中已占额度 {len(old)} 只、需新占额度 {len(new)} 只", flush=True)
                    todo = old + (new[:max(0, remain)] if len(new) > remain else new)
                    if len(new) > remain:
                        print(f"[hk_kline] 额度不足：本轮只抓 {remain}/{len(new)} 只新标的，"
                              f"其余等 7 天滚动释放后重跑（已抓的会自动跳过）", flush=True)

            ensure_dir(config.HK_KLINE_DIR)
            for dir_path, _ in SERIES.values():
                ensure_dir(dir_path)
            ensure_dir(ADJ_DIR)

            t0, done = time.time(), 0
            for ts_code, need in todo:
                errs = []
                for adjust_name in need:
                    try:
                        if adjust_name == "adj":
                            rec = fetch_adj(q, ts_code, limiter) or {
                                k: [] for k in adapter.US_ADJ_COLS}
                            save_json(rec, os.path.join(ADJ_DIR, f"{ts_code}.parquet"),
                                      meta=adapter.meta_for(ts_code, source="futu",
                                                            adjust="adj_factor"))
                            continue
                        rec = fetch_series(q, ts_code, adjust_name, limiter)
                        if rec is None:
                            errs.append(f"{adjust_name}: 无数据")
                            continue
                        bad_fields = adapter.validate(
                            rec, adapter.meta_for(ts_code, source="futu", adjust=adjust_name), kind="daily")
                        if bad_fields:
                            errs.append(f"{adjust_name}: 契约校验失败 " + "; ".join(bad_fields))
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
            print(f"[hk_kline] 完成：处理 {done} 只，失败 {len(g.state)} 只 -> {g.fail_path}",
                  flush=True)
        finally:
            q.close()

    fails = dict(g.state)                    # guard 维护的失败清单（flush 后已含最新记录）
    return FetchResult.done("kline/hk_daily", rows=done,
                            failures={str(k): str((fail_item or {}).get("reason") if isinstance(fail_item, dict) else fail_item)
                                      for k, fail_item in fails.items()},
                            detail={"fail_report": g.fail_path, "series": series})
