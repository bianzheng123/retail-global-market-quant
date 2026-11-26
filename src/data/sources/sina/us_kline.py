# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/sina/us_kline.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（多产物：kline/us_daily/raw、kline/us_daily/hfq、kline/us_daily/us_kline_fail）

抓取美股**抓数名单**（市值前 N，见 `futu/us_pool.py`）的日线。

> **本职是「落盘器 + 新浪源」（2026-11-10 起）**：多源切换的入口是 `data/sources/us_kline_router.py`
> （探针选源 + 等发布），它调本模块 `fetch_kline(rows_fetcher=…, source=…)` 落盘——
> raw/hfq/fail 报告只有这一份实现，换源只换「按票取行」的函数（东财 =
> `data/sources/akshare/us_kline.py::fetch_merged`），**不要另写一套落盘**。

数据源分工（2026-10-28 实测确定）：
  - **不复权 raw**：新浪 `US_MinKService.getDailyK?symbol=AAPL`
        · 全历史一次返回（AAPL 10,062 行，1984-09-07 起），**无额度限制**
        · 字段 `{d, o, h, l, c, v, a}`：v = **股**、a = **美元**（部分标的/年份为 "0" 表示源缺 -> None）
        · 只有不复权（type/adjust/fq 参数实测均无效）
  - **复权因子 adj_factor**：富途 `get_rehab`（由 `futu/us_kline.py --adjust adj` 产出）
        · 实测**不消耗历史 K 线额度**（多次调用后 used_quota 恒为 300）
  - **后复权 hfq**：本地计算 `adapter.hfq_from_raw_adj(raw, adj)`
        · hfq_factor(t) = ∏_{e: ex_div_date(e) ≤ t} (1 / forward_adj_factorA(e))
        · 校准：AAPL 2015-01-02 本地因子 58.20 vs 富途 HFQ 比值 58.1967（一致）；
          拆股日 2020-08-31 raw -74.15% -> hfq +3.39%（跳空被消除）；
          除息日 2026-08-10 raw -1.62% -> hfq -1.53%（分红被剔除）
        · ⚠️ 与富途 HFQ 的**分红处理口径不同**：本地是乘性（分红再投资，主流口径），
          富途是加法（固定金额加回）。AAPL 2026-10-27 累计因子本地 267.6 / 富途 230.8，
          差异全部来自 2012-2026 的 57 次分红再投资；拆股部分两者完全一致（224.0）。

历史范围：`CFG["us_start"]`（当前 `2007-03-19`，真身 `data/store/paths.py::us_start`）起 ——
          新浪返全历史，本脚本落盘前**截断到该起点**，首行 `pre_close` 用截断前一日收盘补齐。

落盘（`data/kline/us_daily/`，代码用 tushare 美股格式 `AAPL`）：
  raw/{ts_code}.parquet   —— 不复权，vol=股、amount=美元（**不换算**，amount 可为 None）
  hfq/{ts_code}.parquet   —— 后复权（OHLC 乘累计因子，vol/amount 原样，adj_factor 列写累计因子）
  us_kline_fail.parquet         —— {ts_code: 失败原因}，与富途脚本共用（值带 `sina:` 前缀区分）

覆盖起点判断（关键）：raw/hfq 文件存在**且首行 trade_date ≤ `CFG["us_first_trade_date"]`** 才算完整，
否则重抓 —— 这样能自动纠正历史遗留的「起点不对」文件（旧富途数据是 2015 起），且保持幂等。
落盘首行记在 meta 的 `first_date`（旧文件是 `sina_first_date`，两个键都认）；换源后仍沿用同一判据。

用法（本模块是库，无命令行入口）：
  # 每日链路：`data/refresh.py` / `earnings_timing.daily` 进程内调用 run(what="raw,hfq")
  # 手工补数：
  python scripts/fetch.py us-kline-sina                    # 全池 raw + hfq
  python scripts/fetch.py us-kline-sina --limit 5          # 小样本
  python scripts/fetch.py us-kline-sina --codes AAPL,MSFT  # 指定标的
  python scripts/fetch.py us-kline-sina --what raw         # 只抓不复权
  python scripts/fetch.py us-kline-sina --refresh          # 忽略已有文件全部重抓
  python scripts/fetch.py us-kline-sina --check            # 只打印待抓数量，不发请求
"""
import os
from typing import Any
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # src
sys.path.insert(0, _SRC)

import bisect
import json
import re
import time
import urllib.request

from data.contract import format_adapter as adapter
from data.sources.fetch_contract import FetchResult
from data.store import paths as config
from common.util.io import load_json, load_with_meta, save_json, ensure_dir, exists

MEMBERS_PATH = config.US_POOL_CODES
RAW_DIR = config.US_RAW_DIR
HFQ_DIR = config.US_HFQ_DIR
ADJ_DIR = config.US_ADJ_DIR
FAIL_PATH = config.US_KLINE_FAIL

START = config.CFG["us_start"]                        # 见 data/store/paths.py::us_start
SINCE = START.replace("-", "")                        # 同一常量的紧凑写法
FIRST_TRADE_DATE = config.CFG["us_first_trade_date"]  # 见 data/store/paths.py::us_first_trade_date
URL_TPL = config.CFG["sina_us_kline_url"]
PAUSE = float(config.CFG["sina_pause"])
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
ALL_WHAT = ("raw", "hfq")

# 代码变更别名：主代码在新浪只有改名后的数据，改名前的历史挂在旧代码下。
# 实测 2026-10-28：META 只有 1,100 行（2022-06-09 起，改名日），而 FB 有 2,786 行
# （2012-05-18 上市日起）。不加别名会丢掉 META 十年历史。
SYMBOL_ALIASES = {
    "META": ("FB",),
}


# --------------------------------------------------------------------------- #
# 取数
# --------------------------------------------------------------------------- #
def fetch_sina(code: Any, retry: Any=2, timeout: Any=30) -> Any:
    """取单个 symbol 的全历史不复权日线（list[dict]）；失败重试，最终抛异常。"""
    url = URL_TPL.format(symbol=code)
    last = None
    for i in range(retry + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA,
                                                       "Accept": "application/json,text/plain,*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read().decode("utf-8", "ignore").strip()
            if not raw:
                raise RuntimeError("空响应")
            # jsonp 版返回 `/*<script>...</script>*/ var _SYM=([{...}]);`，需先剥壳
            _body = raw
            if not _body.lstrip().startswith("["):
                _m = re.search(r"\((\[.*\])\)\s*;?\s*$", _body, re.S)
                if _m:
                    _body = _m.group(1)
            payload = json.loads(_body)
            if not isinstance(payload, list):
                raise RuntimeError(f"非预期结构: {str(payload)[:80]}")
            return payload
        except Exception as e:  # noqa: BLE001
            last = e
            if i < retry:
                time.sleep(2.0)
    raise RuntimeError(f"新浪请求失败: {last}")


def fetch_merged(code: Any) -> Any:
    """主代码 + 代码别名合并（主代码优先，别名只补主代码缺的日期）。"""
    merged = {}
    for sym in (code,) + SYMBOL_ALIASES.get(code, ()):
        for response in fetch_sina(sym):
            day_text = str(response.get("d") or "")
            if day_text and day_text not in merged:
                merged[day_text] = response
    return [merged[day_text] for day_text in sorted(merged)]


def clip_from(rec: Any, since: Any=SINCE) -> Any:
    """把列式 rec 截断到 trade_date >= since，并修正首行 pre_close。

    新浪返全历史（AAPL 从 1984 起），本项目只要 2010 起；截断后首行的 pre_close 用
    截断前一日收盘补齐（否则会留 None，影响下游算涨跌幅）。
    """
    dates = rec.get("trade_date") or []
    n = len(dates)
    if n == 0:
        return rec
    i0 = bisect.bisect_left(dates, since)
    if i0 == 0:
        return rec
    out = {k: (value[i0:] if isinstance(value, list) and len(value) == n else value) for k, value in rec.items()}
    if i0 > 0 and out.get("pre_close") and out["pre_close"][0] is None:
        prev_close = rec["close"][i0 - 1]
        out["pre_close"][0] = prev_close
        column_name = out["close"][0]
        if prev_close not in (None, 0) and column_name is not None:
            out["pct_chg"][0] = (column_name / prev_close - 1.0) * 100.0
    return out


#: 末行落后多少自然日即视为「没跟上」（覆盖周末 + 1 天节假日；再久就重抓）
STALE_DAYS = 2


def _stale_before() -> str:
    """「应有末行」= **美股最近已收盘交易日**（口径真身 `data/freshness/session.py`）。

    为什么不用 `今天 - STALE_DAYS`（2026-11-10 修）：原实现留 2 天宽松，
    于是「末行 = 昨天」也被判成已覆盖 → **增量判据会漏掉最新一天**，
    上层只能靠 `daily_data.refresh_kline(refresh=True)` 全量重抓兜底 ——
    实测每天白跑 1500 只 / 1104s（其中 1070 只 hfq 必然失败）。
    改成精确判据后增量才成立：末行 < 应有日 → 重抓；等于 → 跳过。
    「源还没发布当日 bar」由 `is_covered` 的「今天已抓过就跳过」兜底，不会天天重跑。

    `session` 不可用时退回 `今天 - STALE_DAYS`（保守，宁可多抓一次）。
    """
    try:
        from data.freshness import session as _session

        day_text = _session.latest_closed_day("us") or ""
        if day_text:
            return str(day_text)
    except Exception:                                   # noqa: BLE001  守卫不可用不阻断
        pass
    from datetime import date, timedelta

    return (date.today() - timedelta(days=STALE_DAYS)).strftime("%Y%m%d")


def is_covered(fp: Any) -> Any:
    """文件已覆盖到数据源最早可得日 -> True（详见下方说明）。

    为什么不能只看「首行 <= 20100104」：晚上市标的的首行必然晚于 2010
    （实测 TSLA 2011-01-26、META 2012-05-18、AVGO 2016-02-01、GOOG 2014-04-03、
    新股 SPCX 2026-06-12 / SKHY 2026-07-13），按固定阈值会让这 170+ 只每次重跑都重抓。
    做法：抓取时把**落盘文件的首行**写进 meta `first_date`（旧文件键名 `sina_first_date`，
    两个都认；2026-11-10 起统一写 `first_date`，换源到东财后语义不再绑「新浪」），
    之后比对首行即可 —— 落盘口径是「截断到 us_start」，
    所以 AAPL 的 `first_date=20100104`（数据源首行 19840907 只作记录）。
    无该元数据的旧文件（富途时期落的 9 只）退回按 2010 起点判断，正好触发一次重抓以纠正口径。
    """
    if not exists(fp):
        return False
    rec, meta = load_with_meta(fp)
    dates = (rec or {}).get("trade_date") or []
    if not dates:
        return False
    first = str(dates[0])
    marker = (meta or {}).get("first_date") or (meta or {}).get("sina_first_date")
    if marker:
        # 本脚本落盘的文件：首行口径已对（截断到 us_start、别名合并）。
        # **但还必须查末行新鲜度**（2026-11-09 修）：此前只要 `sina_first_date` 存在就返回
        # True → 美股日线永远停在首次落盘那天（实测 20261105 后再不前进），而读侧已改分片，
        # 结果就是美股策略每天用旧数据出信号。新浪一次请求返回全历史，重抓成本≈1 HTTP/票。
        if str(dates[-1]) >= _stale_before():
            return True
        # 末行仍不够新：若**今天已经抓过这只票**（文件 mtime 是今天），说明数据源还没发布
        # 下一交易日，重抓只会白跑 20 分钟 → 等明天再试（每天最多尝试一次）。
        from datetime import date

        try:
            return date.fromtimestamp(os.path.getmtime(fp)).isoformat() == date.today().isoformat()
        except OSError:
            return False
    # 旧文件（富途时期落的 9 只，无 first_date 元数据）：按 2010 起点判据，触发一次纠正
    return first <= FIRST_TRADE_DATE


# --------------------------------------------------------------------------- #
# 落盘单只
# --------------------------------------------------------------------------- #
def build_raw(code: Any, rows_fetcher: Any=None) -> Any:
    """抓源（缺省新浪，含代码别名合并）-> 契约 rec（截断到 us_start 起）。返回 (rec, err, 源首行)。

    `rows_fetcher(code) -> list[{d,o,h,l,c,v,a}]`：换源只换它（东财实现在
    `data/sources/akshare/us_kline.py::fetch_merged`，行格式与新浪同形）。
    """
    rows = (rows_fetcher or fetch_merged)(code)
    rec = adapter.from_sina_us_daily(code, rows)
    if not rec["trade_date"]:
        return None, "新浪返回 0 行", None
    full_first = rec["trade_date"][0]
    rec = clip_from(rec)
    bad = adapter.validate(rec, adapter.meta_for(code, source="sina", adjust="raw"), kind="us_daily")
    if bad:
        return None, "契约校验失败: " + "; ".join(bad), None
    return rec, None, full_first


def build_hfq(code: Any, raw_rec: Any=None) -> Any:
    """读本地 raw + adj_factor -> 后复权 rec。返回 (rec, err, raw 首行)。"""
    if raw_rec is None:
        raw_rec = load_json(os.path.join(RAW_DIR, f"{code}.parquet"), None)
    if not raw_rec:
        return None, "hfq: 缺 raw_kline", None
    adj_rec = load_json(os.path.join(ADJ_DIR, f"{code}.parquet"), None)
    if adj_rec is None:
        return None, "hfq: 缺 adj_factor（先跑 futu/us_kline.py --adjust adj）", None
    raw_first = (raw_rec.get("trade_date") or [None])[0]
    rec = adapter.hfq_from_raw_adj(raw_rec, adj_rec)
    bad = adapter.validate(rec, adapter.meta_for(code, source="sina+local", adjust="hfq"), kind="us_daily")
    if bad:
        return None, "契约校验失败: " + "; ".join(bad), None
    return rec, None, raw_first


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def load_codes(codes_arg: Any, limit: Any=None) -> Any:
    if codes_arg:
        items = (codes_arg.split(",") if isinstance(codes_arg, str)
                 else [str(column_name) for column_name in codes_arg])
        out = [column_name.strip().upper() for column_name in items if column_name.strip()]
    else:
        rec = load_json(MEMBERS_PATH, None)
        if not rec:
            raise RuntimeError(f"美股抓数名单不存在，请先跑 `python scripts/fetch.py us-pool`: {MEMBERS_PATH}")
        out = list(rec.get("ts_code") or [])
    out = sorted(set(out))
    return out[:limit] if limit else out


def fetch_kline(*, codes: Any=None, what: Any="raw,hfq", refresh: Any=False, dry_run: Any=False,
                rows_fetcher: Any=None, source: Any="sina", pause: Any=None, limit: Any=None) -> FetchResult:
    """抓美股日线（不复权 raw + 本地后复权 hfq）。

    `rows_fetcher`：按票取行函数（缺省 `fetch_merged` = 新浪）；换源由
    `data/sources/us_kline_router.py` 注入东财实现，**落盘/复权/失败报告全部复用本函数**。
    `source`：写进 meta 的 `source` 与失败原因前缀（`sina` / `em`），只影响可追溯性。
    `pause`：单只请求后的休眠秒数（缺省 `sina_pause`；东财由调用方给 `em_pause_sec`）。
    `dry_run=True` = 只算待抓清单并打印、不落盘（原 `--check` 的功能版）；
    `what` 的取值校验属入口层，见 `scripts/fetch.py us-kline-sina`；
    `limit` = 只处理前 N 只（2026-11-12 起进入口，不再由 CLI 先切片）。
    返回 `FetchResult`（`data.sources.fetch_contract` 契约）。
    """
    rows_fetcher = rows_fetcher or fetch_merged
    tag = "us_sina" if source == "sina" else f"us_{source}"
    nap = PAUSE if pause is None else max(0.0, float(pause))
    what = [w.strip() for w in str(what).split(",") if w.strip()]
    bad = [w for w in what if w not in ALL_WHAT]
    if bad:
        raise SystemExit(f"what 含非法值: {bad}（可选 {ALL_WHAT}）")

    codes = load_codes(codes, limit=limit)

    todo = []
    for column_name in codes:
        need = []
        if "raw" in what and (refresh or not is_covered(os.path.join(RAW_DIR, f"{column_name}.parquet"))):
            need.append("raw")
        if "hfq" in what and (refresh or not is_covered(os.path.join(HFQ_DIR, f"{column_name}.parquet"))):
            need.append("hfq")
        if need:
            todo.append((column_name, need))

    # 退市过滤 + 失败冷却（2026-11-10，三市场统一）：
    # 退市事实读 `data/meta/security_status/us.parquet`（`fetch.py security` 刷新）；
    # 冷却读本市场 fail 报告（连续失败 2 次 → 30 天内不再试）。
    # 两者读不到时都自动退化为「不过滤」，不影响抓数正确性。
    from data.store import fail_state as _fs
    from data.store import securities as _sec

    today = time.strftime("%Y%m%d")
    fails = _fs.load(FAIL_PATH)
    if todo:
        cand, delisted = _sec.skip_codes("us", [column_name for column_name, _ in todo], today)
        cand, cooling = _fs.filter_codes(fails, cand, today)
        if delisted or cooling:
            print(f"[{tag}] 跳过 已退市 {len(delisted)} 只{[*delisted[:5]]}、"
                  f"冷却中 {len(cooling)} 只{[*cooling[:5]]}", flush=True)
        keep = set(cand)
        todo = [(column_name, n) for column_name, n in todo if column_name in keep]

    print(f"[{tag}] 池内 {len(codes)} 只，待处理 {len(todo)} 只，序列 {what}，起点 {START}",
          flush=True)
    if dry_run:
        print(f"[{tag}] dry-run：样本 {[column_name for column_name, _ in todo[:8]]}（未抓取、未落盘）", flush=True)
        return FetchResult.done("kline/us_daily", detail={"dry_run": True, "todo": len(todo),
                                                         "source": source})
    if not todo:
        print(f"[{tag}] 全部已覆盖，无需抓取", flush=True)
        return FetchResult.done("kline/us_daily", skipped=len(codes), detail={"source": source})

    ensure_dir(RAW_DIR)
    ensure_dir(HFQ_DIR)
    t0 = time.time()
    # 本次尝试且失败的票（2026-11-13）：`fails` 是**全量失败清单**，同时充当「冷却名单」，
    # 里面常驻着历史坏票（缺 adj_factor / 源侧无此代码）。旧实现把整份清单当本次失败返回，
    # 后果同 A 股那次的病：一只票 → 整个 us·kline 步骤 exit=1 → 编排层「失败即停」
    # 把宽表收口 / 分片同步全跳过 → us_daily 宽表永远停在旧日期 → 全策略 stale。
    failed_now = {}
    for done, (code, need) in enumerate(todo, 1):
        raw_rec, errs = None, []
        if "raw" in need:
            try:
                raw_rec, err, raw_first = build_raw(code, rows_fetcher)
                if raw_rec is not None:
                    meta = adapter.meta_for(code, source=source, adjust="raw")
                    meta["first_date"] = raw_rec["trade_date"][0]        # 落盘首行（覆盖判断用）
                    meta["source_first_date"] = raw_first                # 数据源完整首行（排查用）
                    save_json(raw_rec, os.path.join(RAW_DIR, f"{code}.parquet"), meta=meta)
                if err:
                    errs.append(f"{source}:{err}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"{source}:异常 {e}")
            time.sleep(nap)            # 单只请求后休眠，温和限速（新浪/东财各一份真身）
        if "hfq" in need:
            try:
                hfq_rec, err, raw_first = build_hfq(code, raw_rec)
                if hfq_rec is not None:
                    meta = adapter.meta_for(code, source=f"{source}+local", adjust="hfq")
                    meta["first_date"] = hfq_rec["trade_date"][0]        # 与 raw 落盘首行一致
                    meta["source_first_date"] = raw_first
                    save_json(hfq_rec, os.path.join(HFQ_DIR, f"{code}.parquet"), meta=meta)
                if err:
                    errs.append(f"local:{err}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"local:异常 {e}")

        if errs:
            reason = "; ".join(errs)
            failed_now[code] = reason
            _fs.record(fails, code, reason, today)
        else:
            failed_now.pop(code, None)
            _fs.clear(fails, code)
        if done % 20 == 0 or done == len(todo):
            _fs.save(FAIL_PATH, fails)
            elapsed = time.time() - t0
            eta = elapsed / done * (len(todo) - done)
            print(f"  进度 {done}/{len(todo)}，失败 {len(fails)}，"
                  f"耗时 {elapsed:.0f}s，预计剩余 {eta:.0f}s", flush=True)

    _fs.save(FAIL_PATH, fails)
    print(f"[{tag}] 完成：处理 {len(todo)} 只，本次失败 {len(failed_now)} 只"
          f"（失败清单含历史冷却共 {len(fails)} 只）-> {FAIL_PATH}", flush=True)
    detail = {"source": source, "fail_report": FAIL_PATH, "series": list(what),
              "fail_this_run": len(failed_now), "fail_total": len(fails)}
    # 只有「一只都没成功」才算整体未达成（源整体不可用 / 全局限流）——那时宽表保持旧水位，
    # 由下游 stale 守卫兜住，不许在空数据上推进。个别标的失败只进冷却清单，不阻断链路。
    if len(todo) > len(failed_now):
        if failed_now:
            print(f"[{tag}] ⚠️ 本次 {len(failed_now)} 只失败（占比 "
                  f"{100.0 * len(failed_now) / max(1, len(todo)):.1f}%）：{list(failed_now)[:8]}；"
                  f"已进冷却清单，继续收口宽表", flush=True)
        return FetchResult.done("kline/us_daily", rows=len(todo),
                                failures=failed_now, detail=detail)
    print(f"[{tag}] ✗ 全部 {len(todo)} 只抓取失败：源不可用？宽表将保持旧水位", flush=True)
    return FetchResult.failed("kline/us_daily",
                              f"全部 {len(todo)} 只抓取失败（源不可用或全局限流）",
                              failures=failed_now, detail=detail)
