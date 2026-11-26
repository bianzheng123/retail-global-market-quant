# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/us_kline_router.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md @ DATA-ANCHOR:kline/us_daily

美股日线**统一入口**：源就绪探针 → 选源（新浪主 / 东财备）→ 必要时等发布 → 委派落盘器。

## 为什么要有这一层（2026-11-10 事故的直接修法）

美股定时器在美东 16:00（北京 05:00，冬令时）**收盘那一刻**起跑，而两个中文源都不在收盘瞬间
发布当日日线：实测 2026-11-10 05:00:45 落盘的 `raw/AAPL.parquet` 末行仍是 `20261106`，
同一接口 20:11 美东（= 09:11 北京）才有 `2026-11-09`。旧链路（`sina/us_kline.py` 单源全量重抓）
因此每天都被新鲜度判据标 `stale`，信号不可执行。

本层把「有没有数据可抓」与「抓谁」分开回答：

| 步骤 | 做什么 | 失败时 |
|---|---|---|
| ① 判定「应有哪一天」 | `session.latest_closed_day("us")`（口径真身在 `config/data/session.yaml`） | 算不出 → 返回空串，直接走主源（不叠加新判据） |
| ② 探针 | 用 `probe_code`（缺省 `AAPL`）问每个源「你末行是哪天」 | 某源抛错 → 记「未就绪」，不中断 |
| ③ 选源 | 按 `sources` 顺序（`[sina, em]`）取**第一个已推进到应有日**的源 | 都未就绪且允许等待 → ④ 轮询；否则退回主源（下游照旧判 `stale`，不假装修好了） |
| ④ 等发布 | 每 `ready_poll_sec` 秒重探，直到 `ready_deadline`（北京时刻，缺省 08:00） | 到点仍没有 → 主源 + `stale` 告警（诚实失败，不静默） |
| ⑤ 抓数 | 委派 `sina/us_kline.py::fetch_kline(rows_fetcher=…, source=…)`——**落盘器只有一份**，raw/hfq/fail 报告格式与主源完全一致 | 单票失败进 `us_kline_fail.parquet` |

## 为什么只做「整轮选源」、不做「逐票混源」

同一只票的 raw 必须**全程同源**：两个源在除权日/拆股日的价格口径可能差一点点，
逐票混源会让「复权因子 × raw」的累计涨幅在同一只票上跨源拼接，事后查不出来。
所以一次运行只用一个源，切换粒度 = 运行粒度。

## 参数真身

`config/data/fetch.yaml::us_kline`（`sources` / `probe_code` / `ready_deadline` /
`ready_poll_sec` / `em_pause_sec`），本模块只做装载与分派，不写死数字（红线 3）。

## 时点纪律

等待发生在**抓数之前**、且不持取数锁（探针是只读 HTTP），因此不会挡住其它抓数任务；
等待期间也绝不写库（写库仍是收盘后）。
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, Sequence, Tuple

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.sources.fetch_contract import FetchResult

#: 缺省源顺序（真身在 `config/data/fetch.yaml::us_kline.sources`，这里只是兜底）
DEFAULT_SOURCES = ("sina", "em")
#: 缺省探针票（真身同上）
DEFAULT_PROBE_CODE = "AAPL"
#: 缺省「等到几点」（北京时刻，真身同上）
DEFAULT_DEADLINE = "08:00"
#: 缺省轮询间隔（秒，真身同上）
DEFAULT_POLL_SEC = 300

_TZ_CN = "Asia/Shanghai"


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
def load_cfg() -> Dict[str, object]:
    """读 `config/data/fetch.yaml::us_kline`（缺文件/格式错由 `util.params` 直接报错）。"""
    from common.util import params

    config_map = (params.load("data/fetch.yaml") or {}).get("us_kline") or {}
    sources = tuple(str(source_name).strip().lower() for source_name in (config_map.get("sources") or DEFAULT_SOURCES) if str(source_name).strip())
    return {
        "sources": sources or DEFAULT_SOURCES,
        "probe_code": str(config_map.get("probe_code") or DEFAULT_PROBE_CODE).strip().upper(),
        "ready_deadline": str(config_map.get("ready_deadline") or DEFAULT_DEADLINE),
        "ready_poll_sec": int(config_map.get("ready_poll_sec") or DEFAULT_POLL_SEC),
        "em_pause_sec": float(config_map.get("em_pause_sec") or 0.3),
    }


# --------------------------------------------------------------------------- #
# 探针
# --------------------------------------------------------------------------- #
def _now_cn() -> datetime:
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo(_TZ_CN))


def probe_one(source: str, code: str) -> str:
    """该源上 `code` 的末行交易日（`YYYYMMDD`；取不到返回空串，不抛异常）。"""
    try:
        if source == "sina":
            from data.sources.sina import us_kline as _sina

            rows = _sina.fetch_sina(code)
            for row_item in reversed(rows or []):
                day_text = str(row_item.get("d") or "")[:10]
                if len(day_text) == 10:
                    return day_text.replace("-", "")
            return ""
        if source == "em":
            from data.sources.akshare import us_kline as _em

            return _em.latest_day(code)
        return ""
    except Exception as e:                   # noqa: BLE001  探针异常 = 该源未就绪
        print(f"[us_src] 探针失败 {source}/{code}：{type(e).__name__}: {e}", flush=True)
        return ""


def probe(sources: Sequence[str], code: str) -> Dict[str, str]:
    """`{源: 末行日期}`（未就绪为空串）。"""
    return {source_name: probe_one(source_name, code) for source_name in sources}


def pick_source(expected: str, *, sources: Sequence[str] = DEFAULT_SOURCES,
                probe_code: str = DEFAULT_PROBE_CODE) -> Tuple[str, Dict[str, str]]:
    """选第一个「末行 >= expected」的源；都未就绪则退回第一个源。

    返回 `(源名, 各源探针结果)`。`expected` 为空（算不出应有日）时不判新鲜度，直接用主源。
    """
    got = probe(sources, probe_code)
    if not expected:
        return sources[0], got
    for source_name in sources:
        if got.get(source_name) and got[source_name] >= expected:
            return source_name, got
    return sources[0], got


def wait_ready(expected: str, *, sources: Sequence[str] = DEFAULT_SOURCES,
               probe_code: str = DEFAULT_PROBE_CODE, deadline: str = DEFAULT_DEADLINE,
               poll_sec: int = DEFAULT_POLL_SEC,
               now_fn: Any=None) -> Tuple[str, Dict[str, str]]:
    """轮询到某个源就绪或到达 `deadline`（北京时刻）；返回 `(源名, 最后一次探针结果)`。

    `deadline` 已过 → 只探一次（相当于 `pick_source`）。`now_fn` 仅自检注入用。
    """
    now_fn = now_fn or _now_cn
    t0 = now_fn()
    hh, mm = _parse_hhmm(deadline)
    stop = t0.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if stop < t0:                            # deadline 已过（例：手工补跑在 18:00）
        stop = t0

    src, got = pick_source(expected, sources=sources, probe_code=probe_code)
    print(f"[us_src] 探针：应有交易日 {expected or '—'}；" +
          "，".join(f"{source_name}={value or '未就绪'}" for source_name, value in got.items()) +
          f" → 先用 {src}", flush=True)
    if not expected or (got.get(src) and got[src] >= expected):
        return src, got

    waited = 0
    while now_fn() < stop:
        time.sleep(max(1, int(poll_sec)))
        waited += max(1, int(poll_sec))
        src, got = pick_source(expected, sources=sources, probe_code=probe_code)
        print(f"[us_src] 等数据发布 {waited}s："
              + "，".join(f"{source_name}={value or '未就绪'}" for source_name, value in got.items())
              + f"（截止 {deadline}）", flush=True)
        if got.get(src) and got[src] >= expected:
            print(f"[us_src] 已就绪：{src} 末行 {got[src]}（等了 {waited}s）", flush=True)
            return src, got

    print(f"[us_src] ⚠️ 到 {deadline} 仍无源推进到 {expected}：按主源 {src} 抓，"
          f"下游会判 stale（不要据此下单）", flush=True)
    return src, got


def _parse_hhmm(text: str) -> Tuple[int, int]:
    try:
        hh, mm = str(text).split(":")[:2]
        hour_part, minute_part = int(hh), int(mm)
        if 0 <= hour_part <= 23 and 0 <= minute_part <= 59:
            return hour_part, minute_part
    except Exception:                        # noqa: BLE001
        pass
    raise SystemExit(f"[us_src] us_kline.ready_deadline 非法：{text!r}（应为 'HH:MM' 北京时刻）")


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def fetch_kline(*, codes: Any=None, what: Any="raw,hfq", refresh: Any=False, dry_run: Any=False,
                source: str = "auto", wait_ready_flag: bool = False,
                limit: Any=None) -> FetchResult:
    """美股日线统一入口（跨源选源门面）；签名与 `sina.us_kline.fetch_kline` 兼容。

    `source="auto"`（缺省）= 探针选源；显式给 `sina` / `em` 则跳过探针（排障用）。
    `wait_ready_flag=True` = 源未就绪时轮询等发布，直到 `ready_deadline`（只给每日链路用；
    手工补数保持 False，避免卡在命令行上）。
    `dry_run=True` 只算待抓清单、不联网抓取（也不探针/不等待）。
    返回 `FetchResult`（`data.sources.fetch_contract` 契约；落盘仍由 `sina.us_kline.fetch_kline` 完成，
    因此 `dataset` 与失败清单口径与它完全一致，只在 `detail["source"]` 补上本次选中的源）。
    """
    from data.sources.sina import us_kline as _sina

    config_map = load_cfg()
    if source != "auto":
        chosen, detail = source, {}
    elif dry_run:
        chosen, detail = config_map["sources"][0], {}
    else:
        expected = _expected_day()
        if wait_ready_flag:
            chosen, detail = wait_ready(
                expected, sources=config_map["sources"], probe_code=config_map["probe_code"],
                deadline=config_map["ready_deadline"], poll_sec=config_map["ready_poll_sec"])
        else:
            chosen, detail = pick_source(expected, sources=config_map["sources"],
                                         probe_code=config_map["probe_code"])
            print(f"[us_src] 探针：应有交易日 {expected or '—'}；"
                  + "，".join(f"{source_name}={value or '未就绪'}" for source_name, value in detail.items())
                  + f" → 用 {chosen}", flush=True)

    if chosen == "em":
        from data.sources.akshare import us_kline as _em

        pause = float(config_map["em_pause_sec"])
        result_item = _sina.fetch_kline(codes=codes, what=what, refresh=refresh, dry_run=dry_run,
                                rows_fetcher=_em.fetch_merged, source="em", pause=pause,
                                limit=limit)
    else:
        result_item = _sina.fetch_kline(codes=codes, what=what, refresh=refresh, dry_run=dry_run,
                                source="sina", limit=limit)
    if isinstance(result_item, FetchResult):          # 测试注入的假落盘器可能返回 int，别硬改
        result_item.detail.setdefault("source", chosen)
    return result_item


def _expected_day() -> str:
    """该市场「最近一个已收盘交易日」（口径真身 `data/freshness/session.py`）。"""
    try:
        from data.freshness import session as _session

        return _session.latest_closed_day("us") or ""
    except Exception as e:                   # noqa: BLE001  守卫不可用不阻断抓数
        print(f"[us_src] ⚠️ 收盘判定不可用（{type(e).__name__}: {e}），跳过新鲜度探针", flush=True)
        return ""


def fetch_kline_wait(**kwargs: Any) -> FetchResult:
    """`fetch_kline(wait_ready_flag=True)` 的具名包装（每日链路专用，语义更直白）。"""
    return fetch_kline(**{**kwargs, "wait_ready_flag": True})


__all__ = [
    "DEFAULT_DEADLINE", "DEFAULT_POLL_SEC", "DEFAULT_PROBE_CODE", "DEFAULT_SOURCES",
    "fetch_kline", "fetch_kline_wait", "load_cfg", "pick_source", "probe", "probe_one",
    "wait_ready",
]
