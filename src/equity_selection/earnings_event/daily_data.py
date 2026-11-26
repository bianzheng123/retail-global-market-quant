# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.daily_data：每日信号的多源行情容错链（2026-11-06 上线）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:equity_selection/earnings_event/daily_data.py

为什么单独一层
--------------
`daily` 是**无人值守**跑的（systemd timer 每天 05:30）。这条链路上任何单点失败
（OpenD 没起 / 复权因子没补 / 取数锁被别的抓数任务占着）都不该直接产出「基于旧收盘」的信号，
更不该静默成功——前者会让人照着过期价格下单，后者会让故障永远没人发现。

所以这里把「拿最新行情」拆成四个可观测的步骤：

1. `ensure_futuopend()`：`futuopend.service` 没 active 就 `systemctl --user start`，等它起来；
2. `refresh_kline()`：调新浪 `us_kline.fetch_kline(what="raw,hfq")` 增量补 raw + hfq
   （hfq 需要富途复权因子 `data/kline/us_daily/adj_factor/`；缺因子的票会被记进 fail 报告）；
3. `load_market_with_fallback()`：hfq 优先；**整列缺失的票回落到 raw（不复权）**，
   逐票记来源 `{"hfq"|"raw"}`——同一只票全程同源，所以 MA50 / 浮盈 / 止损仍在同一量级上可比；
4. `stale_trade_days()`：算「最新交易日落后几个工作日」，供上层决定「不发」而不是「发旧的」。

设计约束（不要改）
------------------
· 降级用的 raw 面板**只在内存里覆盖缺失列**，绝不写入 `data/kline/us_daily/hfq`，也不进回测；
· 每只票只允许一个来源（否则复权因子百倍量级差异会让浮盈判断失真）；
· 失败必须抛错或返回显式告警，不允许静默返回旧数据；
· 本模块不做任何 CLI（红线 11），只被 `daily.py` / `scripts` 侧调用。
"""
from __future__ import annotations

import datetime as _dt
import os
from typing import Any
import subprocess
import time

import numpy as np
import pandas as pd

from common.error.market import PoolEmptyNoQuotes
from data.store import paths as data_config
from data.store import market_feed as D

#: 富途网关的 systemd 用户级 unit（仓库外 `~/.config/systemd/user/`）
FUTUOPEND_UNIT = "futuopend.service"
#: 抓数锁冲突时的重试次数与间隔（秒）：每日链路与其它抓数任务可能撞 `DataLockBusy`
LOCK_RETRIES = 3
LOCK_WAIT = 30
#: 等 OpenD 起来的最长秒数（启动后还要登录，实测 10~20s）
OPEND_WAIT = 25

#: 逐票来源标记
SRC_HFQ = "hfq"
SRC_RAW = "raw"

#: 复权因子目录（hfq 的必需输入；由 `scripts/fetch.py us-kline-futu --adjust adj` 产出）
ADJ_DIR = os.path.join(data_config.US_KLINE_DIR, "adj_factor")
RAW_DIR = os.path.join(data_config.US_KLINE_DIR, "raw")


# --------------------------------------------------------------------------- #
# 一、富途网关自愈
# --------------------------------------------------------------------------- #
def _systemctl(*args: str, timeout: int = 20) -> tuple[int, str]:
    """调 `systemctl --user <args>`；返回 `(returncode, stdout+stderr)`。"""
    try:
        proc_result = subprocess.run(["systemctl", "--user", *args], capture_output=True,
                           text=True, timeout=timeout, check=False)
        return int(proc_result.returncode), (proc_result.stdout or "") + (proc_result.stderr or "")
    except FileNotFoundError:                      # 无 systemd 的环境（容器）
        return 127, "systemctl 不可用"
    except subprocess.TimeoutExpired:
        return 124, "systemctl 超时"


def ensure_futuopend(*, wait: int = OPEND_WAIT, dry_run: bool = False) -> dict:
    """确保 FutuOpenD 在跑；不在跑就尝试拉起。返回 `{active, started, detail}`。

    `dry_run=True` 只探测不启动（测试用）。失败**不抛错**——降级链的下一步会兜住，
    但如果后面又缺因子，上层会看到 `detail` 里的原因。
    """
    rc, _ = _systemctl("is-active", FUTUOPEND_UNIT)
    if rc == 0:
        return {"active": True, "started": False, "detail": "已在运行"}
    if dry_run:
        return {"active": False, "started": False, "detail": "未运行（dry_run 不启动）"}

    print(f"[daily-data] ⚠️ {FUTUOPEND_UNIT} 未运行，尝试 systemctl --user start …", flush=True)
    rc, out = _systemctl("start", FUTUOPEND_UNIT, timeout=60)
    if rc != 0:
        return {"active": False, "started": False, "detail": f"启动失败 rc={rc}: {out.strip()[:200]}"}

    deadline = time.time() + max(0, int(wait))
    while time.time() < deadline:
        time.sleep(2)
        if _systemctl("is-active", FUTUOPEND_UNIT)[0] == 0:
            return {"active": True, "started": True, "detail": "已拉起"}
    return {"active": False, "started": True, "detail": f"启动后 {wait}s 内未就绪"}


# --------------------------------------------------------------------------- #
# 二、增量抓数（带锁重试）
# --------------------------------------------------------------------------- #
def _force_refresh() -> bool:
    """是否强制全量重抓日线（真身 `config/data/fetch.yaml::us_kline.force_refresh`）。

    **缺省 0（不强制）**：`sina/us_kline.py::is_covered` 已能按「末行 >= 最近已收盘日」
    判断增量（2026-11-10 修），不带 refresh 才走得通增量；强制全量只在排查口径问题时用。
    """
    try:
        from common.util import params as params_mod

        fetch_cfg = params_mod.load("data/fetch.yaml") or {}
        return bool(int((fetch_cfg.get("us_kline") or {}).get("force_refresh", 0)))
    except Exception:                                   # noqa: BLE001
        return False


def _refresh_adj(adj: Any=None) -> str:
    """补美股**复权因子**（富途 `get_rehab`，不消耗历史 K 线额度）。

    为什么必须在抓 hfq 之前跑（2026-11-10）：hfq 是本地算的（`raw × 除权因子`），
    因子文件缺了就**整只票 hfq 直接失败**。实测池内 1500 只里 1070 只（71%）缺因子，
    因为此前这条补数只存在于 `data/refresh.py` 的 us 链路，而财报线不走它。
    增量口径：`fetch_us_kline` 内部只处理「文件不存在」的票，稳态只有新进池的个位数。

    返回人读 note；**失败不阻断**本次日线抓取（raw 仍可用，hfq 该票会记进 fail 报告）。
    """
    if adj is None:
        from data.sources.futu import us_kline as _fk

        adj = _fk.fetch_us_kline
    try:
        rc = adj(adjust="adj")
        return f"复权因子增量补齐 rc={rc}"
    except Exception as e:                              # noqa: BLE001
        return f"复权因子补抓失败（不阻断日线抓取）：{type(e).__name__}: {e}"


def refresh_kline(*, retries: int = LOCK_RETRIES, wait: int = LOCK_WAIT,
                  fetch: Any=None, guard: bool = True, adj: Any=None) -> dict:
    """增量抓 raw + hfq；锁冲突有限重试。返回 `{ok, attempts, detail}`。

    `fetch` 可注入（测试用），默认懒加载 `data.sources.us_kline_router.fetch_kline`——
    那是**多源统一入口**（探针 → 新浪/东财选源 → 未就绪时等发布，参数
    `config/data/fetch.yaml::us_kline`），不再是单源直连。
    `guard=False` 只给**注入了假 fetch 的自检**用（不联网、不写库）：生产调用方一律不传，
    保持「美股盘中不抓日线」的硬约束（2026-11-09 用户规则）。
    **注意**：`fetch_kline` 对单票失败是「记 fail 报告 + 返回 0」，不代表数据真的更新了；
    真正的「有没有新数据」由 `stale_trade_days()` 判定。

    **增量口径（2026-11-10 改）**：不再硬编码 `refresh=True`，改由
    `us_kline.is_covered` 判「末行 >= 美股最近已收盘交易日」——落后才重抓、追平就整批跳过。
    此前那条「必须传 refresh=True」的结论（2026-11-06）成立的前提是 `is_covered` 只看首行；
    2026-11-09 补了末行判断、2026-11-10 又把「应有末行」从 `今天-2` 改成精确的
    `latest_closed_day("us")`，所以增量现在才真正成立。
    收益（实测 2026-11-10 生产）：数据已最新时同一轮从 **1104s → 0s**；
    真要更新一天时仍需抓全池（新浪只能整段拉全历史）。
    强制全量仍可用 `config/data/fetch.yaml::us_kline.force_refresh=1`（排查口径问题时）。

    **复权因子前置（2026-11-10 新增）**：抓 hfq 之前先跑 `_refresh_adj()` 补富途
    `get_rehab`（不消耗历史 K 线额度，增量只处理缺文件的票）。此前该步只存在于
    `data/refresh.py` 的 us 链路，财报线不走它，导致池内 1070/1500 只缺因子、hfq 必然失败。

    ⚠️ **生产调用带 `wait_ready_flag=True`**（2026-11-10 加）：定时器在美东 16:00 收盘那一刻起跑，
    源往往还没发布当日 bar（实测 05:00:45 落盘末行仍是上一交易日）；统一入口会先轮询等发布
    （截止 `ready_deadline`，缺省北京 08:00）再抓，避免每天白抓一次旧数据。
    """
    from data.store._data_lock import DataLockBusy

    # 收盘守卫（2026-11-09）：美股盘中不抓日线（口径 config/data/session.yaml）
    if guard:
        from data.freshness import session as session_guard

        session_guard.guard(("us",), reason="earnings daily --refresh（美股日线增量）")

    injected = fetch is not None
    if fetch is None:
        from data.sources import us_kline_router as _uk   # 跨源选源门面（2026-11-12 改名）

        fetch = _uk.fetch_kline

    # ① 复权因子先补（hfq 的必需输入；注入的假 fetch 场景不联网）
    adj_note = "" if injected else _refresh_adj(adj)
    if adj_note:
        print(f"[daily-data] {adj_note}", flush=True)

    force = _force_refresh()
    last = ""
    result = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            # 注入的假 fetch 不认 wait_ready_flag（测试不联网、不等待）
            kwargs = {} if injected else {"wait_ready_flag": True}
            # `refresh` 缺省 False：靠 `is_covered` 的「末行 >= 最近已收盘日」判断增量，
            # 数据已最新时整批跳过（实测同一天重复跑 1104s → 0s）。
            fetch_result = fetch(what="raw,hfq", refresh=force, **kwargs)
            # 2026-11-12：取数入口统一返回 `FetchResult`（`data.sources.fetch_contract`）；
            # 注入的假 fetch 在测试里仍可能返回 int，两种都吃。
            from data.sources.fetch_contract import FetchResult

            if isinstance(fetch_result, FetchResult):
                ok, why = fetch_result.exit_code == 0, fetch_result.describe()
            else:
                ok, why = fetch_result == 0, f"rc={fetch_result}"
            result = {"ok": ok, "attempts": attempt,
                      "detail": f"fetch_kline(refresh={force}) {why}",
                      "adj": adj_note}
            break
        except DataLockBusy as e:                  # 别的抓数任务占着锁
            last = f"取数锁被占用（第 {attempt}/{retries} 次）：{e}"
            print(f"[daily-data] ⚠️ {last}", flush=True)
            if attempt < retries:
                time.sleep(max(0, int(wait)))
        except SystemExit as e:                    # what 参数非法等硬错误
            return {"ok": False, "attempts": attempt, "detail": f"fetch_kline 退出：{e}"}

    if result is None:
        result = {"ok": False, "attempts": retries, "detail": last or "抓取失败"}
    if injected:
        return result                             # 测试注入的假 fetch：不碰真实分片

    # 2026-11-09：抓完按票 → 归并进 us_daily 分片（读侧已是分片，不归并会永远读到旧日期）
    # ⚠️ 2026-11-10 修：这段原先写在 for 循环**之后**，而循环成功时是 `return` 出去的
    #    （早返回），于是「按票文件已更新到 20261109、分片仍停在 20261106」→ 信号天天 stale。
    #    实测：2026-11-10 09:15 补数后 `raw/AAPL.parquet` 末行 20261109，而
    #    `wide_meta.read_field_index("us","raw_close").last_day` 仍是 20261106。
    try:
        from data.sources.us_shard import sync_us_shards

        shard = sync_us_shards(lookback=10, verbose=False)
        tables = getattr(shard, "detail", {}).get("tables", shard)
        print(f"[et-data] 美股分片归并：{tables}", flush=True)
    except Exception as e:                      # noqa: BLE001
        print(f"[et-data] ⚠️ 美股分片同步失败（{e}）：本次信号可能判 stale", flush=True)
        result["detail"] += f"；⚠️ 分片同步失败（{type(e).__name__}: {e}）"
        result["ok"] = False

    return result


# --------------------------------------------------------------------------- #
# 三、加载行情（hfq 优先，缺失列回落 raw）
# --------------------------------------------------------------------------- #
def _col_ok(api_frame: pd.DataFrame, code: str) -> bool:
    """该票在面板里是否有可用收盘（末行有限且 > 0）。"""
    if code not in api_frame.columns:
        return False
    value = api_frame[code].iloc[-1]
    return bool(np.isfinite(value) and value > 0)


def load_market_with_fallback(codes: Any, start: str, end: str, *,
                              load: Any=None) -> dict:
    """加载 hfq 面板；整列不可用的票用 raw（不复权）兜底。

    返回 `{panels, raw_panels, trade_days, events, sources, unavailable, warnings}`：
    · `panels` 已是「hfq 优先 + raw 兜底」的混合面板（**逐票同源**）；
    · `sources[code] ∈ {"hfq","raw"}`；
    · `unavailable` 是两边都没有的票（上层必须显式告警）；
    · 可用票数为 0 → 抛 `common.error.market.PoolEmptyNoQuotes`。
    """
    load = load or D.load_market
    fields = D.PRICE_FIELDS

    md = load("us", codes, start, end, fields=fields, verbose=False, basis="hfq")
    panels, trade_days, events = md["panels"], md["trade_days"], md["events"]

    # 第二次加载必须显式要**不复权**（basis="raw"）：2026-11-12 前两次调用参数完全相同，
    # 兜底永远拿不到 `raw_close`，缺复权因子的票会被误判成「无数据」（见 data.load_panels）。
    raw_panels = None
    try:
        raw_panels = load("us", codes, start, end, fields=fields,
                          verbose=False, basis="raw")["panels"]
    except Exception as e:                          # noqa: BLE001
        print(f"[daily-data] ⚠️ raw 面板加载失败（降级源不可用）：{e}", flush=True)

    close_hfq = panels["close"]
    sources, unavailable, warnings = {}, [], []
    n_ok = 0
    for code_text in codes:
        if _col_ok(close_hfq, code_text):
            sources[code_text] = SRC_HFQ
            n_ok += 1
            continue
        if raw_panels is not None and _col_ok(raw_panels["close"], code_text):
            # 整列换成 raw（不复权）：逐票同源，MA50/浮盈仍在同一量级
            for field_name in fields:
                if field_name in panels and field_name in raw_panels:
                    panels[field_name] = panels[field_name].copy()
                    panels[field_name].loc[:, code_text] = raw_panels[field_name][code_text].to_numpy()
            sources[code_text] = SRC_RAW
            warnings.append(f"{code_text} 缺复权因子 → 用不复权 raw 兜底")
            n_ok += 1
            continue
        unavailable.append(code_text)

    if n_ok == 0:
        raise PoolEmptyNoQuotes(f"整池 {len(codes)} 只都拿不到行情（hfq 与 raw 均缺）")

    if unavailable:
        warnings.append(f"{len(unavailable)} 只两边都无行情，已排除：{', '.join(unavailable[:10])}"
                        + ("…" if len(unavailable) > 10 else ""))
    n_raw = sum(1 for value in sources.values() if value == SRC_RAW)
    if n_raw:
        warnings.insert(0, f"{n_raw} 只走不复权降级源（前复权口径不可用），"
                           f"除权日附近 MA50 / 浮盈可能失真")

    return {"panels": panels, "raw_panels": raw_panels, "trade_days": trade_days,
            "events": events, "sources": sources, "unavailable": unavailable,
            "warnings": warnings}


# --------------------------------------------------------------------------- #
# 四、陈旧判定
# --------------------------------------------------------------------------- #
def stale_trade_days(last_day: Any, *, today: str | None = None) -> int:
    """最新交易日距今天差几个工作日（0 = 最新；不区分节假日，用于「发不发」的粗判）。"""
    today = today or _dt.datetime.now().strftime("%Y%m%d")
    try:
        return max(0, len(pd.bdate_range(str(last_day), str(today))) - 1)
    except Exception:                               # noqa: BLE001
        return 0


__all__ = ["ADJ_DIR", "RAW_DIR", "LOCK_RETRIES", "LOCK_WAIT", "OPEND_WAIT",
           "SRC_HFQ", "SRC_RAW",
           "ensure_futuopend", "refresh_kline", "load_market_with_fallback",
           "stale_trade_days"]
