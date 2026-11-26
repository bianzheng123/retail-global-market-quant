# -*- coding: utf-8 -*-
"""美股日线多源选源（`data/sources/us_kline_router.py` + `akshare/us_kline.py`）自检 — **不联网、不写库**。

覆盖：
  1. 东财 secid 前缀映射（`exchange` → `105/106/107`，首选项在前、其余作兜底）；
  2. 东财列解析：缺列必须报错（不静默返回空），正常 DataFrame → 新浪同形行 `{d,o,h,l,c,v,a}`；
  3. `pick_source`：主源已就绪 → 用主源；主源落后、备源就绪 → 切备源；都未就绪 → 退回主源；
  4. `wait_ready`：等一轮就绪即返回；到 deadline 就停（不无限等）；
  5. `_parse_hhmm`：合法/非法；
  6. `is_covered` 认新键 `first_date`（换源后不再只认 `sina_first_date`），且末行新鲜度仍生效；
  7. `fetch_kline(source="em")` 把 `rows_fetcher` / `source` / `pause` 正确传给落盘器（用替身拦截）。

跑法：`python test/data/test_us_kline_source.py`（`python test/run_all.py` 也会收）。
"""
import datetime as _dt
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

import pandas as pd  # noqa: E402

from data.sources import us_kline_router as U  # noqa: E402
from data.sources.akshare import us_kline as EM  # noqa: E402
from data.sources.sina import us_kline as S  # noqa: E402
from common.util.io import save_json  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


# --------------------------------------------------------------------------- #
# 一、secid 映射
# --------------------------------------------------------------------------- #
def case_secid():
    print("[1] 东财 secid 前缀")
    cand = EM.secid_candidates("AAPL")
    _check("首选项带 105（NASDAQ）", cand[0] == "105.AAPL", cand)
    _check("候选覆盖三个前缀", [c.split(".")[0] for c in cand] == ["105", "106", "107"], cand)
    _check("小写代码自动大写", EM.secid_candidates("aapl")[0] == "105.AAPL")
    # 无 exchange 元数据的票：仍给出三前缀候选，不会崩
    _check("未知代码也能给候选", len(EM.secid_candidates("ZZZZ")) == 3)


# --------------------------------------------------------------------------- #
# 二、东财列解析
# --------------------------------------------------------------------------- #
def case_rows():
    print("[2] 东财 DataFrame → 新浪同形行")
    df = pd.DataFrame({
        "日期": ["2026-11-06", "2026-11-09"],
        "开盘": [338.73, 344.995], "最高": [345.79, 352.33],
        "最低": [338.30, 344.78], "收盘": [342.37, 350.69],
        "成交量": [44703806, 48753052], "成交额": [1.53e10, 1.71e10],
    })
    rows = EM._rows_from_df(df)
    _check("行数一致", len(rows) == 2)
    _check("字段同形", set(rows[0]) == {"d", "o", "h", "l", "c", "v", "a"}, rows[0])
    _check("末行收盘 = 350.69", abs(float(rows[-1]["c"]) - 350.69) < 1e-9, rows[-1])
    _check("末行日期 = 2026-11-09", rows[-1]["d"] == "2026-11-09", rows[-1])

    try:
        EM._rows_from_df(df.drop(columns=["成交额"]))
    except RuntimeError as e:
        _check("缺列报错且列出实际列", "成交额" in str(e) and "实际列" in str(e), str(e))
    else:
        _check("缺列必须报错", False)


# --------------------------------------------------------------------------- #
# 三、选源
# --------------------------------------------------------------------------- #
def _fake_probe(mapping):
    return lambda sources, code: {s: mapping.get(s, "") for s in sources}


def case_pick():
    print("[3] pick_source")
    U.probe = _fake_probe({"sina": "20261109", "em": "20261109"})
    src, got = U.pick_source("20261109")
    _check("两源都就绪 → 主源 sina", src == "sina", src)

    U.probe = _fake_probe({"sina": "20261106", "em": "20261109"})
    src, got = U.pick_source("20261109")
    _check("主源落后 → 切 em", src == "em", (src, got))

    U.probe = _fake_probe({"sina": "20261106", "em": "20261106"})
    src, got = U.pick_source("20261109")
    _check("都未就绪 → 退回主源（下游判 stale）", src == "sina", (src, got))

    src, got = U.pick_source("")
    _check("expected 为空 → 不判新鲜度，直接用主源", src == "sina", src)


def case_wait():
    print("[4] wait_ready")
    calls = {"n": 0}

    def probe_slow(sources, code):
        calls["n"] += 1
        # 第一轮：都没 20261109；第二轮起：em 有了
        return {s: ("20261109" if (s == "em" and calls["n"] > 1) else "20261106") for s in sources}

    U.probe = probe_slow
    now = _dt.datetime(2026, 11, 10, 5, 0, tzinfo=_dt.timezone(_dt.timedelta(hours=8)))
    src, got = U.wait_ready("20261109", deadline="09:00", poll_sec=1, now_fn=lambda: now)
    _check("等一轮后切到 em", src == "em" and calls["n"] == 2, (src, calls))

    # deadline 已过 → 只探一次就返回（不睡）
    calls["n"] = 0

    def probe_none(sources, code):
        calls["n"] += 1
        return {s: "20261106" for s in sources}

    U.probe = probe_none
    late = _dt.datetime(2026, 11, 10, 18, 0, tzinfo=_dt.timezone(_dt.timedelta(hours=8)))
    src, got = U.wait_ready("20261109", deadline="09:00", poll_sec=1, now_fn=lambda: late)
    _check("deadline 已过 → 只探一次", src == "sina" and calls["n"] == 1, (src, calls))
    _check("_parse_hhmm 合法", U._parse_hhmm("09:00") == (9, 0))
    try:
        U._parse_hhmm("9点")
    except SystemExit:
        _check("_parse_hhmm 非法直接报错", True)
    else:
        _check("_parse_hhmm 非法直接报错", False)


# --------------------------------------------------------------------------- #
# 四、落盘判据（first_date 兼容）
# --------------------------------------------------------------------------- #
def case_is_covered():
    print("[5] is_covered 认 first_date")
    from datetime import date, timedelta

    today = date.today()
    recent = (today - timedelta(days=1)).strftime("%Y%m%d")
    old = (today - timedelta(days=30)).strftime("%Y%m%d")
    rec = {"trade_date": ["20100104", recent], "close": [1.0, 2.0]}
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "AAPL.parquet")
        save_json(rec, fp, meta={"first_date": "20100104", "source": "em"})
        _check("新键 first_date + 末行新鲜 → 已覆盖", S.is_covered(fp) is True)

        fp2 = os.path.join(td, "OLD.parquet")
        rec2 = {"trade_date": ["20100104", old], "close": [1.0, 2.0]}
        save_json(rec2, fp2, meta={"first_date": "20100104", "source": "em"})
        # 末行 30 天前，但文件 mtime 是今天 → 视为「今天已抓过、源还没新数据」
        _check("末行旧但今天抓过 → 仍判已覆盖（每天只抓一次）", S.is_covered(fp2) is True)


# --------------------------------------------------------------------------- #
# 五、入口把参数正确传给落盘器
# --------------------------------------------------------------------------- #
def case_delegate():
    print("[6] fetch_kline(source='em') 委派参数")
    seen = {}

    def fake_sina_fetch(**kw):
        seen.update(kw)
        return 0

    orig = S.fetch_kline
    S.fetch_kline = fake_sina_fetch
    try:
        rc = U.fetch_kline(codes="AAPL", what="raw", refresh=True, source="em")
        _check("返回 0", rc == 0)
        _check("rows_fetcher 已注入东财实现",
               getattr(seen.get("rows_fetcher"), "__module__", "") == "data.sources.akshare.us_kline",
               seen.get("rows_fetcher"))
        _check("source=em 传给落盘器", seen.get("source") == "em", seen.get("source"))
        _check("pause 用 em_pause_sec", abs(float(seen.get("pause")) - 0.3) < 1e-9, seen.get("pause"))

        seen.clear()
        U.fetch_kline(codes="AAPL", what="raw", source="sina")
        _check("source=sina 时不注入 rows_fetcher", seen.get("rows_fetcher") is None, seen)
    finally:
        S.fetch_kline = orig


def main():
    case_secid()
    case_rows()
    case_pick()
    case_wait()
    case_is_covered()
    case_delegate()
    print("\n全部通过（不联网、不写库）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
