# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md（因子面板巡检小节）

因子面板**质量巡检**：双口径缺失率 + 缺失成因分解 + 尾部健康 + 数据新鲜度 + 财务覆盖缺口。
纯只读、离线（`--repair` 除外），被 `scripts/smoke.py` 第 20 项调用。

**判定 vs 信息（2026-11-13 用户决议）**：只有「尾部整行为空」是**判定项**（`--strict` 会红），
判据真身在 `factors/panels/health.py`（最后健康日 < 应到日）。数据新鲜度、财务覆盖率、
历史整年空全部降级为**报告信息**——它们分别是运维状态与历史事实，不是代码缺陷，
也不该用比例阈值去猜（原 `config/.../panels.yaml` 整份删除）。

## 为什么需要它（2026-11-07 用户提问「数据质量这么差，能不能换个好点的数据源」）

用户手里有一张缺失率表（smallFreeCapLiq 池 × 每月最后交易日 × 池内成分），显示 `f_bp` 2026 年缺失
**10.57%**、`f_f_score` 11.69%。逐层拆开后结论与「数据源」无关：

  ① `f_bp` 的 10.57% 里 334/349 落在**同一天**（20261029），而那天池内 334 只**全部**缺失
     —— 因子面板在行情/估值落盘前构建，尾部 4 个交易日被写成整行 NaN，此后面板的
     「日期区间已覆盖」判定让它永久冻结（根因与修法见 `factors/panels/health.py`）；
  ② 剩下的 1% 级缺失是**负净资产**（`pb<=0` 被 `valuation.SIGN_RULE` 置 None），属真实信息；
  ③ `f_f_score` 的缺失里有一部分是「压根没有财务文件」——采集清单用的是**静态**历史池并集
     （`meta/union_codes`），新上市/池外活跃股不在内。

这三条**没有任何一条能靠换数据源解决**。本脚本把上述判断变成可复现命令，避免下次再用
「手工拼一张表」的方式下结论（也无法复核口径）。

## 两个口径（对应不同问题，不能混用）

| 口径 | 定义 | 回答什么问题 |
|---|---|---|
| `pool`（默认） | smallFreeCapLiq 指数成分 × **每月最后交易日** × 池内股票 | 「选股池里能用到的因子值缺多少」（用户表口径） |
| `market` | 全市场 × 当日有 K 线的股票 × 抽样交易日 | 「因子实现本身在大盘上缺多少」（区分口径置空 vs 真缺数） |

## 缺失成因分解（每格只归一类，按优先级）

| 类别 | 判据 | 该怎么办 |
|---|---|---|
| `tail_blank` | 该因子该日**整行为空** | 跑 `--repair`（尾部重算），或先补数据再重建 |
| `no_bar` | 该股当日没有 K 线（停牌/未上市/已退市） | 池口径问题，不是数据缺陷 |
| `no_fin` | 因子依赖财报，但该股**没有财务文件** | 补采集清单（`fetch.py fundamental`） |
| `window` | 上市不足该因子的 `lookback` 个交易日 | 因子定义使然，只能等或改窗口 |
| `other` | 其余（负净资产、财报缺字段、停牌前后跳变等） | 逐例看，通常是真实信息 |

## 用法

```bash
python scripts/check_factor_panels.py                  # 7 个核心因子 × pool 口径（秒级）
python scripts/check_factor_panels.py --all            # 全部注册因子（约 2~4 分钟）
python scripts/check_factor_panels.py --scope market   # 全市场有 bar 口径（抽样交易日）
python scripts/check_factor_panels.py --strict         # 有尾部整行空 → 退出码 1（smoke 用）
python scripts/check_factor_panels.py --repair         # 只读之外唯一的写动作：修尾部空行
                                                       # 受检集合 = 全部注册面板（与 smoke 第 20 项同集合）
                                                       # 目标日轴截到宽表实际末端（见 `repair_axis`）
python scripts/check_factor_panels.py --json           # 机器可读摘要
```

产物：`log/data/reports/factor_panel_health.csv`（逐因子 × 年 × 口径一行）。
"""
import argparse
import glob
import json
import os
import sys
import time

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.store import paths as config  # noqa: E402
from equity_selection.multifactor.config import presets  # noqa: E402
from equity_selection.multifactor.factor_library import LIBRARY as catalog  # noqa: E402
from equity_selection.multifactor.factors.panels import health  # noqa: E402
from common.util.io import load_json  # noqa: E402

#: 默认体检的 7 个核心因子（= 用户那张表的行；覆盖市值/换手/波动/价值/成长/质量/行为）
CORE_FACTORS = ("small_cap_total_mv", "low_turnover", "down_vol_20", "bp", "np_yoy",
                "piotroski_f_score", "holder_chg")

#: 需要财报文件的数据依赖（`factors/declarations/*` 的 `inputs` 里出现即为财务类）
FIN_INPUTS = {"fina_indicator", "income", "balancesheet", "cashflow"}

OUT_CSV = os.path.join(config.LOG_REPORTS, "factor_panel_health.csv")


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _excel(v):
    """None -> ''，便于 CSV 阅读（不改变 stdout 的数字）。"""
    return "" if v is None else v


# --------------------------------------------------------------------------- #
# 一、面板读取（只读需要的列，避免 66MB × 260 全表加载）
# --------------------------------------------------------------------------- #
def read_panel_cols(path, codes):
    """读因子面板，只保留 `codes` 这些列（列裁剪后转 DataFrame，index=str）。"""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    idx = health.index_col(pf)
    have = set(pf.schema_arrow.names)
    cols = [str(c) for c in codes if str(c) in have]
    if idx is not None:
        cols = cols + [idx]
    if not cols:
        return pd.DataFrame()
    df = pf.read(columns=cols).to_pandas()
    # pyarrow 会按 pandas 元数据自动把索引列还原成 index，故只在它仍是普通列时才手动 set_index
    if idx is not None and idx in df.columns:
        df[idx] = df[idx].astype(str)
        df = df.set_index(idx)
    df.index = df.index.astype(str)
    return df


def pool_samples(days_all):
    """smallFreeCapLiq 池口径采样：`{YYYYMMDD: [ts_code,...]}`，每月最后一个采样日。"""
    path = os.path.join(config.META, "smallFreeCapLiq_pools.parquet")
    if not os.path.exists(path):
        raise SystemExit(f"[check-panels] 缺池文件 {path}（先跑 python scripts/fetch.py build --benchmark smallFreeCapLiq）")
    df = pd.read_parquet(path)
    df["__key__"] = df["__key__"].astype(str)
    out = {}
    for day, grp in df.groupby("__key__"):
        out[day] = sorted(str(c) for c in grp["__value__"].unique())
    # 每月的**最后一个**交易日（用户表格口径；`sorted` 后覆盖写即保留当月最后一天）
    months = {}
    for d in sorted(out):
        months[d[:6]] = d
    cal = set(str(x) for x in days_all)
    keep = [d for d in months.values() if d in cal]
    return {d: out[d] for d in keep}


def alive_and_first(panel):
    """`raw_close` 宽表 → (布尔存活矩阵, 每列首次存活的行号)。"""
    alive = panel.notna()
    first = np.argmax(alive.to_numpy(), axis=0)
    return alive, pd.Series(first, index=panel.columns)


# --------------------------------------------------------------------------- #
# 二、缺失率 + 成因分解
# --------------------------------------------------------------------------- #
def _tail_blank_days(df, k=0):
    """该面板里**整行为空**的交易日集合（k=0 表示扫全表，>0 只看尾部 k 行）。"""
    sub = df if not k else df.tail(int(k))
    nn = sub.notna().sum(axis=1)
    return set(nn[nn == 0].index.astype(str))


def survey_one(fid, samples, alive, first_idx, day_pos, fin_files):
    """单因子在给定采样日上的缺失率与成因分解 → list[dict]（每采样日一行）。"""
    path = presets.factor_path(fid)
    if not os.path.exists(path):
        return []
    all_codes = sorted({c for v in samples.values() for c in v})
    df = read_panel_cols(path, all_codes)
    if df.empty:
        return []
    meta = catalog.meta(fid)
    lookback = int(getattr(meta, "lookback", 0) or 0)
    fin_dep = bool(FIN_INPUTS & set(meta.inputs or ()))
    blank = _tail_blank_days(df)

    rows = []
    for day, codes in samples.items():
        if day not in df.index:
            rows.append({"factor": fid, "day": day, "n": len(codes), "miss": len(codes),
                         "rate": 1.0, "tail_blank": 0, "no_bar": len(codes),
                         "no_fin": 0, "window": 0, "other": 0})
            continue
        row = df.loc[day]
        miss_codes = [c for c in codes if c not in row.index or _num(row.get(c)) is None]
        # 整行空判定优先：此时所有列都缺，逐股归因没有意义
        # 判据是布尔（该行一个非空都没有），不是比例门槛（2026-11-13 删除
        # `tail_min_nonnull_ratio`：比例既会误杀停牌多的日子，也会漏掉「哨兵列有值、
        # 其余全空」；事故形态本身就是整行 0 值）
        row_blank = int(row.notna().sum()) == 0 or day in blank
        cnt = {"tail_blank": 0, "no_bar": 0, "no_fin": 0, "window": 0, "other": 0}
        if row_blank:
            cnt["tail_blank"] = len(miss_codes)
        else:
            p = day_pos.get(day, -1)
            for c in miss_codes:
                is_alive = (bool(alive.at[day, c])
                            if (day in alive.index and c in alive.columns) else False)
                if not is_alive:
                    cnt["no_bar"] += 1
                elif fin_dep and c not in fin_files:
                    cnt["no_fin"] += 1
                elif p >= 0 and p - int(first_idx.get(c, 0)) < lookback:
                    cnt["window"] += 1
                else:
                    cnt["other"] += 1
        rows.append({"factor": fid, "day": day, "n": len(codes), "miss": len(miss_codes),
                     "rate": (len(miss_codes) / len(codes)) if codes else 0.0, **cnt})
    return rows


def aggregate(rows, by="year"):
    """按年（或按因子）汇总缺失率。"""
    if not rows:
        return []
    out = []
    df = pd.DataFrame(rows)
    if by == "year":
        df["_key"] = df["day"].str[:4]
        groups = df.groupby(["factor", "_key"])     # 逐年 × 逐因子（不能只按年，会只剩一个因子）
    else:
        df["_key"] = df["factor"]
        groups = df.groupby("_key")
    for k, grp in groups:
        n = int(grp["n"].sum())
        miss = int(grp["miss"].sum())
        label = str(k[1]) if isinstance(k, tuple) else str(k)   # 年份；按因子聚合时就是因子名
        out.append({"key": label, "factor": grp["factor"].iloc[0], "n": n, "miss": miss,
                    "rate": (miss / n) if n else 0.0,
                    **{c: int(grp[c].sum()) for c in
                       ("tail_blank", "no_bar", "no_fin", "window", "other")}})
    return out


# --------------------------------------------------------------------------- #
# 三、全局体检项
# --------------------------------------------------------------------------- #
def panel_health(fids):
    """尾部健康度：`[(fid, 路径, 是否需修, 原因)]`。

    判据真身在 `factors/panels/health.py::need_repair`：`最后健康日 < 应到日`，
    其中应到日 = `min(目标末端, 该因子最慢依赖源末端)`。不传目标末端（巡检口径），
    只判「是否落后于依赖源」。
    """
    out = []
    for fid in fids:
        p = presets.factor_path(fid)
        if not os.path.exists(p):
            continue
        bad, why = health.need_repair(fid, p)
        out.append({"factor": fid, "path": p, "needs_repair": bad, "reason": why,
                    "freshness_gap": health.freshness_gap(fid, p)})
    return out


def history_blank(fids):
    """**历史整行空画像**（只报告，不判定）：按年统计每个面板「整行空」的日数。

    为什么单列一项：`panel_health` 只看尾部，查不出历史性空洞。
    实测（235 个面板 × 202 个池内采样日）：`f_rd_to_assets` 在 2010–2015 每年 12 个
    采样日整行空（74/202）、`f_f_score` 在 2010–2017 常年空。

    2026-11-13 用户决议：这些早期空洞多属「数据当年不存在」（研发费用 2018 年才强制披露），
    无法回填、也没有动作可做，所以**不再判定**（原 `history_recent_years` /
    `history_blank_year_max` 两个阈值已删除），只把全历史画像打出来。
    """
    out = []
    for fid in fids:
        p = presets.factor_path(fid)
        if not os.path.exists(p):
            continue
        prof = health.blank_year_profile(p)
        if prof:
            out.append({"factor": fid, "path": p, "years": prof})
    return out


def _print_history(rows):
    print("\n=== 历史整行空画像（按自然年；**只报告，不判定**）===")
    if not rows:
        print("（无面板）")
        return
    info = [r for r in rows if any(y["blank_days"] == y["days"] for y in r["years"])]
    for r in info:
        full = [str(y["year"]) for y in r["years"] if y["blank_days"] == y["days"]]
        print(f"  · {r['factor']:<20} 整年空年份：{'、'.join(full)}")
    print(f"  {len(info)}/{len(rows)} 个因子曾出现整年空（早期数据缺失属历史事实，"
          f"不做判定；如怀疑是新出现的空洞，用 --all 看逐年明细）")


def expected_trade_day(today=None):
    """按**系统日期**推算「此刻应该已经有的最后一个交易日」（节假日未剔除）。

    为什么不用交易日历当目标（2026-11-08 实测教训）：`data/meta/trade_cal.parquet`
    自己也会停更——实测停在 20261029，于是巡检把「整条 A 股链路停更 9 天」报成
    「行情滞后 0 天」。用日历当尺子去量日历覆盖的数据，等于自己骗自己。
    这里只回退周末（节假日不剔除），宁可保守显示「可能滞后」，也不显示虚假的健康。
    """
    import datetime as _dt
    d = today or _dt.date.today()
    if isinstance(d, str):
        d = _dt.datetime.strptime(d, "%Y%m%d").date()
    while d.weekday() >= 5:                 # 5=周六 6=周日
        d -= _dt.timedelta(days=1)
    return d.strftime("%Y%m%d")


def _workdays_between(lo, hi):
    """`(lo, hi]` 之间的工作日数（节假日未剔除，用于日历落后时的粗估）。"""
    import datetime as _dt
    a = _dt.datetime.strptime(str(lo), "%Y%m%d").date()
    b = _dt.datetime.strptime(str(hi), "%Y%m%d").date()
    n = 0
    while a < b:
        a += _dt.timedelta(days=1)
        if a.weekday() < 5:
            n += 1
    return n


def data_freshness(days):
    """**多源末端对比**：行情 / 估值 / 沪深300 指数 / 财务各自停在哪一天。

    为什么必须分开看（2026-11-07 实测教训）：只查行情会漏掉「个股到 1029、
    沪深300 只到 1023、财务公告到 1031」这种**多源不同步**——`f_beta_252d` /
    `f_sty_idio_vol_60` 尾部 4 天空的真正原因就是指数数据落后，而不是面板构建时序。
    只看单一末端会把它误判成「面板冻结」，修错方向。

    目标日（2026-11-08 改）：**按系统日期推算**，不再用 `days[-1]`（交易日历末端）。
    日历自身停更时，用日历当天花板会让所有滞后都算成 0 天。
    """
    from data.store import wide_store, wide_meta
    meta = wide_meta.read_market_meta("cn").get("tables") or {}
    cal_last = str(days[-1]) if days else ""
    target = expected_trade_day()
    if cal_last and cal_last > target:      # 日历比系统日期还新（补跑历史/时区差）
        target = cal_last
    cal_stale = bool(cal_last and cal_last < target)

    def _lag(last):
        if not last or not days:
            return None
        if last >= target:
            return 0
        n = sum(1 for d in days if last < d <= target)
        if cal_stale and last <= cal_last:
            # 日历覆盖不到 target 右侧，超出部分按工作日粗估（标在输出里，不混进精确计数）
            n += _workdays_between(cal_last, target)
        return n

    out = {"target": target, "sources": {}}
    for label, key in (("行情 raw_close", "raw_close"), ("估值 pb", "pb"),
                       ("估值 total_mv", "mv_total_mv")):
        last = str((meta.get(key) or {}).get("last_day") or "")
        out["sources"][label] = {"last_day": last, "lag_days": _lag(last)}
    try:
        from equity_selection.multifactor.factors.runtime.index_close import load_index_close
        s = load_index_close()
        last = str(s.index.max()) if s is not None and len(s) else ""
    except Exception:                       # noqa: BLE001 — 指数缺失不阻断巡检
        last = ""
    out["sources"]["沪深300指数"] = {"last_day": last, "lag_days": _lag(last)}

    # 财务：抽样 120 只取最大公告日（全量扫 4900 份约 1 分钟，抽样足够判断时效）
    fin_dir = config.FIN_DATA_DIR
    last_ann, n_samp = "", 0
    if os.path.isdir(fin_dir):
        names = sorted(n for n in os.listdir(fin_dir) if n.endswith(".parquet"))
        step = max(1, len(names) // 120)
        for n in names[::step][:120]:
            try:
                # 财务文件是 `common.util.io` 编码的 parquet（dict_record，四表为四段），
                # 不能直接 `pd.read_parquet`（读出来是列式 DataFrame，`rec.get('fina')` 为 None）
                rec = load_json(os.path.join(fin_dir, n), None)
            except Exception:               # noqa: BLE001
                continue
            for tbl in ("fina", "income"):
                rows = rec.get(tbl) if hasattr(rec, "get") else None
                if rows is None:
                    continue
                try:
                    ann = max((str(r.get("ann_date") or "") for r in rows), default="")
                except TypeError:
                    ann = ""
                if ann > last_ann:
                    last_ann = ann
            n_samp += 1
    out["sources"][f"财务公告日(抽样{n_samp}只)"] = {
        "last_day": last_ann, "lag_days": _lag(last_ann)}
    out["last_day"] = out["sources"]["行情 raw_close"]["last_day"]
    out["lag_days"] = out["sources"]["行情 raw_close"]["lag_days"]
    out["calendar_last_day"] = cal_last
    out["calendar_stale"] = cal_stale
    return out


def financial_coverage(days, alive):
    """活跃股票（当日有 K 线）中「没有财务文件」的比例与样例。"""
    fin_dir = config.FIN_DATA_DIR
    have = {n[:-8] for n in os.listdir(fin_dir) if n.endswith(".parquet")} \
        if os.path.isdir(fin_dir) else set()
    day = days[-1] if days else ""
    if not day or day not in alive.index:
        return {"day": day, "active": 0, "missing": 0, "ratio": None, "samples": []}
    codes = [str(c) for c in alive.columns[alive.loc[day].to_numpy()]]
    miss = [c for c in codes if c not in have]
    return {"day": day, "active": len(codes), "missing": len(miss),
            "ratio": (len(codes) - len(miss)) / len(codes) if codes else None,
            "samples": sorted(miss)[:10]}


def repair_axis(days):
    """`--repair` 的目标日轴：截到宽表**实际末端**（`wide_meta.market_last_day("cn")`）。

    为什么不能直接用交易日历末端（2026-11-25 实测）：日历含「今天」（实测 20261125），
    而当天收盘数据要晚上才落盘（宽表末端 20261124）。`repair_tail` 第一步是
    `panel_builder._check_freshness`（目标末日 ≤ 宽表末端，**0 容忍**），于是
    `--repair` 在盘前/盘中必然 `SystemExit`，把「今天还没抓数」误当成要修的目标日。

    截断口径与增量刷新 `updater._universe_and_days` 一致（两处都按宽表末端定日轴）；
    0 容忍的闸门本身不动——它拦的是「把没有数据的未来日写成整行空」。
    读不到宽表末端时**退回原日轴**（保持硬失败语义，不静默跳过校验）。
    """
    days = [str(trade_date) for trade_date in (days or [])]
    try:
        from data.store import wide_meta
        last = str(wide_meta.market_last_day("cn") or "")
    except Exception:                       # noqa: BLE001 — 元数据不可读 → 维持旧行为
        return days
    if not last:
        return days
    picked = [trade_date for trade_date in days if trade_date <= last]
    return picked or days


# --------------------------------------------------------------------------- #
# 四、主流程
# --------------------------------------------------------------------------- #
def fscore_parts_report(codes):
    """Piotroski F-Score 的 **9 项数据可得性分解**（只读财务文件，不构建因子上下文）。

    为什么单列一项（2026-11-07）：`f_f_score` 要求 9 项全齐才出分，池内缺失 11.7%。
    但「缺失」有三种完全不同的成因，处理方式相反：
      · `no_file`：连财务文件都没有 → 采集清单问题（补抓即可）；
      · `miss:<字段>`：有文件但某张表缺列 → 源端或字段清单问题（要换源/加字段）；
      · `need>=2q`：只有 1 期财报 → 上市太新，差分算不出来（换源也补不了）。
    不分开就只能看见一个「11.7%」，没法判断该不该换数据源。
    """
    from common.util.io import load_json
    rows = []
    for code in codes:
        p = os.path.join(config.FIN_DATA_DIR, f"{code}.parquet")
        if not os.path.exists(p):
            rows.append({"code": code, "reason": "no_file"})
            continue
        rec = load_json(p, {}) or {}
        fina = [r for r in (rec.get("fina") or []) if isinstance(r, dict)]
        bal = [r for r in (rec.get("balance") or []) if isinstance(r, dict)]
        last_f = max(fina, key=lambda r: str(r.get("end_date") or ""), default={})
        last_b = max(bal, key=lambda r: str(r.get("end_date") or ""), default={})
        miss = [f"fina.{f}" for f in ("roa", "grossprofit_margin", "assets_turn")
                if last_f.get(f) is None]
        miss += [f"balance.{f}" for f in ("total_cur_assets", "total_cur_liab", "total_share")
                 if last_b.get(f) is None]
        if len(fina) < 2:
            miss.append("need>=2期(差分)")
        rows.append({"code": code, "reason": "|".join(miss) if miss else "ok"})
    return rows


def _print_fscore(rows, title):
    print(f"\n=== {title} ===")
    if not rows:
        print("（无数据）")
        return
    from collections import Counter
    cnt = Counter(r["reason"] for r in rows)
    total = len(rows)
    for reason, n in cnt.most_common():
        print(f"  {reason:<48}{n:>6}  {n / total:>7.2%}")
    bad = [r["code"] for r in rows if r["reason"] != "ok"]
    print(f"  合计 {total} 只，可分项齐备 {total - len(bad)} 只；缺口样例 {bad[:6]}")


def _print_table(rows, title):
    print(f"\n=== {title} ===")
    if not rows:
        print("（无数据）")
        return
    head = ["因子", "年/键", "样本", "缺失", "缺失率", "尾部空", "无K线", "无财报", "窗口不足", "其它"]
    print("{:<16}{:<8}{:>8}{:>8}{:>9}{:>8}{:>8}{:>8}{:>10}{:>7}".format(*head))
    for r in rows:
        print("{:<16}{:<8}{:>8d}{:>8d}{:>8.2f}%{:>8d}{:>8d}{:>8d}{:>10d}{:>7d}".format(
            r["factor"], r["key"], r["n"], r["miss"], r["rate"] * 100,
            r["tail_blank"], r["no_bar"], r["no_fin"], r["window"], r["other"]))


def run(scope, fids, market_step):
    trade_cal = [str(d) for d in load_json(config.TRADE_CAL, [])]
    from data.store import wide_store
    close = wide_store.load("raw_close")
    if close is None:
        raise SystemExit("[check-panels] 缺 raw_close 宽表：先跑 "
                         "python scripts/fetch.py fetch-data --task kline")
    close.index = close.index.astype(str)
    close.columns = close.columns.astype(str)
    alive, first_idx = alive_and_first(close)
    day_pos = {d: i for i, d in enumerate(close.index)}

    if scope == "pool":
        samples = pool_samples(trade_cal)
    else:
        days = [d for d in close.index if d in set(trade_cal)][::max(1, int(market_step))]
        samples = {d: [str(c) for c in close.columns[alive.loc[d].to_numpy()]] for d in days}

    fin_files = {n[:-8] for n in os.listdir(config.FIN_DATA_DIR)
                 if n.endswith(".parquet")} if os.path.isdir(config.FIN_DATA_DIR) else set()

    done = [d for d in samples]
    print(f"[check-panels] 口径 {scope}：{len(done)} 个采样日"
          f"（{done[0]}~{done[-1]}），{len(fids)} 个因子", flush=True)
    t0 = time.time()
    rows = []
    for i, fid in enumerate(fids, 1):
        rows += survey_one(fid, samples, alive, first_idx, day_pos, fin_files)
        if i % 10 == 0:
            print(f"  [survey] {i}/{len(fids)}（{time.time() - t0:.0f}s）", flush=True)
    return rows, alive, trade_cal


def main():
    ap = argparse.ArgumentParser(description="因子面板质量巡检（缺失率 + 成因分解 + 尾部健康）")
    ap.add_argument("--scope", choices=("pool", "market"), default="pool")
    ap.add_argument("--all", action="store_true", help="全部注册因子（默认 7 个核心因子）")
    ap.add_argument("--factors", default="", help="逗号分隔的因子 id（覆盖默认集合）")
    ap.add_argument("--market-step", type=int, default=20, help="market 口径的抽样步长（交易日）")
    ap.add_argument("--strict", action="store_true",
                    help="有面板尾部整行为空 → 退出码 1（其余项只报告，不判定）")
    ap.add_argument("--repair", action="store_true", help="修复尾部整行为空的面板（唯一写动作）")
    ap.add_argument("--panels-only", action="store_true",
                    help="只做尾部健康 + 新鲜度（扫全部注册因子，约 10 秒；smoke 用）")
    ap.add_argument("--fscore-parts", action="store_true",
                    help="额外输出 Piotroski 9 项的数据可得性分解（无文件 / 缺字段 / 期数不足）")
    ap.add_argument("--json", action="store_true", help="输出机器可读摘要")
    args = ap.parse_args()

    if args.factors:
        fids = [s.strip() for s in args.factors.split(",") if s.strip()]
    elif args.all or args.panels_only:
        fids = list(catalog.ids())
    else:
        fids = [f for f in CORE_FACTORS if catalog.kind_of(f)]
        if not fids:
            fids = list(CORE_FACTORS)

    unknown = [f for f in fids if catalog.kind_of(f) is None]
    if unknown:
        raise SystemExit(f"[check-panels] 未知因子 id：{unknown}（见 factors/declarations）")

    if args.panels_only:
        rows, alive = [], None
        trade_cal = [str(d) for d in load_json(config.TRADE_CAL, [])]
        per_year = per_factor = []
    else:
        rows, alive, trade_cal = run(args.scope, fids, args.market_step)
        per_year = aggregate(rows, by="year")
        per_factor = aggregate(rows, by="factor")
        if not args.json:
            _print_table(per_year, f"口径 {args.scope}：按年（池内成分 × 采样日）")
            _print_table(per_factor, f"口径 {args.scope}：按因子合计")

    # 尾部健康 / `--repair` 的受检集合 = **全部注册面板**（或 `--factors` 点名），与 smoke
    # 第 20 项（`--panels-only --strict`）判定同一集合。缺失率盘点仍按 `fids`（默认 7 个核心）。
    # 为什么必须分开（2026-11-25）：沿用 `fids` 时 `--repair` 只查 7 个核心因子，而报错信息
    # 让它修的面板（`beta_252d` / `idio_vol_60`）不在其中 → 命令跑完「已修复 0 个」，红还在。
    audit_fids = fids if args.factors else list(catalog.ids())
    health_rows = panel_health(audit_fids)
    bad = [r for r in health_rows if r["needs_repair"]]
    hist_rows = history_blank(fids)
    fresh = data_freshness(trade_cal) if trade_cal else {
        "target": "", "sources": {}, "last_day": "", "lag_days": None}
    fin = financial_coverage(trade_cal, alive) if alive is not None else {
        "day": "", "active": 0, "missing": 0, "ratio": None, "samples": []}

    if not args.json:
        print("\n=== 尾部健康（判据：面板行轴内有没有尾部整行为空）===")
        print(f"受检 {len(health_rows)} 个面板，需重算 {len(bad)} 个")
        for r in bad:
            print(f"  ✗ {r['factor']:<18}{r['reason']}  ({r['path']})")
        lag = [r for r in health_rows if r.get("freshness_gap")]
        if lag:
            print(f"  （仅信息，不判定）{len(lag)} 个面板落后于依赖源，等抓数/增量刷新：")
            for r in lag[:5]:
                print(f"    · {r['factor']:<18}{r['freshness_gap']}")
        _print_history(hist_rows)
        print(f"\n=== 数据新鲜度（应到交易日 {fresh['target']}，系统日期推算、节假日未剔除；**仅信息**）===")
        cal_tag = "  ⚠️ 已停更（滞后天数含工作日粗估）" if fresh.get("calendar_stale") else ""
        print(f"  交易日历末端            {fresh.get('calendar_last_day') or '（无）'}{cal_tag}")
        for name, v in fresh["sources"].items():
            lag = "未知" if v["lag_days"] is None else f"落后 {v['lag_days']} 天"
            print(f"  {name:<22}{v['last_day'] or '（无）':<12}{lag}")
        print(f"\n=== 财务覆盖（{fin['day']} 活跃股；**仅信息，不判定**）===")
        if fin["ratio"] is None:
            print("（无法判定）")
        else:
            print(f"有财报 {fin['active'] - fin['missing']}/{fin['active']} = "
                  f"{fin['ratio']:.2%}；缺口样例 {fin['samples'][:5]}"
                  f"（缺口主因是采集清单用静态 meta/union_codes，"
                  f"补数：python scripts/fetch.py fundamental）")

    fscore_rep = []
    if args.fscore_parts:
        cal = [str(d) for d in load_json(config.TRADE_CAL, [])]
        samples = pool_samples(cal)
        day = max(samples) if samples else ""
        if day:
            fscore_rep = fscore_parts_report(samples[day])
            if not args.json:
                _print_fscore(fscore_rep,
                              f"F-Score 分项可得性（smallFreeCapLiq 池 {day}，{len(samples[day])} 只）")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        if not args.json:
            print(f"\n逐采样日明细 -> {os.path.normpath(OUT_CSV)}")

    summary = {
        "scope": args.scope, "factors": fids,
        "per_year": per_year, "per_factor": per_factor,
        "panels_needing_repair": [{k: r[k] for k in ("factor", "path", "reason")} for r in bad],
        "history_blank": [{"factor": r["factor"], "years": r["years"]} for r in hist_rows],
        "freshness": fresh, "financial": fin, "csv": os.path.normpath(OUT_CSV),
        "fscore_parts": fscore_rep,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))

    if args.repair and bad:
        from equity_selection.multifactor.factors.panels import panel_builder as builder
        axis = repair_axis(trade_cal)
        print(f"\n[check-panels] 修复 {len(bad)} 个面板的尾部空行"
              f"（目标日轴 {axis[0]}~{axis[-1]}）...", flush=True)
        fixed = builder.repair_tail([r["factor"] for r in bad], axis)
        print(f"[check-panels] 已修复 {len(fixed)} 个", flush=True)
        summary["repaired"] = sorted(fixed)
        bad = [r for r in panel_health([r["factor"] for r in bad]) if r["needs_repair"]]

    if args.strict:
        # 唯一判定项：**尾部整行为空**（判据见 `health.need_repair`）。
        # 2026-11-13 起「历史整年空 / 数据滞后 / 财务覆盖率」全部降级为报告信息：
        # 前者是历史事实无法回填、后两者是「今天还没抓数」的运维状态，都不是代码缺陷
        # （smoke 的 `--panels-only` 是代码体检，不该因此变红）。
        errs = [f"{r['factor']} 尾部整行为空：{r['reason']}" for r in bad]
        if errs:
            for e in errs:
                print(f"✗ {e}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
