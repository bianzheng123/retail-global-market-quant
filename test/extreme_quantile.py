#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""极端分位胜率矩阵：宏观因子在「分位 top/bottom」时的后验胜率（研究入口，只读）。

    python test/extreme_quantile.py                        # 9 指数 × 9 因子 × 2 lookback × 10%/20% × 20/60 日
    python test/extreme_quantile.py --indices smallFreeCapLiq,zz2000 --predict-days 20
    python test/extreme_quantile.py --out /tmp/extreme.csv

**只读**：不写 `result/`、不写 `data/`、不改任何正式产物。统计真身是
`timings/s3_single_filter/extreme.py::extreme_quantile_stats`（纯函数），本文件只做
「装配指数 → 算分位 → 逐口径统计 → 打印 / 落 CSV」的编排。

口径三条（详见 extreme.py 模块 docstring）：
1. 胜率必须与**同指数全样本基准胜率**并列（`excess_win_rate`）；
2. 未来收益按 `forward_days` 抽稀，避免重叠样本把事件数与置信区间算虚；
3. 分位来自滚动分位 `rolling_pct`（右端含当日），不用全样本分位（前视）。
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.store import paths as data_config  # noqa: E402
from benchmark import registry  # noqa: E402
from benchmark.index import IndexContext  # noqa: E402
from timings import factors as F  # noqa: E402
from timings.s1_candidates.candidate_pool import expand_pool  # noqa: E402
from timings.s2_preprocess.timing_context import TimingContext  # noqa: E402
from timings.s2_preprocess.asset_series import load_target  # noqa: E402
from timings.s2_preprocess.matrix import score_matrix  # noqa: E402
from timings.s3_single_filter import evaluate as ev  # noqa: E402
from timings.s3_single_filter.extreme import extreme_quantile_stats, summarize_rows  # noqa: E402
from common.util.io import load_json, read_panel_str  # noqa: E402

DEFAULT_INDICES = ("hs300,zz500,zz1000,zz2000,smallFreeCapLiq,smallCap500,"
                   "smallFreeCapLiqEtf,smallCapEtf,smallCap500Etf")
DEFAULT_OUT = "/tmp/extreme_quantile.csv"


def _parse_list(text: str, cast=str) -> list:
    return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="test/extreme_quantile.py", description="极端分位胜率矩阵（只读研究入口）")
    ap.add_argument("--indices", default=DEFAULT_INDICES,
                    help=f"逗号分隔的指数 key（缺省 {DEFAULT_INDICES}）")
    ap.add_argument("--factors", default="",
                    help="逗号分隔的宏观因子名（缺省 = 全部 9 个 macro 因子）")
    ap.add_argument("--lookbacks", default="20,60", help="因子 lookback 网格（缺省 20,60）")
    ap.add_argument("--pcts", default="0.10,0.20", help="尾部比例（缺省 0.10,0.20）")
    ap.add_argument("--predict-days", default="20,60", help="未来收益窗口（缺省 20,60）")
    ap.add_argument("--norm-window", type=int, default=252, help="滚动分位窗口（缺省 252）")
    ap.add_argument("--start", default="20100101", help="起始交易日（缺省 20100101）")
    ap.add_argument("--end", default=None,
                    help="截止交易日（缺省 = 收益宽表末端；**不要**用系统日期——"
                         "交易日历可能已含今日而行情未落盘，会 KeyError）")
    ap.add_argument("--min-events", type=int, default=10, help="事件数下限（缺省 10，仅标记不丢弃）")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"CSV 输出路径（缺省 {DEFAULT_OUT}）")
    return ap.parse_args(argv)


def _macro_pool(names, lookbacks, norm_window: int):
    """宏观因子池 → 候选实例（`expand_pool` 与择时主流程同一个展开器）。"""
    specs = F.by_category()["macro"]
    if names:
        keep = set(names)
        missing = [n for n in keep if n not in {s.name for s in specs}]
        if missing:
            raise SystemExit(f"[extreme] 未知宏观因子 {missing}；可选 {[s.name for s in specs]}")
        specs = [s for s in specs if s.name in keep]
    cfg = {"candidates": [{"factor": s.name, "factor_params": {"lookback": list(lookbacks)}}
                          for s in specs],
           "norm_window": int(norm_window)}
    return expand_pool(cfg)


def _load_targets(keys, start: str, end: str | None = None) -> dict:
    """一次读全市场收益宽表 → 逐指数装配 `TimingTarget`（与 `timings.data.load_target` 同源）。

    `end` 缺省取**收益宽表末端**（不是交易日历末端、更不是系统日期）：日历由
    `scripts/fetch.py calendar` 提前铺到年底，而行情只到昨天，用日历末端建池会
    `KeyError: '<明天>'`（2026-11-13 实际踩到）。
    """
    cal = [str(d) for d in load_json(data_config.TRADE_CAL, [])]
    if not cal:
        raise SystemExit(f"[extreme] 缺交易日历 {data_config.TRADE_CAL}")
    ret_panel = read_panel_str(data_config.RET_PANEL)
    if end in (None, ""):
        if ret_panel is None or not len(ret_panel):
            raise SystemExit(f"[extreme] 缺收益宽表 {data_config.RET_PANEL}，无法确定 end")
        end = str(ret_panel.index.max())
        src = "缺省：收益宽表末端"
    else:
        src = "参数 --end"
    days_all = [d for d in cal if str(start) <= d <= str(end)]
    print(f"[extreme] 样本区间 {days_all[0] if days_all else '—'}~{end}（end 来自 {src}）",
          flush=True)
    out = {}
    for key in keys:
        idx = registry.get(key)
        if idx is None:
            print(f"[extreme] ⚠️ 跳过未知指数 {key!r}")
            continue
        try:
            target = load_target(SimpleNamespace(index=key, start=str(start), end=str(end)))
        except SystemExit as e:
            print(f"[extreme] ⚠️ 跳过 {key}：{str(e).splitlines()[0]}")
            continue
        out[key] = target
        print(f"[extreme] {key:<16} {target.label}：{len(target.days)} 日 "
              f"{target.days[0]}~{target.days[-1]}", flush=True)
    if not out:
        raise SystemExit("[extreme] 没有任何可用指数")
    return out


def main(argv=None) -> int:
    args = _parse_args(argv)
    keys = _parse_list(args.indices)
    lookbacks = _parse_list(args.lookbacks, int)
    pcts = _parse_list(args.pcts, float)
    fwd_days = _parse_list(args.predict_days, int)
    names = _parse_list(args.factors)

    insts = _macro_pool(names, lookbacks, args.norm_window)
    print(f"[extreme] 因子实例 {len(insts)} 个（宏观 {len(F.by_category()['macro'])} 类 × "
          f"lookback {lookbacks}，分位窗口 {args.norm_window}）", flush=True)
    print(f"[extreme] 口径：pct {pcts} × forward_days {fwd_days}，side top/bottom", flush=True)

    targets = _load_targets(keys, args.start, args.end)

    rows = []
    for key, target in targets.items():
        ctx = TimingContext(target.days, bench_frames=target.frames, nav=target.nav,
                            bench_key=target.key, valuation=target.valuation,
                            breadth_path=target.breadth_path)
        q = score_matrix(insts, ctx)
        for h in fwd_days:
            fwd = ev.forward_return(target.close, h)
            for inst in insts:
                res = extreme_quantile_stats(q[inst.label], fwd, pct=0.10, side="both",
                                             forward_days=h, min_events=int(args.min_events))
                for p in pcts:
                    if float(p) == 0.10:
                        stats = res
                    else:
                        stats = extreme_quantile_stats(
                            q[inst.label], fwd, pct=float(p), side="both",
                            forward_days=h, min_events=int(args.min_events))
                    for sd in ("top", "bottom"):
                        rows.append({
                            "指数": key, "forward_days": h, "factor": inst.factor,
                            "lookback": inst.params["lookback"],
                            "norm_window": int(args.norm_window),
                            "pct": float(p), **stats[sd],
                        })
        print(f"[extreme] {key} 完成（{len(insts)} 实例 × {len(pcts)} pct × {len(fwd_days)} h）",
              flush=True)

    df = summarize_rows(rows)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        df.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"\n[extreme] 明细 {len(df)} 行 → {args.out}")

    # ---- 控制台：每个 (pct, forward_days) 一张「因子 × 指数」的 excess_win_rate 表 ----
    for p in pcts:
        for h in fwd_days:
            d = df[(df["pct"] == float(p)) & (df["forward_days"] == h) & (df["side"] == "top")]
            if d.empty:
                continue
            d = d.copy()
            d["变量"] = [f"{f.replace('macro_', '')}.{lb}"
                         for f, lb in zip(d["factor"], d["lookback"])]
            piv = d.pivot_table(index="变量", columns="指数", values="excess_win_rate")
            print("\n" + "=" * 120)
            print(f"top {int(p * 100)}% 事件的**超额胜率**（做多方向；未来 {h} 日，"
                  f"基准 = 同指数全样本上涨占比）")
            print("=" * 120)
            print(piv.reindex(columns=[k for k in targets if k in piv.columns]
                              ).round(3).to_string())

    # ---- 最强 / 最弱的 12 个「极端分位信号」（|excess_win_rate| 排序） ----
    d = df.dropna(subset=["excess_win_rate"]).copy()
    if len(d):
        d["abs_ex"] = d["excess_win_rate"].abs()
        d["变量"] = [f"{f.replace('macro_', '')}.{lb}" for f, lb in zip(d["factor"], d["lookback"])]
        top = d.sort_values("abs_ex", ascending=False).head(12)
        print("\n" + "=" * 120)
        print("|超额胜率| 最强的 12 个（含方向、事件数、赔率；`insufficient=True` 的事件数不足，不宜下结论）")
        print("=" * 120)
        print(top[["指数", "变量", "pct", "forward_days", "side", "n_events", "win_rate",
                   "base_win_rate", "excess_win_rate", "payoff", "insufficient"]
                  ].round(3).to_string(index=False))
    print("\n[extreme] 完成（只读，未改动任何正式产物）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
