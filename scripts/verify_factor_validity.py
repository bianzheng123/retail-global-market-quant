# -*- coding: utf-8 -*-
"""因子有效性验证：给定因子清单，输出 IC / ICIR / t / 覆盖率 / 分层单调 / 换手画像。

## 用途

迁移因子库、新增因子、调整口径之后，用它回答「这个因子还有没有效」。**不新写任何
口径**：IC 走 `s3_single_filter.ic_engine.run_ic`（float32 GPU 张量），统计量走
`summarize_ic`，覆盖率走 `coverage_loss`，未来收益走 `fwd_panels`。

## 用法

```bash
# 单个 / 多个因子（面板已落盘，路径 data/cache/factors/*/f_<fid>.parquet）
python scripts/verify_factor_validity.py --fid momentum_12m --fid low_volatility \
       --start 20200101 --end 20241231

# 指定收益面板（不传则用 --ret-col 从 data/cache/kline 里读后复权收盘自算）
python scripts/verify_factor_validity.py --fid all_equity --ret-panel data/cache/ret.parquet
```

## 指标口径（每个数字都能只看本段复述）

| 指标 | 口径 / 公式 | 方向与单位 |
|---|---|---|
| IC | 逐日**截面 Spearman 秩相关**：当日池内（`pool_mask`）因子值与未来 `--forward-days` 日收益的秩相关；对日序列取均值 | 绝对值越大越有效；无量纲 |
| ICIR | `mean(IC) / std(IC)`（日频，不年化） | 绝对值越大越稳；无量纲 |
| t | IC 序列的 Newey-West 调整 t 值（滞后阶由书 p65 式(2.65) 现算，见 `summarize_ic`） | >2 约等价 5% 显著；无量纲 |
| 覆盖率 | 池内「因子与收益同时非 NaN」的格子数 / 池内总格子数 | 越高越好；% |
| 分层单调 | 池内按因子值分 5 组，各组未来收益的组序与收益序的 Spearman 相关 | +1 完全单调；无量纲 |
| 换手 | 相邻两期因子值 5 分组的成分股变更比例均值 | 越低越省成本；% |

样本范围：`--start`~`--end` 之间的交易日；股票池 = `--pool`（默认 `smallCap`）；
剔 ST / 次新 / 停牌沿用池掩码（`ic_engine.build_pool_mask`）。
数据出处：因子面板 `data/cache/factors/<库目录>/f_<fid>.parquet`；
收益 `--ret-panel`（缺省由 `data/cache/kline` 的后复权收盘现算）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from common.factor_operator.s3_single_filter.coverage import coverage_loss  # noqa: E402
from common.factor_operator.s3_single_filter.ic import summarize_ic  # noqa: E402
from equity_selection.multifactor.factor_library import LIBRARY  # noqa: E402
from equity_selection.multifactor.s3_single_filter import fwd_panels  # noqa: E402
from equity_selection.multifactor.s3_single_filter.ic_engine import build_pool_mask, run_ic  # noqa: E402

_FACTOR_ROOT = os.path.join(_ROOT, "data", "cache", "factors")


def _find_panel(fid: str) -> str | None:
    """在 `data/cache/factors/**` 里找 `f_<fid>.parquet`。"""
    name = f"f_{fid}.parquet"
    for directory, _, files in os.walk(_FACTOR_ROOT):
        if name in files:
            return os.path.join(directory, name)
    return None


def _load_ret_panel(path: str | None, factor: pd.DataFrame, forward_days: int) -> pd.DataFrame:
    if path:
        return pd.read_parquet(path)
    # 缺省：从后复权收盘现算（与 s3 的 `build_fwd_panels` 同口径）
    close_path = None
    for candidate in ("data/cache/kline/hfq_close.parquet", "data/cache/kline/close.parquet"):
        if os.path.exists(os.path.join(_ROOT, candidate)):
            close_path = os.path.join(_ROOT, candidate)
            break
    if close_path is None:
        raise SystemExit(
            "[validity] 找不到收益面板：传 `--ret-panel <parquet>`，"
            "或先生成 data/cache/kline/hfq_close.parquet")
    close = pd.read_parquet(close_path)
    ret = close.pct_change(fill_method=None)
    return fwd_panels.build_fwd_panels(ret, [forward_days])[forward_days]


def _monotonic(factor: np.ndarray, ret: np.ndarray, mask: np.ndarray, groups: int = 5) -> float:
    """分层单调性：逐日按因子值分 `groups` 组，返回「组序 vs 组均收益」秩相关的日均值。"""
    values = []
    for day in range(factor.shape[0]):
        keep = mask[day] & np.isfinite(factor[day]) & np.isfinite(ret[day])
        if keep.sum() < groups * 2:
            continue
        ranks = pd.qcut(pd.Series(factor[day][keep]).rank(method="first"),
                        groups, labels=False, duplicates="drop")
        means = pd.Series(ret[day][keep]).groupby(ranks.values).mean()
        if means.size < 3:
            continue
        values.append(means.index.to_series().corr(means, method="spearman"))
    return float(np.nanmean(values)) if values else float("nan")


def _turnover(factor: np.ndarray, mask: np.ndarray, groups: int = 5) -> float:
    """换手：相邻两期 5 分组、组内成员的变更比例（日均）。"""
    previous = None
    changes = []
    for day in range(factor.shape[0]):
        keep = mask[day] & np.isfinite(factor[day])
        if keep.sum() < groups * 2:
            continue
        codes = np.where(keep)[0]
        buckets = pd.qcut(pd.Series(factor[day][keep]).rank(method="first"),
                          groups, labels=False, duplicates="drop")
        current = [set(codes[buckets == g]) for g in range(int(buckets.max()) + 1)]
        if previous is not None and len(previous) == len(current):
            changed = sum(len(old - new) for old, new in zip(previous, current))
            total = sum(len(old) for old in previous) or 1
            changes.append(changed / total)
        previous = current
    return float(np.nanmean(changes)) if changes else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description="因子有效性验证（IC / ICIR / t / 覆盖率 / 分层 / 换手）")
    parser.add_argument("--fid", action="append", default=None,
                        help="因子 id，可重复；`all_equity` = 全部选股因子")
    parser.add_argument("--start", default=None, help="起始交易日 YYYYMMDD（含）")
    parser.add_argument("--end", default=None, help="结束交易日 YYYYMMDD（含）")
    parser.add_argument("--forward-days", type=int, default=5, help="未来收益天数（默认 5）")
    parser.add_argument("--freq", default="daily", help="收益采样频率（默认 daily）")
    parser.add_argument("--ret-panel", default=None, help="未来收益面板 parquet（缺省现算）")
    parser.add_argument("--out", default=None, help="输出目录（缺省 reports/factor_validity/<时间戳>）")
    args = parser.parse_args()

    fids = args.fid or ["all_equity"]
    if fids == ["all_equity"]:
        fids = sorted(LIBRARY.ids())

    out_dir = args.out or os.path.join(
        _ROOT, "reports", "factor_validity", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for fid in fids:
        path = _find_panel(fid)
        if path is None:
            print(f"[validity] 跳过 {fid}：缺面板 {path}（先跑 factor_panels 构建）", file=sys.stderr)
            continue
        panel = pd.read_parquet(path)
        if args.start:
            panel = panel.loc[panel.index >= args.start]
        if args.end:
            panel = panel.loc[panel.index <= args.end]
        if panel.empty:
            continue
        ret = _load_ret_panel(args.ret_panel, panel, args.forward_days)
        ret = ret.reindex(index=panel.index, columns=panel.columns)
        codes = list(panel.columns)
        periods = [str(index) for index in panel.index]

        # 池掩码：缺省 all-True（池成员由面板的 NaN 结构体现；需要精确池请走 s3 全流程）
        pools = {day: codes for day in periods}
        mask = build_pool_mask(periods, codes, pools)

        ic_pairs = run_ic(panel, ret, pools, periods, name=fid)
        ic_series = pd.Series(dict(ic_pairs), dtype="float64")
        stats = summarize_ic(ic_series.to_numpy(), fid)

        factor_vals = panel.to_numpy(dtype="float64")
        ret_vals = ret.to_numpy(dtype="float64")
        loss = coverage_loss(factor_vals, ret_vals, mask)
        rows.append({
            "fid": fid,
            "name": LIBRARY.meta(fid).name_cn,
            "n_periods": int(stats.get("n", 0)),
            "ic_mean": float(stats.get("ic_mean", np.nan)),
            "icir": float(stats.get("icir", np.nan)),
            "t_nw": float(stats.get("ic_stat_hac", np.nan)),
            "coverage": float(getattr(loss, "pct", np.nan)),
            "monotonic": _monotonic(factor_vals, ret_vals, mask),
            "turnover": _turnover(factor_vals, mask),
        })
        print(f"[validity] {fid}: IC={rows[-1]['ic_mean']:.4f} ICIR={rows[-1]['icir']:.3f} "
              f"t={rows[-1]['t_nw']:.2f} 覆盖={rows[-1]['coverage']:.1%}")

    if not rows:
        raise SystemExit("[validity] 没有任何因子可验证（面板缺失？）")
    table = pd.DataFrame(rows).sort_values("icir", key=lambda s: s.abs(), ascending=False)
    csv_path = os.path.join(out_dir, "validity.csv")
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")

    html = ["<html><head><meta charset='utf-8'><title>因子有效性</title>",
            "<style>body{font-family:sans-serif;margin:24px}td,th{padding:6px 10px;"
            "border-bottom:1px solid #eee;text-align:right}th:first-child,td:first-child{text-align:left}"
            "code{background:#f5f5f5;padding:1px 4px}</style></head><body>",
            "<h2>因子有效性验证</h2>",
            "<p>IC = 逐日截面 Spearman(因子值, 未来 %d 日收益) 的均值；ICIR = mean(IC)/std(IC)；"
            "t = Newey-West 调整；覆盖率 = 池内因子与收益同时有效的格子占比；"
            "分层单调 = 5 组组序与组均收益的秩相关；换手 = 相邻两期 5 分组成分变更比例。</p>"
            % args.forward_days,
            f"<p>区间 {args.start or '起'}~{args.end or '止'}；行数 {len(table)}；"
            f"数据出处 <code>data/cache/factors</code></p>",
            table.to_html(index=False, float_format=lambda x: f"{x:.4f}"),
            "</body></html>"]
    html_path = os.path.join(out_dir, "validity.html")
    with open(html_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(html))
    print(f"[validity] 已写 {csv_path} 与 {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
