# -*- coding: utf-8 -*-
"""timings.s5_composite.pool_screen：**择时因子池的训练窗七步筛选 → 等权冻结**。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: timings/s5_composite/pool_screen.py

## 为什么需要它（2026-11-11）

`train.yaml` 的 `strategy_timings.items[i].params.factors` 是**手写因子清单**：写哪几个因子、
权重多少，全靠人挑。选股侧的 ②~⑤（`preprocess` → `single_filter` → `group_filter` →
`composite`）是「池 + 七步筛选」自动裁决，择时侧一直没有这套（`docs/01_运维/训练运行_配置与执行命令.md` §10.8
原话：「主配置没有『因子池 + 筛选』阶段」）。

本模块把预研链路（`timings.py` 的 s3/s4）那套七步漏斗搬进交付链路：**只加一条分支**，
不新增阶段、不改 WFO 折框架。写法：

```yaml
strategy:
  timings:
    - enabled: true
      signal: composite
      params:
        screen: {candidates: [set:all], norm_window: 252}   # ← 因子池（阈值在 config/timings/gates.yaml）
        norm_window: 252
        weight_scheme: equal                                # screen 只允许 equal / fixed
        buckets: [{lt: 0.05, pos: 0.70}, {pos: 1.0}]
        default_pos: 1.0
```

`timing_position()` 看到 `params.screen` 就调本模块：训练窗内筛因子 → 把入选因子**冻结**成
`params.factors`（等权）→ 再走原来的 `CompositeTiming`（分位 → 合成 → 分档 → 唯一 shift(1)）。
线上 `predict.yaml` 只存冻结后的 `factors`，**不复筛**（线上没有训练窗，复筛即前视）。

## 七步漏斗（判据真身 `config/timings/gates.yaml`，本模块不写任何门槛数字）

```
候选池（config/timings/sets.yaml 的 set:all / 内联清单）
  → 可用性过滤（按择时对象的量价列 / 市场级数据源，drop 掉算不出来的）
  → ①IC → ②稳定性 → ③分层单调 → ④换手        （timings.s3_single_filter.screening）
  → ⑤共线 → ⑥增量正交 → ⑦折外确认             （timings.s4_group_filter.group_filtering）
  → 入选集合 → params.factors（等权 1.0，靠 weighted_mean 归一）
```

## 防前视（硬契约）

* 筛选**只看训练窗**：`learn_span` 由调用方给（WFO 折内 = `fold.train`；s6 车道 =
  `train_eff_range`），没给就 `SystemExit`——**绝不退回「全区间筛」**；
* 训练窗尾部再截 `max(执行周期, 各因子 predict_days)` 天（`fold_fit_days`），保证「未来收益」
  不跨进测试窗（`stats.evaluate` 内部还会按各因子 predict_days 再截一次自己的尾部）；
* 分位矩阵是**点-in-time 滚动分位**（右端含当日、不含未来），全轴一次算完、折内只 `reindex`；
* 仓位序列的唯一 `shift(1)` 仍在 `timings.s5_composite.signals.positions_from_value`。

## 空入选（显式退化，不放宽门槛）

某折训练窗一个因子都没过门槛 → 返回 `frozen=None`，调用方让该档**不生效（满仓）**，
并在日志与 `timing_screen*.csv` 里写明。**不会**自动放宽门槛，也不会静默换成别的档。
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from timings.config import params as _gate_params
from timings.s1_candidates.candidate_pool import expand_pool
from timings.s2_preprocess.timing_context import TimingContext, valuation_path
from timings.s2_preprocess.asset_series import usable_factors
from timings.s2_preprocess.matrix import score_matrix
from timings.s3_single_filter import evaluate as _ev
from timings.s3_single_filter import screening as s3_stage
from timings.s3_single_filter import stats as screen_stats
from timings.s4_group_filter import group_filtering as s4_stage

#: `params.screen` 允许的键（因子池本身 + 分位窗口；阈值一律在 `config/timings/gates.yaml`）
SCREEN_KEYS = ("candidates", "norm_window")


def fold_fit_days(train_days: Any, instances: Any, rebalance_days: int) -> Tuple[List[str], int]:
    """折内**实际可用**的训练日（尾部截掉未来收益会跨窗的那段），返回 `(days, fit_h)`。

    `fit_h = max(执行周期, 各因子 predict_days)`：折内筛选要同时满足「方案评估用执行周期」
    和「筛选用因子各自的预测期」，所以取最大者截一次。截断只在这里做一次
    （`stats.evaluate` 内部还会按因子 predict_days 再截自己的尾部）。

    真身在本模块（2026-11-11 自 `timings/s6_backtest/scan.py` 上提）：预研链路与交付链路
    现在共用同一处截断规则，避免「两处各写一份、只改一处」。
    """
    fit_h = max([int(rebalance_days)]
                + [int(getattr(i, "predict_days", rebalance_days)) for i in (instances or [])])
    keep = max(len(train_days) - fit_h, 1)
    return list(train_days[:keep]), fit_h


def _bench_view(bench: str, bench_frames: Any) -> SimpleNamespace:
    """择时对象的「可用性视图」（`usable_factors` 只读这四个属性）。

    为什么不 construct `TimingTarget`：交付链路手上只有 `frames` + 择时基准 key，没有指数
    成分/估值装配结果；`usable_factors` 也只需要市场、可用列、宽度文件与估值文件是否存在。
    """
    from data.store import paths as _dc

    bench_index = None
    try:
        from benchmark import get as _get_index
        bench_index = _get_index(bench)
    except Exception:                          # 未注册的基准：按无市场信息处理
        bench_index = None
    return SimpleNamespace(
        market=str(getattr(bench_index, "market", "") or ""),
        available_cols=tuple(str(column_name) for column_name in getattr(bench_frames, "columns", ())),
        has_breadth=os.path.exists(_dc.BREADTH_DAILY),
        has_valuation=os.path.exists(valuation_path(str(bench))),
    )


def _parse_screen_cfg(params: Mapping, where: str = "params.screen") -> dict:
    """校验 `params.screen` 并返回规范化配置（`candidates` 必填、`norm_window` 对齐）。"""
    screen_cfg = params.get("screen")
    if not isinstance(screen_cfg, Mapping):
        raise SystemExit(
            f"[timings] {where} 必须是映射 {{candidates, norm_window}}，收到 {type(screen_cfg).__name__}")
    extra = [k for k in screen_cfg if k not in SCREEN_KEYS]
    if extra:
        raise SystemExit(
            f"[timings] {where} 出现未知键 {extra}；只允许 {list(SCREEN_KEYS)}"
            "（七步门槛真身 config/timings/gates.yaml，不写在这里）")
    cands = screen_cfg.get("candidates")
    if not isinstance(cands, (list, tuple)) or not cands:
        raise SystemExit(
            f"[timings] {where}.candidates 必须是非空列表，例如 [set:all]（引用 "
            "`config/timings/sets.yaml` 的因子库）或 [{factor: vol, factor_params: {window: 20}}]")
    nw = params.get("norm_window")
    if nw is None:
        raise SystemExit(
            "[timings] `params.screen` 需要同时写 `params.norm_window`（合成侧的滚动分位窗口）："
            "筛选用的分位窗口必须与执行时一致，否则筛出来的因子在求值时换了尺子")
    pool_nw = screen_cfg.get("norm_window")
    if pool_nw is not None and int(pool_nw) != int(nw):
        raise SystemExit(
            f"[timings] {where}.norm_window={pool_nw} 与 params.norm_window={nw} 不一致："
            "筛选与合成必须用同一个分位窗口（要么删掉 screen.norm_window 让它跟随，要么改成同值）")
    return {"candidates": list(cands), "norm_window": int(nw)}


def _drop_unusable(instances: Sequence, view: SimpleNamespace) -> Tuple[List, List[str]]:
    """按择时对象的数据可得性过滤候选（`usable_factors` 是唯一判据）。

    只 drop「这个对象根本算不出来」的因子（如 smallFreeCapLiq 只有 close → 依赖 high/low 的
    `range_pos` / `atr` / `boll_width`）。**不是**放宽筛选门槛——它们进不了七步漏斗，
    因为分子/分母都不存在。日志里逐个点名，产物里也留一份（`dropped`）。
    """
    ok = set(usable_factors(view))
    keep = [i for i in instances if i.factor in ok]
    dropped = sorted({i.factor for i in instances if i.factor not in ok})
    return keep, dropped


def _forward_by_h(close: pd.Series, heights: Iterable[int]) -> Dict[int, pd.Series]:
    """`{h: 未来 h 日收益}`（`evaluate.forward_return` 是全项目唯一「看未来」的地方）。"""
    return {int(h): _ev.forward_return(close, int(h)) for h in sorted({int(item) for item in heights})}


def freeze_composite(params: Mapping, trade_days: Any, bench_frames: Any, bench_nav: Any, bench: str,
                     learn_span: Any, *, matrix_cache: Optional[dict] = None,
                     screen_out: Optional[dict] = None) -> Any:
    """训练窗内七步筛选 → 冻结 `params`（`factors` 等权 + `weight_scheme=equal`）。

    返回 `(frozen_params, frame)`：

    * `frozen_params` = 原 `params` 去掉 `screen`、补上入选因子清单（等权 1.0）；
      **一个都没入选时返回 `None`**（调用方让该档不生效，不静默换档）；
    * `frame` = 七步漏斗明细（每候选一行的判定列 + `passed`），供落盘与报告用。

    `screen_out`（可选，就地写入）：`frozen_params` / `factors` / `frame` / `dropped` /
    `n_pool` / `fit_range` / `learn_span` / `empty`——调用方拿去写 CSV 与日志。

    `matrix_cache`（可选）：进程级 `{bench: {实例 key: 分位序列}}`。同一进程里回测各折与交付链路
    各建一份仓位缓存，筛选会各跑一遍；有了它 46 个因子的全轴分位只算一次。
    """
    pool = _parse_screen_cfg(params)
    if params.get("factors"):
        raise SystemExit(
            "[timings] `params.screen`（因子池+七步筛选）与 `params.factors`（手写清单）互斥：\n"
            "  · 要筛选 → 删掉 factors，只写 screen；\n"
            "  · 要固定清单 → 删掉 screen，把因子与权重写死在 factors")
    scheme = str(params.get("weight_scheme") or "equal").strip().lower()
    if scheme not in ("equal", "fixed"):
        raise SystemExit(
            f"[timings] `params.screen` 的 weight_scheme 只能是 equal / fixed（当前 {scheme!r}）：\n"
            "  筛选只负责「选哪些因子」，权重一律等权；要学 max_icir 请走预研链路 "
            "`python timings.py --config <timings.yaml>`")

    # 训练窗必须先给：任何数据装配（尤其分位矩阵）都不该在「没有训练窗」时白算一遍，
    # 更不能让人误以为「没给就全区间筛」——那是前视，没有兜底开关。
    if learn_span is None:
        raise SystemExit(
            "[timings] `params.screen`（因子池 + 七步筛选）必须绑定**训练窗**：\n"
            "  当前调用没给 learn_span（一次性切分 / 无 fold）。\n"
            "  修法：用 wfo 折（`validation.fold_stride_months` 派生的折）逐折训练窗筛、测试窗只评估；\n"
            "  或者先跑一次定稿，把入选因子写死成 `params.factors`（线上不复筛）。\n"
            "  ⚠️ 不允许用全区间筛 = 前视，这条没有兜底开关。")
    tds = [str(day_text) for day_text in trade_days]
    if not tds:
        raise SystemExit("[timings] 择时筛选缺交易日序列（trade_days 为空）")
    lo, hi = str(learn_span[0]), str(learn_span[1])
    learn_days = [day_text for day_text in tds if lo <= day_text <= hi]
    if not learn_days:
        raise SystemExit(
            f"[timings] 训练窗 {lo}~{hi} 与择时交易日无交集（trade_days {tds[0]}~{tds[-1]}）；"
            "检查 validation.split 的折几何")

    view = _bench_view(bench, bench_frames)
    instances = expand_pool(pool, where="params.screen",
                           market=(view.market or None))

    instances, dropped = _drop_unusable(instances, view)
    if dropped:
        print(f"[timings] 择时因子池：{len(dropped)} 个因子在 {bench} 上算不出来（缺量价列/数据源），"
              f"已剔除：{dropped}", flush=True)
    if not instances:
        raise SystemExit(
            f"[timings] 择时因子池在 {bench} 上没有任何可用因子（只有 {list(view.available_cols)}）：\n"
            "  自建指数（smallFreeCapLiq / smallcap / *_etf）只有 close；要跑量价类因子请换官方宽基"
            "（hs300 / zz500 / zz1000 / zz2000）")

    # 市场级数据源守卫（宽度/拥挤度/基差/信用/估值）：缺文件或覆盖不足 → 当场失败，
    # 不然后面的全 NaN 会静默落 default_pos，把「没数据」写成「信号无效」。
    from timings.s5_composite import variants as _variants
    _variants.guard_data_needs(
        {"factors": [{"factor": i.factor} for i in instances]}, bench_frames, bench,
        where="params.screen.candidates")

    gates = _gate_params.load_gates()
    rebalance_days = int(gates["common"]["rebalance_days"])

    ctx = TimingContext(tds, bench_frames=bench_frames, nav=bench_nav, bench_key=bench)
    cache = None if matrix_cache is None else matrix_cache.setdefault(str(bench), {})
    matrix = score_matrix(instances, ctx, cache=cache)

    fit_days, fit_h = fold_fit_days(learn_days, instances, rebalance_days)
    close = pd.Series(bench_frames["close"], dtype="float64").reindex(pd.Index(tds))
    heights = {int(i.predict_days) for i in instances} | {rebalance_days}
    fwd_by_h = _forward_by_h(close, heights)
    sub_matrix = matrix.reindex(pd.Index(fit_days))
    sub_fwd = {h: series_value.reindex(pd.Index(fit_days)) for h, series_value in fwd_by_h.items()}
    fwd_of = screen_stats.fwd_by_label(instances, sub_fwd)

    frame, s3ctx = s3_stage.apply_single_filter(
        screen_stats.evaluate(sub_matrix, fwd_of, fit_days, instances=instances),
        sub_matrix, fwd_of, fit_days, gates)
    frame = s4_stage.apply_group_filter(frame, s3ctx, sub_matrix, fwd_of, fit_days, gates)
    frame = frame.assign(训练窗起点=lo, 训练窗终点=hi,
                         折内实际用至=(fit_days[-1] if fit_days else ""),
                         尾部截断日=fit_h)

    selected = sorted(str(item) for item in frame.loc[frame["passed"].fillna(False), "实例"]) \
        if "passed" in frame.columns else []
    print(f"[timings] 择时筛选（{bench}）：训练窗 {lo}~{hi} "
          f"（折内实际用 {len(fit_days)} 日，尾部截 {fit_h} 日，候选 {len(instances)} 个）"
          f"→ {s4_stage.describe_funnel(frame)}", flush=True)

    frozen = None
    if selected:
        by_label = {str(i.label): i for i in instances}
        frozen = {k: value for k, value in dict(params).items() if k != "screen"}
        frozen["factors"] = [{"factor": by_label[k].factor,
                              "factor_params": dict(by_label[k].params),
                              "weight": 1.0} for k in selected]
        frozen["weight_scheme"] = "equal"
        print(f"[timings] 择时筛选入选 {len(selected)} 个因子（等权）：{', '.join(selected)}",
              flush=True)
    else:
        print(f"[timings] ⚠️ 择时筛选：训练窗 {lo}~{hi} 没有任何因子通过七步门槛 → "
              f"该折该档**不生效（满仓）**；不放宽门槛、不换档", flush=True)

    if screen_out is not None:
        screen_out.clear()
        screen_out.update({
            "frozen_params": frozen,
            "factors": selected,
            "frame": frame,
            "dropped": dropped,
            "n_pool": len(instances),
            "learn_span": (lo, hi),
            "fit_range": ((fit_days[0], fit_days[-1]) if fit_days else ("", "")),
            "cut_days": fit_h,
            "empty": not selected,
        })
    return frozen, frame


__all__ = ["SCREEN_KEYS", "fold_fit_days", "freeze_composite"]
