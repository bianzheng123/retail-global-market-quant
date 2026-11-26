# -*- coding: utf-8 -*-
"""equity_selection.earnings_event.wfo：**择时参数的滚动样本外（WFO）选参**（库，无 CLI）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:equity_selection/earnings_event/wfo.py

## 为什么有它（2026-11-05 用户决议）

> 「就只是学习择时，并且买入时间应该限定为公司财报发出后的 20 天内」
> 「这个参数不应该是学习出来的吗？你应该通过调整学习的参数来重新训练这个模型」

策略本体（事件触发 / 财报后 20 个交易日内买入 / 趋势确认 / 止损 / 持仓数 / 成本）**完全不动**；
要学的是 `strategy_timings.items` 那一组择时参数。学习方式 = **滚动 WFO**：

    for 折年份 in 2012..2026:
        train = 前 5 个自然年      # 候选档逐档评估、按 strategy.select 选一档
        test  = 该年                # 训练窗选出的那一档 → 只评估，不反选
    OOS = 各折 test 段日收益拼接

## 2026-11-11：接入统一协调器（本文件不再自带折循环）

此前本模块自带一整套折循环（自己派生窗口、自己选档、自己拼样本外），与
`equity_selection/multifactor/tuning/*` 的 5 份实现互为第二套口径。现在改成只实现「三段行为」：

| 段 | 方法 | 做什么 |
|---|---|---|
| 训练 | `fit_train` | **不拟合**（择时参数不训练），只把训练段交给下一段 |
| 验证 | `select_valid` | `valid is None`（滚动折）→ 在**训练段**上逐档评估，按 `strategy.select` 选一档 |
| 测试 | `evaluate_test` | 选中档 + 同折「不择时」对照，各评估一次 |

划分在 `validation.tuning.split_plan`、折循环在 `validation.tuning.loop`、选优规则在
`validation.tuning.select.RankPolicy`（`rank_by` → `tie_break` → 平手优先不择时 → 再优先因子更少，
与旧 `select_variant` 逐位一致）。

## 产物（落 `config.out`，报告落其父目录 `doc/`）

    timing_wfo_scan.csv     逐折 × 逐档的训练窗指标（含是否被选中）
    timing_wfo_folds.csv    逐折：窗口 / 选中档 / 测试段指标 / 同折不择时对照
    timing_wfo_oos.csv      样本外拼接日收益与净值（选中档 vs 不择时）
    timing_selected.json    选优口径 + 逐折被选记录 + 定稿方案 + OOS 指标
    doc/报告_<title>.html   人读唯一口径（逐折表 + OOS 曲线 + 各档被选次数）
"""
import datetime as _dt
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from equity_selection.earnings_event import report as et_report
from equity_selection.earnings_event import event_run as et_run
from equity_selection.earnings_event import config_view as et_spec
from timings.s5_composite.variants import expand_timings
from common.util.io import ensure_dir
from validation.experiment_folder import resolve_run_paths  # noqa: E402
from validation.summary import RunSummary  # noqa: E402
from validation.experiment_folder import finish_run, open_run  # noqa: E402
from validation.tuning import RankPolicy, Segment, SegmentMethod, WfoContext, loop
from validation.tuning import pick as rank_pick
from validation.wfo.metrics import perf_window
from validation.wfo.protocol import FoldResult, FoldWindow
from validation.wfo.report import fold_metric_row
from validation.wfo.window_spec import fold_spec_of_axis

#: 训练窗/测试窗最少交易日（不足则该折标 `short` 并跳过，不硬跑出垃圾指标）
MIN_TRAIN_DAYS = 250
MIN_TEST_DAYS = 60

#: 曲线列名（`FoldResult.curves` 的键）
BEST_VID = "best"
NONE_VID = "none"


# --------------------------------------------------------------------------- #
# 一、网格 / 标签
# --------------------------------------------------------------------------- #
def expand_grid(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """`strategy_timings.items` → 候选档清单（≤ `spec.MAX_TIMING_VARIANTS`；超限开跑前报错）。"""
    raw = ((spec.get("strategy_timings") or {}).get("items") or [])
    variants = expand_timings(raw)
    cap = int(et_spec.MAX_TIMING_VARIANTS)
    if len(variants) > cap:
        raise SystemExit(
            f"[et-wfo] 择时网格展开后 {len(variants)} 档 > 上限 {cap}："
            "请减少 `strategy_timings` 的数组取值（WFO 逐折逐档跑，网格越大越慢）")
    for variant_item in variants:
        variant_item["n_factors"] = len(((variant_item.get("params") or {}).get("factors") or []))
    return variants


def label_of(variant: Any) -> str:
    """**可读**的方案标签（报表/CSV 用）：`ma_dev(50,100)+vol(20)@252|3档`。

    中立层 `variant_label` 只拼 `composite:equal-1f#7`（同参数个数会重名），
    在逐折表里根本看不出选了什么；这里把「因子 + 参数 + 分位窗口 + 分档」拼进去。
    """
    if not variant.get("enabled"):
        return "none（不择时）"
    params = variant.get("params") or {}
    parts = []
    for item in params.get("factors") or []:
        fp = dict((item or {}).get("factor_params") or {})
        arg = ",".join(str(fp[k]) for k in sorted(fp)) if fp else ""
        parts.append(f"{item.get('factor')}({arg})" if arg else str(item.get("factor")))
    buckets = params.get("buckets") or []
    nb = "3档" if len(buckets) > 2 else "2档"
    sig = params.get("sigmoid")
    tail = f"+sig{sig.get('k')}" if isinstance(sig, dict) and sig.get("k") else ""
    return f"{'+'.join(parts)}@{params.get('norm_window')}|{nb}{tail}"


def select_variant(train_rows: Sequence[dict], rule: Dict[str, Any]
                   ) -> Optional[dict]:
    """按 `strategy.select` 在**训练窗**指标里选最优档（保持旧函数名，内部走 `RankPolicy`）。

    `train_rows` = `[{label, perf, n_factors, enabled}]`。
    排序：`rank_by` 降序 → 各 `tie_break` 降序 → **平手优先「不择时」** → 再优先因子更少。
    任一口径缺值（None/NaN）视为最差。
    """
    policy = RankPolicy.from_select(rule, prefer_disabled=True, prefer_fewer_factors=True)
    picked = rank_pick(train_rows, policy, prefix="train")
    if picked is None:
        return None
    return {"label": picked.row.get("label"), "perf": picked.row.get("perf"),
            "enabled": bool(picked.row.get("enabled")),
            "n_factors": int(picked.row.get("n_factors") or 0)}


# --------------------------------------------------------------------------- #
# 二、三段行为实现
# --------------------------------------------------------------------------- #
class TimerMethod(SegmentMethod):
    """财报择时：训练段不拟合、验证段（滚动折 = 训练段末）选档、测试段只评估。"""

    name = "earnings-timings"

    def __init__(self, spec: dict, cfg_path: str, variants: List[dict], rule: dict) -> None:
        self.spec = spec
        self.cfg_path = cfg_path
        self.variants = variants
        self.rule = dict(rule or {})
        self._setup: Optional[dict] = None
        self._days: List[str] = []
        self._pos: Dict[str, Any] = {}
        self._metas: Dict[str, dict] = {}
        self._fold: Optional[FoldWindow] = None
        self._warmup = 0

    # ---- 三段自述 ----
    def behaviors(self) -> Any:
        from validation.tuning.method import SegmentBehavior
        return (
            SegmentBehavior("train", "fit_train", "不拟合（择时参数不训练），只登记训练段"),
            SegmentBehavior("valid", "select_valid",
                            "在训练段上逐档评估，按 strategy.select 选一档"),
            SegmentBehavior("test", "evaluate_test",
                            "选中档 + 同折「不择时」对照，各评估一次"),
        )

    # ---- 一次装配（含每档全轴仓位）----
    def _ensure(self) -> dict:
        if self._setup is not None:
            return self._setup
        setup = et_run.prepare_run(self.spec, self.cfg_path)
        self._days = [str(trade_date) for trade_date in setup["trade_days"]]
        # 每档全轴仓位只算一次（因果：滚动分位右端含当日 + 唯一一次 shift(1)）
        for meta_value in self.variants:
            lb = label_of(meta_value)
            self._pos[lb], self._metas[lb] = et_run.timing_series(
                self.spec, self._days, setup["bench"], timing_cfg=meta_value,
                bench_rets=setup["timing_bench_rets"],
                bench_meta=setup["timing_bench_meta"])
            meta_map = self._metas[lb] or {}
            print(f"[et-wfo] 候选 {lb:<28} 平均仓位 {meta_map.get('avg_pos')} / "
                  f"空仓占比 {meta_map.get('empty_ratio')}（{meta_value['n_factors']} 因子，"
                  f"对象={meta_map.get('object')}）", flush=True)
        self._setup = setup
        return setup

    def calendar(self) -> Sequence[str]:
        return self._ensure()["trade_days"]

    def plan_warmup(self) -> int:
        return 0

    def prepare(self, axis: Sequence[str]) -> Any:
        return self._ensure()

    def fold_data(self, shared: Any, fold: FoldWindow) -> Any:
        self._fold = fold
        return shared

    def skip_fold(self, plan: Any) -> Optional[str]:
        n_tr = len(plan.train.days)
        n_te = len(plan.test.days)
        if n_tr < MIN_TRAIN_DAYS or n_te < MIN_TEST_DAYS:
            return (f"训练 {n_tr} 日 / 测试 {n_te} 日（门槛 "
                    f"{MIN_TRAIN_DAYS}/{MIN_TEST_DAYS}）")
        return None

    # ---- ① 训练段：不拟合 ----
    def fit_train(self, train: Segment) -> Dict[str, Any]:
        return {"train": train}

    # ---- ② 验证段：逐档评估 + 选档 ----
    def select_valid(self, fitted: Dict[str, Any], valid: Optional[Segment]) -> Dict[str, Any]:
        seg: Segment = valid if valid is not None else fitted["train"]
        start_day, end_day = seg.range
        rows, scan = [], []
        for variant_item in self.variants:
            lb = label_of(variant_item)
            try:
                variant_result = et_run.run_variant(self._setup, start=start_day, end=end_day,
                                         timings=(self._pos[lb], self._metas[lb]), label=lb)
                perf_stats = perf_window(variant_result["res"]["port_ret"], start_day, end_day)
            except Exception as exc:  # noqa: BLE001  单档失败不中断整轮
                scan.append({"fold": int(self._fold.month), "variant": lb,
                             "error": str(exc)[:200]})
                rows.append({"label": lb, "error": True})
                continue
            scan.append({"fold": int(self._fold.month), "variant": lb,
                         "enabled": bool(variant_item.get("enabled")), "n_factors": variant_item["n_factors"],
                         **_flat(perf_stats, "train")})
            rows.append({"label": lb, "perf": perf_stats, "enabled": bool(variant_item.get("enabled")),
                         "n_factors": variant_item["n_factors"]})
        best = select_variant(rows, self.rule)
        if best is None:
            raise SystemExit(f"[et-wfo] {self._fold.label} 训练窗全部候选失败，无法选档")
        print(f"[et-wfo] 折 {self._fold.month}：训练窗选中 {best['label']}"
              f"（{self.rule.get('rank_by')} 降序，tie {self.rule.get('tie_break')}）", flush=True)
        return {"best": best, "rows": rows, "scan": scan, "train": seg}

    # ---- ③ 测试段：只评估 ----
    def evaluate_test(self, chosen: Dict[str, Any], test: Segment) -> FoldResult:
        lb = str(chosen["best"]["label"])
        te_s, te_e = test.range
        t_best = et_run.run_variant(self._setup, start=te_s, end=te_e,
                                    timings=(self._pos[lb], self._metas[lb]), label=lb)
        p_best = perf_window(t_best["res"]["port_ret"], te_s, te_e)
        if lb == "none":
            t_none, p_none = t_best, p_best
        else:
            t_none = et_run.run_variant(self._setup, start=te_s, end=te_e,
                                        timings=(None, None), label="none")
            p_none = perf_window(t_none["res"]["port_ret"], te_s, te_e)
        ir_vs_none = _ir_vs(t_best["res"]["port_ret"], t_none["res"]["port_ret"])
        tr_s, tr_e = chosen["train"].range
        fold_row = {
            "fold": int(self._fold.month),
            "train_range": f"{tr_s}~{tr_e}", "test_range": f"{te_s}~{te_e}",
            "train_days": len(chosen["train"].days), "test_days": len(test.days),
            "selected": lb, "skipped": False,
            "train_annual": round(float(chosen["best"]["perf"].get("annual_return") or 0.0), 4),
            "train_sharpe": round(float(chosen["best"]["perf"].get("sharpe") or 0.0), 4),
            **_flat(p_best, "test"), **_flat(p_none, "none"),
            "test_excess_vs_none": (None if not (p_best and p_none) else
                                    round(float(p_best.get("annual_return") or 0.0)
                                          - float(p_none.get("annual_return") or 0.0), 4)),
            "test_ir_vs_none": (None if ir_vs_none is None else round(float(ir_vs_none), 4)),
        }
        print(f"[et-wfo] 折 {self._fold.month}：测试段年化 "
              f"{p_best.get('annual_return', float('nan')):.2%}"
              f"（不择时 {p_none.get('annual_return', float('nan')):.2%}）", flush=True)
        curves = {BEST_VID: pd.Series(p_best["series"], dtype="float64").sort_index(),
                  NONE_VID: pd.Series(p_none["series"], dtype="float64").sort_index()}
        return FoldResult(window=self._fold, curves=curves, picks=fold_row,
                          extra={"schema": "et_wfo_2", "month": int(self._fold.month),
                                 "scan": chosen["scan"], "fold_row": fold_row,
                                 "selected": lb})


# --------------------------------------------------------------------------- #
# 三、编排（唯一入口）
# --------------------------------------------------------------------------- #
def _ir_vs(port_a: Any, port_b: Any) -> Optional[float]:
    """两条日收益 → 信息比率（算术日超额、`ddof=1`、×√252）。

    缺值/非有限值在这里先清掉；重叠日 < 2、标准差为 0 返回 `None`
    （表格显示「—」，不填 0）。
    """
    def _clean(perf_dict: Any) -> Dict[str, float]:
        out = {}
        for k, perf_value in (perf_dict or {}).items():
            try:
                float_value = float(perf_value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(float_value):
                out[str(k)] = float_value
        return out

    a = pd.Series(_clean(port_a), dtype="float64")
    b = pd.Series(_clean(port_b), dtype="float64")
    common = a.index.intersection(b.index)
    if len(common) < 2:
        return None
    diff = (a[common] - b[common]).astype("float64")
    std = float(diff.std(ddof=1))
    if not np.isfinite(std) or std <= 0:
        return None
    return float(diff.mean() / std * np.sqrt(252))


def _flat(perf: dict, prefix: str) -> dict:
    """`perf_window` 结果 → 报表列（保留 4 位小数；calmar 现算）。

    唯一实现 `validation.wfo.report.fold_metric_row`（两条 WFO 线共用）。
    """
    return fold_metric_row(perf, prefix)


def _skipped_row(year: int, plan: Any, reason: str) -> dict:
    """跳过的折也要在 `timing_wfo_folds.csv` 里留一行（否则报表看不出少了几折）。"""
    tr = plan.range("train")
    te = plan.range("test")
    return {"fold": int(year), "train_range": f"{tr[0]}~{tr[1]}",
            "test_range": f"{te[0]}~{te[1]}", "train_days": len(plan.train.days),
            "test_days": len(plan.test.days), "selected": "short", "skipped": True,
            "reason": reason}


def run_timing_wfo(cfg_path: str, out: Optional[str] = None,
                   no_report: bool = False,
                   overrides: Sequence[str] = ()) -> dict:
    """滚动 WFO 选择时参数（唯一编排入口）。返回 summary（含 OOS 指标与产物路径）。

    `overrides`：`--set` 风格的临时覆盖（`("strategy.n_holdings=20",)`）；由
    `equity_selection.earnings_event.event_run.run_strategy_config` 透传，保证「单跑」与「网格选参」看到同一份参数。
    """
    from data.store import market_feed as et_data
    from equity_selection.earnings_event import primitives as et_prim  # 局部 import：只有选参才需要读池表
    from validation.tuning import split_plan as plan_mod

    cfg_path = os.path.abspath(cfg_path)
    spec = et_spec.load_spec(cfg_path, list(overrides or ()))
    try:
        _market = spec["market"]
        prim_df = None if _market == "us" else et_prim.load_primitives(market=_market)
        avail = et_data.bench_keys(_market, prim_df)
    except SystemExit:
        avail = None
    et_spec.validate(spec, avail)

    validation_cfg = spec.get("validation") or {}
    split = validation_cfg.get("split")
    if not split:
        raise SystemExit(
            "[et-wfo] 缺 `validation.split`：WFO 选参必须显式声明折几何，例如\n"
            "    validation:\n"
            "      fold_stride_months: 12\n"
            "      eval_role: test\n"
            "      split: {train_months: 60, eval_months: 12}")
    _pool = spec.get("stock_candidates") or {}
    _start = _pool.get("start") or "20100101"
    _end = _pool.get("end")
    _start_month = int(str(_start).replace("-", "")[:6])
    _end_month = (int(str(_end).replace("-", "")[:6])
                  if _end and str(_end).lower() != "now"
                  else int(_dt.date.today().strftime("%Y%m")))
    _ty = int(split.get("train_months", 36))
    _ey = int(split.get("eval_months", 12))
    _role = str(validation_cfg.get("eval_role") or "test").strip().lower()
    fold_spec = fold_spec_of_axis(
        _start_month, max(_end_month, _start_month),
        train_months=_ty, eval_months=_ey, eval_role=_role,
        stride_months=int(validation_cfg.get("fold_stride_months", 12) or 12))
    if len(fold_spec.resolve_months()) < 2:
        raise SystemExit(
            "[et-wfo] 只派生出 1 折，没有「训练窗内选参」的语义：请拉长 stock_candidates.start~end，"
            "或把 validation.fold_stride_months 调小（至少 2 折）")
    rule = dict(spec["strategy_equity_selection"].get("select") or {})
    variants = expand_grid(spec)

    paths = resolve_run_paths(spec, yaml_path=cfg_path, out=out).ensure_dirs()
    result_dir, doc_dir = paths.result_dir, paths.doc_dir
    # 配置快照（整棵根 `config/`）：与单跑同一口径，WFO 也要能回答「这次用了哪套门槛」
    open_run(paths)
    try:
        months = fold_spec.resolve_months()
        print(f"[et-wfo] {spec.get('name')}｜两段折（train {fold_spec.train_months}m → "
              f"eval {fold_spec.eval_months}m，role={fold_spec.eval_role}，"
              f"折月 {months[0]}..{months[-1]}，共 {len(months)} 折）"
              f"｜候选 {len(variants)} 档｜选优 {rule.get('rank_by')}"
              f"（tie {rule.get('tie_break')}）", flush=True)
        _ow = et_spec.selection_spec(spec)["confirm"]["observe_window"]
        print(f"[et-wfo] 择时对象 = 该档 `bench` 声明（空 = 策略池内等权净值，close-only）；"
              f"策略本体与 `strategy.stock_selection.confirm.observe_window={_ow}` 不参与搜索",
              flush=True)

        method = TimerMethod(spec, cfg_path, variants, rule)
        ctx = WfoContext(out_dir=result_dir, spec=fold_spec, workers=1, force=True,
                         schema="et_wfo_2")
        results, fails = loop.run_folds(method, ctx, calendar=method.calendar())

        # ---- 逐折表 / 扫描表 / 样本外拼接 ----
        scan_rows: List[dict] = []
        fold_rows: List[dict] = []
        oos_best, oos_none = {}, {}
        picks: List[str] = []
        for fold_month in months:
            year_result = results.get(int(fold_month))
            if year_result is None:
                fold_rows.append(_skipped_row(int(fold_month), plan_mod.fold_plan(
                    method.fold_window(int(fold_month), fold_spec), method.calendar(), 0),
                    "该折执行失败（见上方日志）"))
                continue
            if (year_result.extra or {}).get("skipped"):
                fold_rows.append(_skipped_row(int(fold_month), plan_mod.fold_plan(
                    method.fold_window(int(fold_month), fold_spec), method.calendar(), 0),
                    str((year_result.extra or {}).get("reason") or "short")))
                continue
            scan_rows.extend((year_result.extra or {}).get("scan") or [])
            fold_rows.append(dict((year_result.extra or {}).get("fold_row") or year_result.picks or {}))
            picks.append(str((year_result.extra or {}).get("selected") or year_result.picks.get("selected")))
            for vid, store in ((BEST_VID, oos_best), (NONE_VID, oos_none)):
                curve_series = year_result.curves.get(vid)
                if curve_series is not None and len(curve_series):
                    store.update({str(k): float(curve_value) for k, curve_value in curve_series.items()})

        # ⚠️ 样本外拼接**刻意**不用 `validation.wfo.report.concat_oos`：那边重叠折是
        # 「先到的折赢」（`seen` 去重），这里按「折月升序覆盖」= **后折赢**（`store.update`），
        # 且缺失日按 0 收益补齐。`test_months > 1` 时两种口径的净值不同 → 想统一必须先决定
        # 重叠折归属，不能顺手替换（数字会变）。
        dates = sorted(set(oos_best) | set(oos_none))
        if not dates:
            raise SystemExit("[et-wfo] 没有任何折产出样本外结果（检查折月与数据覆盖）")
        ret_best = np.array([float(oos_best.get(trade_date, 0.0)) for trade_date in dates], dtype="float64")
        ret_none = np.array([float(oos_none.get(trade_date, 0.0)) for trade_date in dates], dtype="float64")
        nav_best = np.cumprod(1.0 + ret_best)
        nav_none = np.cumprod(1.0 + ret_none)
        p_oos_best = perf_window({trade_date: float(ret_value) for trade_date, ret_value in zip(dates, ret_best)},
                                 dates[0], dates[-1])
        p_oos_none = perf_window({trade_date: float(ret_value) for trade_date, ret_value in zip(dates, ret_none)},
                                 dates[0], dates[-1])

        scan_df = pd.DataFrame(scan_rows)
        folds_df = pd.DataFrame(fold_rows)
        oos_df = pd.DataFrame({"trade_date": dates,
                               "ret_best": ret_best.round(8), "nav_best": nav_best.round(6),
                               "ret_none": ret_none.round(8), "nav_none": nav_none.round(6)})
        scan_df.to_csv(os.path.join(result_dir, "timing_wfo_scan.csv"),
                       index=False, encoding="utf-8-sig")
        folds_df.to_csv(os.path.join(result_dir, "timing_wfo_folds.csv"),
                        index=False, encoding="utf-8-sig")
        oos_df.to_csv(os.path.join(result_dir, "timing_wfo_oos.csv"),
                      index=False, encoding="utf-8-sig")

        promo = pd.Series(picks).value_counts().to_dict() if picks else {}
        # 定稿候选 = 被选次数最多的档；**平手只用训练窗指标打破**（绝不看测试窗）
        selected = max(promo, key=promo.get) if promo else None
        tied = [k for k, row_value in promo.items() if row_value == promo.get(selected)] if selected else []
        if len(tied) > 1:
            col = {"sharpe": "train_sharpe", "calmar": "train_calmar",
                   "annual_return": "train_annual", "total_return": "train_annual"}.get(
                str(rule.get("rank_by") or "sharpe"), "train_sharpe")
            scores = {}
            for lb in tied:
                vals = [float(ret_value[col]) for ret_value in scan_rows
                        if ret_value.get("variant") == lb and isinstance(ret_value.get(col), (int, float))]
                scores[lb] = float(np.mean(vals)) if vals else -np.inf
            selected = max(scores, key=scores.get)
            print(f"[et-wfo] ⚠️ 平手 {tied} → 按训练窗 {col} 均值定稿 {selected}"
                  f"（{ {k: round(row_value, 4) for k, row_value in scores.items()} }）", flush=True)

        summary = {
            "strategy": "earnings_timing_timing_wfo",
            "config": os.path.relpath(cfg_path, et_run._WS),      # noqa: SLF001  与其它产物同口径
            "rule": {"rank_by": rule.get("rank_by"), "tie_break": rule.get("tie_break")},
            "folds": {"kind": fold_spec.kind, "train_months": fold_spec.train_months,
                      "eval_months": fold_spec.eval_months,
                      "eval_role": fold_spec.eval_role, "months": months,
                      "n_ok": len(picks), "n_skipped": len(months) - len(picks)},
            "grid": [{"label": label_of(row_value), "enabled": bool(row_value.get("enabled")),
                      "n_factors": row_value["n_factors"], "params": row_value.get("params")}
                     for row_value in variants],
            "promotion": promo,
            "selected": selected,
            "selected_tie": tied if len(tied) > 1 else [],
            "oos": {"period": [dates[0], dates[-1]],
                    "best": _flat(p_oos_best, "oos"),
                    "none": _flat(p_oos_none, "none")},
            "observe_window": et_spec.selection_spec(spec)["confirm"]["observe_window"],
            "files": {"scan": "timing_wfo_scan.csv", "folds": "timing_wfo_folds.csv",
                      "oos": "timing_wfo_oos.csv"},
        }
        with open(os.path.join(result_dir, "timing_selected.json"), "w", encoding="utf-8") as file_handle:
            json.dump(summary, file_handle, ensure_ascii=False, indent=2, default=str)

        html = ""
        if not no_report:
            title = str((spec.get("report") or {}).get("title") or spec.get("name") or "")
            html = et_report.write_wfo(doc_dir, spec, folds_df=folds_df, oos_df=oos_df,
                                       summary=summary, scan_df=scan_df,
                                       html_path=paths.report_path(title))
            summary["report_html"] = html

        print(f"[et-wfo] 样本外 {dates[0]}~{dates[-1]}：选中档年化 "
              f"{p_oos_best.get('annual_return', float('nan')):.2%} vs 不择时 "
              f"{p_oos_none.get('annual_return', float('nan')):.2%}", flush=True)
        print(f"[et-wfo] 逐折被选次数 {promo}", flush=True)
        if fails:
            print(f"[et-wfo] ⚠️ 失败折 {fails}（已在 folds 表标 skipped，不计入 OOS）", flush=True)

        # ---- 统一摘要（schema=equity_selection.run/1）：OOS 指标进 `metrics`，选参信息进 `params` ----
        run = RunSummary(
            name=str(spec.get("name") or ""),
            method="earnings_trend",
            yaml_path=os.path.relpath(cfg_path, et_run._WS),          # noqa: SLF001
            result_dir=result_dir,
            doc_dir=doc_dir,
            report_html=summary.get("report_html") or "",
            data_range=list((summary.get("oos") or {}).get("period") or []),
            cost={"single_side": None, "basis": "wfo（各折同一套成本口径）"},
            benchmarks={},
            params={
                "mode": "timing_wfo",
                "rule": summary.get("rule"),
                "folds": summary.get("folds"),
                "promotion": promo,
                "selected": selected,
                "grid_size": len(variants),
                "exp_dir": paths.exp_dir,
                "backtest_start": None,
            },
            mechanism=str(et_spec.mechanism_text(spec)) + et_spec.timing_text(spec),
            metrics=dict(summary.get("oos") or {}),
            files=[file_name for file_name in ("timing_wfo_scan.csv", "timing_wfo_folds.csv",
                               "timing_wfo_oos.csv", "timing_selected.json")
                   if os.path.exists(os.path.join(result_dir, file_name))],
            notes=[
                "结论只认样本外拼接（逐折只用训练窗选参）；「全样本最优档」不是结论",
                "逐折内从空仓起步，不继承折前持仓（折间无状态泄漏）",
                "WFO 不产逐笔归因：样本外结果是逐折持仓的拼接，没有单条完整持仓轨迹",
                "定稿：把选中档写死成 strategy_timings.items 的一档，再跑一次本入口即产归因与单条轨迹",
            ],
        )
        from validation.summary import write_summary
        write_summary(run)
        summary["run"] = run
    finally:
        finish_run(paths)
    return run
