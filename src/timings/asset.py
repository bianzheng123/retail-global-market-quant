# -*- coding: utf-8 -*-
"""timings.asset：**单资产择时的唯一门面类** `SingleAssetTiming`。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: timings/asset.py

## 这个类解决什么问题（2026-11-11 用户决议）

以前「择时」这条链路没有统一入口：七步编排写在 `benchmark` 之外的策略层
（原 `index/study.py`），资产被写死成「基准注册表里的一条指数」。结果是：

* 换一个资产（个股、海外指数、自建组合）就要复制一份编排；
* 想知道「择时到底被谁调用、传了什么」只能去读 592 行过程式代码。

现在收敛成一个类：**输入 = 一个权益资产 + 一组因子 + 一份档位配置，输出 = 回测摘要 dict**，
内部仍按 s1~s7 七步执行（七步实现一直留在 `timings/s1_candidates` ~ `timings/s7_report`，
本类只做编排与状态传递，不重写任何算法）。

## 三个入参

| 入参 | 类型 | 含义 |
|---|---|---|
| `asset` | `str` / 映射 / 带 `key` 的对象 | **单个权益资产**。`str` = 基准注册表 key（`benchmark.timing_bench_choices()` 里的取值）；映射写法 `{"kind": "index", "key": "smallFreeCapLiq"}`。`kind != "index"`（个股 / 自建组合）当前**显式报错**并列出缺口，不静默降级 |
| `factors` | 实例列表 / 因子池配置 / `None` | `None` = 用 `spec.instances`（配置层已展开）；给 `{"candidates": [...]}` = 就地按池配置展开；给实例列表 = 直接用 |
| `spec` | 研究 spec（dataclass，如 `equity_selection.index.study.IndexStudySpec`） | 承载窗口 / 成本 / 折几何 / 门槛 / 产物目录等全部策略字段；本类只按属性读，**不 import 策略层**（避免 `timings → equity_selection.index` 环） |

## 七步（顺序即执行顺序，`STEPS` 是唯一拓扑）

| 步 | 方法 | 做什么 |
|---|---|---|
| ① | `_step1_candidates` | 候选因子池（档位 `params.screen` 已在配置层展开成实例清单） |
| ② | `_step2_preprocess` | 装配择时对象 + 样本补足 + 全轴滚动分位矩阵 |
| ③ | `_step3_single_filter` | 训练窗 ①IC ②稳定性 ③分层 ④换手 |
| ④ | `_step4_group_filter` | ⑤共线 ⑥增量 ⑦折外确认（七步漏斗） |
| ⑤ | `_step5_composite` | 训练窗内定权 → 加权合成 → **仓位（唯一 `shift(1)`）→ 日收益** |
| ⑥ | `_step6_backtest` | 全样本扫描 + 滚动样本外 |
| ⑦ | `_step7_report` | 汇总 + HTML 报告 |

## 防前视（硬契约，与收敛前逐字一致）

* 筛选与权重**只看训练窗**，且内部先截掉尾部 `rebalance_days` 个交易日；
* 测试窗只用来评估，不参与「选因子 / 定权重 / 选方案」；
* 仓位序列的 point-in-time 由 `timings.s5_composite.signals.positions_from_series` 的唯一
  `shift(1)` 保证（t 日信号只影响 t+1 起的仓位）。

## 依赖方向（硬约束）

`asset.py` 只允许 import：包内 `s1~s7` / `timings.block` / `timings.config`，以及
`benchmark` / `validation` / `common.util`。**绝不** import `equity_selection.*`
（否则形成 `timings → equity_selection.index → timings` 环），也绝不 import `data.sources`。
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from benchmark import get as get_benchmark
from common.util import config_snapshot as _snapshot
from timings.config.study_types import MIN_TEST_DAYS
from timings.s2_preprocess import backfill, sufficiency
from timings.s2_preprocess.timing_context import TimingContext
from timings.s2_preprocess.asset_series import check_needs, coverage_warnings, floor_start, load_target
from timings.s2_preprocess.matrix import score_matrix
from timings.s3_single_filter import evaluate as ev
from timings.s3_single_filter import screening as s3_stage
from timings.s3_single_filter import stats as screen
from timings.s4_group_filter import group_filtering as ops
from timings.s5_composite.variants import expand_timings, needs_factor_screen
from timings.s6_backtest import metrics as M
from timings.s6_backtest import scan as runner
from timings.s7_report import artifacts as art
from timings.s7_report.report import build_report

#: 阶段表（顺序即执行顺序）
STEPS: tuple[tuple[int, str, str], ...] = (
    (1, "s1_candidates", "候选因子池：档位 params.screen 展开成实例清单"),
    (2, "s2_preprocess", "装配择时对象 + 样本补足 + 全轴滚动分位矩阵"),
    (3, "s3_single_filter", "训练窗 ①IC ②稳定性 ③分层 ④换手"),
    (4, "s4_group_filter", "⑤共线 ⑥增量 ⑦折外（七步漏斗汇总）"),
    (5, "s5_composite", "定权 → 合成 → 仓位（唯一 shift(1)）→ 日收益"),
    (6, "s6_backtest", "全样本扫描 + 滚动样本外"),
    (7, "s7_report", "落盘产物 + HTML 报告"),
)

STAGES: tuple[str, ...] = tuple(name for _, name, _ in STEPS)

#: 已接线的资产类型。加新类型要同时补 `_load_asset` 的装配分支与逐市场口径，别只放开这个元组。
ASSET_KINDS: tuple[str, ...] = ("index",)


def normalize_asset(asset: Any) -> dict:
    """把 `asset` 入参归一成 `{"kind": ..., "key": ...}`；不支持的资产类型**显式报错**。"""
    if isinstance(asset, str):
        kind, key = "index", asset.strip()
    elif isinstance(asset, Mapping):
        kind = str(asset.get("kind") or "index").strip().lower()
        key = str(asset.get("key") or "").strip()
    elif asset is not None and getattr(asset, "key", None):
        kind, key = "index", str(getattr(asset, "key")).strip()
    elif asset is None:
        raise SystemExit(
            "[timings] SingleAssetTiming 缺 asset：给基准注册表 key（str）"
            "或 {'kind': 'index', 'key': ...}。")
    else:
        raise SystemExit(
            f"[timings] SingleAssetTiming 的 asset 不可识别：{type(asset).__name__}；"
            f"可选写法：str（指数 key）/ {{'kind': 'index', 'key': '...'}}。")
    if not key:
        raise SystemExit("[timings] SingleAssetTiming 的 asset 缺 key。")
    if kind not in ASSET_KINDS:
        raise SystemExit(
            f"[timings] 暂不支持 asset.kind={kind!r}（已接线 {list(ASSET_KINDS)}）。\n"
            f"  接个股的缺口（按顺序补）：\n"
            f"    ① s2_preprocess/asset_series.py::load_target 目前只认基准注册表 key，"
            f"需加「个股面板 → Target」的装配分支；\n"
            f"    ② 个股的交易日历 / 复权口径 / 停牌处理要随 market 分派；\n"
            f"    ③ 市场宽度类因子（breadth/crowding）对个股无意义，需按 kind 过滤候选池。\n"
            f"  补完把 kind 加进 timings.asset.ASSET_KINDS。")
    return {"kind": kind, "key": key}


class SingleAssetTiming:
    """单个权益资产的择时链路：资产 + 因子 + 档位配置 → 七步 → 回测摘要。

    用法（策略层薄编排就这几行）：

    ```python
    from timings import SingleAssetTiming

    summary = SingleAssetTiming(asset="smallFreeCapLiq", factors=None, spec=study).run(
        snapshot_entry="index", source_yaml=study.yaml_path)
    ```

    * `factors=None` → 用 `spec.instances`（配置层已展开的实例清单）；
    * `factors=[...]` → 直接替换候选实例（会同步进 `spec`，避免两处清单漂移）；
    * 任何一步失败**直接抛异常**，不静默降级（缺数据、因子池不可用、折几何无解都属失败）。
    """

    def __init__(self, asset: Any = None, factors: Any = None, spec: Any = None) -> None:
        if spec is None:
            raise SystemExit(
                "[timings] SingleAssetTiming 缺 spec：需要一份研究 spec（如 "
                "equity_selection.index.study.IndexStudySpec），承载窗口/成本/折几何/门槛。")
        self.spec = spec
        self.asset = normalize_asset(asset if asset is not None else getattr(spec, "index", None))
        self.factors = self._resolve_factors(factors)
        self.spec = self._bind_factors(self.spec, self.factors)
        #: 七步之间传递的中间态（键 = 阶段名），仅供调试与后续步骤消费
        self.state: dict = {}

    # ------------------------------------------------------------------ #
    # 入参归一
    # ------------------------------------------------------------------ #
    def _resolve_factors(self, factors: Any) -> list:
        if factors is None:
            out = list(getattr(self.spec, "instances", ()) or ())
        elif isinstance(factors, Mapping):
            from timings.s1_candidates import candidate_pool as _pool

            market = str(getattr(get_benchmark(self.asset["key"]), "market", "") or "")
            out = list(_pool.expand_pool(dict(factors), where="SingleAssetTiming(factors)", market=market))
        elif isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)):
            out = list(factors)
        else:
            raise SystemExit(
                f"[timings] factors 不可识别：{type(factors).__name__}；"
                f"可选：None（用 spec.instances）/ 池配置 dict / 实例列表。")
        if not out:
            # 空因子池只在「没有任何档位吃因子矩阵」时合法（如 `signal: dual_ma` 纯价格规则）：
            # 这类配置不筛因子、不算分位，硬塞一个全量因子池既慢又会把实验做成「因子实验」。
            if not needs_factor_screen(expand_timings(getattr(self.spec, "timings", ()) or ())):
                return []
            raise SystemExit(
                "[timings] 候选因子为空：检查 strategy_timings.items[].params.screen"
                "（`composite` 档必须有因子池或固定 factors；只有 `dual_ma` 档时可以没有因子）")
        return out

    @staticmethod
    def _bind_factors(spec: Any, factors: list) -> Any:
        """把外部传入的实例清单写回 spec，保证七步与产物摘要看到同一份候选。"""
        if list(getattr(spec, "instances", ()) or ()) == factors:
            return spec
        try:
            return replace(spec, instances=factors)
        except TypeError:                      # 非 dataclass / 无该字段：退回属性赋值
            try:
                spec.instances = factors
            except Exception:                  # noqa: BLE001 —— 只读 spec 也能跑，不因此失败
                pass
            return spec

    # ------------------------------------------------------------------ #
    # 七步
    # ------------------------------------------------------------------ #
    def _step1_candidates(self) -> tuple:
        print(f"[timings] ==== 第 1/7 步 · s1_candidates — 候选因子池 ====", flush=True)
        if self.factors:
            print(f"[timings] 候选实例 {len(self.factors)} 个"
                  f"（分位窗口 {sorted({int(i.norm_window) for i in self.factors})}）", flush=True)
        else:
            print("[timings] 本配置没有因子档（如 `signal: dual_ma` 纯价格规则）："
                  "因子池 / 分位矩阵 / 七步筛选整段跳过", flush=True)
        out = tuple(self.factors)
        self.state["candidates"] = out
        return out

    def _prepare_target(self) -> tuple:
        spec = self.spec
        pin = (spec.extend_back_start if str(spec.extend_back) == "date" else None)
        lo = min([day_text for day_text in (spec.start, pin) if day_text]) if (spec.start or pin) else None
        target = load_target(spec, start=lo)
        before = sufficiency.judge(len(target.days), self.factors, spec.gates)
        print(f"[timings] {sufficiency.describe(before)}", flush=True)
        log, backfill_skipped = [], False
        if (not before["ok"]) and str(spec.extend_back) == "auto":
            want = floor_start(target.days, before["short_days"])
            if want and want < target.days[0]:
                steps = backfill.plan_backfill(self.factors, target, want)
                log = backfill.run_backfill(steps)
                backfill_skipped = any(log_item.get("skipped") for log_item in log)
                print(f"[timings] {backfill.describe(log)}；按补数后的起点 {want} 重新装配", flush=True)
                try:
                    wider = load_target(spec, start=want)
                except SystemExit as e:
                    print(f"[timings] ⚠️ 按补数后的起点重装失败，用原区间继续：{e}", flush=True)
                else:
                    if len(wider.days) > len(target.days):
                        target = wider
        after = sufficiency.judge(len(target.days), self.factors, spec.gates)
        print(f"[timings] {sufficiency.describe(after)}", flush=True)
        info = {
            "extend_back": spec.extend_back, "extend_back_start": spec.extend_back_start,
            "data_start_used": target.days[0], "data_end_used": target.days[-1],
            "n_days_used": len(target.days), "judge_before": before, "judge_after": after,
            "backfill": log, "backfill_skipped": backfill_skipped,
        }
        return target, info

    def _step2_preprocess(self) -> tuple:
        spec = self.spec
        print(f"[timings] ==== 第 2/7 步 · s2_preprocess — 装配择时对象 + 分位矩阵 ====", flush=True)
        target, sample_info = self._prepare_target()
        print(f"[timings] 择时对象 {target.label}（{target.key}）：{len(target.days)} 个交易日 "
              f"{target.days[0]}~{target.days[-1]}", flush=True)
        check_needs(target, self.factors)
        os.makedirs(spec.result_dir, exist_ok=True)
        ctx = TimingContext(target.days, bench_frames=target.frames, nav=target.nav,
                            bench_key=target.key, valuation=target.valuation,
                            breadth_path=target.breadth_path)
        exec_days = int(spec.gates["common"]["rebalance_days"])
        hs = sorted({int(getattr(i, "predict_days", exec_days)) for i in self.factors}
                    | {exec_days})
        fwd_by_h = {h: ev.forward_return(target.close, h) for h in hs}
        # `close` 只服务价格规则类信号（`dual_ma`）；因子类方案不用它，但同一份 Data 传下去
        # 可以让 `_dual_ma_plan` 不必回头读盘/重装 context（口径与分位矩阵同一条收盘价）。
        runner_data = runner.Data(days=list(target.days), rets=target.rets,
                           fwd=fwd_by_h[exec_days], fwd_by_h=fwd_by_h,
                           cost_rate=float(spec.cost_rate), close=target.close,
                           frames=target.frames, valuation=target.valuation)
        matrix = score_matrix(self.factors, ctx)
        print(f"[timings] 分位矩阵：{matrix.shape[0]} 交易日 × {matrix.shape[1]} 个候选因子实例",
              flush=True)
        warns = coverage_warnings(target, matrix)
        for w in warns:
            print(f"[timings] ⚠️ {w}", flush=True)
        target = replace(target, sample_info={**sample_info, "coverage_warnings": warns})
        self.state.update(target=target, runner_data=runner_data, matrix=matrix)
        return target, runner_data, matrix

    def _step3_single_filter(self, matrix: pd.DataFrame,
                             runner_data: Any) -> tuple:
        spec = self.spec
        print("[timings] ==== 第 3/7 步 · s3_single_filter — ①IC ②稳定性 ③分层 ④换手 ====",
              flush=True)
        fwd_of = screen.fwd_by_label(self.factors, runner_data.fwd_by_h)
        frame = screen.evaluate(matrix, fwd_of, runner_data.days, instances=self.factors)
        out = s3_stage.apply_single_filter(frame, matrix, fwd_of, runner_data.days, spec.gates)
        self.state["single_filter"] = out
        return out

    def _step4_group_filter(self, frame: pd.DataFrame, s3ctx: Any, matrix: pd.DataFrame,
                            runner_data: Any) -> pd.DataFrame:
        spec = self.spec
        print("[timings] ==== 第 4/7 步 · s4_group_filter — ⑤共线 ⑥增量 ⑦折外 ====", flush=True)
        fwd_of = screen.fwd_by_label(self.factors, runner_data.fwd_by_h)
        out = ops.apply_group_filter(frame, s3ctx, matrix, fwd_of, runner_data.days, spec.gates)
        art.write_csv(spec.result_dir, "screen", out)
        print(f"[timings] {ops.describe_funnel(out)}（全样本，样本内参考；"
              f"门槛见 config/timings/gates.yaml）", flush=True)
        self.state["screen"] = out
        return out

    def _step5_composite(self, runner_data: Any, variants: Any, instances_by_label: dict, frame: pd.DataFrame,
                         matrix: pd.DataFrame, train_days: Any) -> list:
        """⑤ 训练窗内定权 + 加权合成 → **仓位（唯一 `shift(1)`）→ 扣成本日收益**。"""
        spec = self.spec
        print("[timings] ==== 第 5/7 步 · s5_composite — 定权 → 合成 → 仓位 ====", flush=True)
        plans = []
        for variant_item in variants:
            plan = runner.learn_signal(spec, runner_data, variant_item, instances_by_label, frame, matrix, train_days)
            if plan is None:
                print(f"[timings] ⚠️ 跳过方案 {variant_item['label']}：该分位窗口没有入选因子", flush=True)
                continue
            plan = runner.apply_positions(plan, runner_data)
            print(f"[timings] 方案 {plan.label}：{plan.describe}", flush=True)
            plans.append(plan)
        self.state["plans"] = plans
        return plans

    def _step6_backtest(self, runner_data: Any, instances_by_label: dict, matrix: pd.DataFrame,
                        plans: Any) -> dict:
        spec = self.spec
        print("[timings] ==== 第 6/7 步 · s6_backtest — 扫描 + 分段 + 样本外 ====", flush=True)
        scan, ic_df, q_df, navs = runner.scan_rows(spec, runner_data, plans)
        art.write_csv(spec.result_dir, "scan", scan)
        # IC / 分位表只对 `composite` 方案成立（`dual_ma` / `levels` 没有连续得分）；
        # 空表不落盘——0 字节 CSV 既没用又会被下游 `pd.read_csv` 报 EmptyDataError。
        if len(ic_df):
            art.write_csv(spec.result_dir, "ic", ic_df)
        if len(q_df):
            art.write_csv(spec.result_dir, "quantile", q_df)
        for label, nav in navs.items():
            art.write_csv(spec.result_dir, art.nav_name(label), nav.to_frame(name="nav"), index=True)
        # 逐日仓位（+可选 state）落盘：季度/空仓段归因要回答「某个空仓日被哪一层打的」，
        # 靠净值反推只能猜；`state` 只有 `three_stage` 给（其余档只落 pos）。
        for plan in plans:
            if plan.pos is None or not len(plan.pos):
                continue
            panel_df = plan.pos.to_frame(name="pos")
            if plan.state is not None and len(plan.state):
                panel_df["state"] = plan.state.reindex(panel_df.index).fillna("")
            art.write_csv(spec.result_dir, art.positions_name(plan.label), panel_df, index=True)

        folds, oos_nav, wfo_summary, screen_folds, weight_folds, rule_folds = runner.run_folds(
            spec, runner_data, instances_by_label, matrix)
        art.write_csv(spec.result_dir, "wfo_folds", folds)
        art.write_csv(spec.result_dir, "wfo_oos_nav", oos_nav, index=True)
        # 无 `composite` 档时这两张表本来就是空的（不跑七步筛选 / 不学权重）→ 不落空文件
        if len(screen_folds):
            art.write_csv(spec.result_dir, "screen_folds", screen_folds)
        if len(weight_folds):
            art.write_csv(spec.result_dir, "weights_folds", weight_folds)
        if rule_folds is not None and len(rule_folds):
            art.write_csv(spec.result_dir, "rules_folds", rule_folds)
        learned = (wfo_summary or {}).get("learned_levels") or {}
        if learned:
            art.write_json(spec.result_dir, "learned_levels", learned)
        print(f"[timings] 样本外拼接 {wfo_summary['period'][0]}~{wfo_summary['period'][1]}："
              f"择时年化 {wfo_summary['timings'].get('annual_return')} / "
              f"买入持有 {wfo_summary['buy_hold'].get('annual_return')}"
              f"（{wfo_summary['n_folds']} 折）", flush=True)
        wfo = {"folds": folds, "oos_nav": oos_nav, "summary": wfo_summary,
               "screen_folds": screen_folds, "weights_folds": weight_folds}
        arts = {"scan": scan, "ic": ic_df, "quantile": q_df, "navs": navs, "wfo": wfo}
        self.state["arts"] = arts
        return arts

    def _step7_report(self, target: Any, screen_all: pd.DataFrame, plans: Any, arts: dict) -> dict:
        spec = self.spec
        print("[timings] ==== 第 7/7 步 · s7_report — 落盘摘要 + HTML 报告 ====", flush=True)
        scan = arts["scan"]
        wfo = arts["wfo"]
        sel = [log_item["实例"] for _, log_item in screen_all.iterrows() if log_item["passed"]]
        best_in_sample = scan[scan["启用择时"]].sort_values(
            "夏普", ascending=False, na_position="last")
        summary = {
            "name": spec.name,
            "yaml_path": spec.yaml_path,
            "method": "index",
            "asset": dict(self.asset),
            "target": target.describe(),
            "factor_pool": {
                "n_instances": len(self.factors),
                "norm_windows": sorted({int(i.norm_window) for i in self.factors}),
                "candidates": spec.factor_pool.get("candidates"),
            },
            "sample": dict(getattr(target, "sample_info", {}) or {}),
            "gates": dict(spec.gates),
            "screen": {"n_total": int(len(screen_all)), "n_selected": int(len(sel)),
                       "selected": sel, "in_sample_reference": True},
            "cost": {"raw": spec.cost_raw, "rate": spec.cost_rate, "basis": "single_side"},
            "split": ({
                "train_months": spec.fold.train_months,
                "eval_months": spec.fold.eval_months, "eval_role": spec.fold.eval_role,
                "stride_months": spec.fold.stride_months,
                "folds": spec.fold.resolve_months(), "min_test_days": MIN_TEST_DAYS,
            }),
            "timings": {
                "n_candidates": int(len([plan_item for plan_item in plans if plan_item.scheme != "none"])),
                "entries": [{"label": plan_item.label, "weight_scheme": plan_item.scheme,
                             "norm_window": plan_item.norm_window, "sigmoid": plan_item.sigmoid,
                             "n_factors": len(plan_item.labels), "labels": list(plan_item.labels),
                             "weights": plan_item.weights, "describe": plan_item.describe} for plan_item in plans],
                "in_sample_best": (best_in_sample.iloc[0]["方案"]
                                   if len(best_in_sample) else None),
            },
            "wfo": (wfo or {}).get("summary"),
            "files": ([art.ARTIFACTS[k] for k in ("screen", "scan", "ic", "quantile")]
                      + [art.ARTIFACTS["screen_folds"], art.ARTIFACTS["weights_folds"],
                         art.ARTIFACTS["wfo_folds"], art.ARTIFACTS["wfo_oos_nav"]]
                      + [art.nav_name(plan_item.label) for plan_item in plans]
                      + [art.positions_name(plan_item.label) for plan_item in plans
                         if plan_item.pos is not None and len(plan_item.pos)]),
        }
        for _name in ("rules_folds", "learned_levels"):
            _p = os.path.join(spec.result_dir, art.ARTIFACTS[_name])
            if os.path.exists(_p) and art.ARTIFACTS[_name] not in summary["files"]:
                summary["files"].append(art.ARTIFACTS[_name])
        summary["files"] = [file_name for file_name in summary["files"]
                            if os.path.exists(os.path.join(spec.result_dir, file_name))]
        summary["report_html"] = build_report(summary, spec)
        art.write_json(spec.result_dir, "report", summary)
        print(f"[timings] 完成：{summary['report_html']}", flush=True)
        return summary

    # ------------------------------------------------------------------ #
    # 编排
    # ------------------------------------------------------------------ #
    def run(self, *, snapshot_entry: str = "index", source_yaml: Optional[str] = None) -> dict:
        """按 s1→s7 跑完整链路，返回 `report.json` 那份摘要 dict。

        `snapshot_entry` / `source_yaml` 只影响「整棵 `config/` 快照」的登记方式，
        与算法无关（默认沿用 `method: index` 的产物契约）。
        """
        spec = self.spec
        _snapshot.snapshot_config(getattr(spec, "exp_dir", ""),
                                  entry=snapshot_entry,
                                  source_yaml=source_yaml or (getattr(spec, "yaml_path", "") or None))
        try:
            self._step1_candidates()
            target, runner_data, matrix = self._step2_preprocess()
            instances_by_label = {i.label: i for i in self.factors}

            enabled = [variant_item for variant_item in expand_timings(spec.timings) if variant_item["enabled"]]
            # 只有 `composite` 档吃「训练窗筛选帧」；`levels` / `dual_ma` 都在信号层给仓位，
            # 七步筛选（线性 IC / 单调 / 换手 / 共线）对它们没有意义 → 整段跳过。
            needs_screen = needs_factor_screen(enabled)
            if needs_screen:
                frame, s3ctx = self._step3_single_filter(matrix, runner_data)
                screen_all = self._step4_group_filter(frame, s3ctx, matrix, runner_data)
            else:
                print("[timings] 没有 `composite` 档：跳过第 3/4 步七步筛选"
                      f"（本配置信号 {sorted({str(variant_item.get('signal')) for variant_item in enabled})}）", flush=True)
                screen_all = pd.DataFrame()

            plans = [runner.baseline_plan(runner_data)] + self._step5_composite(
                runner_data, enabled, instances_by_label, screen_all, matrix, runner_data.days)
            arts = self._step6_backtest(runner_data, instances_by_label, matrix, plans)
            summary = self._step7_report(target, screen_all, plans, arts)
        finally:
            _snapshot.update_manifest_used(getattr(spec, "exp_dir", ""))
        return summary


__all__ = ["SingleAssetTiming", "STEPS", "STAGES", "ASSET_KINDS", "MIN_TEST_DAYS", "normalize_asset"]
