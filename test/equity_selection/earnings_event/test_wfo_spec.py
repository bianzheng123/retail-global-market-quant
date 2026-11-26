# -*- coding: utf-8 -*-
"""财报支线「择时参数 WFO 选参」的**纯逻辑**自检（不跑回测，秒级）。

跑法：`python test/equity_selection/earnings_event/test_wfo_spec.py`（`test/` 下不放 `__init__.py`，一律直跑）。

覆盖：
1. 网格展开：`strategy_timings.items` 数组 → 候选档；> `MAX_TIMING_VARIANTS` 开跑前报错；
2. 折几何：`FoldSpec` + `validation.wfo.windows` 在真实交易日历上切出「60 个月训练 → 12 个月测试」；
3. 选优规则：`rank_by` 降序 → `tie_break` → 平手优先「不择时」→ 再优先因子更少；
4. 单跑与网格互斥：`timing_series` 遇到多档启用必须报错并提示改用 `train.py`（统一入口自动走 WFO）；
5. `spec.validate` 接受网格配置、且仍拦住非法 `select` / `split`。
"""
import os
import sys
import tempfile

import pandas as pd

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from validation.wfo import windows as wfo_windows  # noqa: E402
from validation.wfo.window_spec import FoldSpec  # noqa: E402
from equity_selection.earnings_event import config_view as et_spec  # noqa: E402
from equity_selection.earnings_event import wfo as et_wfo  # noqa: E402

#: 一份最小可校验配置（`strategy_timings.items` 由用例替换）
#: 2026-11-11 起：选股逻辑在 `strategy.stock_selection`（顶层 `screen` 已删除）
_BASE = """
name: t_wfo
stock_candidates:
  market: us
  boards: [all]
  kind: pool
strategy_equity_selection:
  method: earnings_trend
  # 2026-11-13 起信号数值**没有代码缺省**（真身 = 实验 train.yaml），夹具必须写全
  n_holdings: 8
  stop_loss: {{enabled: false}}
  para:
    events: {{source: earnings_us, anchor: earn_date}}
    confirm: {{observe_window: 20, ma_window: 50}}
  select: {select}
strategy_timings:
  items:
{timings}
validation:
  fold_stride_months: 12
  eval_role: valid
  split: {split}
"""


def _timing_block(factors: str, norm: str = "252", extra: str = "") -> str:
    return (
        "    - enabled: false\n"
        "      signal: null\n"
        "      params: {}\n"
        "      bench: null\n"
        "    - enabled: true\n"
        "      signal: composite\n"
        "      params:\n"
        "        factors:\n"
        f"{factors}"
        f"        norm_window: {norm}\n"
        "        buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}]\n"
        "        default_pos: 1.0\n"
        "      bench: null\n"
        f"{extra}"
    )


_F1 = "          - {factor: ma_slope_ts, factor_params: {window: 20, lag: 10}, weight: 1.0}\n"


def _spec(timings=None, select="{rank_by: sharpe, tie_break: [calmar]}",
          split="{train_months: 60, eval_months: 12}", prim_avail=None):
    text = _BASE.format(timings=timings or _timing_block(_F1), select=select, split=split)
    fd, fp = tempfile.mkstemp(suffix=".yaml", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        sp = et_spec.load_spec(fp)
    finally:
        try:
            os.unlink(fp)
        except OSError:
            pass
    et_spec.validate(sp, prim_avail or {"SP500": 503})
    return sp


def _expect_exit(fn, what, must_contain=()):
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        for frag in must_contain:
            if frag not in msg:
                raise AssertionError(f"{what}：报错缺 {frag!r}\n实际：{msg}") from None
        return msg
    raise AssertionError(f"应当 SystemExit：{what}")


def _self_test() -> None:
    # ---- ① 网格展开 + 可读标签 ----
    grid = _spec(timings=_timing_block(_F1, norm="[126, 252]"))
    variants = et_wfo.expand_grid(grid)
    assert len(variants) == 3, f"期望 3 档（none + 2 个分位窗口），实际 {len(variants)}"
    labels = [et_wfo.label_of(v) for v in variants]
    assert labels[0].startswith("none"), labels
    assert labels[1].startswith("ma_slope_ts(10,20)@126"), labels
    assert len(set(labels)) == len(labels), f"标签必须唯一：{labels}"

    # ---- ② 网格超上限：开跑前报错（不静默截断）----
    many = _timing_block(_F1, norm="[" + ", ".join(str(x) for x in range(2, 2 + 70)) + "]")
    _expect_exit(lambda: _spec(timings=many), "网格 70 档 > 上限 60",
                 must_contain=(str(et_spec.MAX_TIMING_VARIANTS),))

    # ---- ③ 折几何：60 个月训练 → 12 个月测试，折月 2012-12..2026-12 ----
    cal = [d.strftime("%Y%m%d") for d in pd.bdate_range("2007-03-19", "2026-10-31")]
    fs = FoldSpec.from_mapping({"train_months": 60, "eval_months": 12, "eval_role": "valid",
                                "stride_months": 12,
                                "start_month": 201212, "end_month": 202612})
    months = fs.resolve_months()
    assert months[0] == 201212 and months[-1] == 202612 and len(months) == 15, months
    win = wfo_windows.window(months[0], cal, train_months=fs.train_months,
                             eval_months=fs.eval_months)
    tr_s, tr_e = win["train"]
    te_s, te_e = win["eval"]
    assert tr_s.startswith("2007") and tr_e.startswith("2011"), (tr_s, tr_e)
    assert te_s.startswith("2012") and te_e.startswith("2012"), (te_s, te_e)
    assert tr_e < te_s, "训练窗必须在测试窗之前（防前视）"

    # ---- ④ 选优规则 ----
    def perf(sharpe, calmar_mdd=-0.2, ann=0.1):
        return {"sharpe": sharpe, "annual_return": ann, "max_drawdown": calmar_mdd,
                "total_return": 1.0, "n_days": 1000}

    rule = {"rank_by": "sharpe", "tie_break": ["calmar", "annual_return"]}
    best = et_wfo.select_variant([
        {"label": "a", "perf": perf(0.5), "enabled": True, "n_factors": 1},
        {"label": "b", "perf": perf(0.9), "enabled": True, "n_factors": 3},
    ], rule)
    assert best["label"] == "b", "sharpe 高者应胜出"
    # sharpe 平手 → calmar（annual/|mdd|）高者胜
    best = et_wfo.select_variant([
        {"label": "a", "perf": perf(0.5, calmar_mdd=-0.4), "enabled": True, "n_factors": 1},
        {"label": "b", "perf": perf(0.5, calmar_mdd=-0.2), "enabled": True, "n_factors": 1},
    ], rule)
    assert best["label"] == "b", "平手应看 calmar"
    # 全平 → 优先「不择时」
    best = et_wfo.select_variant([
        {"label": "x", "perf": perf(0.5), "enabled": True, "n_factors": 1},
        {"label": "none（不择时）", "perf": perf(0.5), "enabled": False, "n_factors": 0},
    ], rule)
    assert not best["enabled"], "全平手时应优先不择时"
    # 都不择时/同等 enabled → 因子更少优先
    best = et_wfo.select_variant([
        {"label": "many", "perf": perf(0.5), "enabled": True, "n_factors": 3},
        {"label": "one", "perf": perf(0.5), "enabled": True, "n_factors": 1},
    ], rule)
    assert best["label"] == "one", "全平手时应优先因子更少的档"
    # 有 error 的档不参与
    assert et_wfo.select_variant([{"label": "e", "error": True}], rule) is None

    # ---- ⑤ 单跑 vs 网格：多档启用必须报错并提示 train.py ----
    from equity_selection.earnings_event import event_run as et_run
    sp2 = _spec(timings="    - enabled: true\n      signal: composite\n      params:\n"
                        "        factors:\n" + _F1 +
                        "        norm_window: 252\n"
                        "        buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}]\n"
                        "        default_pos: 1.0\n"
                        "    - enabled: true\n      signal: composite\n      params:\n"
                        "        factors:\n" + _F1 +
                        "        norm_window: 126\n"
                        "        buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}]\n"
                        "        default_pos: 1.0\n")
    _expect_exit(lambda: et_run.timing_series(sp2, ["20200102"], {}),
                 "单跑遇到两档启用", must_contain=("train.py",))

    # ---- ⑥ 非法 select / split 仍被拦住 ----
    _expect_exit(lambda: _spec(select="{rank_by: nonsense}"), "非法 rank_by",
                 must_contain=("rank_by",))
    _expect_exit(lambda: _spec(select="{rank_by: sharpe, tie_break: [sharpe]}"),
                 "tie_break 重复 rank_by", must_contain=("tie_break",))
    _expect_exit(lambda: _spec(select="{rank_by: sharpe, whatever: 1}"), "select 未知键",
                 must_contain=("unknown",) if False else ("未知字段",))
    _expect_exit(lambda: _spec(split="{mode: nope, train_months: 60}"), "split.mode 非法",
                 must_contain=("mode",))

    print("[equity_selection.earnings_event.wfo] ✓ self-test 通过"
          "（网格展开/上限、折几何、选优四条规则、单跑互斥、非法 select/split）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
