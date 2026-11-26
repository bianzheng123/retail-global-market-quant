# -*- coding: utf-8 -*-
"""财报支线「配置结构 + 多因子择时接入」自检
（`src/equity_selection/earnings_event/config_view.py` + `run.py::timing_series`）。

跑法：`python test/equity_selection/earnings_event/test_spec_timing.py`（`test/` 下不放 `__init__.py`，一律直跑）。

## 为什么需要它

2026-11-04 中立层择时重构把 `signal: factor` 删了，只剩 `composite`；财报支线的 `spec.py`
当时仍按旧的单因子写法校验，于是**配置写 composite 被拒、写 factor 又在构造择时器时炸**。
这个自检把「能接上」的硬约束钉死在机器上：

1. `signal: composite` 能通过 `validate`（并真的构造出择时器）；
2. 旧的 `signal: factor` **必须**被拒，且文案给出 composite 迁移写法；
3. 依赖 `high/low/vol` 的因子在「close-only 择时对象」上**必须**被拒，
   且文案里列出该市场真正可用的因子（如 `ma_slope`）；
4. `weight_scheme != equal` 在财报支线被拒（没有训练窗可学权重）。

2026-11-11 起追加「配置结构」四条（选股逻辑归入 `strategy_equity_selection.para`、
`timings` 四键、`bench` 真正生效）：

5. 旧顶层 `screen` / `strategy.cash` **必须**硬报错，且文案给出可照抄的迁移缩进；
6. `strategy_equity_selection.para` 的未知子块必须报错（本支线只有 events/rank/confirm/cash）；
7. `timings[].bench` 只接受空或该市场基准 key（非法 key 报错并列出可用）；
8. `bench=spx` 时 `timing_series` 的择时对象**换成该基准**（meta.object 可证）。

外加一条仓位语义：`position_series` 覆盖全部交易日、取值 ∈ [0,1]、
**`pos[t]` 只依赖 t−1 及之前**（改最后一根 bar 不会影响任何一天的仓位）。
"""
import os
import sys
import tempfile

import numpy as np

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.earnings_event import event_run as et_run  # noqa: E402
from equity_selection.earnings_event import config_view as et_spec  # noqa: E402
from timings import TimingContext, build_signal  # noqa: E402
from timings.s5_composite.variants import expand_timings  # noqa: E402

#: 一份最小可校验的财报配置（其余字段由 `spec.DEFAULTS` 补齐）
#: 2026-11-11 起：选股逻辑在 `strategy_equity_selection.para`（顶层 `screen` 已删除）
#: 2026-11-13 起：信号数值（n_holdings / ma_window / observe_window / stop_loss）**没有代码缺省**，
#:   真身 = 实验 train.yaml，夹具必须写全
_BASE = """
name: t_spec_timing
stock_candidates:
  market: us
  boards: [all]
  kind: pool
strategy_equity_selection:
  method: earnings_trend
  n_holdings: 8
  stop_loss: {{enabled: false}}
  para:
    events: {{source: earnings_us, anchor: earn_date}}
    confirm: {{ma_window: 50, observe_window: 20}}
strategy_timings:
  items:
    - enabled: true
      signal: {signal}
      params:
{params}
      bench: {bench}
"""

_GOOD_PARAMS = """        factors:
          - factor: ma_slope_ts
            factor_params: {window: 20, lag: 5}
            weight: 1.0
        norm_window: 60
        buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}]
        default_pos: 1.0"""

#: 基准 / 停泊 / 择时对象可用 key（由原语成员表注入；候选池走板块口径，不需要它）
_BENCH_AVAIL = {"spx": 503}


def _load_text(text):
    """写临时 yaml → `load_spec`（不做校验）。"""
    fd, fp = tempfile.mkstemp(suffix=".yaml", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        return et_spec.load_spec(fp)
    finally:
        try:
            os.unlink(fp)
        except OSError:
            pass


def _load(signal, params=_GOOD_PARAMS, bench="null"):
    """写临时 yaml → `load_spec`；返回 spec（不做校验）。"""
    return _load_text(_BASE.format(signal=signal, params=params, bench=bench))


def _validate(signal, params=_GOOD_PARAMS, bench="null"):
    """跑一遍 `validate`（不合法直接 SystemExit）。"""
    return et_spec.validate(_load(signal, params, bench), _BENCH_AVAIL)


def _expect_exit(fn, what, must_contain=()):
    """断言 `fn()` 抛 SystemExit，且文案包含全部 `must_contain` 片段。"""
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        for frag in must_contain:
            if frag not in msg:
                raise AssertionError(f"{what}：报错文案缺 {frag!r}\n实际：{msg}") from None
        return msg
    raise AssertionError(f"应当 SystemExit：{what}")


def _synth_ctx(n=320, seed=7):
    """合成一条「池内等权净值」：随机游走 + 连续唯一交易日，喂 `TimingContext`。

    ⚠️ 交易日必须**唯一且升序**（用 `pd.bdate_range` 生成）：手工拼 `YYYYMMDD` 会撞日，
    撞日会让 `TimingContext` 的 dict 少键、`reindex` 出现重复索引，把 shift 语义测成假阳/假阴。
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.011, n)
    nav_arr = np.cumprod(1.0 + rets)
    days = [d.strftime("%Y%m%d") for d in pd.bdate_range("2010-01-04", periods=n)]
    nav = {d: float(v) for d, v in zip(days, nav_arr)}
    return TimingContext(days, bench_close=nav, nav=nav), days


def _self_test() -> None:
    # ① composite 能过 validate（= 真的能接上）
    spec = _validate("composite")
    blk = spec["strategy_timings"]["items"][0]
    assert blk["signal"] == "composite"
    assert blk["bench"] is None, "bench 缺省必须是 None（null）"
    sig = build_signal("composite", blk["params"])
    assert sig.describe(), "composite.describe() 不应为空（报告/机制摘要要用它）"

    # ② 旧的单因子写法必须被拒，并给出 composite 迁移写法
    _expect_exit(lambda: _validate("factor"),
                 "signal: factor（2026-11-04 已删除）",
                 must_contain=("composite", "factors"))

    # ③ close-only 对象上，依赖 high/low/vol 的因子必须被拒，并列出可用因子
    heavy = """        factors:
          - factor: range_pos
            factor_params: {window: 120}
            weight: 1.0
        norm_window: 60
        buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}]
        default_pos: 1.0"""
    _expect_exit(lambda: _validate("composite", heavy),
                 "range_pos 需要 high/low，close-only 对象",
                 must_contain=("high", "ma_slope_ts"))

    # ④ weight_scheme 非 equal：财报支线没有训练窗 → 拒
    icw = _GOOD_PARAMS.replace("        norm_window: 60",
                               "        norm_window: 60\n        weight_scheme: ic_weighted")
    _expect_exit(lambda: _validate("composite", icw), "weight_scheme=ic_weighted",
                 must_contain=("equal", "weight"))

    # ⑤ A 股专属因子在 market=us 下被拒（宏观因子读 A 股数据）
    macro = """        factors:
          - factor: macro_score
            factor_params: {lookback: 120}
            weight: 1.0
        norm_window: 60
        buckets: [{lt: 0.5, pos: 0.0}, {pos: 1.0}]
        default_pos: 1.0"""
    _expect_exit(lambda: _validate("composite", macro), "macro_score 在 us 下不可用",
                 must_contain=("macro_score",))

    # ⑥ 旧顶层 `screen` → 硬报错 + 迁移缩进（2026-11-11）
    _expect_exit(
        lambda: _load_text("""
name: t_legacy_screen
stock_candidates: {market: us, boards: [all], kind: pool}
screen:
  events: {source: earnings_us, anchor: earn_date}
"""),
        "旧顶层 screen 必须报错",
        must_contain=("screen", "strategy_equity_selection", "para"))

    # ⑦ 旧 `strategy.cash` → 硬报错 + 指到 stock_selection.cash
    _expect_exit(
        lambda: _load_text("""
name: t_legacy_cash
stock_candidates: {market: us, boards: [all], kind: pool}
strategy:
  cash: {park_in: none}
"""),
        "旧 strategy.cash 必须报错",
        must_contain=("strategy_equity_selection", "para"))

    # ⑧ 选股块的未知子块（本支线没有 factors / composite）→ 硬报错
    _expect_exit(
        lambda: _load_text("""
name: t_bad_selection
stock_candidates: {market: us, boards: [all], kind: pool}
strategy_equity_selection:
  method: earnings_trend
  para:
    events: {source: earnings_us, anchor: earn_date}
    composite: {factors: null}
"""),
        "strategy_equity_selection.para 未知子块",
        must_contain=("composite", "events", "confirm", "cash"))

    # ⑨ timings[].bench：非法 key 报错并列出可用；合法 key 通过且被 expand 保留
    _expect_exit(lambda: _validate("composite", bench="QQQ"),
                 "bench=QQQ 不是基准注册表 key",
                 must_contain=("bench", "spx"))
    sp = _validate("composite", bench="spx")
    variants = expand_timings(sp["strategy_timings"]["items"])
    assert len(variants) == 1 and variants[0]["bench"] == "spx", \
        f"expand_timings 必须把 bench 带到变体上：{variants}"
    assert variants[0]["params"].get("bench") is None, \
        "bench 是**档位键**不是 params 子键（写进 params 会被 build_signal 当未知参数）"

    # ⑩ bench=spx 时择时对象换成该基准（meta.object 可证），仓位仍只依赖 t−1
    _, days = _synth_ctx(n=120, seed=11)
    rng = np.random.default_rng(3)
    pool_ret = {d: float(r) for d, r in zip(days, rng.normal(0.0004, 0.011, len(days)))}
    sp_ret = {d: float(r) for d, r in zip(days, rng.normal(0.0002, 0.008, len(days)))}
    pos_sp, meta_sp = et_run.timing_series(sp, days, pool_ret,
                                          bench_rets={"spx": sp_ret})
    assert pos_sp is not None and meta_sp, "bench=spx 档必须产出仓位与 meta"
    assert meta_sp["bench"] == "spx" and "spx" in str(meta_sp["object"]), \
        f"择时对象必须记成 spx 原语等权：{meta_sp.get('object')!r}"
    assert "池内等权净值" not in str(meta_sp["object"]), "填了 bench 就不该再写成池内等权净值"

    # ⑪ 仓位语义：覆盖全部交易日、∈[0,1]、pos[t] 只依赖 t−1 及之前
    ctx, days = _synth_ctx()
    params = {"factors": [{"factor": "ma_slope_ts",
                           "factor_params": {"window": 20, "lag": 5},
                           "weight": 1.0}],
              "norm_window": 60,
              "buckets": [{"lt": 0.5, "pos": 0.0}, {"pos": 1.0}],
              "default_pos": 1.0}
    pos = build_signal("composite", params).position_series(ctx)
    assert list(pos) == days, "position_series 必须覆盖全部交易日（不缺日、不乱序）"
    vals = np.asarray(list(pos.values()), dtype="float64")
    assert np.isfinite(vals).all(), "仓位不得为 NaN（缺数据落 default_pos）"
    assert (vals >= -1e-12).all() and (vals <= 1 + 1e-12).all(), \
        f"仓位必须落在 [0,1]，实际 [{vals.min():.3f}, {vals.max():.3f}]"
    assert set(np.round(vals, 6)) <= {0.0, 1.0}, "buckets 只有两档（0 / 1），不应出现中间仓位"

    # 只改**最后一根** bar：pos 全部不变（若把 shift(1) 丢了，最后一天会跟着变）
    nav2 = dict(ctx.nav)
    last = days[-1]
    nav2[last] = nav2[last] * 2.0
    ctx2 = TimingContext(days, bench_close=nav2, nav=nav2)
    pos2 = build_signal("composite", params).position_series(ctx2)
    same = sum(1 for d in days if abs(pos[d] - pos2[d]) < 1e-12)
    assert same == len(days), (
        f"pos[t] 只能依赖 t−1 及之前：改最后一根 bar 后仍有 {len(days) - same} 天仓位变化"
        "（检查 `positions_from_value` 的 shift(1) 是否被绕过）")

    print("[equity_selection.earnings_event.config_view] ✓ self-test 通过"
          "（composite 接入 / 旧 factor 迁移 / close-only 白名单 / weight_scheme / 市场 /"
          " 旧 screen 与 cash 迁移报错 / 选股块白名单 / bench 白名单与择时对象 / shift 语义）")


def main() -> int:
    _self_test()
    print("[selftest] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
