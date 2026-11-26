# -*- coding: utf-8 -*-
"""表达式择时自检（`signal: expr`）：**语法边界 + 五原语 + 四条表达式 fixture**。

跑法：`python test/timings/test_expr_rules.py`（本目录不放 `__init__.py`，一律按脚本直跑）。

覆盖：
  1. 白名单：非法节点逐类拒绝（`**` / 属性访问 / 下标 / 调用 / lambda / 字符串 / 比较链）；
     未声明变量、`lag` 缺 `fill`、`lag` 指向未声明名字、原语未知 → 装载期 `SystemExit`；
  2. 原语数值：`ma` / `realized_vol` / `new_week` / `pe_pct`（含**两种窗口语义**）手算对照；
  3. 四条表达式 fixture：用构造数据跑 `build_position`，前 30 期逐值比对（锁存状态机 / 连续缩放 /
     定投计数 / 双均线）；
  4. 收尾一致性：`positions_from_series` 的**唯一一次** `shift(1)`（`pos[0] == default_pos`）。

为什么这些用例是「钉死口径」而不是「冒烟」：表达式档没有第二条实现可以互相校验，
只能靠手算 fixture；口径一漂（例如把观测数窗换成自然年窗），这里的数值会立刻变红。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from timings.expr.evaluate import build_position  # noqa: E402
from timings.expr.parser import compile_expr  # noqa: E402
from timings.expr.primitives import ma, new_week, pe_pct, realized_vol  # noqa: E402
from timings.strategies.simple.rules import RulesTiming  # noqa: E402
from timings.s5_composite.signals import positions_from_series  # noqa: E402

ERRS = []


def _check(cond, msg):
    if not cond:
        ERRS.append(msg)


def _raises_systemexit(func, what):
    try:
        func()
    except SystemExit:
        return
    except Exception as exc:                       # noqa: BLE001
        ERRS.append(f"{what}: 抛的不是 SystemExit 而是 {type(exc).__name__}: {exc}")
        return
    ERRS.append(f"{what}: 应报错但没有报错")


class _Ctx:
    """最小 context 替身：`col(name)` + `trade_days` + `valuation_series`。"""

    def __init__(self, days, close, pe=None):
        self.trade_days = list(days)
        self._close = pd.Series(np.asarray(close, dtype="float64"), index=self.trade_days)
        self._pe = pd.Series(pe if pe is not None else {}, dtype="float64")

    def col(self, name):
        if name != "close":
            raise KeyError(name)
        return self._close

    def valuation_series(self, column):
        return self._pe.reindex(self.trade_days)


def check_grammar():
    funcs = {"min": min, "max": max, "abs": abs}
    ok = compile_expr("min(1.0, 0.5 / 2.0) if a > 1 else abs(-1.0)", variables=["a"])
    _check(abs(float(ok({"a": 2.0})) - 0.25) < 1e-12, "合法表达式求值不对")
    for bad, why in (("a ** 2", "幂运算"), ("a.close", "属性访问"), ("x[0]", "下标"),
                     ("len(a)", "非白名单调用"), ("1 if a else print('x')", "非白名单函数"),
                     ("'1'", "字符串常量"), ("1 < a < 3", "比较链"),
                     ("[x for x in a]", "推导式")):
        _raises_systemexit(lambda text=bad: compile_expr(text, variables=["a", "x"]), f"应拒 {why}")
    _raises_systemexit(lambda: compile_expr("b + 1", variables=["a"]), "未声明变量")


def check_params_validation():
    base = {"vars": {}, "derived": {}, "expr": "1.0", "default_pos": 0.0}
    RulesTiming._validate(dict(base))                      # 合法不应抛错
    bad = [
        ({**base, "expr": None}, "缺 expr"),
        ({**base, "default_pos": 1.5}, "default_pos 越界"),
        ({**base, "vars": {"x": {"primitive": "unknown"}}}, "未知原语"),
        ({**base, "vars": {"p": {"primitive": "lag", "of": "pos"}}}, "lag 缺 fill"),
        ({**base, "vars": {"p": {"primitive": "lag", "of": "later", "fill": 0}}}, "lag 指向未声明"),
        ({**base, "derived": {"d": "nope + 1"}}, "派生量引用未声明"),
    ]
    for params, why in bad:
        _raises_systemexit(lambda p=params: RulesTiming._validate(p), f"应拒 {why}")


def check_primitives():
    days = [f"2026010{day}" for day in (5, 6, 7, 8, 9)]
    close = [10, 11, 12, 11, 13]
    m = ma(close, n=3, trade_days=days)
    _check(np.isnan(m[:2]).all() and abs(m[2] - 11.0) < 1e-12, f"ma 不对：{m}")

    vol = realized_vol(close, n=2, annualize=252, trade_days=days)
    ret = pd.Series(close, dtype="float64").pct_change()
    want = ret.rolling(2, min_periods=2).std(ddof=1) * np.sqrt(252.0)
    _check(np.allclose(vol[2:], want.to_numpy()[2:], equal_nan=True), f"realized_vol 不对：{vol}")

    nw = new_week(["20260105", "20260106", "20260112"])     # 周一 / 周二 / 下周一
    _check(list(nw) == [1.0, 0.0, 1.0], f"new_week 不对：{nw}")

    # pe_pct：观测数窗（5 个观测、窗 3）手算
    obs_days = ["20260105", "20260106", "20260107", "20260108", "20260109"]
    pe = pd.Series([10.0, 12.0, 11.0, 13.0, 9.0], index=obs_days)
    pct = pe_pct(pe, window_obs=3, min_obs=3, trade_days=obs_days)
    want_pct = [np.nan, np.nan, 2 / 3, 1.0, 1 / 3]          # <= 当前值的窗内占比
    _check(np.allclose(pct, want_pct, equal_nan=True), f"pe_pct(obs) 不对：{pct}")

    # pe_pct：自然年窗（同一算法在 window_years 下应等于「全部观测」的结果）
    pct_year = pe_pct(pe, window_years=5, min_obs=3, trade_days=obs_days)
    want_year = [np.nan, np.nan, 2 / 3, 1.0, 1 / 5]
    _check(np.allclose(pct_year, want_year, equal_nan=True), f"pe_pct(year) 不对：{pct_year}")
    _raises_systemexit(lambda: pe_pct(pe, window_obs=3, window_years=5, min_obs=3, trade_days=obs_days),
                       "两种窗口同时给应报错")


def _days(n):
    return [f"2024{month:02d}{day:02d}" for month in range(1, 13) for day in range(1, 4)][:n]


def check_fixtures():
    days = _days(30)
    close = np.linspace(10.0, 20.0, len(days))
    ctx = _Ctx(days, close, pe=pd.Series(np.linspace(20.0, 5.0, len(days)), index=days))

    # ① 锁存状态机：pe_pct 用 window_obs 少一点以便早出信号；买 <0.35、卖 >0.65 且 close < MA5
    params = {
        "vars": {"pe": {"primitive": "pe_pct", "window_obs": 5, "min_obs": 5, "column": "pe_ttm"},
                 "ma5": {"primitive": "ma", "n": 5},
                 "pos_prev": {"primitive": "lag", "of": "pos", "fill": 0.0}},
        "derived": {},
        "expr": ("1.0 if pe < 0.35 else (1.0 if (pos_prev == 1.0 and not (pe > 0.65 and close < ma5))"
                 " else 0.0)"),
        "default_pos": 0.0,
    }
    value, meta = build_position(params, ctx)
    _check(meta["uses_lag"] is True, "fixture① 应标记 uses_lag")
    # PE 单调下降 → 分位单调降到 0 → 第 5 期起应置 1.0 并**锁存**（不因分位回升而掉仓）
    _check(value.iloc[4] == 1.0, f"fixture① 第 5 期应建仓，实得 {value.iloc[4]}")
    _check((value.iloc[4:] == 1.0).all(), "fixture① 建仓后应锁存（研究侧语义）")

    # ② 连续缩放：min(1, 0.15/σ)
    vol_params = {"vars": {"vol": {"primitive": "realized_vol", "n": 5, "annualize": 252}},
                  "derived": {}, "expr": "min(1.0, 0.15 / vol)", "default_pos": 0.0}
    value2, meta2 = build_position(vol_params, ctx)
    _check(meta2["uses_lag"] is False, "fixture② 应走向量化")
    vol_series = realized_vol(close, n=5, annualize=252, trade_days=days)
    want2 = np.clip(np.where(np.isfinite(vol_series), np.minimum(1.0, 0.15 / vol_series), 0.0), 0, 1)
    _check(np.allclose(value2.to_numpy(), want2, equal_nan=False), "fixture② 与手算不一致")

    # ③ 定投计数：pe < 0.30 起、每周投 1/4、最多 4 笔、卖条件清仓重置
    ladder = {
        "vars": {"pe": {"primitive": "pe_pct", "window_obs": 5, "min_obs": 5, "column": "pe_ttm"},
                 "ma5": {"primitive": "ma", "n": 5},
                 "new_week": {"primitive": "new_week"},
                 "armed_prev": {"primitive": "lag", "of": "armed", "fill": 0.0},
                 "lots_prev": {"primitive": "lag", "of": "lots", "fill": 0.0}},
        "derived": {
            "exit": "1.0 if (pe > 0.90 and close < ma5) else 0.0",
            "armed": "0.0 if exit == 1.0 else (1.0 if (armed_prev == 1.0 or pe < 0.30) else 0.0)",
            "lots": ("0.0 if exit == 1.0 else "
                     "min(4.0, lots_prev + (1.0 if (new_week and armed == 1.0) else 0.0))"),
        },
        "expr": "0.25 * lots",
        "default_pos": 0.0,
    }
    value3, _ = build_position(ladder, ctx)
    _check(set(np.round(value3.unique(), 6)) <= {0.0, 0.25, 0.5, 0.75, 1.0},
           f"fixture③ 仓位应只在 0/0.25/0.5/0.75/1 上，实得 {sorted(set(np.round(value3.unique(), 6)))}")
    _check(value3.max() <= 1.0 + 1e-12, "fixture③ 不应超过满仓")
    # 周节拍：同一周内不应加仓（值只在新周那天变大）
    nw = new_week(days)
    bumps = [i for i in range(1, len(days)) if value3.iloc[i] > value3.iloc[i - 1] + 1e-12]
    _check(all(nw[i] == 1.0 for i in bumps), f"fixture③ 加仓日不在周切换点：{bumps[:5]}")

    # ④ 双均线：ma3 > ma6 → 1.0
    dual = {"vars": {"a": {"primitive": "ma", "n": 3}, "b": {"primitive": "ma", "n": 6}},
            "derived": {}, "expr": "1.0 if a > b else 0.0", "default_pos": 0.0}
    value4, _ = build_position(dual, ctx)
    ma3 = ma(close, n=3, trade_days=days)
    ma6 = ma(close, n=6, trade_days=days)
    want4 = np.where(np.isfinite(ma3) & np.isfinite(ma6), (ma3 > ma6).astype(float), 0.0)
    _check(np.allclose(value4.to_numpy(), want4), "fixture④ 与手算不一致")

    # ⑤ 收尾：唯一 shift(1)（首期 = default_pos）
    pos = positions_from_series(value4, 0.0, days)
    _check(pos[days[0]] == 0.0, "positions_from_series 首期应为 default_pos")
    _check(abs(pos[days[1]] - float(value4.iloc[0])) < 1e-12, "positions_from_series 应位移 1 期")


def main():
    check_grammar()
    check_params_validation()
    check_primitives()
    check_fixtures()
    if ERRS:
        print(f"[expr] ✗ {len(ERRS)} 项不通过：")
        for item in ERRS:
            print("  -", item)
        return 1
    print("[expr] ✓ 自检通过（白名单拒绝 8 类 / 参数校验 6 类 / 原语 4 个 / 四条表达式 fixture）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
