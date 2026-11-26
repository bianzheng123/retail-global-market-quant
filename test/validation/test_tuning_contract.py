# -*- coding: utf-8 -*-
"""三段行为契约自检：`validation.tuning/{plan,method,loop,select}`。

覆盖四件事（都是本次重构最容易出错的地方）：

  1. **划分唯一入口**：`plan.by_ratio / by_years / confirm` 的 `as_dict()` 与
     `validation.split` 逐键一致（换对象不改数）；
  2. **预热归属**：train 用段内前 W 天、valid/test 用前一段尾部 W 天；
     预热装不下 / 段越界必须报错，不静默降级；
  3. **三段行为**：`loop` 只在训练段调 `fit_train`、只调一次 `evaluate_test`、
     二分时 `select_valid` 收到 `valid=None`；`skip_fold` 记 skipped 而不是失败；
  4. **选参规则**：`RankPolicy` 三条旧规则（下限 / 边际 / 字典序平手）逐位一致。

运行：`python test/validation/test_tuning_contract.py`
"""
from __future__ import annotations

import os
import sys
import tempfile

import pandas as pd

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_SRC, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from validation import split as split_mod                     # noqa: E402
from validation.tuning import RankPolicy, SegmentMethod, loop, pick  # noqa: E402
from validation.tuning import split_plan as plan_mod                # noqa: E402
from validation.wfo.protocol import FoldResult, WfoContext  # noqa: E402
from validation.wfo.window_spec import FoldSpec  # noqa: E402


def _days(y0: int, y1: int, per_year: int = 8):
    out = []
    for y in range(y0, y1 + 1):
        for i in range(per_year):
            out.append(f"{y}{(i % 12) + 1:02d}{5 + (i // 12) * 10:02d}")
    return sorted(set(out))


def t_plan_equivalence():
    days = _days(2010, 2019, 12)
    for ratio, warm in (("7:3", 0), ("7:3", 3), ("6:2:2", 3)):
        p = plan_mod.by_ratio(days, ratio, warm, who="t")
        raw = split_mod.split_plan(days, ratio, warm, who="t")
        assert p.as_dict() == raw, f"by_ratio 与 split_plan 不一致（{ratio}/{warm}）"
        assert p["train_eff_days"] == p.eff_days("train")
        assert p.summary() == split_mod.plan_summary(raw)
    py = plan_mod.by_years(days, 5, 1, 2, who="t")
    assert py.as_dict() == split_mod.split_plan_by_years(days, 5, 1, 2, who="t")
    pc = plan_mod.confirm(days, eval_years=2, warmup=0, who="t")
    assert pc.as_dict() == split_mod.tail_holdout_plan(days, eval_years=2, warmup=0, who="t")
    print("✅ 划分：三个构造器与 split.py 逐键一致（换对象不改数）")


def t_warmup_attribution():
    days = _days(2010, 2019, 12)
    p = plan_mod.by_ratio(days, "7:3", 3, who="t")
    # train 预热 = 段内前 3 天；有效区间 = train.days[3:]
    assert p.train.warmup == p.train.days[:3]
    assert p.eff_days("train") == p.train.days[3:]
    # eval 预热 = 训练段尾部 3 天（两段折只有 train / eval）
    assert p.eval.warmup == p.train.days[-3:]
    # 预热装不下 → 必须报错（不静默降级）
    try:
        plan_mod.by_ratio(days, "7:3", 10 ** 6, who="t")
    except SystemExit:
        pass
    else:
        raise AssertionError("预热超过训练段长度时必须报错")
    print("✅ 预热：train 段内头部 / valid·test 取前段尾部；装不下即报错")


class _Fake(SegmentMethod):
    """最小三段实现：只记录调用，不碰行情。折窗口由 `fold_data` 记住（与真实实现同一写法）。"""

    name = "fake"

    def __init__(self, cal, skip=()):
        self._cal = list(cal)
        self._skip = set(skip)
        self.calls = []
        self._fold = None

    def calendar(self):
        return self._cal

    def skip_fold(self, plan):
        if int(plan.eval.days[0][:4]) in self._skip:
            return "太短"
        return None

    def fold_data(self, shared, fold):
        self._fold = fold
        return shared

    def fit_train(self, train):
        self.calls.append(("fit", train.range))
        return {"n": len(train.days)}

    def select_valid(self, fitted, valid):
        self.calls.append(("select", None if valid is None else valid.range))
        return {"chosen": fitted["n"]}

    def evaluate_test(self, chosen, test):
        self.calls.append(("test", test.range))
        s = pd.Series({d: 0.001 for d in test.days}, dtype="float64")
        return FoldResult(window=self._fold, curves={"v": s},
                          picks={"chosen": chosen["chosen"]})


class _FakeTwoWay(_Fake):
    """二分（滚动折）：`select_valid` 必须收到 `valid=None`。"""

    def select_valid(self, fitted, valid):
        assert valid is None, "二分折不应传验证段"
        return super().select_valid(fitted, valid)


def t_loop_contract():
    days = _days(2010, 2019, 12)
    spec = FoldSpec(train_months=60, eval_months=12, eval_role="test",
                    start_month=201612, end_month=201812)
    months = spec.resolve_months()
    with tempfile.TemporaryDirectory() as tmp:
        m = _Fake(days)
        ctx = WfoContext(out_dir=tmp, spec=spec, workers=1, force=True, schema="t1")
        results, fails = loop.run_folds(m, ctx, verbose=False)
        assert not fails, fails
        assert sorted(results) == months, sorted(results)
        kinds = [c[0] for c in m.calls]
        assert kinds.count("fit") == len(months)
        assert kinds.count("select") == len(months)
        assert kinds.count("test") == len(months), "评估段必须只评估一次/折"
        assert all(c[1] is None for c in m.calls if c[0] == "select"), "role=test 时选参在训练段内完成（eval 只评一次）"

        # 断点续跑：同 schema 直接复用，不再调三段
        m.calls.clear()
        ctx_reuse = WfoContext(out_dir=tmp, spec=spec, workers=1, force=False, schema="t1")
        loop.run_folds(m, ctx_reuse, verbose=False)
        assert not m.calls, f"同 schema 应复用折产物，却又跑了 {m.calls[:2]}"

        # schema 变了 → 全部重跑
        ctx2 = WfoContext(out_dir=tmp, spec=spec, workers=1, force=False, schema="t2")
        loop.run_folds(m, ctx2, verbose=False)
        assert len(m.calls) == 3 * len(months), "schema 不一致必须重跑"

        # skip_fold：记 skipped 且不产生曲线
        m2 = _Fake(days, skip=(2017,))
        ctx3 = WfoContext(out_dir=os.path.join(tmp, "skip"), spec=spec, workers=1,
                          force=True, schema="t3")
        res2, fails2 = loop.run_folds(m2, ctx3, verbose=False)
        assert not fails2
        assert res2[201712].extra.get("skipped"), "skip_fold 应标 skipped"
        assert not len(res2[201712].curves), "跳过的折不产生曲线"
        assert len(res2[201612].curves), "其它折照常评估"

        # 二分：select_valid 收到 valid=None
        spec2 = FoldSpec(train_months=60, eval_months=12, eval_role="test",
                         start_month=201612, end_month=201712)
        m3 = _FakeTwoWay(days)
        ctx4 = WfoContext(out_dir=os.path.join(tmp, "two"), spec=spec2, workers=1,
                          force=True, schema="t4")
        res3, fails3 = loop.run_folds(m3, ctx4, verbose=False)
        assert not fails3, fails3
        assert all(w.eval is not None for w in (r.window for r in res3.values())), \
        "role=test： eval 段就是评估段（与 role=valid 的选参段区分）"

    print("✅ 三段契约：fit/select/test 各一次、二分传 valid=None、续跑与 schema 失效、skip 记 skipped")


def t_rank_policy():
    rows = [
        {"label": "a", "perf": {"annual_return": 0.20, "sharpe": 1.0, "max_drawdown": -0.2},
         "enabled": True, "n_factors": 3},
        {"label": "b", "perf": {"annual_return": 0.10, "sharpe": 1.0, "max_drawdown": -0.1},
         "enabled": False, "n_factors": 0},
        {"label": "c", "perf": {"annual_return": 0.30, "sharpe": 0.5, "max_drawdown": -0.3},
         "enabled": True, "n_factors": 5},
    ]
    pol = RankPolicy.from_select({"rank_by": "sharpe", "tie_break": ["calmar"]},
                                 prefer_disabled=True, prefer_fewer_factors=True)
    got = pick(rows, pol, prefix="val")
    assert got.row["label"] == "b", "夏普同为 1.0 时平手优先「不择时」"
    # 年化地板：全不达标 → fallback=True 且仍取最大
    pol2 = RankPolicy(rank_by="sharpe", annual_floor=0.99)
    got2 = pick(rows, pol2, prefix="val")
    # 无偏好时平手保持原顺序（与旧 pandas `idxmax` 取首个最大值一致）
    assert got2.fallback and got2.row["label"] == "a"
    # 风控档：无满足者保留基线
    abl = [{"timings": "none", "stop": None, "val_annual": 0.1, "val_sharpe": 0.5},
           {"timings": "x", "stop": None, "val_annual": 0.1, "val_sharpe": 0.6}]
    pol3 = RankPolicy(rank_by="sharpe", sharpe_margin=0.05,
                      keep_baseline_when_empty=True)
    got3 = pick(abl, pol3, prefix="val", base_annual=0.2, base_sharpe=0.5)
    assert got3.kept_baseline and got3.row["timings"] == "none"
    print("✅ 选参：字典序平手 / 年化地板兜底 / 风控档保留基线")


if __name__ == "__main__":
    t_plan_equivalence()
    t_warmup_attribution()
    t_loop_contract()
    t_rank_policy()
    print("\n[validation.tuning] ✓ 三段行为契约自检通过")
