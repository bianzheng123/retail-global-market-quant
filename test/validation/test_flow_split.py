# -*- coding: utf-8 -*-
"""训练流程第二段自检：`validation.split.DataSplitter`（数据集切分）。

覆盖五件事（都是「换个写法就会改数」的地方）：

  1. **`validation` 判据**：`val_months≥1` → 三分；折月只由 `test_stride_months` 派生（无 single 分支）；
  2. **几何唯一**：`samples()` 的三段区间必须与 `validation.wfo.windows.window` 逐位一致，
     且能通过 `tuning.split_plan.fold_plan` 的结构断言（预热归属也在此校验）；
  3. **执行契约**：`fit()` 只收到训练段（三分时带验证段）、`inference()` 只收到测试段；
  4. **断点续跑**：同 schema 复用不重跑；换 schema 必须重跑；落盘是 `folds/<id>/fold.json`；
  5. **失败隔离 / 跳过**：单样本失败不打断整轮；段长不足记 skipped 且不调策略。

运行：`python test/validation/test_flow_split.py`（也兼容 pytest：函数名 `t_*` 需手动调）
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

from validation.eval_unit import EvalUnit, EvalUnitSet                    # noqa: E402
from validation.split import DataSplitter                          # noqa: E402
from validation.tuning import split_plan as plan_mod               # noqa: E402
from validation.wfo import protocol, windows                       # noqa: E402


# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #
def _days(y0: int, y1: int) -> list:
    """2010~2019、每年 12×2 个交易日（足够切三段，不依赖真实日历）。"""
    out = []
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            for d in (5, 20):
                out.append(f"{y}{m:02d}{d:02d}")
    return sorted(set(out))


# 两段折（train / eval）：`eval_role` 必填，决定 eval 段是「选参」还是「只评一次」
TWO_WAY = {"fold_stride_months": 12, "eval_role": "test",
           "split": {"train_months": 60, "eval_months": 12}}
VALID_WAY = {"fold_stride_months": 12, "eval_role": "valid",
             "split": {"train_months": 60, "eval_months": 12}}
THREE_WAY = VALID_WAY           # 旧三段折的用例统一走「eval 参与选参」口径
STRIDE2 = {"fold_stride_months": 24, "eval_role": "test",
           "split": {"train_months": 60, "eval_months": 12}}


class FakeStrategy:
    """最小策略桩（`structs.strategy.Strategy` 契约）：记录调用、产 [`ret`] 一条日收益曲线。"""

    name = "fake"
    label = "fake"

    def __init__(self, *, ret: float = 0.001, boom_on: str = "") -> None:
        self.ret = ret
        self.boom_on = boom_on
        self.calls = []
        self.trained = []
        self.inferred = []
        self._n_train = 0

    @property
    def params(self):
        return {"ret": self.ret}

    def fit(self, sample, view):
        """拟合只看训练段（`view.train`），返回已拟合的自身。"""
        self.calls.append(("fit", view.train.range, None))
        self.trained.append(len(view.train.days))
        self._n_train = len(view.train.days)
        return self

    def inference(self, sample, view):
        """前向只看评估段（`view.eval`）；已拟合结果只来自同一个 self。"""
        test = view.eval
        self.calls.append(("inference", test.range))
        self.inferred.append(test.range)
        if self.boom_on and test.range[0].startswith(self.boom_on):
            raise SystemExit("boom（故意失败）")
        return {"curves": {"ret": pd.Series({d: self.ret for d in test.days})},
                "picks": {"n_train": self._n_train},
                "extra": {"n_test": len(test.days)}}


# --------------------------------------------------------------------------- #
# 1) validation 判据
# --------------------------------------------------------------------------- #
def t_parse_modes():
    cal = _days(2010, 2019)
    dt = DataSplitter(TWO_WAY, cal, start="20100101", end="20191231")
    plan = dt.parse()
    assert (plan.train_months, plan.eval_months, plan.eval_role) == (60, 12, "test"), plan.describe()
    # 首个可跑折月 = 轴起点月 + train + val + test − 1 = 2010-01 + 60 + 0 + 12 − 1 = 2015-12
    assert plan.fold_months[0] == 201512 and plan.fold_months[-1] == 201912, plan.fold_months

    plan3 = DataSplitter(THREE_WAY, cal, start="20100101", end="20191231").parse()
    assert (plan3.eval_months, plan3.eval_role) == (12, "valid"), plan3.describe()
    assert plan3.fold_months[0] == 201512, plan3.fold_months

    plan_s2 = DataSplitter(STRIDE2, cal, start="20100101", end="20191231").parse()
    assert plan_s2.stride_months == 24 and plan_s2.fold_months == (201512, 201712, 201912), plan_s2.fold_months

    # 缺 split → 明确报错（不静默兜底）
    try:
        DataSplitter({}, cal).parse()
    except SystemExit as exc:
        assert "validation.split" in str(exc)
    else:
        raise AssertionError("缺 validation.split 应报错")
    print("✅ 判据：val_months→二分/三分 / test_stride_months→折数（无 single 分支）")


# --------------------------------------------------------------------------- #
# 2) 几何唯一（与 windows.window 逐位一致 + fold_plan 结构断言）
# --------------------------------------------------------------------------- #
def t_samples_match_windows():
    cal = _days(2010, 2019)
    dt = DataSplitter(TWO_WAY, cal, start="20100101", end="20191231")
    samples = dt.samples()
    assert len(samples) == len(dt.parse().fold_months)
    for s in samples:
        w = windows.window(s.month, cal, 60, 12)
        assert s.train == tuple(w["train"]) and s.eval == tuple(w["eval"]), s.describe()
        assert s.eval is not None
        # fold_plan 会自己断言「折窗口与切出来的三段一致」
        seg = plan_mod.fold_plan(s.to_fold_window(), cal, 0)
        assert seg.range("eval") == s.eval

    s3 = DataSplitter(THREE_WAY, cal, start="20100101", end="20191231").samples()[0]
    w3 = windows.window(s3.month, cal, 60, 12)
    assert s3.eval == tuple(w3["eval"]), s3.describe()

    stride2 = DataSplitter(STRIDE2, cal, start="20100101", end="20191231").samples()
    assert [s.id for s in stride2] == ["fold201512", "fold201712", "fold201912"], stride2.ids()
    assert all(s.kind == "fold" for s in stride2)
    print("✅ 几何：samples() 与 windows.window 逐位一致（折号只由 stride_months 决定）")


# --------------------------------------------------------------------------- #
# 3) 执行契约（fit 只看训练段、inference 只看测试段）
# --------------------------------------------------------------------------- #
def t_split_calls_strategy():
    cal = _days(2010, 2019)
    st = FakeStrategy()
    with tempfile.TemporaryDirectory() as tmp:
        dt = DataSplitter(TWO_WAY, cal, start="20100101", end="20191231", out_dir=tmp)
        res = dt.split(st)
        assert len(res.results) == 5 and not res.fails and not res.skipped, res.describe()
        assert res.ok_ids() == res.ids()
        # 三段互不重叠：训练段止 < 测试段起
        tr = ("", "")
        for call in st.calls:
            if call[0] == "fit":
                tr = call[1]
            else:
                assert tr[1] < call[1][0], "inference 收到了与训练段重叠的区间"
        # 落盘契约
        for s in res.samples:
            fdir = protocol.fold_dir_of(tmp, s.to_fold_window())
            assert os.path.exists(os.path.join(fdir, "fold.json")), fdir
        back = protocol.load_folds(tmp, "split_m1")
        assert len(back) == 5
        oos, overlap = res.oos("ret")
        assert len(oos) > 0 and overlap >= 0
    print("✅ 契约：逐样本 train→inference，产物落 folds/<id>/fold.json")


# --------------------------------------------------------------------------- #
# 4) 断点续跑（同 schema 复用、换 schema 重跑）
# --------------------------------------------------------------------------- #
def t_resume_and_schema():
    cal = _days(2010, 2019)
    with tempfile.TemporaryDirectory() as tmp:
        st1 = FakeStrategy()
        DataSplitter(TWO_WAY, cal, start="20100101", end="20191231", out_dir=tmp).split(st1)
        n1 = len(st1.trained)
        assert n1 == 5

        st2 = FakeStrategy()
        res2 = DataSplitter(TWO_WAY, cal, start="20100101", end="20191231",
                            out_dir=tmp).split(st2)
        assert len(res2.results) == 5
        assert len(st2.trained) == 0, "同 schema 应复用折产物，不重跑"

        st3 = FakeStrategy()
        DataSplitter(TWO_WAY, cal, start="20100101", end="20191231", out_dir=tmp,
                     schema="split_2").split(st3)
        assert len(st3.trained) == 5, "schema 变了必须重跑（否则半新半旧）"

        st4 = FakeStrategy()
        DataSplitter(TWO_WAY, cal, start="20100101", end="20191231", out_dir=tmp,
                     force=True).split(st4)
        assert len(st4.trained) == 5, "force=True 必须忽略已有产物"
    print("✅ 断点：同 schema 复用 / 换 schema 重跑 / force 重跑")


# --------------------------------------------------------------------------- #
# 5) 失败隔离与跳过
# --------------------------------------------------------------------------- #
def t_failure_and_skip():
    cal = _days(2010, 2019)
    with tempfile.TemporaryDirectory() as tmp:
        st = FakeStrategy(boom_on="2018")
        res = DataSplitter(TWO_WAY, cal, start="20100101", end="20191231",
                           out_dir=tmp).split(st)
        assert res.fails == ["fold201812"], res.fails
        assert len(res.results) == 4, "单样本失败不应打断其余折"

        st2 = FakeStrategy()
        res2 = DataSplitter(TWO_WAY, cal, start="20100101", end="20191231",
                            min_test_days=10_000).split(st2)
        assert len(res2.skipped) == 5 and not res2.fails
        assert len(st2.trained) == 0, "跳过样本不应调用策略"
    print("✅ 隔离：失败只记该样本；段长不足记 skipped 且不调策略")


# --------------------------------------------------------------------------- #
# 6) 样本自身的结构断言
# --------------------------------------------------------------------------- #
def t_sample_guards():
    s = EvalUnit(id="fold202012", train=("20140101", "20181231"),
               eval=("20190101", "20191231"), role="test", meta={"month": 202012})
    assert s.month == 202012 and s.to_fold_window().label == "fold202012"
    assert "train" in s.describe()

    for bad in (
        dict(id="", train=("20140101", "20181231"), eval=("20190101", "20191231")),
        dict(id="x", train=("20190101", "20191231"), eval=("20150101", "20151231")),
        dict(id="x", train=("20140101", "20181231"), eval=("20180101", "20181231")),
        dict(id="x", train=("20140101", "20181231"),
             eval=("20190101", "20191231")),
    ):
        try:
            EvalUnit(**bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"非法 Sample 应报错：{bad}")

    try:
        EvalUnitSet([s, EvalUnit(id="fold202012", train=("20140101", "20181231"),
                             eval=("20190101", "20191231"), role="test", meta={"month": 202012})])
    except SystemExit:
        pass
    else:
        raise AssertionError("重复样本 id 应报错")
    print("✅ 样本：区间顺序 / id 唯一 / kind 校验")


if __name__ == "__main__":
    t_parse_modes()
    t_samples_match_windows()
    t_split_calls_strategy()
    t_resume_and_schema()
    t_failure_and_skip()
    t_sample_guards()
    print("\n[validation.split] ✓ 数据集切分自检通过")
