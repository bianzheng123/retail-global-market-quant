# -*- coding: utf-8 -*-
"""第 2 步：「给数字」的只读上下文（`src/inference/s2_data.py`）。

跑法：`python test/inference/test_s2_data.py`（`python test/run_all.py` 自动收集）。

**不读 `data/`**：`wide_store.load` 用假 DataFrame 打桩，所以本文件可在任何机器上跑。

覆盖：
  1. **时点纪律**：`asof` 之后的行一律读不到（`_clip` 与 `wide()` 两条路径都验）
  2. `asof` 为空 = 不截断（线上日常链路）
  3. 交易日序列按 `asof` 收口（`end` 给得比 `asof` 晚也不越界）
  4. `option()` 点号取配置；`clear_cache()` 使旧切片失效
  5. `build_data_context` 按策略列表汇总市场（空回退 `cn`）
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd  # noqa: E402

import inference.s2_data as s2  # noqa: E402


def _frame():
    return pd.DataFrame(
        {"AAA": [1.0, 2.0, 3.0], "BBB": [4.0, 5.0, 6.0]},
        index=["20261104", "20261105", "20261106"],
    )


class _StubStore:
    """把 `data.store.wide_store.load` 换成返回固定 DataFrame。"""

    def __init__(self, frame):
        self.frame = frame
        self.calls = 0

    def __enter__(self):
        from data.store import wide_store

        self._mod = wide_store
        self._orig = wide_store.load

        def fake_load(name, days=None, codes=None, **kw):
            self.calls += 1
            return self.frame.copy()

        wide_store.load = fake_load
        return self

    def __exit__(self, *exc):
        self._mod.load = self._orig
        return False


def test_clip_drops_future_rows():
    df = _frame()
    assert list(s2._clip(df, "20261105").index) == ["20261104", "20261105"]
    assert list(s2._clip(df, "20261106").index) == ["20261104", "20261105", "20261106"]


def test_clip_noop_when_asof_empty():
    df = _frame()
    assert list(s2._clip(df, "").index) == ["20261104", "20261105", "20261106"]


def test_wide_is_clipped_to_asof():
    with _StubStore(_frame()):
        ctx = s2.DataContext(asof="20261105", markets=("cn",))
        got = ctx.wide("raw_close")
        assert list(got.index) == ["20261104", "20261105"], "asof 之后的行必须不可见"


def test_wide_unclipped_when_asof_empty():
    with _StubStore(_frame()):
        ctx = s2.DataContext(asof="", markets=("cn",))
        assert len(ctx.wide("raw_close")) == 3


def test_wide_cache_and_clear():
    with _StubStore(_frame()) as store:
        ctx = s2.DataContext(asof="20261106", markets=("cn",))
        ctx.wide("raw_close")
        ctx.wide("raw_close")
        assert store.calls == 1, "同一进程同一切片应命中缓存"
        ctx.clear_cache()
        ctx.wide("raw_close")
        assert store.calls == 2


def test_trade_days_capped_by_asof():
    ctx = s2.DataContext(asof="20261105", markets=("cn",))
    days = ctx.trade_days("cn", start="20260101", end="20261231")
    assert days, "交易日历应可用"
    assert max(days) <= "20261105", "end 给得比 asof 晚也不能越界"
    assert min(days) >= "20260101"


def test_option_dotted_path():
    """点号路径读法（线上唯一的跨策略配置 = `markets.<市场>.data_ready_at`）。"""
    ctx = s2.DataContext(options={"markets": {"cn": {"data_ready_at": "18:30"}}})
    assert ctx.option("markets.cn.data_ready_at") == "18:30"
    assert ctx.option("missing.key", 7) == 7


def test_build_data_context_markets():
    class _Ref:
        def __init__(self, m):
            self.market = m

    ctx = s2.build_data_context([_Ref("cn"), _Ref("us"), _Ref("cn")], asof="2026-11-05",
                                options={"a": 1})
    assert ctx.markets == ("cn", "us")
    assert ctx.asof == "20261105"                       # 归一成 8 位
    assert ctx.option("a") == 1
    assert s2.build_data_context([]).markets == ("cn",)  # 空回退 cn


def main() -> int:
    cases = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in cases:
        try:
            fn()
            print(f"  ✓ {name}")
        except AssertionError as e:
            failed.append(name)
            print(f"  ✗ {name}: {e}")
    print(f"[inference.s2_data] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
