# -*- coding: utf-8 -*-
"""取数横切层（`data/sources/guard.py`）自检 — **不联网、不写业务数据**（只用临时目录）。

覆盖：
  1. `fail_path_of()`：三市场日线的失败清单路径映射，未登记数据集返回空串；
  2. `run()` 的锁成对：正常退出与异常退出都要把引用计数还回 0；
  3. 交易时段拦截：`session.guard` 抛 `SystemExit` 时锁必须已释放（不能把锁留给进程）；
  4. 目标过滤：已退市的进 `delisted`、冷却中的进 `cooling`，只有剩下的进 `targets`；
  5. 自愈：`fail()` 累加次数、`done()` 立刻解除冷却，退出时写回同一份失败清单；
  6. 异常不写回：入口中途抛异常时失败清单保持原样（避免重试把次数重复累加）；
  7. `run_entry()`：参数未在注册表登记的立即报错（不被入口 `**kwargs` 悄悄吃掉）；
     正常调用返回 `FetchResult`，且不直接调入口时也会加锁/释放。

跑法：`python test/data/test_guard.py`（`python test/run_all.py` 也会收）。
"""
import contextlib
import os
import sys
import tempfile
import time

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data.sources import guard  # noqa: E402
from data.sources.fetch_contract import FetchResult  # noqa: E402
from data.store import _data_lock, fail_state, securities  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


@contextlib.contextmanager
def _patch(obj, name, value):
    """极简 monkeypatch（不引 pytest）：临时替换模块属性。"""
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _today():
    return time.strftime("%Y%m%d")


def _fail_file(tmp, name="fail.parquet"):
    return os.path.join(tmp, name)


def case_paths():
    print("[1] 失败清单路径映射")
    _check("cn 日线 → kline_fail", guard.fail_path_of("kline/cn_daily", "cn")
           .endswith("kline_fail.parquet"))
    _check("us 日线 → us_kline_fail", guard.fail_path_of("kline/us_daily", "us")
           .endswith("us_kline_fail.parquet"))
    _check("hk 日线 → hk_kline_fail", guard.fail_path_of("kline/hk_daily", "hk")
           .endswith("hk_kline_fail.parquet"))
    _check("不传市场时按数据集唯一命中", guard.fail_path_of("kline/cn_daily")
           == guard.fail_path_of("kline/cn_daily", "cn"))
    _check("未登记数据集 → 空串（不做冷却记账）",
           guard.fail_path_of("valuation/cn_daily", "cn") == "")


def case_lock_pairing():
    print("[2] 锁成对（正常 / 异常）")
    try:
        with guard.scope("valuation/cn_daily", market="cn", lock=True,
                       market_guard=False) as g:
            _check("进入后持锁 1 层", _data_lock.depth() == 1, str(_data_lock.depth()))
            g.targets = ["x"]
        _check("正常退出后计数归零", _data_lock.depth() == 0, str(_data_lock.depth()))
    except _data_lock.DataLockBusy:
        print("  · 跳过（当前有别的进程在取数，锁被占用）")

    try:
        with guard.scope("valuation/cn_daily", market="cn", lock=True,
                       market_guard=False):
            raise RuntimeError("模拟入口崩掉")
    except RuntimeError:
        pass
    _check("异常退出后计数归零", _data_lock.depth() == 0, str(_data_lock.depth()))

    before = _data_lock.depth()
    with guard.scope("valuation/cn_daily", market="cn", lock=False, market_guard=False):
        pass
    _check("lock=False 不碰锁", _data_lock.depth() == before)


def case_session_guard():
    print("[3] 交易时段拦截（盘中硬失败）")
    from data.freshness import session

    calls = []

    def _boom(markets, **kw):
        calls.append((tuple(markets), kw.get("reason", "")))
        raise SystemExit("[收盘守卫] 模拟盘中")

    with _patch(session, "guard", _boom):
        try:
            with guard.scope("kline/cn_daily", market="cn", lock=True,
                           market_guard=False):
                pass                       # market_guard=False：不该调 session
            _check("market_guard=False 不调收盘守卫", not calls)
        except SystemExit:
            _check("market_guard=False 不应被拦", False)

        try:
            with guard.scope("kline/cn_daily", market="cn", lock=True,
                           market_guard=True):
                pass
            _check("盘中应被拦", False, "没有抛 SystemExit")
        except SystemExit:
            _check("盘中拦截抛 SystemExit", True)
        _check("守卫收到市场与原因", calls and calls[0][0] == ("cn",)
               and "kline/cn_daily" in calls[0][1], str(calls[:1]))
        _check("被拦后锁已释放", _data_lock.depth() == 0, str(_data_lock.depth()))


def case_filter_and_heal():
    print("[4] 退市/冷却过滤 + 自愈写回")
    tmp = tempfile.mkdtemp()
    fp = _fail_file(tmp)
    day = _today()
    fail_state.save(fp, {"B": {"reason": "源脏数据", "fail_count": 2, "last_try_day": day}})

    with _patch(securities, "skip_codes",
                lambda market, codes, target: ([c for c in codes if c != "C"], ["C"])):
        with guard.scope("kline/cn_daily", market="cn", targets=["A", "B", "C"],
                       target_day=day, fail_path=fp, market_guard=False, lock=False) as g:
            _check("冷却中的票被剔除", g.cooling == ["B"], str(g.cooling))
            _check("已退市的票被剔除", g.delisted == ["C"], str(g.delisted))
            _check("只剩该抓的", g.targets == ["A"], str(g.targets))
            _check("skipped 计数", g.skipped == 2, str(g.skipped))
            g.fail("A", "网络超时")
            g.done("B")                    # B 复牌/源恢复 → 立刻解除冷却

    state = fail_state.load(fp)
    _check("失败票被记账", int(state["A"]["fail_count"]) == 1, str(state.get("A")))
    _check("成功票被解除冷却", "B" not in state, str(sorted(state)))
    _check("单标的失败不抛异常（整体由入口决定）", True)


def case_no_flush_on_error():
    print("[5] 异常路径不写回（防重复累加）")
    tmp = tempfile.mkdtemp()
    fp = _fail_file(tmp, "fail2.parquet")
    day = _today()
    fail_state.save(fp, {"A": {"reason": "旧原因", "fail_count": 1, "last_try_day": day}})
    before = fail_state.load(fp)

    try:
        with guard.scope("kline/cn_daily", market="cn", targets=["A"],
                       target_day=day, fail_path=fp, market_guard=False, lock=False) as g:
            g.fail("A", "又失败一次")
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    after = fail_state.load(fp)
    _check("失败清单原样未动", after == before, f"{before} -> {after}")


def case_run_entry():
    print("[6] run_entry：参数校验 + 归一")
    from data.sources import dataset_registry as registry

    seen = {}

    class _FakeMod:
        @staticmethod
        def fetch_meta(**kw):
            seen.update(kw)
            return FetchResult.done("meta/cn_stock_list", rows=len(kw))

    with _patch(registry, "module", lambda key: _FakeMod):
        rep = guard.run_entry("tushare.meta", {"limit": 3}, market_guard=False)
        _check("返回 FetchResult", isinstance(rep, FetchResult))
        _check("参数透传给入口", seen == {"limit": 3}, str(seen))
        _check("dataset 用注册表口径", rep.dataset == "meta/cn_stock_list", rep.dataset)
        _check("加锁已释放", _data_lock.depth() == 0, str(_data_lock.depth()))

        try:
            guard.run_entry("tushare.meta", {"nope": 1}, market_guard=False)
            _check("未登记参数应报错", False, "没有抛 SystemExit")
        except SystemExit as e:
            _check("未登记参数报错并提示登记", "registry" in str(e), str(e))


def main():
    case_paths()
    case_lock_pairing()
    case_session_guard()
    case_filter_and_heal()
    case_no_flush_on_error()
    case_run_entry()
    print("\n全部通过（test/data/test_guard.py）")


if __name__ == "__main__":
    main()
