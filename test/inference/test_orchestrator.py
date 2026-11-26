# -*- coding: utf-8 -*-
"""四步流水线编排自检（`src/inference/orchestrator.py`）：串联 / 失败隔离 / 两态。

2026-11-13 起只有 `ok` / `failed`：数据落后、`MarketDataUnavailable`、宽表守卫不通过一律 `failed`。

跑法：`python test/inference/test_orchestrator.py`（`python test/run_all.py` 自动收集）。

**全部打桩**：不抓数（`fetch=False`）、不读 `data/`、不写盘、不发信。
策略实现用 `sys.modules` 里注册的假模块（`test_fake_inference_api`），所以本文件
不会 import 任何真实策略包——也正因为如此，它同时证明了「新增一条策略线不需要改
`src/inference/`」：只要模块按契约提供 `STRATEGY` / `fetch_request` / `predict` 就能跑。

覆盖：
  1. `s4_position` 的时点口径（已收盘才计入当天）与滞后交易日数
  2. 单条策略失败（SystemExit）只标 failed，其余照出（**旧入口会整轮中止**）
  3. 数据落后 → `failed` + 「本次无可用信号」+ 该策略自己的补数命令
  4. `predict` 抛普通异常 → `failed`（带异常类型，便于排障）
  5. 策略抛 `common.error.market.MarketDataUnavailable` → `failed`（没有可执行数据）
  6. 策略自己声明的 `post_check` 非空 → `failed`（多因子宽表守卫走这条）
  7. 写出不合规契约 → 降级 `failed`（绝不让下游拿到坏结构）
  8. `fetch=False` 时不抓数、`RunReport.to_dict()` 结构完整
  9. **交付物目录即登记**：`predict/<名>/predict.yaml` 一放就能被发现（2026-11-13 起没有登记表）
 10. method 没有推理实现（如 `index`）→ 直接报错，不静默少一条信号
"""
import datetime as dt
import os
import sys
import types
from zoneinfo import ZoneInfo

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import inference.orchestrator as orch  # noqa: E402
import inference.registry as registry_mod  # noqa: E402
import inference.s4_position as s4  # noqa: E402
from common.error.market import MarketDataUnavailable  # noqa: E402
from inference.contract import STATUS_FAILED, STATUS_OK  # noqa: E402
from inference.discover import Registry, discover  # noqa: E402
from inference.s3_strategy import StrategyRef  # noqa: E402

_NY = ZoneInfo("America/New_York")
_IMPL = "test_fake_inference_api"
#: 推理层参数快照（2026-11-13 起没有判定项：新鲜度零容忍是固定口径）
_PARAMS: dict = {}


class _Unavailable(MarketDataUnavailable):
    """假策略抛的「数据不可用」：统一异常族的子类（编排层一次 isinstance 判定）。"""


def _install(sched, *, kind="fake", max_stock_weight=1.0, post_check=""):
    """把假策略模块塞进 `sys.modules`（`sched` = {策略名: (模式, payload)}）。"""
    mod = types.ModuleType(_IMPL)
    mod.STRATEGY = {"kind": kind, "label": "假线", "market": "us",
                    "max_stock_weight": max_stock_weight, "replay": True, "priority": 10}

    def fetch_request(ref):
        return {"markets": [ref.market], "steps": ["kline"]}

    def prepare(data, ref, *, fetch=True):
        mode, _ = sched.get(ref.name, ("ok", None))
        if mode == "prepare_fail":
            raise SystemExit("参数真身已过期：请按因子档重训")
        return ["prepare ok"]

    def predict(data, ref, *, asof=None):
        mode, payload = sched.get(ref.name, ("ok", None))
        if mode == "predict_fail":
            raise ValueError("池为空")
        if mode == "unavailable":
            raise _Unavailable("本地无可用行情")
        return payload or {}

    def post_check_fn(ref, result):
        return post_check

    mod.fetch_request = fetch_request
    mod.prepare = prepare
    mod.predict = predict
    if post_check:
        mod.post_check = post_check_fn
    sys.modules[_IMPL] = mod
    registry_mod.clear_cache()
    return mod


def _ref(name, market="us"):
    return StrategyRef(name=name, impl=_IMPL, market=market,
                       config="/tmp/%s.yaml" % name,
                       result_dir="/tmp/%s" % name, source="x/%s.yaml" % name)


def _weights(*, asof="20261106", stock=1.0, positions=(0.6, 0.4)):
    """策略 `predict()` 应返回的形状（dict，不是 StrategySignal）。"""
    return {
        "asof": asof,
        "holdings": [{"rank": i + 1, "code": "AAA%d" % i, "name": "",
                      "position": p} for i, p in enumerate(positions)],
        "stock_weight": stock,
        "cash_weight": 1.0 - stock,
        "is_rebalance": None,
        "notes": ["一条策略提示"],
    }


def _run(sched, refs, *, now=None, params=None, post_check=""):
    _install(sched, post_check=post_check)
    reg = Registry(root="/tmp", refs=list(refs),
                   params_source="config/inference/data_ready.yaml")
    return orch.run_daily_signals(
        market="all", fetch=False, params=dict(params or _PARAMS), registry=reg,
        now=now or dt.datetime(2026, 11, 7, 18, 30, tzinfo=_NY))


# --------------------------------------------------------------------------- #
# 1. 时点口径
# --------------------------------------------------------------------------- #
def test_latest_closed_day_cn_before_and_after_close():
    days = ["20261104", "20261105", "20261106"]
    sh = ZoneInfo("Asia/Shanghai")
    before = dt.datetime(2026, 11, 6, 10, 0, tzinfo=sh)
    after = dt.datetime(2026, 11, 6, 16, 0, tzinfo=sh)
    assert s4._latest_closed_day("cn", now=before, trade_days=days) == "20261105"
    assert s4._latest_closed_day("cn", now=after, trade_days=days) == "20261106"


def test_latest_closed_day_us_respects_close_hour():
    before = dt.datetime(2026, 11, 6, 10, 0, tzinfo=_NY)      # 周五盘中
    after = dt.datetime(2026, 11, 6, 17, 0, tzinfo=_NY)       # 周五收盘后
    assert s4._latest_closed_day("us", now=before) == "20261105"
    assert s4._latest_closed_day("us", now=after) == "20261106"


def test_lag_days_counts_trade_days():
    """交易日计数：尺子在数据层（`Freshness.lag`），这里注入日历与最近收盘日。"""
    from data.freshness.freshness import Freshness

    fresh = Freshness()
    fresh._trade_days = lambda: ["20261102", "20261103", "20261104", "20261105", "20261106"]
    fresh._latest_closed = lambda *a, **k: "20261106"
    assert fresh.lag("20261104", market="cn") == 2


# --------------------------------------------------------------------------- #
# 2-8. 编排语义
# --------------------------------------------------------------------------- #
def test_failure_is_isolated():
    sched = {"坏了": ("prepare_fail", None), "正常": ("ok", _weights())}
    rep = _run(sched, [_ref("坏了"), _ref("正常")])
    counts = rep.counts()
    assert counts[STATUS_FAILED] == 1 and counts[STATUS_OK] == 1
    bad = rep.by_strategy("坏了")
    assert "重训" in bad.error
    good = rep.by_strategy("正常")
    assert good.n_holdings() == 2
    assert abs(good.stock_weight - 1.0) < 1e-9 and abs(good.cash_weight) < 1e-9
    assert good.notes and "一条策略提示" in good.notes


def test_failed_when_data_lags():
    # 11-07（周六）美东：最近已收盘 = 11-06（周五）；信号日 11-05 → 落后 1 个交易日
    sched = {"旧数据": ("ok", _weights(asof="20261105"))}
    rep = _run(sched, [_ref("旧数据")])
    sig = rep.by_strategy("旧数据")
    assert sig.status == STATUS_FAILED
    assert "本次无可用信号" in sig.error
    assert "补数" in sig.error
    assert sig.latest_trade_day == "20261106"


def test_predict_exception_becomes_failed():
    rep = _run({"池空": ("predict_fail", None)}, [_ref("池空")])
    sig = rep.by_strategy("池空")
    assert sig.status == STATUS_FAILED
    assert "ValueError" in sig.error and "池为空" in sig.error


def test_data_unavailable_becomes_failed():
    """策略抛 `MarketDataUnavailable` → 两态下同样是 failed（没有可执行数据），error 保留原因。"""
    rep = _run({"没行情": ("unavailable", None)}, [_ref("没行情")])
    sig = rep.by_strategy("没行情")
    assert sig.status == STATUS_FAILED
    assert "本地无可用行情" in sig.error


def test_post_check_becomes_failed():
    rep = _run({"守卫": ("ok", _weights())}, [_ref("守卫")],
               post_check="宽表末交易日落后：本次无可用信号\n  修：python scripts/fetch.py refresh")
    sig = rep.by_strategy("守卫")
    assert sig.status == STATUS_FAILED
    assert "宽表末交易日落后" in sig.error


def test_bad_contract_is_downgraded():
    """策略给出个股仓位之和 0.5 的「正常」信号 → 必须降级 failed。"""
    rep = _run({"坏契约": ("ok", _weights(positions=(0.3, 0.2)))}, [_ref("坏契约")])
    sig = rep.by_strategy("坏契约")
    assert sig.status == STATUS_FAILED
    assert "契约自检失败" in sig.error


def test_all_failed_flag_and_dict():
    sched = {"a": ("prepare_fail", None), "b": ("predict_fail", None)}
    rep = _run(sched, [_ref("a"), _ref("b")])
    assert rep.all_failed() is True
    payload = rep.to_dict()
    assert payload["counts"][STATUS_FAILED] == 2
    assert payload["fetch"]["skipped"].startswith("--no-fetch")
    assert payload["schema_version"]
    assert all(s["schema_version"] for s in payload["signals"])
    # 失败信号也带策略自报的标签（报告不用认识具体策略）
    assert payload["signals"][0]["provenance"]["label"] == "假线"


# --------------------------------------------------------------------------- #
# 9. 交付物目录即登记（2026-11-13 起没有登记表）
# --------------------------------------------------------------------------- #
def test_new_line_only_needs_delivery_dir():
    """在 `predict/` 下放一个交付物目录（+ METHOD_IMPL 一行）→ 就能被发现并跑通。

    这条用例守的是新契约：**策略清单不再由配置维护**。发现只需要
    「目录里有 predict.yaml」+「method 在 METHOD_IMPL 里」，不改 `discover.py` 的逻辑。
    """
    import tempfile

    _install({"新线": ("ok", _weights())})
    registry_mod.METHOD_IMPL["fake_line"] = _IMPL          # 模拟「新线在自己的包里有 inference_api」
    try:
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "新线"))
            with open(os.path.join(root, "新线", "predict.yaml"), "w", encoding="utf-8") as f:
                f.write("name: 新线\n"
                        "stock_candidates:\n  market: us\n"
                        "strategy_equity_selection:\n  method: fake_line\n")
            reg = discover(root=root)
            assert reg.names() == ["新线"], reg.notes
            assert reg.refs[0].impl == _IMPL
            assert reg.refs[0].market == "us"
            assert reg.refs[0].market_inferred is False
            rep = orch.run_daily_signals(fetch=False, params=dict(_PARAMS), registry=reg,
                                         refs=reg.refs,
                                         now=dt.datetime(2026, 11, 7, 18, 30, tzinfo=_NY))
            assert rep.by_strategy("新线").status == STATUS_OK
    finally:
        registry_mod.METHOD_IMPL.pop("fake_line", None)


def test_unknown_method_fails_loudly():
    """`predict/` 下的交付物 method 没有推理实现 → 直接报错（不静默少一条线上信号）。"""
    import tempfile

    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "坏策略"))
        with open(os.path.join(root, "坏策略", "predict.yaml"), "w", encoding="utf-8") as f:
            f.write("name: 坏策略\n"
                    "stock_candidates:\n  market: cn\n"
                    "strategy_equity_selection:\n  method: nosuch\n")
        try:
            discover(root=root)
        except SystemExit as e:
            assert "nosuch" in str(e)
            return
        raise AssertionError("method=nosuch 没有推理实现，应当报错")


def main() -> int:
    cases = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    try:
        for name, fn in cases:
            try:
                fn()
                print(f"  ✓ {name}")
            except AssertionError as e:
                failed.append(name)
                print(f"  ✗ {name}: {e}")
    finally:
        sys.modules.pop(_IMPL, None)
        registry_mod.clear_cache()
    print(f"[inference.orchestrator] {len(cases) - len(failed)}/{len(cases)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
