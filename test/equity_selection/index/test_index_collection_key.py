# -*- coding: utf-8 -*-
"""`stock_candidates.collection` 作为**择时对象**的键名归一自检（camelCase / 全小写都要能解析）。

跑法：`python test/equity_selection/index/test_index_collection_key.py`（本目录不放 `__init__.py`）。

回归对象（2026-11-25）：`method: index` 线把 `stock_candidates.collection` 先 `.lower()` 再比
`timing_bench_choices()` 的白名单，而注册表键是 camelCase（`smallFreeCap2k` / `smallFreeCapLiq`），
于是 `collection: smallFreeCap2k` 会报「smallfreecap2k 未知」。官方指数（`hs300` / `cyb`）全小写，
所以存量 14 档择时实验一直没暴露它——只有自建指数会撞上。

| # | 用例 | 期望 |
|---|---|---|
| K1 | `resolve` 写规范 camelCase（smallFreeCap2k） | 通过，回写规范键 |
| K2 | `resolve` 写全小写（smallfreecap2k） | 通过，回写规范键 `smallFreeCap2k` |
| K3 | `validate_method` 写规范 camelCase | 通过 |
| K4 | `validate_method` 写全小写 | 通过 |
| K5 | `build_predict` 输入全小写 | 交付物写规范键 |
| K6 | `from_train_spec` 写全小写 | 研究视图 `index` = 规范键 |
| K7 | 真未知键 | 报错并列出可选值 |
"""
import os
import sys
from types import SimpleNamespace

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.config.stock_candidates import resolve  # noqa: E402
from equity_selection.index.delivery import build_predict, validate_method  # noqa: E402
from equity_selection.index.study import from_train_spec  # noqa: E402

ERRS = []
CANONICAL = "smallFreeCap2k"


def _shape_of(collection: str) -> dict:
    """一份 `kind: index` 的 predict 交付物骨架（`predict` 窗口不写 end）。"""
    return {
        "name": "key-case-probe",
        "stock_candidates": {"kind": "index", "collection": collection, "start": "20170103"},
        "strategy_equity_selection": {"method": "index", "para": {}},
        "strategy_timings": {"items": [{"enabled": False}]},
    }


def _train_spec(collection: str) -> SimpleNamespace:
    """最小 `TrainSpec` 影子：`from_train_spec` 只按属性读这六块，不写盘、不读行情。"""
    return SimpleNamespace(
        name="key-case-probe",
        out_dir="",
        stock_candidates={"kind": "index", "collection": collection,
                          "start": "20170103", "end": "20240101"},
        strategy_equity_selection={"method": "index", "para": {}},
        strategy_timings={"items": [{"enabled": False}]},
        backtest={"cost": 0.001},
        validation={"split": {"train_months": 36, "eval_months": 12},
                    "fold_stride_months": 12, "eval_role": "test"},
        report={},
    )


def _check(label: str, fn) -> None:
    try:
        fn()
    except SystemExit as exc:
        ERRS.append(f"{label}：应通过但报错 —— {str(exc).splitlines()[0][:110]}")
        return
    print(f"  ✓ {label}")


def main() -> int:
    # ---- K1/K2：配置装载层归一到注册表规范键 ----
    def k1() -> None:
        out = resolve({"kind": "index", "collection": CANONICAL,
                       "start": "20170103", "end": "now"}, method="index", window="train")
        assert out["collection"] == CANONICAL, out

    def k2() -> None:
        out = resolve({"kind": "index", "collection": CANONICAL.lower(),
                       "start": "20170103", "end": "now"}, method="index", window="train")
        assert out["collection"] == CANONICAL, out

    _check("K1 resolve 规范 camelCase", k1)
    _check("K2 resolve 全小写 → 规范键", k2)

    # ---- K3/K4：交付物方法级校验（原 `key.lower() not in timing_bench_choices()` 处）----
    def k3() -> None:
        assert validate_method(_shape_of(CANONICAL), where="K3") is True

    def k4() -> None:
        assert validate_method(_shape_of(CANONICAL.lower()), where="K4") is True

    _check("K3 validate_method 规范 camelCase", k3)
    _check("K4 validate_method 全小写", k4)

    # ---- K5：交付物落盘写规范键（下游 IndexStrategy 按注册表 key 精确取指数）----
    def k5() -> None:
        study = SimpleNamespace(name="key-case-probe", index=CANONICAL.lower(),
                                start="20170103", select={}, timings=[{"enabled": False}])
        doc = build_predict(study)
        assert doc["stock_candidates"]["collection"] == CANONICAL, doc["stock_candidates"]

    _check("K5 build_predict 写规范键", k5)

    # ---- K6：研究视图（原 `collection.lower()` 比白名单处）----
    def k6() -> None:
        study = from_train_spec(_train_spec(CANONICAL.lower()))
        assert study.index == CANONICAL, study.index

    _check("K6 from_train_spec 全小写 → 规范键", k6)

    # ---- K7：真未知键仍要报错并列出可选值（不许静默兜底）----
    def k7() -> None:
        try:
            resolve({"kind": "index", "collection": "not-a-bench",
                     "start": "20170103", "end": "now"}, method="index", window="train")
        except SystemExit as exc:
            assert "not-a-bench" in str(exc), str(exc)
            print(f"  ✓ K7 未知键被拒：{str(exc).splitlines()[0][:72]}")
            return
        raise AssertionError("K7：未知键应报错但通过了")

    try:
        k7()
    except AssertionError as exc:
        ERRS.append(str(exc))

    if ERRS:
        print(f"\n✗ {len(ERRS)} 项不通过：")
        for item in ERRS:
            print("  -", item)
        return 1
    print("\n✓ 自检通过（7 项：键名归一 6 项 + 未知键拒绝 1 项）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
