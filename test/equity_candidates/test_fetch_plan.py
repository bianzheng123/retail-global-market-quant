# -*- coding: utf-8 -*-
"""两维抓数计划（`equity_candidates/fetch/plan.py`）的自检。

覆盖：
  1. 维度一（范围）：市场/板块归一，票名单原样（不并全市场）；
  2. 维度二（属性）：财务表子集 / 资金子任务 / 指数代码注入到步骤 kwargs；
  3. 自建指数：`benches=()` 明确不建、非空逐个建、`None` 走缺省 smallFreeCapLiq；
  4. 参数越界（属性子集不在注册表登记范围）→ 硬失败；
  5. 线上名单为空 → 硬失败（不静默回退全市场）；
  6. `merge_attrs` 的「任一未声明 → 不裁剪」语义。

只读（不联网、不写盘）；跑法：`python test/equity_candidates/test_fetch_plan.py`。
"""
from __future__ import annotations

import importlib
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

plan_mod = importlib.import_module("equity_candidates.fetch.plan")

_FAILS: list = []


def _eq(name, got, want):
    if got == want:
        print(f"  ✓ {name}")
    else:
        _FAILS.append(name)
        print(f"  ✗ {name}: got={got!r} want={want!r}")


def _raises(name, fn, needle=""):
    try:
        fn()
    except SystemExit as e:
        text = str(e)
        if needle and needle not in text:
            _FAILS.append(name)
            print(f"  ✗ {name}: 报错文案缺 {needle!r}：{text[:160]}")
        else:
            print(f"  ✓ {name}")
        return
    except Exception as e:                                    # noqa: BLE001
        _FAILS.append(name)
        print(f"  ✗ {name}: 抛了 {type(e).__name__}（应为 SystemExit）：{e}")
        return
    _FAILS.append(name)
    print(f"  ✗ {name}: 没有报错")


def _step(plan, base):
    return [s for s in plan.steps if s.name == base or s.name.startswith(base + ":")]


def test_two_dims():
    """两维：范围来自 boards/codes，属性来自 attrs。"""
    plan = plan_mod.build_plan(
        boards=("cn_main", "cn_gem"),
        codes=("600519.SH", "000001.SZ", "300750.SZ"),
        attrs={
            "fundamental/cn_finance": {"tasks": ("fina",)},
            "capital/cn_flow": {"tasks": ("moneyflow",)},
            "kline/cn_index": {"codes": ("000300.SH",)},
        },
        benches=("smallFreeCapLiq", "smallCap"),
        needs={"kline", "mv", "fundamental", "capital_flow", "index", "bench_pools"},
        lazy_weekly=True,
    )
    _eq("市场 = cn", plan.markets, ("cn",))
    _eq("板块原样", plan.boards, ("cn_main", "cn_gem"))
    _eq("票名单不并全市场", plan.codes, ("000001.SZ", "300750.SZ", "600519.SH"))

    fund = _step(plan, "fundamental")
    _eq("财务表子集注入", fund[0].kwargs.get("tasks"), ("fina",))
    flow = _step(plan, "capital_flow")
    _eq("资金子任务注入", flow[0].kwargs.get("tasks"), ("moneyflow",))
    idx = _step(plan, "index")
    _eq("指数代码注入", idx[0].kwargs.get("codes"), ("000300.SH",))
    bench = _step(plan, "bench_pools")
    _eq("自建指数逐个建", sorted(s.kwargs.get("name") for s in bench),
        ["smallCap", "smallFreeCapLiq"])
    _eq("plan.to_dict 两维可见", set(plan.to_dict()["attrs"]),
        {"fundamental/cn_finance", "capital/cn_flow", "kline/cn_index"})


def test_benches_semantics():
    base = dict(boards=("cn_main",), codes=("600519.SH",), needs={"kline", "bench_pools"})
    explicit_empty = plan_mod.build_plan(benches=(), **base)
    _eq("benches=() → 明确不建", _step(explicit_empty, "bench_pools"), [])
    default = plan_mod.build_plan(benches=None, **base)
    _eq("benches=None → 缺省 smallFreeCapLiq",
        [s.kwargs.get("name") for s in _step(default, "bench_pools")], ["smallFreeCapLiq"])


def test_attr_param_guard():
    _raises("属性子集参数越界硬失败",
            lambda: plan_mod.build_plan(boards=("cn_main",), codes=("600519.SH",),
                                        attrs={"kline/cn_daily": {"tasks": ("x",)}}),
            "未登记")
    _raises("未登记数据集硬失败",
            lambda: plan_mod.build_plan(boards=("cn_main",), codes=("600519.SH",),
                                        attrs={"nope/dataset": {}}),
            "未在 dataset_registry 登记")


def test_online_requires_scope():
    # 线上「策略没声明板块」→ 计划必须把这件事记成降级（s1_fetch 的 gate 据此在联网前硬失败），
    # 而不是悄悄按市场全部板块 + 全名单抓。
    p = plan_mod.build_plan(markets=("cn",), boards=(), codes=(), online=True)
    _eq("线上未声明板块 → 标记降级（gate 用）", bool(p.degraded), True)
    # 手工路径（online=False）允许兜底，不应抛错
    p2 = plan_mod.build_plan(boards=("cn_main", "cn_gem"), codes=(), allow_universe=False)
    _eq("手工路径按板块成员兜底（不空）", bool(p2.codes), True)
    _eq("兜底不越板块（无科创板 688）",
        any(c.startswith("688") for c in p2.codes), False)


def test_merge_attrs():
    merged = plan_mod.merge_attrs([
        {"fundamental/cn_finance": {"tasks": ("fina",), "_why": ["a:fina"]}},
        {"fundamental/cn_finance": {"tasks": ("income",), "_why": ["b:income"]}},
    ])
    _eq("同数据集子集取并集", merged["fundamental/cn_finance"]["tasks"], ("fina", "income"))
    _eq("任一未声明 → None（不裁剪）",
        plan_mod.merge_attrs([{"kline/cn_daily": {}}, None]), None)


def test_plan_save_shape():
    p = plan_mod.build_plan(boards=("cn_main",), codes=("600519.SH",),
                            attrs={"kline/cn_daily": {}}, needs={"kline"})
    d = p.to_dict()
    _eq("机读 schema", d["schema_version"], "fetch_plan/1")
    _eq("机读含两维与步骤", {"markets", "boards", "attrs", "steps", "degraded"} <= set(d), True)
    _eq("codes 只存数量与前几项（不落全量）", "codes" in d, False)


def main():
    print("[test_fetch_plan] 开始")
    test_two_dims()
    test_benches_semantics()
    test_attr_param_guard()
    test_online_requires_scope()
    test_merge_attrs()
    test_plan_save_shape()
    if _FAILS:
        print(f"[test_fetch_plan] ✗ {len(_FAILS)} 项失败：{_FAILS}")
        return 1
    print("[test_fetch_plan] ✓ 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
