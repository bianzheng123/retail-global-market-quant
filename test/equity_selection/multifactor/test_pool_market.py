# -*- coding: utf-8 -*-
"""池口径自检：**先市场、后板块短名** + 门槛条件按市场本币（2026-11-03 用户规则）。

跑法：`python test/equity_selection/multifactor/test_pool_market.py`（本目录不放 `__init__.py`）。

覆盖：
  1. 短名映射（cn/us/hk + `all`）与全局名的内部表示不变；
  2. `stock_candidates` 缺 `market` / 非法 market / boards 缺写 → 快速失败；
  3. 跨市场写法（别的市场的短名、带前缀的全局名）→ 报错并指路；
  4. 单位按市场本币：cn 元/万元/亿元、us 美元、hk 港元；写错币种当场报错；
  5. us/hk 写 filters → 「门槛条件未接入」（币种校验先于它，便于区分是写错还是没开）；
  6. A 股缺 `filters` 仍注入默认池「小市值低流动指数」（口径零漂移）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.contract import board as board_mod  # noqa: E402
from equity_candidates import resolve as pools_mod  # noqa: E402
from equity_selection.multifactor.config.adapter import parse_pool_spec  # noqa: E402
from benchmark.custom import rules as smallfreecapliq_mod  # noqa: E402  # 默认池口径真身（2026-11-12 在 benchmark/custom/rules.py）


def _expect_exit(label, fn, needle=""):
    """期望 SystemExit；返回 True=符合预期。`needle` 用来确认报错点在正确的地方。"""
    try:
        fn()
    except SystemExit as e:
        if needle and needle not in str(e):
            print(f"[pool_market] ✗ {label}：报错文案缺少 {needle!r}（实际：{e}）")
            return False
        return True
    print(f"[pool_market] ✗ {label}：应报错但没有报错")
    return False


def main() -> int:
    ok = True

    def check(cond, msg):
        nonlocal ok
        if not cond:
            print(f"[pool_market] ✗ {msg}")
            ok = False

    # ---- 1) 短名 -> 全局名 ----
    check(board_mod.normalize_boards_in("cn", ["main", "gem"]) == ("cn_main", "cn_gem"),
          "cn 短名映射错误")
    check(board_mod.normalize_boards_in("hk", ["main"]) == ("hk_main",),
          "hk main 应映射到 hk_main（与 cn main 消歧）")
    check(board_mod.normalize_boards_in("us", "all") == ("us_all",),
          "us 逗号串映射错误（美股只有 all）")
    check(board_mod.normalize_boards_in("us", ["all"]) == board_mod.US_BOARDS,
          "all 应展开为本市场全部板块")
    check(board_mod.short_boards_of("cn") == ("main", "gem", "star", "bj"),
          "cn 短名清单错误")
    check(board_mod.short_boards_of("us") == ("all",),
          "us 短名清单应只有 all")
    check(set(board_mod.SHORT_BOARDS) == {"main", "gem", "star", "bj", "all"},
          "SHORT_BOARDS 应是各市场短名并集")

    # ---- 2) A 股只准引用自建指数（2026-11-13 用户定稿）；非 A 股仍内联 ----
    ok &= _expect_exit("A 股写内联池（旧写法已下线）",
                       lambda: parse_pool_spec({"market": "cn", "boards": ["main"]}),
                       "没有 collection")
    ok &= _expect_exit("collection 不存在",
                       lambda: parse_pool_spec({"collection": "nope"}), "不存在")
    ok &= _expect_exit("非 A 股短名跨市场",
                       lambda: parse_pool_spec({"market": "us", "boards": ["main"]}),
                       "一个池只能覆盖一个市场")

    # ---- 3) 单位按市场本币（换算因子不变，只换词） ----
    check(pools_mod.units_of("cn", "circ_mv") == {"元": 1e-4, "万元": 1.0, "亿元": 1e4},
          "cn 市值单位表错误")
    check(pools_mod.units_of("us", "circ_mv") == {"美元": 1e-4, "万美元": 1.0, "亿美元": 1e4},
          "us 市值单位表错误")
    check(pools_mod.units_of("hk", "avg_amount")["亿港元"] == 1e5,
          "hk 成交额单位换算错误")
    # 2026-11-11 起 `normalize_filters` 返回**表达式树**（纯 all 也是 `{"all": [...]}`），
    # 取叶子要经 `filters_flat`（等价旧版扁平列表语义）。
    cn_t = pools_mod.normalize_filters(
        [{"field": "circ_mv", "op": "<", "value": 50, "unit": "亿元"}], market="cn")
    cn_f = pools_mod.filters_flat(cn_t)
    check(cn_f[0]["value"] == 500000.0 and cn_f[0]["unit"] == "万元",
          "落盘单位应是万元（归一后 value=500000）")
    ok &= _expect_exit(
        "cn 池写美元",
        lambda: pools_mod.normalize_filters(
            [{"field": "circ_mv", "op": "<", "value": 50, "unit": "亿美元"}], market="cn"),
        "unit='亿美元' 不支持")
    ok &= _expect_exit(
        "us 池写人民币",
        lambda: pools_mod.normalize_filters(
            [{"field": "circ_mv", "op": "<", "value": 50, "unit": "亿元"}], market="us"),
        "unit='亿元' 不支持")
    # 币种对、但**该市场没有这一列**：归一（形状 + 单位）本身能过，可得性由建池侧判
    # （`equity_candidates/resolve.py::_snapshot_leaf` 只认 total_mv，报错含「不可用」+ 补数方向；
    #  端到端行为由 `test/equity_candidates/test_candidates.py` 覆盖）。
    us_circ = pools_mod.filters_flat(pools_mod.normalize_filters(
        [{"field": "circ_mv", "op": "<", "value": 50, "unit": "亿美元"}], market="us"))
    check(us_circ[0]["value"] == 500000.0 and us_circ[0]["unit"] == "万美元",
          "us 币种合法的 circ_mv 条件应能归一（落盘单位万美元）")

    # 展示词按市场换币种，数值口径不变
    text_cn = pools_mod.filter_text(cn_f[0], "cn")
    text_us = pools_mod.filter_text(cn_f[0], "us")
    check("50亿元" in text_cn, f"cn 条件摘要应显示人民币：{text_cn}")
    check("50亿美元" in text_us, f"us 条件摘要应显示美元：{text_us}")

    # ---- 4) A 股引用 → 展开成 smallFreeCapLiq 口径（唯一真身 config/benchmark/custom/smallFreeCapLiq.yaml）----
    pool = parse_pool_spec({"collection": "smallFreeCapLiq"})
    check(pool.boards == ("cn_main", "cn_gem"), f"解析后的内部板块名错误：{pool.boards}")
    check(pools_mod.filters_flat(pool.filters) == smallfreecapliq_mod.smallfreecapliq_filters(),
          "collection=smallFreeCapLiq 展开后的条件应与指数 yaml 完全一致"
          f"（实际 {pools_mod.filters_flat(pool.filters)}）")
    check(pool.exclude_new_days == 60, "smallFreeCapLiq 应同步 exclude_new_days=60")
    check(smallfreecapliq_mod.is_smallfreecapliq_pool(pools_mod.spec_dict(pool)),
          "引用展开后应被 is_smallfreecapliq_pool 识别（阈值零漂移）")

    pool_us = parse_pool_spec({"market": "us", "boards": ["all"]})
    check(pool_us.boards == ("us_all",), "us 板解析错误")
    check(not pools_mod.filters_flat(pool_us.filters) and pool_us.exclude_new_days is None,
          "非 A 股池不应注入 A 股默认条件 / 次新口径")

    # ---- 5) 交付物契约：候选域必须**显式**声明（A 股 collection / 非 A 股三键）----
    from equity_selection.multifactor.config.strategy_schema import validate_method
    _base = {
        "name": "t",
        "strategy_equity_selection": {"method": "multifactor",
                                      "para": {"composite": {"weight_schema": "equal",
                                                             "factors": ["small_cap_total_mv"]}}},
        "strategy_timings": {"items": [{"enabled": False}]},
    }
    _inline = dict(_base, stock_candidates={"market": "cn", "boards": ["main"]})   # 缺 filters
    ok &= _expect_exit("交付物内联池缺 filters 键",
                       lambda: validate_method(dict(_inline), "t/predict.yaml"),
                       "filters")
    # `collection` 形态的声明校验由 test/equity_candidates/test_guard.py 覆盖；
    # 完整交付物字段校验由 test/cli/case_samples.py（真实样例 yaml）覆盖，这里不重复造最小 doc。

    if ok:
        print("[pool_market] ✓ 先市场后板块 + 本币单位口径 + 交付物候选域显式声明 全部通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
