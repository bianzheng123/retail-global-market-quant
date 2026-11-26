# -*- coding: utf-8 -*-
"""候选股入口 + 策略层越界断言 自检。

跑法：`python test/equity_candidates/test_guard.py`（本目录不放 `__init__.py`——根级 `test`
会与标准库的 `test` 包同名，一律按脚本直跑）。

覆盖：
  1. `EquityCandidates.parser.parse(method=...)`：交付物必须显式声明候选域
     （缺块/空块、非 index 缺 `market`/`boards`/`filters`、index 合法与越权键、`collection` 引用形态）；
  2. `EquityCandidates.members(block, asof)`：缺 `asof`/非法日期即报错；原始块与冻结视图都能解析；
     **逐日 PIT**——不同日期成员不同，存在「t1 在池、t2 已漂出池」的票；当日空 → 硬失败不回退；
  3. `equity_selection.guard.require_within_scope` / `violations_of`（**断言归策略层**）：
     越界即失败（文案含 asof 与代码）、`allow` 结转豁免。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_candidates import EquityCandidates  # noqa: E402
from equity_selection.guard import require_within_scope, violations_of  # noqa: E402

_C = EquityCandidates()


def _declared(block, *, method, where=""):
    """原 `require_declared` 的等价调用：声明解析里的「必须显式声明候选域」校验。"""
    return _C.parser.parse(block, method=method, where=where)

_FAILS = []

#: 小市值低流动池（与线上 `A股_低流动池_M3_三因子_周频10只` 同池口径），逐日重算
_LOWLIQ = {
    "market": "cn",
    "boards": ["main", "gem"],
    "exclude_st": True,
    "exclude_new_days": 60,
    "filters": [
        {"field": "circ_mv", "op": "<", "value": 25, "unit": "亿元"},
        {"field": "avg_amount", "op": "<", "value": 5000, "unit": "万元", "window": 60},
    ],
    "start": "20100104",
    "end": "now",
}


def _check(name, ok, detail=""):
    if ok:
        print(f"  ✓ {name}")
    else:
        print(f"  ✗ {name}  {detail}")
        _FAILS.append(name)


def _raises(fn, must_contain=()):
    """跑一段应当失败的逻辑，返回报错文本；不失败返回空串。"""
    try:
        fn()
    except SystemExit as e:
        text = str(e)
        if all(k in text for k in must_contain):
            return text
        _FAILS.append(f"报错文案缺少 {must_contain}")
        print(f"  ! 报错文案缺少 {must_contain}：{text[:160]}")
        return text
    return ""


def case_declared():
    print("[1] parser.parse(method=...)：交付物必须显式声明候选域")
    _check("缺块报错", bool(_raises(
        lambda: _declared(None, method="multifactor", where="p.yaml"),
        ["缺 stock_candidates", "唯一"])))
    _check("空块报错", bool(_raises(
        lambda: _declared({}, method="multifactor", where="p.yaml"),
        ["缺 stock_candidates"])))
    _check("缺 filters 键报错（不许靠缺省注入默认池）", bool(_raises(
        lambda: _declared({"market": "cn", "boards": ["main"]},
                                 method="multifactor", where="p.yaml"),
        ["filters", "显式冻结"])))
    _check("缺 market 报错", bool(_raises(
        lambda: _declared({"boards": ["main"], "filters": []},
                                 method="multifactor", where="p.yaml"), ["market"])))
    _check("boards 空报错", bool(_raises(
        lambda: _declared({"market": "cn", "boards": [], "filters": []},
                                 method="multifactor", where="p.yaml"), ["boards 为空"])))
    _check("filters 允许显式 []", not _raises(
        lambda: _declared({"market": "cn", "boards": ["main"], "filters": []},
                                 method="earnings_trend", where="p.yaml")))
    _check("index 只留 start/end 合法", not _raises(
        lambda: _declared({"start": "20100104", "end": "now"},
                                 method="index", where="p.yaml")))
    _check("index 多写 boards 报错", bool(_raises(
        lambda: _declared({"start": "20100104", "end": "now", "boards": ["main"]},
                                 method="index", where="p.yaml"), ["只允许", "不选股"])))
    _check("index 缺 start 报错", bool(_raises(
        lambda: _declared({"end": "now"}, method="index", where="p.yaml"),
        ["缺 start"])))
    # A 股引用形态（2026-11-13 用户定稿）：`collection: <自建指数名>`，池字段在指数 yaml
    _check("A 股 collection 引用合法", not _raises(
        lambda: _declared({"collection": "smallFreeCapLiq"}, method="multifactor", where="p.yaml")))
    _check("collection + end 合法", not _raises(
        lambda: _declared({"collection": "smallFreeCapLiq", "end": "now"},
                                 method="earnings_trend", where="p.yaml")))
    _check("collection 多写池字段报错（两个真身）", bool(_raises(
        lambda: _declared({"collection": "smallFreeCapLiq", "market": "cn"},
                                 method="multifactor", where="p.yaml"),
        ["只允许", "唯一真身"])))
    _check("collection 为空报错", bool(_raises(
        lambda: _declared({"collection": " "}, method="multifactor", where="p.yaml"),
        ["collection 为空"])))


def case_members():
    print("[2] members(block, asof)：按日现算（PIT），不许无日期")
    _check("缺 asof 报错", bool(_raises(
        lambda: _C.members(_LOWLIQ, ""), ["必须给 asof", "逐日"])))
    _check("asof 非法报错", bool(_raises(
        lambda: _C.members(_LOWLIQ, "2024-01-02"), ["非法"])))

    d1, d2 = "20240102", "20240401"
    m1 = _C.members(_LOWLIQ, d1, where="test")
    m2 = _C.members(_LOWLIQ, d2, where="test")
    _check("当日成员非空", len(m1) > 0 and len(m2) > 0, (len(m1), len(m2)))
    _check("成员逐日变化（两天名单不同）", set(m1) != set(m2),
           (len(m1), len(m2), len(set(m1) & set(m2))))
    drifted = sorted(set(m1) - set(m2))
    _check("存在「t1 在池、t2 漂出池」的票", bool(drifted), (d1, d2))
    if drifted:
        _check("t1 该票在域内、t2 不在域内",
               drifted[0] in set(m1) and drifted[0] not in set(m2), drifted[0])

    # 冻结视图（全局板块名 + 无 market）——线上 `data_dependencies.pool.spec` 的形态
    frozen = _C.parser.parse(_LOWLIQ, where="test").to_dict()
    m1_frozen = _C.members(frozen, d1, where="test")
    _check("冻结视图与原始块成员一致", m1_frozen == m1, (len(m1_frozen), len(m1)))

    # 池区间之外 / 非交易日 → 当日无成员即失败（不许回退并集）
    text = _raises(lambda: _C.members(_LOWLIQ, "19900102"), ["候选股为空", "不回退"])
    _check("当日无成员 → 硬失败且显式拒绝回退", bool(text), (text or "")[:80])

    # 未展开的引用形态 → 明确报「先展开」，不在数据层偷偷读 benchmark（分层约束）
    _check("未展开 collection → 提示先 expand_pool_ref", bool(_raises(
        lambda: _C.members({"collection": "smallFreeCapLiq"}, d1),
        ["未展开", "expand_pool_ref"])))


def case_scope():
    print("[3] equity_selection.guard.require_within_scope：越界即失败；allow 只放结转（断言归策略层）")
    members = _C.members(_LOWLIQ, "20240102", where="test")
    inside = members[:5]
    outside = "999999.SZ"
    if outside in set(members):
        outside = "999998.SZ"

    _check("全部在池内 → 通过", not _raises(
        lambda: require_within_scope(inside, members, asof="20240102", where="live")))
    _check("越界 → 报错并列出代码", bool(_raises(
        lambda: require_within_scope(list(inside) + [outside], members,
                                     asof="20240102", where="live"),
        ["不在当日候选池内", outside, "20240102"])))
    _check("结转豁免 allow 生效", not _raises(
        lambda: require_within_scope(list(inside) + [outside], members,
                                     asof="20240102", where="live", allow=[outside])))
    _check("allow 不放行其他越界票", bool(_raises(
        lambda: require_within_scope([outside, "999997.SZ"], members,
                                     asof="20240102", where="live", allow=[outside]),
        ["999997.SZ"])))
    _check("violations_of 返回升序差集",
           violations_of(["b", "a"], ["a"], allow=["b"]) == [], violations_of(["b", "a"], ["a"], allow=["b"]))
    _check("violations_of 空输入返回空", violations_of([], members) == [])


def main():
    print("=" * 78)
    print("候选股入口自检（声明 / 按日成员）+ 策略层越界断言")
    print("=" * 78)
    case_declared()
    case_members()
    case_scope()
    print("-" * 78)
    if _FAILS:
        print(f"✗ 失败 {len(_FAILS)} 项：{_FAILS}")
        return 1
    print("全部通过（test/equity_candidates/test_guard.py）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
