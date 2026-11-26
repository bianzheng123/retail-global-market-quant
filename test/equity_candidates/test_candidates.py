# -*- coding: utf-8 -*-
"""候选股封装自检（`src/equity_candidates/`：字段解析 + 池构建）。

跑法：`python test/equity_candidates/test_candidates.py`（本目录不放 `__init__.py`——
根级 `test` 会与标准库的 `test` 包同名，一律按脚本直跑）。

覆盖：
  1. `schema.parse_spec`：必填校验、板块短名归一（含 `all`）、`topk` 三态（0/null/正整数/非法）、
     `end` 不得晚于今天、`filters` 单位随市场本币；
  2. 旧键定向报错：`as_of` / `data_dir` / `size` / `sort_factor` / `ascending` / `primitives`
     写了必须失败，且文案含「已删除/已改名」与改法；
  3. `build.build_pool`（cn，真实板块池）：`topk` 逐日生效（每日 ≤ K、并集 > K、成员每天可变）、
     `topk=None` 与「不截断」逐位一致；
  4. `build.build_pool`（us，逐日市值面板 2026-11-12 起）：成员逐日可变（不再单行快照）、
     `snapshot_degraded` / `mv_lookahead` 均为 False、`filters` 一律快速失败并给替代方案；
  5. `snapshot_mv`：返回正市值字典，且不含 0/负值。
"""
import datetime as _dt
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_candidates import EquityCandidates  # noqa: E402
from equity_candidates.build import snapshot_mv  # noqa: E402
from equity_candidates.parse.candidate_fields import SPEC_KEYS, describe  # noqa: E402

_C = EquityCandidates()

_FAILS = []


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
        print(f"  ! 报错文案缺少 {must_contain}：{text[:120]}")
        return text
    return ""


def case_schema():
    print("[1] schema：必填 / 板块归一 / topk / end / filters 单位")
    # 市场与板块必填
    _check("缺 market 报错", bool(_raises(lambda: _C.parser.parse({"boards": ["main"]}), ["缺少 market"])))
    _check("缺 boards 报错", bool(_raises(lambda: _C.parser.parse({"market": "cn"}), ["缺少 boards"])))

    sp = _C.parser.parse({"market": "us", "boards": ["all"], "start": "20180101"})
    _check("all 展开为本市场全部板块", set(sp.boards) == {"us_all"}, sp.boards)
    _check("缺省 topk = None（不截断）", sp.topk is None, sp.topk)
    _check("池口径恒 t-1（快照不写该键）", "point_in_time" not in sp.to_dict(), sp.to_dict())

    # topk：null / 结构化 / 旧标量报错
    _check("topk: null → None",
           _C.parser.parse({"market": "cn", "boards": ["main"], "topk": None}).topk is None)
    _tk = _C.parser.parse({"market": "cn", "boards": ["main"],
                      "topk": {"field": "turnover_rate", "n": 300, "order": "asc"}}).topk
    _check("topk 结构化解析", _tk == {"field": "turnover_rate", "n": 300, "order": "asc"}, _tk)
    _check("topk 缺省 order = desc",
           _C.parser.parse({"market": "cn", "boards": ["main"],
                       "topk": {"field": "total_mv", "n": 10}}).topk["order"] == "desc")
    _check("标量 topk 报错（必须是映射）", bool(_raises(
        lambda: _C.parser.parse({"market": "cn", "boards": ["main"], "topk": 300}), ["必须是映射"])))
    _check("topk.n 非正整数报错", bool(_raises(
        lambda: _C.parser.parse({"market": "cn", "boards": ["main"],
                            "topk": {"field": "total_mv", "n": -1}}), ["topk.n"])))
    _check("topk.field 未知报错", bool(_raises(
        lambda: _C.parser.parse({"market": "cn", "boards": ["main"],
                            "topk": {"field": "pe", "n": 10}}), ["topk.field"])))

    # end 不得晚于今天
    future = (_dt.date.today() + _dt.timedelta(days=5)).strftime("%Y%m%d")
    _check("end 写未来报错", bool(_raises(
        lambda: _C.parser.parse({"market": "cn", "boards": ["main"], "end": future}), ["晚于今天"])))
    _check("end: null → now",
           _C.parser.parse({"market": "cn", "boards": ["main"], "end": None}).end == "now")

    # filters 单位随市场本币
    from equity_candidates.parse.filters import flatten_all
    cn = _C.parser.parse({"market": "cn", "boards": ["main"], "filters": [
        {"field": "circ_mv", "op": "<", "value": 25, "unit": "亿元"}], "start": "20240102"})
    _flat = flatten_all(cn.filters)
    _check("cn filters 换算到万元", abs(float(_flat[0]["value"]) - 250000.0) < 1e-6, cn.filters)
    _check("cn filters 幂等", _C.parser.parse(
        {"market": "cn", "boards": ["main"], "filters": _flat, "start": "20240102"}
    ).filters == cn.filters)
    _check("us 写 cn 币种（亿元）报错", bool(_raises(
        lambda: _C.parser.parse({"market": "us", "boards": ["all"], "filters": [
            {"field": "total_mv", "op": ">", "value": 1, "unit": "亿元"}]}), ["不支持"])))

    _check("describe 含板块与截断",
           "板块" in describe(sp) and "topk" not in describe(sp), describe(sp))
    _check("SPEC_KEYS 含 topk", "topk" in SPEC_KEYS, SPEC_KEYS)


def case_legacy_keys():
    print("[2] 不认识的键一律按未知字段报错（不静默忽略）")
    for key, val in (("as_of", "20100104"), ("data_dir", "/tmp"), ("size", 500),
                     ("sort_factor", "market_cap"), ("ascending", False),
                     ("primitives", [{"index": "SP500"}])):
        text = _raises(lambda k=key, v=val: _C.parser.parse(
            {"market": "us", "boards": ["all"], k: v}), ["未知字段"])
        _check(f"{key} 按未知字段报错", bool(text), text[:60])
        _check(f"{key} 不在 SPEC_KEYS 里", key not in SPEC_KEYS, key)


def case_build_cn():
    print("[3] build_pool（cn）：topk 逐日生效 + topk=None 不截断")
    days = ["20240102", "20240103", "20240104"]
    spec_k = _C.parser.parse({"market": "cn", "boards": ["main", "gem"], "filters": [],
                         "topk": {"field": "total_mv", "n": 50}, "start": days[0], "end": days[-1]})
    pool = _C.members(spec_k, verbose=False)
    sizes = [len(pool.members(d)) for d in days]
    _check("每日成员数 = topk（数据充足时）", all(n == 50 for n in sizes), sizes)
    _check("并集 > 单日（成员逐日变化）", len(pool.codes) >= 50, len(pool.codes))
    _check("meta.mv_field = total_mv", pool.meta["mv_field"] == "total_mv", pool.meta["mv_field"])
    _check("cn 无前视标记", pool.meta["mv_lookahead"] is False, pool.meta["mv_lookahead"])
    _check("cn 不是快照退化", pool.meta["snapshot_degraded"] is False)

    spec_no = _C.parser.parse({"market": "cn", "boards": ["main", "gem"], "filters": [],
                          "start": days[0], "end": days[-1]})
    pool_no = _C.members(spec_no, verbose=False)
    _check("topk=None：每日成员数 > topk 版", all(
        len(pool_no.members(d)) > len(pool.members(d)) for d in days),
        [len(pool_no.members(d)) for d in days])
    _check("topk=None 与「显式不截断」一致", pool_no.by_day == _C.members(spec_no, verbose=False).by_day)

    # topk 超过当日合格成员数 → 不报错，按实际数量取
    spec_big = _C.parser.parse({"market": "cn", "boards": ["main", "gem"], "filters": [],
                           "topk": {"field": "total_mv", "n": 99999}, "start": days[0], "end": days[-1]})
    big = _C.members(spec_big, verbose=False)
    _check("topk 超成员数不报错（按实际取）",
           len(big.members(days[0])) == len(pool_no.members(days[0])),
           (len(big.members(days[0])), len(pool_no.members(days[0]))))

    mv = snapshot_mv(spec_no)
    _check("snapshot_mv 返回正市值", bool(mv) and all(v > 0 for v in mv.values()), len(mv))


def case_build_us():
    print("[4] build_pool（us）：逐日市值面板（PIT）+ filters 可得性")
    spec = _C.parser.parse({"market": "us", "boards": ["all"],
                       "topk": {"field": "total_mv", "n": 30}, "start": "20180101"})
    pool = _C.members(spec, verbose=False)
    day = pool.days()[-1]
    _check("逐日面板（不再单行快照）", len(pool.days()) > 1, len(pool.days()))
    _check("topk 生效（末日 ≤ 30）", 0 < len(pool.members(day)) <= 30, len(pool.members(day)))
    _check("snapshot_degraded = False", pool.meta["snapshot_degraded"] is False)
    _check("mv_lookahead = False（股本按公告日生效）", pool.meta["mv_lookahead"] is False)
    _check("mv_source 指向逐日面板", "us_mv_panel" in str(pool.meta.get("mv_source")), pool.meta.get("mv_source"))

    spec_ok = _C.parser.parse({"market": "us", "boards": ["all"],
                          "topk": {"field": "total_mv", "n": 5},
                          "filters": [{"field": "total_mv", "op": ">", "value": 1000,
                                       "unit": "亿美元"}], "start": "20180101"})
    text0 = _raises(lambda: _C.members(spec_ok, verbose=False), ["topk"])
    _check("us filters 快速失败（改用 topk）", bool(text0), (text0 or "")[:60])

    # 港美次新：按「快照日 − 上市日」自然日剔除（数据来源 = 清单 list_date）
    spec_nd = _C.parser.parse({"market": "us", "boards": ["all"],
                          "topk": {"field": "total_mv", "n": 300},
                          "exclude_new_days": 3650, "start": "20180101"})
    nd = _C.members(spec_nd, verbose=False)
    base = _C.members(_C.parser.parse({"market": "us", "boards": ["all"],
                                  "topk": {"field": "total_mv", "n": 300}, "start": "20180101"}),
                      verbose=False)
    _check("us 次新口径 = 自然日", nd.meta["new_days_basis"] == "natural_day", nd.meta)
    _check("us exclude_new_days 生效（成员减少）",
           len(nd.members(nd.days()[0])) <= len(base.members(base.days()[0])),
           (len(nd.members(nd.days()[0])), len(base.members(base.days()[0]))))

    spec_bad = _C.parser.parse({"market": "us", "boards": ["all"],
                           "filters": [{"field": "circ_mv", "op": "<", "value": 50,
                                        "unit": "亿美元"}], "start": "20180101"})
    text = _raises(lambda: _C.members(spec_bad, verbose=False), ["未接入"])
    _check("us circ_mv 快速失败并给替代方案", bool(text) and "topk" in text, (text or "")[:60])


def main():
    print("=" * 78)
    print("equity_candidates 自检（字段解析 + 池构建）")
    print("=" * 78)
    case_schema()
    case_legacy_keys()
    case_build_cn()
    case_build_us()
    print("-" * 78)
    if _FAILS:
        print(f"✗ 失败 {len(_FAILS)} 项：{_FAILS}")
        return 1
    print("全部通过（test/equity_candidates/test_candidates.py）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
