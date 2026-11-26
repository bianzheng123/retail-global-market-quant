# -*- coding: utf-8 -*-
"""抓数失败冷却（`data/store/fail_state.py`）自检 — 不联网、不写业务数据（临时文件）。

覆盖用户 2026-11-10 的要求「三市场逻辑统一」：
  1. 旧格式 `{code: "原因"}` **已删除**（直接报错）；`无数据/未知股票` 这类**永久失败**一次进冷却；
  2. 冷却判据：连续失败 ≥ `skip_after` 且距上次 < `cooldown_days` → 跳过；到期自愈；
  3. 成功一次立刻恢复（`clear`）；
  4. 阈值读 `config/data/fetch.yaml::fetch_fail`，改配置即改行为。

跑法：`python test/data/test_fail_state.py`
"""
import os
import sys
import tempfile

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data.store import fail_state as fs  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def case_normalize():
    print("[1] 旧格式已删除 + 永久失败一次到阈值")
    # 旧格式 `{code: "原因"}` 已下线：直接报错，不再静默迁移（2026-11-15）
    for bad in ({"A": "sina: 无数据"}, {"B": 3}):
        try:
            fs.normalize(bad)
        except SystemExit:
            pass
        else:
            _check(f"旧格式 {bad} 应被拒绝", False, str(bad))

    new = fs.normalize({"A": {"reason": "x", "fail_count": 5, "last_try_day": "20260101"}})
    _check("新格式 → 原样保留", new["A"]["fail_count"] == 5, str(new["A"]))

    # 永久失败（退市 / 源无此票 / 脏数据）**一次就达阈值**；网络类只记 1 次
    st = {}
    for code, reason in (("A", "sina: 无数据"), ("B", "网络超时"),
                         ("C", "get_rehab 未知股票 INDV"),
                         ("D", "URL can't contain control characters")):
        fs.record(st, code, reason, "20260101")
    _check("A（无数据）立刻达阈值", fs.is_permanent("sina: 无数据") and st["A"]["fail_count"] == 2, str(st["A"]))
    _check("A 写入尝试日期", bool(st["A"]["last_try_day"]), str(st["A"]))
    _check("B（网络）只计 1 次", st["B"]["fail_count"] == 1, str(st["B"]))
    _check("C（未知股票）也视为永久", st["C"]["fail_count"] == 2, str(st["C"]))
    _check("D（URL 脏数据）也视为永久", st["D"]["fail_count"] == 2, str(st["D"]))
    _check("永久失败直接进冷却", fs.skip(st, "A", "20260101"), str(st["A"]))


def case_skip_and_heal():
    print("[2] 冷却判据 + 到期自愈 + 成功恢复")
    st = fs.normalize({})
    fs.record(st, "X", "网络超时", "20261110")
    _check("失败 1 次 < 阈值 → 不跳", not fs.skip(st, "X", "20261110"), str(st["X"]))
    fs.record(st, "X", "网络超时", "20261110")
    _check("失败 2 次 == 阈值 → 进冷却", fs.skip(st, "X", "20261110"), str(st["X"]))
    _check("同一天仍然跳过", fs.skip(st, "X", "20261110"))
    _check("冷却期外（+31 天）→ 自愈可试", not fs.skip(st, "X", "20261211"),
           "cooldown_days 应使 30 天后恢复")

    fs.clear(st, "X")
    _check("成功后立刻恢复", not fs.skip(st, "X", "20261110") and "X" not in st, str(st))


def case_filter_and_roundtrip():
    print("[3] filter_codes 拆分 + 落盘往返（旧格式已删除）")
    fp = os.path.join(tempfile.mkdtemp(prefix="fail_state_"), "us_kline_fail.parquet")
    _check("文件不存在 → 空状态", fs.load(fp) == {})

    from common.util.io import save_json

    # 旧格式**已删除**：文件里还是 `{code: "原因"}` 就该报错，不静默迁移
    save_json({"OLD": "sina: 无数据"}, fp)
    try:
        fs.load(fp)
    except SystemExit:
        pass
    else:
        _check("旧格式文件应被拒绝", False, "sina: 无数据")

    save_json({"NET": {"reason": "超时", "fail_count": 1, "last_try_day": "20261110"}}, fp)
    st = fs.load(fp)
    keep, cooling = fs.filter_codes(st, ["NET", "NEW"], "20261110")
    _check("网络类（1 次）与新票保留", keep == ["NET", "NEW"], str(keep))
    _check("未达阈值不冷却", cooling == [], str(cooling))

    fs.save(fp, st)
    again = fs.load(fp)
    _check("往返保持 fail_count", again["NET"]["fail_count"] == 1, str(again.get("NET")))
    _check("summary 可读", "失败" in fs.summary(again), fs.summary(again))

    fs.prune(again, ["NEW"])
    _check("prune 清掉退出池的票", set(again) == set(), str(again))


def case_cfg():
    print("[4] 阈值真身（config/data/fetch.yaml::fetch_fail）")
    cfg = fs.cfg()
    _check("skip_after 可读", int(cfg.get("skip_after") or 0) >= 1, str(cfg))
    _check("cooldown_days 可读", int(cfg.get("cooldown_days") or 0) >= 1, str(cfg))
    st = {"X": {"reason": "r", "fail_count": 5, "last_try_day": "20261110"}}
    _check("配置 30 天 → 第 29 天仍冷却", fs.skip(st, "X", "20261209"), str(fs.cfg()))
    _check("配置 30 天 → 第 31 天恢复", not fs.skip(st, "X", "20261211"), str(fs.cfg()))


def main():
    case_normalize()
    case_skip_and_heal()
    case_filter_and_roundtrip()
    case_cfg()
    print("\n全部通过（test/data/test_fail_state.py）")


if __name__ == "__main__":
    main()
