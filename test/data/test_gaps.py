# -*- coding: utf-8 -*-
"""本地数据缺口扫描（`data/freshness/gaps.py`）自检 — **不联网、不写业务数据**（只用临时目录）。

覆盖：
  1. `quarter_ends()`：区间 → 季末报告期（含端点、跨年、非法输入）；
  2. 票级缺口：目录里没有文件的票必须被报出来（不读文件内容，全量也不慢）；
  3. 字段级缺口：字段不齐的票进 `incomplete_codes`（复用 `fetch_fundamental.has_fields` 判据）；
  4. 报告期级缺口：有文件但缺某期 → 进 `stale_codes` 且 `missing_periods` 给出缺哪几期；
  5. `GapReport` 三个比率的口径：`ratio`（全部缺口）/ `repairable_ratio`（字段+期）/
     `missing_ratio`（无文件）——预检用 repairable，票级只告警；
  6. `preflight_cfg()`：配置缺省值齐全（真身 `config/data/fetch.yaml::gap`）。

跑法：`python test/data/test_gaps.py`（`python test/run_all.py` 也会收）。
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

from data.freshness import gaps  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def _write_fin(root, code, *, tables=None, periods=("20250930",), fields_full=True):
    """造一个财务文件：`tables` 决定写哪几张表，`fields_full=False` 模拟老版本缺列。"""
    from common.util.io import save_json
    from data.sources.tushare.fundamental import TASK_SPECS

    use = tables or tuple(TASK_SPECS)
    rec = {}
    for t in TASK_SPECS:
        rows = []
        if t in use:
            specs = TASK_SPECS[t][1]
            keep = specs if fields_full else specs[:2]      # 只留前两列 = 字段不齐
            for p in periods:
                row = {f: 0.0 for f in keep}
                row["end_date"] = p
                row["ann_date"] = p
                rows.append(row)
        rec[t] = rows
    save_json(rec, os.path.join(root, "%s.parquet" % code))


def case_quarter_ends():
    print("[1] 季末报告期生成")
    _check("2026 全年 → 4 期", gaps.quarter_ends("20260101", "20261231")
           == ("20260331", "20260630", "20260930", "20261231"), str(gaps.quarter_ends("20260101", "20261231")))
    _check("跨年 2025Q4~2026Q2", gaps.quarter_ends("20251001", "20260630")
           == ("20251231", "20260331", "20260630"), str(gaps.quarter_ends("20251001", "20260630")))
    _check("区间内无季末 → 空", gaps.quarter_ends("20260102", "20260330") == ())
    _check("非法输入 → 空", gaps.quarter_ends("", "2026") == ())
    _check("y0 > y1 → 空", gaps.quarter_ends("20270101", "20260101") == ())


def case_scan_fundamental():
    print("[2] 票级 / 字段级 / 报告期级缺口")
    root = tempfile.mkdtemp(prefix="gaps_fin_")
    codes = ["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"]
    # 000001: 完整（含 20250930 + 20251231）
    _write_fin(root, "000001.SZ", periods=("20250930", "20251231"))
    # 000002: 字段不齐
    _write_fin(root, "000002.SZ", fields_full=False, periods=("20250930", "20251231"))
    # 000003: 字段齐但缺 20251231
    _write_fin(root, "000003.SZ", periods=("20250930",))
    # 000004: 没有文件

    rep = gaps.scan_fundamental(codes, periods=("20250930", "20251231"), fin_dir=root)
    _check("扫描数 = 4", rep.scanned == 4, str(rep.scanned))
    _check("票级缺口 = 000004", rep.missing_codes == ("000004.SZ",), str(rep.missing_codes))
    _check("字段级缺口 = 000002", rep.incomplete_codes == ("000002.SZ",), str(rep.incomplete_codes))
    _check("期级缺口 = 000003", rep.stale_codes == ("000003.SZ",), str(rep.stale_codes))
    _check("缺期明细给 20251231",
           rep.missing_periods.get("000003.SZ") == ("20251231",), str(rep.missing_periods))
    _check("gap_codes 三合一", rep.gap_codes() == ("000002.SZ", "000003.SZ", "000004.SZ"),
           str(rep.gap_codes()))
    _check("ok() = False", rep.ok() is False)

    print("[3] 三个比率口径")
    _check("ratio = 3/4", abs(rep.ratio() - 0.75) < 1e-9, str(rep.ratio()))
    _check("repairable_ratio = 2/4（不含无文件）",
           abs(rep.repairable_ratio() - 0.5) < 1e-9, str(rep.repairable_ratio()))
    _check("missing_ratio = 1/4", abs(rep.missing_ratio() - 0.25) < 1e-9, str(rep.missing_ratio()))
    _check("summary 可读", "缺口" in rep.summary(), rep.summary())
    _check("to_dict 可序列化", isinstance(rep.to_dict(), dict))

    print("[4] 全齐时 ok() = True")
    only_good = gaps.scan_fundamental(["000001.SZ"], periods=("20250930", "20251231"), fin_dir=root)
    _check("无缺口", only_good.ok() is True and only_good.gap_codes() == (), str(only_good.to_dict()))

    print("[5] 不给 periods 时只判票级+字段级")
    rep2 = gaps.scan_fundamental(codes, fin_dir=root)
    _check("期级不判（stale 空）", rep2.stale_codes == (), str(rep2.stale_codes))
    _check("expected_periods 空", rep2.expected_periods == ())


def case_cfg_and_dispatch():
    print("[6] 配置缺省 + 分派")
    cfg = gaps.preflight_cfg({})
    for key in ("fin_preflight_enabled", "max_repairable_gap_ratio",
                "warn_missing_file_ratio", "auto_repair", "sample"):
        _check(f"缺省含 {key}", key in cfg, str(cfg))
    _check("未知数据集不炸", gaps.scan_dataset("no_such").dataset == "no_such")
    _check("DATASETS 覆盖五类",
           set(gaps.DATASETS) == {"fundamental", "kline", "mv", "capital_flow", "futures"},
           str(gaps.DATASETS))


def case_has_fields_period_floor():
    """期齐判据（2026-11-19）：键齐但缺早段也必须判「不齐」，否则补不上历史。"""
    print("[7] has_fields 期齐判据 + 分段切界")
    from data.sources.tushare.fundamental import (
        SEGMENT_YEARS, TABLE_MIN_END, TASK_SPECS, _segments, has_fields,
    )

    fields = TASK_SPECS["fina"][1]

    def _rows(ends):
        out = []
        for e in ends:
            row = {f: 0.0 for f in fields}
            row["end_date"] = e
            row["ann_date"] = e
            out.append(row)
        return out

    truncated = _rows(["20121231", "20130331", "20130630"])
    _check("键齐时老口径判齐", has_fields(truncated, fields))
    _check("键齐但缺早段 → 期齐判据判不齐",
           not has_fields(truncated, fields, TABLE_MIN_END["fina"]))
    filled = _rows(["20061231", "20121231", "20130331"])
    _check("最早 end_date 达标 → 判齐", has_fields(filled, fields, TABLE_MIN_END["fina"]))
    missing_col = [{k: v for k, v in row.items() if k != fields[0]} for row in filled]
    _check("缺列仍判不齐", not has_fields(missing_col, fields, TABLE_MIN_END["fina"]))
    _check("只有 fina 登记分段", set(SEGMENT_YEARS) == {"fina"}, str(SEGMENT_YEARS))
    _check("只有 fina 登记最早期", set(TABLE_MIN_END) == {"fina"}, str(TABLE_MIN_END))
    segs = _segments("20070101", "20261119", 8)
    _check("3 段（20 年 / 8 年）", len(segs) == 3, str(segs))
    _check("首段起点 = start", segs[0][0] == "20070101", str(segs[0]))
    _check("末段终点 = end", segs[-1][1] == "20261119", str(segs[-1]))
    _check("段界首尾相接无空洞",
           all(int(segs[i + 1][0][:4]) == int(segs[i][1][:4]) + 1
               for i in range(len(segs) - 1)), str(segs))
    _check("同段内只 1 段", len(_segments("20190101", "20200101", 8)) == 1)


def main():
    case_quarter_ends()
    case_scan_fundamental()
    case_cfg_and_dispatch()
    case_has_fields_period_floor()
    print("\n全部通过（test/data/test_gaps.py）")


if __name__ == "__main__":
    main()
