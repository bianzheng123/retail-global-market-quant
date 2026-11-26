#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md（第九章「scripts/repair_data.py」小节 + 第十章阈值表）

**数据缺口扫描与精准补数**（长期运维脚本，不是一次性脚本）。

## 一段话

`fetch_fundamental(only_missing=True)` 只知道「有没有这个文件」；可真正让因子面板变 NaN 的
缺口有三种：**票级**（活跃股没文件）、**报告期级**（有文件但缺 2023Q2）、**字段级**（老版本
少列）。本脚本先把缺口扫成一份报告（`--scan`，只读、不联网、不写盘），再只补这些缺口
（`--fill`），不做「把已经正确的数据再重抓一遍」这种事。

## 两个模式

| 模式 | 行为 | 会不会改数据 |
|---|---|---|
| `--scan` | 扫本地，打印缺口报告 + 一条可复制的补齐命令 | **不会**（纯只读） |
| `--fill` | 按扫描结果只补缺口票/缺的表 | 会（按 `--dry-run` 可先看不做） |

## 为什么不走 `refresh()`

`refresh()` 是**每日增量链路**（收盘守卫、取数锁、按市场串行、依赖顺序）。
补数是「补历史窟窿」，与「今天有没有新数据」无关：财务只写 `data/fundamental/`，
不碰行情宽表，因此不套收盘守卫（盘中补财务不会产生半根 bar）。

## 口径真身（不复制判据）

- 表键与字段清单：`src/data/sources/tushare/fundamental.py::TASK_SPECS`
- 字段齐不齐：同模块 `has_fields()`（与每日链路**同一份**判据，否则补完仍判不齐 → 死循环）
- 缺口结构：`src/data/freshness/gaps.py::GapReport`
- 报告期：`end_date` 季末（`gaps.quarter_ends`）

用法：

```bash
# 1) 先看有没有洞（默认扫全部数据集；票级全量、内容级抽查 200 只以免读 6000 个文件）
python scripts/repair_data.py --scan --dataset fundamental --sample 200

# 2) 只扫某个窗口（换策略时按「够用窗口」补）
python scripts/repair_data.py --scan --dataset fundamental --start 20150101 --end 20261110

# 3) 按扫描结果精准补齐（只补缺的票/缺的表；--dry-run 先看不做）
python scripts/repair_data.py --fill --dataset fundamental --start 20150101 --end 20261110 --dry-run
python scripts/repair_data.py --fill --dataset fundamental --start 20150101 --end 20261110

# 4) 把报告落盘（机读，便于对比两次运行之间的缺口变化）
python scripts/repair_data.py --scan --dataset fundamental --json log/repair_gap.json
```
"""
import argparse
import json
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from data.freshness import gaps  # noqa: E402


def _split(v):
    if not v:
        return ()
    if isinstance(v, (list, tuple)):
        out = []
        for x in v:
            out.extend(_split(x))
        return tuple(out)
    return tuple(x.strip() for x in str(v).split(",") if x.strip())


def _datasets(a):
    names = _split(a.dataset)
    unknown = [n for n in names if n not in gaps.DATASETS]
    if unknown:
        raise SystemExit(f"[repair] 未知数据集 {unknown}（可选 {list(gaps.DATASETS)}）")
    return names or gaps.DATASETS


def _tables(a):
    t = _split(a.tables)
    return t or None


def _hint(dataset, report, *, start, end, tables):
    """给出「直接可复制」的补齐命令（人读报告的一部分）。"""
    if dataset == "fundamental":
        parts = ["python scripts/repair_data.py --fill --dataset fundamental"]
        if start:
            parts.append(f"--start {start}")
        if end:
            parts.append(f"--end {end}")
        if tables:
            parts.append(f"--tables {','.join(tables)}")
        return " ".join(parts)
    if dataset in ("kline", "mv"):
        return "python scripts/fetch.py refresh --boards cn_main,cn_gem   # 行情类按日增量补段"
    if dataset == "capital_flow":
        return "python scripts/fetch.py capital-flow --task margin,moneyflow"
    if dataset == "futures":
        return "python scripts/fetch.py futures"
    return ""


def do_scan(a) -> int:
    names = _datasets(a)
    tables = _tables(a)
    reports = {}
    print("[repair] 缺口扫描（只读：不联网、不写盘）", flush=True)
    for name in names:
        r = gaps.scan_dataset(name, codes=_split(a.codes) or None,
                              start=a.start, end=a.end, tables=tables, sample=a.sample)
        reports[name] = r
        print("\n── %s ──" % name, flush=True)
        print("  " + r.summary(), flush=True)
        if r.detail:
            print("  · %s" % r.detail, flush=True)
        for note in r.notes:
            print("  · %s" % note, flush=True)
        if r.missing_codes:
            print("  · 无文件样例: %s" % "、".join(r.missing_codes[:10]), flush=True)
        if r.incomplete_codes:
            print("  · 字段不齐样例: %s" % "、".join(r.incomplete_codes[:10]), flush=True)
        if r.stale_codes:
            print("  · 缺报告期样例: %s" % "、".join(r.stale_codes[:10]), flush=True)
        if r.expected_periods:
            print("  · 应到报告期: %s ~ %s（共 %d 期）"
                  % (r.expected_periods[0], r.expected_periods[-1], len(r.expected_periods)),
                  flush=True)
        if not r.ok():
            cmd = _hint(name, r, start=a.start, end=a.end, tables=tables)
            if cmd:
                print("  → 补齐命令: %s" % cmd, flush=True)
    if a.json:
        path = a.json if os.path.isabs(a.json) else os.path.join(_WS, a.json)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: v.to_dict() for k, v in reports.items()}, f,
                      ensure_ascii=False, indent=2)
        print("\n[repair] 报告 → %s" % path, flush=True)
    n_gap = sum(len(r.gap_codes()) for r in reports.values())
    print("\n[repair] 合计缺口 %d 项（%s）"
          % (n_gap, "、".join("%s=%d" % (k, len(v.gap_codes())) for k, v in reports.items())),
          flush=True)
    return 0


def do_fill(a) -> int:
    names = _datasets(a)
    tables = _tables(a)
    rc = 0
    for name in names:
        r = gaps.scan_dataset(name, codes=_split(a.codes) or None,
                              start=a.start, end=a.end, tables=tables, sample=0)
        print("\n── %s ──" % name, flush=True)
        print("  " + r.summary(), flush=True)
        if r.ok():
            print("  · 无缺口，跳过", flush=True)
            continue
        target = list(r.gap_codes())
        if a.limit and len(target) > a.limit:
            target = target[: a.limit]
            print("  · --limit 生效：本次只补前 %d 只" % len(target), flush=True)
        cmd = _hint(name, r, start=a.start, end=a.end, tables=tables)
        if name != "fundamental":
            # 行情类/低频类的补齐要走 refresh 的依赖顺序与锁，这里不重复实现一套编排
            print("  → 该数据集不在本脚本补齐（走编排链路）：%s" % (cmd or "—"), flush=True)
            continue
        if a.dry_run:
            print("  · --dry-run：将补 %d 只（%s …）" % (len(target), "、".join(target[:5])),
                  flush=True)
            continue
        from data.sources.tushare import fundamental as ff

        print("  · 开始补 %d 只（只抓缺的表；已完整的票会被 has_fields 跳过）"
              % len(target), flush=True)
        try:
            ff.fetch_fundamental(codes=target, tasks=tables, only_missing=False,
                                 start=a.start, end=a.end)
        except SystemExit as e:
            print("  ✗ 补齐中止：%s" % e, flush=True)
            rc = 1
        except Exception as e:                          # noqa: BLE001
            print("  ✗ 补齐异常：%s: %s" % (type(e).__name__, e), flush=True)
            rc = 1
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="数据缺口扫描（--scan，只读）与精准补数（--fill，只补缺口）",
        epilog="缺口结构见 src/data/freshness/gaps.py；表键/字段真身见 tushare/fundamental.py::TASK_SPECS。")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", action="store_true", help="只扫描并打印缺口报告（不写盘、不联网）")
    mode.add_argument("--fill", action="store_true", help="按扫描结果只补缺口")
    ap.add_argument("--dataset", action="append", default=None,
                    help="要处理的数据集（可重复/逗号分隔）：%s" % ",".join(gaps.DATASETS))
    ap.add_argument("--tables", default=None,
                    help="财务表键（income,fina,balance,cashflow；缺省全部）")
    ap.add_argument("--codes", default=None, help="只处理这些票（逗号分隔 ts_code）")
    ap.add_argument("--start", default=None, help="窗口起点 YYYYMMDD（缺省不限）")
    ap.add_argument("--end", default=None, help="窗口终点 YYYYMMDD（缺省不限）")
    ap.add_argument("--sample", type=int, default=0,
                    help="内容级（字段/报告期）抽查前 N 只；0 = 全量（票级始终全量）")
    ap.add_argument("--limit", type=int, default=None, help="--fill 时最多补 N 只（小样本试跑）")
    ap.add_argument("--dry-run", action="store_true", help="--fill 时只打印要补什么，不抓")
    ap.add_argument("--json", default=None, help="--scan 时把报告落盘到该路径（相对工作区根）")
    args = ap.parse_args(argv)
    return do_scan(args) if args.scan else do_fill(args)


if __name__ == "__main__":
    sys.exit(main())
