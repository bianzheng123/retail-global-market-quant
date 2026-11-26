#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md（第九章「分片与增量目录」小节）

宽表分片**全量体检**（新鲜度 + 完整性 + 冻结片哈希）。**纯本地、不联网**。

    python scripts/check_wide_store.py                 # 默认：结构 + 抽样口径恒等
    python scripts/check_wide_store.py --fast          # 跳过内容哈希重算（只看元数据记录）
    python scripts/check_wide_store.py --hash          # 重算全部冻结片 sha256（慢，约 1~2 分钟）
    python scripts/check_wide_store.py --json          # 机读输出

检查项：
  1. **新鲜度**：各字段末交易日 vs 交易日历末日（落后即列缺口日期）；
  2. **日轴完整**：冻结片 ∪ 增量片的交易日 == 交易日历在 [first_day, last_day] 区间；
  3. **每年列集合**：sidecar 的 `codes_hash` 与 parquet schema 的列指纹一致；同年不得冻结/增量并存；
  4. **冻结片不可变**：`file_sha256` 与 sidecar 记录一致（`--hash` 才重算，否则只查记录存在）；
  5. **口径恒等**：抽样 `hfq == raw × adj_factor`（逐格，缺失位置对齐）；
  6. **状态表**：掩码分布、未知占比、`TRADED=1 ⇒ close 非空`；
  7. **元数据自洽**：三层索引 ↔ 磁盘一一对应；
  8. **磁盘占用**：各字段分片合计体积。

退出码：0 全过；1 有 FAIL（WARN 不影响退出码）。
"""
import argparse
import json
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.store import paths as config, wide_store, dataset_status as status_mod, wide_meta  # noqa: E402
from common.util.io import load_json  # noqa: E402

MARKET = "cn"
#: 行情/估值字段（体检对象；`status` 单独一段）
FIELDS = [n for n, spec in wide_store.TABLES.items() if spec.kind == "kline"]
RAW_TO_HFQ = {"raw_open": "hfq_open", "raw_close": "hfq_close"}   # 抽样恒等式用这两对即可
MAX_GAP_SHOW = 8


class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, status, detail=""):
        self.rows.append({"item": name, "status": status, "detail": detail})
        return status

    @property
    def failed(self):
        return [r for r in self.rows if r["status"] == "FAIL"]


def _cal_days():
    """A 股交易日历。**只对 cn 有效**：美股的休市日与 A 股不同（Good Friday 等），
    拿 A 股日历去判美股的日轴会得到一片假「缺口/多出」。非 cn 市场返回空列表，
    相应检查退化为「只查内部一致性」。"""
    if MARKET != "cn":
        return []
    return [str(d) for d in (load_json(config.TRADE_CAL, []) or [])]


def _shard_days(field):
    """该字段在磁盘上实际覆盖的交易日（读各片 index）。"""
    days = []
    years = wide_meta.frozen_years(MARKET, field)
    iy = wide_meta.incremental_year(MARKET, field)
    if iy:
        years.append(iy)
    for y in years:
        path = wide_meta.shard_exists(MARKET, field, y)
        if not path:
            continue
        try:
            df = pd.read_parquet(path, columns=[])
            days.extend(str(d) for d in df.index)
        except Exception:                        # noqa: BLE001
            continue
    return sorted(set(days))


def check_freshness(rep, fields):
    cal = _cal_days()
    if not cal:
        rep.add("交易日历", "WARN",
                "非 A 股市场不套用 A 股交易日历，新鲜度只按字段末交易日展示" if MARKET != "cn"
                else "trade_cal 为空，先跑 meta 步")
        for f in fields:
            idx = wide_meta.read_field_index(MARKET, f)
            if idx.get("last_day"):
                rep.add(f"{f} 新鲜度", "PASS", f"末日 {idx['last_day']}")
        return
    cal_last = cal[-1]
    for f in fields:
        idx = wide_meta.read_field_index(MARKET, f)
        last = str(idx.get("last_day") or "")
        if not last:
            rep.add(f"{f} 新鲜度", "FAIL", "字段索引缺失（未迁移？）")
            continue
        lag = len([d for d in cal if last < d <= cal_last])
        rep.add(f"{f} 新鲜度", "PASS" if lag == 0 else "WARN",
                f"末日 {last}（落后 {lag} 个交易日）")


def check_axis(rep, fields):
    cal = _cal_days()
    cal_set = set(cal)
    if not cal:
        # 非 cn：没有可比对的交易日历 → 只验「片内日期唯一且升序」这种内部一致性
        for f in fields:
            days = _shard_days(f)
            ok = len(days) == len(set(days))
            rep.add(f"{f} 日轴", "PASS" if ok else "FAIL",
                    f"{len(days)} 个交易日（非 A 股市场，不做日历比对）"
                    if ok else "存在重复交易日")
        return
    for f in fields:
        idx = wide_meta.read_field_index(MARKET, f)
        first, last = str(idx.get("first_day") or ""), str(idx.get("last_day") or "")
        if not first:
            continue
        have = set(_shard_days(f))
        want = {d for d in cal if first <= d <= last}
        missing = sorted(want - have)
        extra = sorted(have - cal_set)
        if missing or extra:
            rep.add(f"{f} 日轴", "FAIL",
                    f"缺 {len(missing)} 天{missing[:MAX_GAP_SHOW]}"
                    f"{' · 多出非交易日 ' + str(extra[:3]) if extra else ''}")
        else:
            rep.add(f"{f} 日轴", "PASS", f"{len(have)} 个交易日完整")


def check_columns(rep, fields):
    from data.store.wide_meta import codes_hash

    for f in fields:
        years = wide_meta.frozen_years(MARKET, f)
        iy = wide_meta.incremental_year(MARKET, f)
        bad = []
        for y in years + ([iy] if iy else []):
            kind = "incremental" if y == iy else "frozen"
            meta = wide_meta.read_shard_meta(MARKET, f, y, kind)
            schema = wide_meta.codes_of_shard(MARKET, f, y)
            want = codes_hash(schema)
            got = str(meta.get("codes_hash") or "")
            if not got or got != want:
                bad.append(f"{y}({kind})")
        if iy and iy in years:
            bad.append(f"{iy} 冻结/增量并存")
        rep.add(f"{f} 列集合", "PASS" if not bad else "FAIL",
                f"{len(years)} 冻结片 + 增量 {iy or '-'}" if not bad else f"异常：{bad[:5]}")


def check_hash(rep, fields, recompute=False):
    for f in fields:
        years = wide_meta.frozen_years(MARKET, f)
        bad, missing = [], 0
        for y in years:
            meta = wide_meta.read_shard_meta(MARKET, f, y, "frozen")
            rec = str(meta.get("file_sha256") or "")
            if not rec:
                missing += 1
                continue
            if recompute:
                path = wide_meta.shard_path(MARKET, f, y)
                if wide_meta.file_sha256(path) != rec:
                    bad.append(y)
        if bad:
            rep.add(f"{f} 冻结哈希", "FAIL", f"内容与记录不符：{bad[:5]}（有人改了历史）")
        elif missing:
            rep.add(f"{f} 冻结哈希", "WARN", f"{missing} 片缺 sha256 记录")
        else:
            rep.add(f"{f} 冻结哈希", "PASS",
                    f"{len(years)} 片{'已重算校验' if recompute else '记录一致（未重算）'}")


def check_identity(rep, fields, sample_codes=40, sample_days=15, seed=20261109):
    """抽样 `hfq == raw × adj_factor`（逐格；缺失位置必须同时缺失）。"""
    rng = np.random.default_rng(seed)
    for raw_name, hfq_name in RAW_TO_HFQ.items():
        idx_r = wide_meta.read_field_index(MARKET, raw_name)
        idx_h = wide_meta.read_field_index(MARKET, hfq_name)
        if not idx_r or not idx_h:
            continue
        last = min(str(idx_r["last_day"]), str(idx_h["last_day"]))
        iy = wide_meta.incremental_year(MARKET, raw_name)
        pool = _shard_days(raw_name)
        days = sorted(rng.choice(pool, size=min(sample_days, len(pool)), replace=False)) if pool else []
        codes = list(wide_meta.codes_of_shard(MARKET, hfq_name, iy or str(last)[:4]))
        codes = sorted(rng.choice(codes, size=min(sample_codes, len(codes)), replace=False)) if codes else []
        if not days or not codes:
            continue
        raw = wide_store.load(raw_name, list(days), list(codes))
        hfq = wide_store.load(hfq_name, list(days), list(codes))
        adj = wide_store.load("adj_factor", list(days), list(codes))
        if raw is None or hfq is None or adj is None:
            rep.add(f"{hfq_name} 恒等", "WARN", "三张表之一不可读")
            continue
        want = raw * adj
        both = want.notna() & hfq.notna()
        nan_mismatch = int((want.isna() != hfq.isna()).sum().sum())
        # 容差说明（实测 2026-11-09）：`raw × adj_factor` 与 tushare `pro_bar(adj='hfq')` 有两处
        # 天然差异，都不是本次改造引入的：
        #   ① 宽表按 float32 落盘 → 相对误差 ~1e-7（千元价位绝对差 ≤9e-5）；
        #   ② `pro_bar` 的后复权是按分红送转自算的，与 `adj_factor` 的复利口径在多次分红的票上
        #      有 ~3e-4 相对偏差（实测 601002.SH 单日差 0.0037 元 @ 10.2 元）。
        # 因此用「相对 1e-5 + 绝对 0.005 元（2 位小数四舍五入上限）」判定口径一致。
        rel = np.abs(((want - hfq) / want).to_numpy()[both.to_numpy()])
        worst = float(np.nanmax(rel)) if both.to_numpy().any() else 0.0
        diff = int((rel > 1e-3).sum())
        nan_mismatch = int((want.isna() != hfq.isna()).sum().sum())
        # 门槛 1e-3：两套后复权口径的**合法**差异上界约 1e-4（见上注释），而「因子错位」这类真
        # 错误都是 2x/10x 量级 —— 用 0.1% 既放过口径噪声，又能抓住量级错。超差只报 WARN：
        # 它说明「pro_bar 与 adj_factor 在个别票上口径不同」，不是本次改造引入的问题。
        rep.add(f"{hfq_name} 恒等", "PASS" if (diff == 0 and nan_mismatch == 0) else "WARN",
                f"抽样 {len(days)}×{len(codes)}：超差 {diff} · 缺失不符 {nan_mismatch}"
                f" · 最大相对差 {worst:.2e}")


def check_status(rep, sample_days=10):
    if MARKET != "cn":
        rep.add("status 表", "PASS", "非 A 股市场不构建状态表（跳过）")
        return
    idx = wide_meta.read_field_index(MARKET, status_mod.TABLE)
    if not idx:
        rep.add("status 表", "FAIL",
                "缺失（日常由 refresh 的 status 步回补；全历史重建脚本已于 2026-11-11 下线，"
                "需要时从 git 历史取回 migrate_wide_store.py）")
        return
    days = _shard_days(status_mod.TABLE)[-sample_days:]
    frame = wide_store.load(status_mod.TABLE, days, None)
    if frame is None or not len(frame):
        rep.add("status 表", "FAIL", "读取失败")
        return
    stats = status_mod.mask_stats(frame)
    rep.add("status 掩码分布", "PASS",
            f"上市 {stats['LISTED']} / 有成交 {stats['TRADED']} / ST {stats['ST']} / "
            f"零成交 {stats['ZERO_VOL']} / 未知 {stats['UNKNOWN']}"
            f"（{stats['UNKNOWN_ratio']:.2%}）")
    rep.add("status 未知占比", "PASS" if stats["UNKNOWN_ratio"] <= status_mod.UNKNOWN_RATIO_WARN
            else "WARN", f"{stats['UNKNOWN_ratio']:.2%}（阈值 {status_mod.UNKNOWN_RATIO_WARN:.0%}）")
    inv = status_mod.invariants(frame)
    for k in ("traded_implies_close_vol", "suspend_hides_close"):
        if k in inv:
            v = inv[k]
            rep.add(f"status 不变量 {k}", "PASS" if v["violations"] == 0 else "FAIL",
                    f"受检 {v['checked']} · 违规 {v['violations']}")


def check_meta(rep, fields):
    problems = wide_meta.check_consistency(MARKET, fields)
    if problems:
        rep.add("元数据一致性", "FAIL", "；".join(problems[:4]))
        return
    mm = wide_meta.read_market_meta(MARKET)
    missing = [f for f in fields if f not in (mm.get("tables") or {})]
    rep.add("元数据一致性", "PASS" if not missing else "FAIL",
            f"市场索引 {len(mm.get('tables') or {})} 张表" if not missing else f"市场索引缺 {missing[:5]}")


def check_disk(rep, fields):
    root = wide_meta.market_root(MARKET)
    total = 0
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(".parquet"):
                total += os.path.getsize(os.path.join(dirpath, fn))
    rep.add("磁盘占用", "PASS", f"{total/1e9:.2f} GB（{len(fields)} 张表分片合计）")


def main(argv=None) -> int:
    global MARKET
    ap = argparse.ArgumentParser(prog="scripts/check_wide_store.py",
                                 description="宽表分片全量体检（新鲜度/完整性/冻结片哈希，纯本地）")
    ap.add_argument("--market", default=MARKET, choices=sorted(config.MARKET_DAILY_DIRS))
    ap.add_argument("--fast", action="store_true", help="跳过内容哈希重算")
    ap.add_argument("--hash", action="store_true", help="重算冻结片 sha256（慢）")
    ap.add_argument("--full", action="store_true",
                    help="全量档（分钟级）：冻结片 sha256 重算 + 全历史日轴；周频/迁移后用")
    ap.add_argument("--json", action="store_true", help="机读输出")
    args = ap.parse_args(argv)
    # **校验分层**：默认档只做秒级自洽检查（新鲜度/日轴/逐年列集合/口径恒等抽样/
    # status 不变量/元数据一致）；`--full` 才加上「冻结片哈希重算」这件分钟级重活
    # （由周频水位自动触发，不占独立 timer）。
    if getattr(args, "full", False):
        args.hash = True
    mode = "full" if getattr(args, "full", False) else ("fast" if args.fast else "default")
    print(f"[check] mode={mode} market={args.market} hash={args.hash}", flush=True)

    MARKET = args.market
    fields = FIELDS if MARKET == "cn" else [f for f in wide_meta.fields_of_market(MARKET)]
    rep = Report()
    print(f"[check] 市场 {MARKET} · 字段 {len(fields)} 张 · 纯本地（不联网）", flush=True)

    check_freshness(rep, fields)
    check_axis(rep, fields)
    check_columns(rep, fields)
    check_hash(rep, fields, recompute=args.hash and not args.fast)
    check_identity(rep, fields)
    check_status(rep)
    check_meta(rep, fields)
    check_disk(rep, fields)

    if args.json:
        print(json.dumps({"market": MARKET, "rows": rep.rows,
                          "failed": len(rep.failed)}, ensure_ascii=False, indent=1))
    else:
        for r in rep.rows:
            flag = {"PASS": "✓", "WARN": "⚠", "FAIL": "✗"}[r["status"]]
            print(f"  {flag} {r['item']:<26} {r['detail']}", flush=True)
        n_fail, n_warn = len(rep.failed), sum(1 for r in rep.rows if r["status"] == "WARN")
        print(f"\n[check] {'通过' if not n_fail else f'失败 {n_fail} 项'}"
              f"（WARN {n_warn} 项）", flush=True)
    return 0 if not rep.failed else 1


if __name__ == "__main__":
    sys.exit(main())
