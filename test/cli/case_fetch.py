# -*- coding: utf-8 -*-
"""`scripts/fetch.py` 的子命令路由：`--task` 分派、`--limit` 切片、退出码映射。

handler 内部是**懒 import**，所以打桩目标是「真实模块里的功能函数」
（如 `data.sources.tushare.meta.fetch_meta`），不是 `scripts.fetch.xxx`。
"""
import os

import pytest

#: 子命令 → 该子命令里必须存在的参数（`--help` 断言用）
#: 与 `scripts/fetch.py::_build_parser` 逐条对齐；新增/删子命令必须同步这里。
SUBCOMMANDS = {
    # ---- A 股取数 ----
    "fetch-data": ["--task", "--limit"],
    "index": ["--task", "--codes", "--start", "--limit", "--refresh"],
    "fundamental": ["--task", "--codes", "--dry-run", "--force", "--only-missing", "--limit"],
    "fama": ["--task", "--limit"],
    "capital-flow": ["--task", "--codes", "--start", "--end", "--limit", "--refresh"],
    "fund-sentiment": ["--only-list", "--only-share", "--include-delisted", "--limit"],
    "sync-daily-basic": ["--day", "--days", "--policy", "--dry-run", "--start", "--end"],
    "breadth": ["--task"],
    "sw-industry": ["--limit", "--dry-run"],
    "macro": [],
    "minute-kline": ["--freq", "--probe", "--verify-only", "--codes", "--start", "--end",
                     "--limit", "--refresh", "--universe", "--no-retry"],
    "security": ["--market"],
    "index-quote": ["--codes", "--list"],
    "index-basic": ["--codes", "--start", "--end", "--limit", "--refresh"],
    "breadth-daily": ["--start", "--end", "--limit", "--from-cache", "--from-network"],
    "futures-basis": ["--start", "--limit"],
    "futures-holding": ["--start", "--limit"],
    "credit": ["--start", "--refresh"],
    "limit-up-state": ["--start", "--end", "--limit", "--refresh", "--dry-run"],
    "limit-up-pool": ["--start", "--end", "--days", "--kind", "--limit", "--refresh", "--dry-run"],
    "qvix": ["--codes", "--refresh"],
    "southbound": ["--refresh"],
    "repurchase": ["--refresh"],
    # ---- 美股 ----
    "us-kline": ["--adjust", "--check", "--codes", "--limit", "--refresh", "--skip-quota-check"],
    "us-kline-sina": ["--what", "--check", "--codes", "--limit", "--refresh"],
    "us-earnings": ["--start", "--end", "--codes", "--limit", "--refresh", "--events-only",
                    "--calendar-only", "--by-code-only"],
    "us-pool": ["--check", "--top-n"],
    "us-shares": ["--all", "--bulk", "--check", "--codes", "--limit", "--refresh", "--start"],
    "us-mv": ["--check", "--start", "--end"],
    "us-delisted": ["--check"],
    "us-stock-list": ["--check", "--limit", "--no-cap"],
    "us-treasury": ["--start", "--refresh"],
    "us-index": ["--codes", "--refresh", "--list", "--check"],
    # ---- 港股 ----
    "hk-kline": ["--adjust", "--check", "--codes", "--limit", "--refresh", "--skip-quota-check"],
    "hk-index": ["--codes", "--refresh"],
    "hk-index-pe": ["--codes", "--monthly", "--refresh"],
    "hk-stock-list": ["--check", "--limit", "--no-cap"],
    # ---- 缓存 / 调度 / 只读 ----
    "cache": ["--check", "--fields", "--prune-boards"],
    "screen-cache": ["--table", "--sig", "--clear"],
    "prep-cache": ["--sig", "--fid", "--clear"],
    "refresh": ["--market", "--boards", "--codes", "--list", "--weekly", "--force-weekly",
                "--from-strategy"],
    "lock-status": [],
    "index-list": [],
    "trigger-list": [],
    "trigger-render": [],
    # 唯一数据构建入口（原 rebuild_pools / build_shared_panels 并入）
    "build": ["--config", "--full", "--panel", "--factors", "--benchmark",
              "--market", "--boards", "--start", "--end", "--dry-run",
              "--limit", "--tolerance", "--allow-shrink", "--no-clean"],
}


def test_all_subcommands_registered(load_entry):
    mod = load_entry("fetch")
    parser = mod._build_parser()
    # 收集子命令名（argparse 私有属性但稳定：dest=cmd 的 choices）
    actions = [a for a in parser._actions if getattr(a, "choices", None) and a.dest == "cmd"]
    assert actions, "未注册任何子命令"
    names = set(actions[0].choices)
    assert names == set(SUBCOMMANDS), f"子命令集合不一致：多 {names - set(SUBCOMMANDS)} / " \
                                      f"少 {set(SUBCOMMANDS) - names}"


@pytest.mark.parametrize("cmd", sorted(SUBCOMMANDS))
def test_subcommand_help_exits_0(load_entry, run_entry, cmd):
    mod = load_entry("fetch")
    rc, out, _err = run_entry(mod, [cmd, "--help"])
    assert rc == 0, cmd
    assert "usage:" in out
    for flag in SUBCOMMANDS[cmd]:
        assert flag in out, f"{cmd} 的 --help 缺 {flag}"


def test_no_subcommand_prints_help_and_returns_1(load_entry, run_entry):
    mod = load_entry("fetch")
    rc, out, _err = run_entry(mod, [])
    assert rc == 1
    assert "usage:" in out


def test_fetch_data_dispatch(load_entry, run_entry, monkeypatch):
    """`--task` 分派到三个独立数据集模块（2026-11-12 拆文件后 meta/valuation/kline 各一个）。"""
    mod = load_entry("fetch")
    from data.sources.tushare import kline as kline_mod
    from data.sources.tushare import meta as meta_mod
    from data.sources.tushare import valuation as val_mod

    calls = []
    monkeypatch.setattr(meta_mod, "fetch_meta", lambda **k: calls.append(("meta", k)))
    monkeypatch.setattr(val_mod, "fetch_mv", lambda **k: calls.append(("mv", k)))
    monkeypatch.setattr(kline_mod, "fetch_kline", lambda **k: calls.append(("kline", k)))

    assert run_entry(mod, ["fetch-data", "--task", "meta", "--limit", "3"])[0] == 0
    assert run_entry(mod, ["fetch-data", "--task", "mv"])[0] == 0
    assert run_entry(mod, ["fetch-data", "--task", "kline", "--limit", "5"])[0] == 0
    assert calls[0] == ("meta", {"limit": 3})
    assert calls[1] == ("mv", {"limit": None})
    assert calls[2] == ("kline", {"limit": 5})


def test_fama_and_macro_route(load_entry, run_entry, monkeypatch):
    mod = load_entry("fetch")
    from data.sources.tushare import fama, macro

    seen = {}
    monkeypatch.setattr(fama, "fetch_fama",
                        lambda *, task, limit: seen.update(fama=(task, limit)) or None)
    monkeypatch.setattr(macro, "fetch_macro", lambda: seen.update(macro=True) or None)

    assert run_entry(mod, ["fama", "--task", "rf", "--limit", "5"])[0] == 0
    assert run_entry(mod, ["macro"])[0] == 0
    assert seen["fama"] == ("rf", 5)
    assert seen["macro"] is True


def test_universe_subcommand_removed(load_entry, run_entry):
    """2026-11-15：全市场名单下线，`fetch.py universe` 子命令必须不存在（红线 13）。"""
    mod = load_entry("fetch")
    rc, _out, _err = run_entry(mod, ["universe", "--market", "cn"])
    assert rc != 0


def test_cache_stats_is_readonly(load_entry, run_entry, monkeypatch):
    """无 `--ensure` = 只打印统计，不调 `ensure()`。"""
    mod = load_entry("fetch")
    from data.store import wide_store

    monkeypatch.setattr(wide_store, "stats", lambda: {
        "mv_total_mv": {"exists": True, "rows": 1, "cols": 2, "last_day": "20261030",
                        "size_mb": 0.1, "built_at": "2026-11-02T00:00:00"}})
    monkeypatch.setattr(wide_store, "ensure",
                        lambda *a, **k: pytest.fail("只读统计不该调 ensure()"))

    rc, out, _err = run_entry(mod, ["cache"])
    assert rc == 0
    assert "[OK" in out and "mv_total_mv" in out


def test_screen_cache_unknown_table_rejected(load_entry, run_entry):
    mod = load_entry("fetch")
    rc, _out, err = run_entry(mod, ["screen-cache", "--table", "不存在"])
    assert rc == 1
    assert "未知表" in err


def test_datalock_busy_maps_to_exit_2(load_entry, run_entry, monkeypatch):
    """锁被占用 → 退出码 2（等价于重构前取数脚本的 sys.exit(2)）。"""
    mod = load_entry("fetch")
    from data.sources.tushare import macro
    from data.store._data_lock import DataLockBusy

    def _busy():
        raise DataLockBusy({"pid": 1, "cmd": "other", "started_at": "x"})

    monkeypatch.setattr(macro, "fetch_macro", _busy)
    rc, _out, _err = run_entry(mod, ["macro"])
    assert rc == 2


# --------------------------------------------------------------------------- #
# build（2026-11-11：唯一数据构建入口）
# --------------------------------------------------------------------------- #
def _sample_train_config(samples):
    return os.path.join(samples, "train.yaml")


def test_build_dry_run_parses_config_and_plans(load_entry, run_entry, samples, monkeypatch):
    """`build --config` 自己解析出市场/板块/区间，并把窗口传给 `ingest.plan`。"""
    mod = load_entry("fetch")
    from equity_candidates.fetch import ingest

    seen = {}
    monkeypatch.setattr(ingest, "build_plan",
                        lambda **kw: seen.update(kw) or [])
    monkeypatch.setattr(ingest, "print_fetch_plan", lambda steps: seen.update(plan=steps))
    monkeypatch.setattr(ingest, "refresh",
                        lambda **kw: pytest.fail("dry-run 不该执行抓数"))

    rc, out, _err = run_entry(mod, ["build", "--config", _sample_train_config(samples),
                                    "--dry-run"])
    assert rc == 0, out
    assert "kind=multifactor" in out
    assert "cn_main,cn_gem" in out
    # 起点 = train.yaml 声明的 stock_candidates.start（20200102）回溯 1 年并取整到年初；
    # 终点 = 声明终点（早于最新已收盘日）。`kind: pool` 的 start 以 train.yaml 为准（缺则解析失败）。
    assert seen["window"] == ("20190101", "20240131")
    assert "pools" in seen["needs"] and "kline" in seen["needs"]
    assert seen["plan"] == []


def test_build_benchmark_dry_run(load_entry, run_entry, monkeypatch):
    mod = load_entry("fetch")
    from benchmark.custom import build as build_mod

    monkeypatch.setattr(build_mod, "build_benchmark",
                        lambda *a, **k: pytest.fail("dry-run 不该重建基准池"))
    rc, out, _err = run_entry(mod, ["build", "--benchmark", "smallFreeCapLiq", "--dry-run"])
    assert rc == 0
    assert "基准池 smallFreeCapLiq" in out


def test_build_panel_ret_passes_window(load_entry, run_entry, samples, monkeypatch):
    mod = load_entry("fetch")
    from data.store import ret_panel

    seen = {}
    monkeypatch.setattr(ret_panel, "build",
                        lambda **kw: seen.update(kw) or {"rows": 1, "rows_rebuilt": 1,
                                                         "start": kw.get("start"),
                                                         "end": kw.get("end")})
    rc, out, _err = run_entry(mod, ["build", "--config", _sample_train_config(samples),
                                    "--panel", "ret"])
    assert rc == 0, out
    assert seen["start"] == "20190101" and seen["end"] == "20240131"
    assert "ret_panel" in out


def test_build_requires_config_or_scope(load_entry, run_entry):
    rc, _out, err = run_entry(load_entry("fetch"), ["build"])
    assert rc == 1
    assert "--config" in err


def test_build_invalid_range_rejected(load_entry, run_entry, tmp_path):
    """区间非法必须硬报错，不允许悄悄退化成「全量抓取」。"""
    cfg = tmp_path / "bad.yaml"
    # A 股只准引用自建指数；`end` 早于 smallFreeCapLiq 定义起点（20170103）→ 区间非法
    cfg.write_text("stock_candidates: {collection: smallFreeCapLiq, end: '20080101'}\n",
                   encoding="utf-8")
    rc, _out, err = run_entry(load_entry("fetch"), ["build", "--config", str(cfg),
                                                   "--dry-run"])
    assert rc != 0
    assert "区间非法" in err
