# -*- coding: utf-8 -*-
"""只读真跑：`ENTRIES` 里全部入口的 `--help` + `fetch.py` 的无副作用子命令。

**全程不联网、不写盘、不读大面板**：只允许 `refresh --list`（打印计划）、`cache`（只统计
元信息）、`lock-status`（读锁文件）、`index-list`（读注册表）。并断言 `refresh --list`
前后**文件集合不变**。
"""
import os

import pytest

from conftest import ENTRIES  # noqa: E402  （pytest 会把 test/cli 加入 sys.path）

#: 每个入口 `--help` 输出里必须出现的标志串（防止参数被悄悄改名）
HELP_MARKERS = {
    "train": ["--config"],
    "predict": ["--strategy"],
    "predict_replay": ["--strategy", "--date", "--list"],
    "fetch": ["<子命令>", "refresh", "cache", "build"],
    "report": ["TRAIN_YAML"],
    "predict_ic": ["--strategy", "--through", "--no-mail"],
}


@pytest.mark.parametrize("name", sorted(ENTRIES))
def test_entry_help_runs_and_mentions_flags(run_script, ws_root, name):
    rel = os.path.relpath(ENTRIES[name], ws_root)
    r = run_script(rel, "--help", timeout=120)
    assert r.returncode == 0, f"{rel} --help 失败：{r.stderr[-500:]}"
    assert r.stdout.splitlines()[0].startswith("usage:")
    for marker in HELP_MARKERS[name]:
        assert marker in r.stdout, f"{rel} 的 --help 缺 {marker}"


def test_fetch_refresh_list_is_pure(run_script, ws_root):
    """`refresh --list` 只打印计划：输出含步骤数，且不产生任何新文件。"""
    data_dir = os.path.join(ws_root, "data")

    def snapshot():
        out = set()
        for dirpath, _dirnames, filenames in os.walk(data_dir):
            for fn in filenames:
                out.add(os.path.join(dirpath, fn))
        return out

    before = snapshot()
    r = run_script("scripts/fetch.py", "refresh", "--boards", "cn_main,cn_gem", "--list",
                   timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "窗口" in r.stdout
    assert "cn_main" in r.stdout
    assert snapshot() == before, "`refresh --list` 不该写盘"


def test_fetch_cache_stats_is_readonly(run_script):
    r = run_script("scripts/fetch.py", "cache", timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert ("[OK" in r.stdout) or ("[MISS" in r.stdout)


def test_fetch_lock_status(run_script):
    r = run_script("scripts/fetch.py", "lock-status", timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "锁文件" in r.stdout


def test_fetch_index_list(run_script):
    r = run_script("scripts/fetch.py", "index-list", timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "benchmark_pool 可选" in r.stdout
