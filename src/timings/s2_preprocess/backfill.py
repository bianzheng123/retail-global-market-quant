# -*- coding: utf-8 -*-
"""timings.s2_preprocess.backfill：**样本补足第二级 —— 往前补抓历史**（子进程调取数入口）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR:timings/s2_preprocess/backfill.py

## 触发条件与边界

只有 `sufficiency.judge()` 判定「扩到数据起点后仍不够 `min_n`」且 `target.extend_back=auto`
（缺省）时才被调用；补到数据源真实起点仍不够 → 调用方跳过该因子/该折并告警（不放宽门槛）。

## 为什么走 subprocess（而不是 import `data.refresh`）

* `src/timings/` 只被允许 import `data.store.paths`（落盘路径常量）；直接调 `data.refresh`
  会把「编排」这一层也拉进依赖图，容易出现 `data → timings` 的回环；
* 与 `src/benchmark/` 的既有约定一致：**补数只允许 subprocess 调既有取数脚本**；
* 子进程天然隔离：取数崩溃/限额/锁占用都不会污染研究进程。

## 幂等与安全

* 每个取数脚本自身是「断点续传 / 已存在即跳过 / 覆盖重算」，本模块不额外删文件；
* 取数锁 `data/.fetch.lock` 被占用时，脚本以退出码 **2** 结束 → 这里记为 `skipped`，
  研究链路继续用现盘数据（报告里标注 `backfill_skipped`）；
* 单条命令有超时上限，超时记 `skipped` 并继续下一条。

## 按 `needs` 最小化范围

只补候选池**实际用到**的数据集（`macro` / `breadth` / `crowding` / `valuation` /
`futures` / `credit`）+ 择时对象自身的行情（官方宽基才需要），不做「全都重抓」。
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Any, Iterable, List, Mapping

from timings.factors import FACTOR_REGISTRY

#: 仓库根（`src/timings/s2_preprocess/backfill.py` 往上三层）
_WS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
#: 取数入口（唯一；`src/` 内没有也不允许有 CLI）
FETCH_SCRIPT = os.path.join(_WS, "scripts", "fetch.py")

#: 单条取数命令的缺省超时（秒）：全量重建宽度/基差是分钟级，给足 30 分钟
DEFAULT_TIMEOUT = 1800


def _cmd(*args: str) -> List[str]:
    """`python scripts/fetch.py <args>`（用当前解释器，保证与研究的 venv 一致）。"""
    return [sys.executable, FETCH_SCRIPT, *args]


def _needs_of(instances: Iterable) -> set:
    """候选池实际用到的数据依赖集合（因子注册表里的 `needs`）。"""
    out = set()
    for inst in instances or ():
        spec = FACTOR_REGISTRY.get(str(getattr(inst, "factor", "")))
        if spec is not None:
            out |= set(spec.needs)
    return out


def plan_backfill(instances: Iterable, target: Any, want_start: str) -> List[dict]:
    """按 `needs` 拼出**要跑哪些取数命令**（不执行，便于单测/试跑）。

    返回 `[{"dataset", "start", "cmd": [..]}]`；顺序固定（行情 → 宏观 → 宽度 → 估值 →
    基差 → 信用），便于日志与复跑对得上。
    """
    needs = _needs_of(instances)
    start = str(want_start or "")
    steps: List[dict] = []

    def add(dataset: str, cmd: List[str], step_item: str = "") -> None:
        steps.append({"dataset": dataset, "start": step_item or None, "cmd": cmd})

    # ① 择时对象自身的行情（自建指数来自 A 股收益宽表，不在这里补）
    kind = str(getattr(target, "kind", "") or "")
    if kind == "official_parquet":
        args = ["index", "--task", "daily"] + (["--start", start] if start else [])
        add("index", _cmd(*args), start)
    # ② 宏观（接口按区间全量刷新，无 --start）
    if "macro" in needs:
        add("macro", _cmd("macro"))
    # ③ 日频宽度 / 拥挤度（同一脚本一起产出）
    if needs & {"breadth", "crowding"}:
        add("breadth_daily", _cmd("breadth-daily", *(["--start", start] if start else [])), start)
    # ④ 指数估值（只对官方指数有意义；`--codes` 取该对象的候选代码）
    if "valuation" in needs:
        codes = ",".join(str(code_text) for code_text in (getattr(target, "codes", ()) or ()))
        args = ["index-basic"] + (["--start", start] if start else [])
        args += (["--codes", codes] if codes else [])
        add("index_basic", _cmd(*args), start)
    # ⑤ 股指期货基差（全历史一次重建）
    if "futures" in needs:
        add("futures_basis", _cmd("futures-basis"))
    # ⑥ 信用利差（akshare 按年起抓，可给起点）
    if "credit" in needs:
        add("credit", _cmd("credit", *(["--start", start] if start else [])), start)
    return steps


def run_backfill(steps: Iterable[Mapping], timeout: int = DEFAULT_TIMEOUT,
                 cwd: str = None) -> List[dict]:
    """逐条执行取数命令，返回**结构化日志**（`[{dataset, start, cmd, rc, skipped, reason}]`）。

    * 退出码 0 → 成功；2 → 取数锁被占用（`skipped=True`，用现盘数据继续）；
    * 其它非 0 → `skipped=False` 但带 `reason`（调用方告警，不中断研究）；
    * 超时 / 起不来 → `skipped=True` + `reason`。
    """
    log: List[dict] = []
    for step in steps or ():
        cmd = list(step.get("cmd") or ())
        if not cmd:
            continue
        print(f"[timings] 补数：{' '.join(cmd)}", flush=True)
        try:
            proc = subprocess.run(cmd, cwd=cwd or _WS, capture_output=True,
                                  text=True, timeout=int(timeout))
        except subprocess.TimeoutExpired:
            log.append({"dataset": step.get("dataset"), "start": step.get("start"),
                        "cmd": " ".join(cmd), "rc": None, "skipped": True,
                        "reason": f"超时（>{timeout}s）"})
            print(f"[timings] ⚠️ 补数超时：{step.get('dataset')}", flush=True)
            continue
        except OSError as e:
            log.append({"dataset": step.get("dataset"), "start": step.get("start"),
                        "cmd": " ".join(cmd), "rc": None, "skipped": True,
                        "reason": f"启动失败：{e}"})
            continue
        rc = int(proc.returncode)
        skipped = rc == 2
        reason = ""
        if skipped:
            reason = "取数锁被占用（退出码 2），用现盘数据继续"
        elif rc != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            reason = tail[-1][:300] if tail else f"退出码 {rc}"
        log.append({"dataset": step.get("dataset"), "start": step.get("start"),
                    "cmd": " ".join(cmd), "rc": rc, "skipped": skipped,
                    "reason": reason})
        if rc not in (0, 2):
            print(f"[timings] ⚠️ 补数失败（{step.get('dataset')}，rc={rc}）：{reason}", flush=True)
    return log


def describe(log: Iterable[Mapping]) -> str:
    """一行摘要（日志 / 报告口径章共用）。"""
    rows = list(log or ())
    if not rows:
        return "补数：未触发"
    ok = sum(1 for row_item in rows if row_item.get("rc") == 0)
    skip = sum(1 for row_item in rows if row_item.get("skipped"))
    fail = len(rows) - ok - skip
    parts = [f"补数 {len(rows)} 项：成功 {ok}"]
    if skip:
        parts.append(f"跳过 {skip}")
    if fail:
        parts.append(f"失败 {fail}")
    return "、".join(parts)


__all__ = ["DEFAULT_TIMEOUT", "FETCH_SCRIPT", "describe", "plan_backfill", "run_backfill"]
