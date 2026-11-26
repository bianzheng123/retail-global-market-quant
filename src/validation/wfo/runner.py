# -*- coding: utf-8 -*-
"""validation.wfo.runner：**折串行执行器**（逐折执行、失败隔离、断点续跑）。

设计要点（改之前先读）：

  1. 全轴数据（行情宽表 / 池名单 / 涨跌停集合等）由 `method.prepare(axis)` 在**进程内一次**
     装配，放在模块级 `_SHARED`，各折按窗口切片复用（实测 0.05s/折 vs 整段重建 190s）。
     它只是「一次 WFO 的只读缓存」，与进程/序列化无关。
  2. **折间不并行（2026-11-08 用户决定）**：每一折内部已经有并行——折内 step1 的筛选按
     `strategy_equity_selection.para.single_filter.workers` 起进程池，那是全仓**唯一**的进程池调用点。折间再并行只会造出
     两级嵌套，且每折各占一份 CUDA 上下文与回测面板（约 2GB/折），收益抵不过复杂度。
     代价：8 折串行约 64 分钟（单折筛选约 8 分钟，见 `s5_composite/fit.py` 的实测注记）。
  3. 单折数据由 `method.fold_data(_SHARED, fold)` 切片；`limit_perfold=True`（旧口径 A/B）
     时 `_SHARED` 为 None，各折自建。
  4. 每折产物落 `folds/fold<YYYYMM>/fold.json`（含 schema），**schema 不匹配即重跑**；
     `ctx.force=True` 时忽略已完成标记。

**为什么这里连一个 `mp`/`fork` 都没有**：折在主进程里逐个跑，所以不存在「fork 之后子进程
能不能建 CUDA」这个问题，回测也因此可以固定走 GPU（唯一设备路径见 `common.util.gpu.require_cuda`）。

本模块不含任何策略/市场逻辑，也不 import 因子层或数据层。
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from validation.wfo import protocol, windows

# --------------------------------------------------------------------------- #
# 模块级只读状态（一次 WFO 的上下文；不跨调用复用，`run_folds` 每次重设）
# --------------------------------------------------------------------------- #
_SHARED: Any = None
_METHOD: Any = None
_CTX: Optional[protocol.WfoContext] = None
_WINDOWS: Dict[int, protocol.FoldWindow] = {}


def shared() -> Any:
    """本次 WFO 装配的全轴数据（None = 各折自建，旧口径）。"""
    return _SHARED


def set_shared(shared_data: Any) -> Any:
    """注入全轴数据（方法在 `prepare()` 里调，或用 `limit_perfold` 显式关闭）。"""
    global _SHARED
    _SHARED = shared_data
    return _SHARED


def prepare_shared(method: Any, spec: Any, months: Sequence[int],
                   ctx: Optional[protocol.WfoContext] = None) -> Dict[int, protocol.FoldWindow]:
    """派生折窗口 + 一次装配全轴数据，返回 `{折月: FoldWindow}`。"""
    global _WINDOWS
    wins = {int(month_num): method.fold_window(int(month_num), spec) for month_num in months}
    if not wins:
        raise SystemExit("[wfo] 没有待跑的折（折月为空）")
    _WINDOWS = wins
    if ctx is not None and ctx.limit_perfold:
        set_shared(None)
        print("[wfo] limit_perfold：行情数据按折重建（旧口径，仅 A/B）", flush=True)
        return wins
    axis = (min(win_item.train[0] for win_item in wins.values()),
            max(win_item.eval[1] for win_item in wins.values()))
    t0 = time.time()
    fold_data = method.prepare(axis)
    if fold_data is not None:
        print(f"[wfo] 全轴装配 {axis[0]}~{axis[1]}（{len(wins)} 折共享，"
              f"{time.time() - t0:.0f}s）", flush=True)
    set_shared(fold_data)
    return wins


# --------------------------------------------------------------------------- #
# 单折执行
# --------------------------------------------------------------------------- #
def fold_job(fold_month: int) -> protocol.FoldResult:
    """单折执行体：切片全轴数据 → 跑方法 → 落盘。

    **不设任何设备环境变量**：折内回测与筛选一样走 GPU（唯一设备路径）。
    """
    if _METHOD is None or _CTX is None:
        raise SystemExit("[wfo] runner 未初始化（先调 run_folds / prepare_shared）")
    fold = _WINDOWS[int(fold_month)]
    fold_data = _METHOD.fold_data(shared(), fold)
    fold_result = _METHOD.run_fold(fold, fold_data, _CTX)
    protocol.save_fold(fold_result, protocol.fold_dir_of(_CTX.out_dir, fold), _CTX.schema)
    return fold_result


def run_folds(method: Any, ctx: protocol.WfoContext, months: Optional[Sequence[int]] = None,
              spec: Any = None) -> Tuple[Dict[int, protocol.FoldResult], List[int]]:
    """**逐折串行**跑一批折，返回 `({折月: FoldResult}, 失败折月列表)`。

    `spec` 缺省取 `ctx.spec`；`months` 缺省取 `spec.resolve_months()`。
    已完成的折（同 schema 的 `fold.json`）在 `ctx.force=False` 时直接复用。

    失败隔离：单折的 `SystemExit` / 任意异常只记进 `fails`，不打断其余折——「一折崩了整轮
    白跑」是 WFO 最贵的坑。折日志直接打到 stdout（不再落 `run.log` 再回显：串行执行没有交错问题）。
    """
    global _METHOD, _CTX
    spec = spec if spec is not None else ctx.spec
    fold_months = [int(month_num) for month_num in
                   (months if months is not None else spec.resolve_months())]
    if not fold_months:
        raise SystemExit("[wfo] 折月为空：检查 test_stride_months / start_month~end_month")
    _METHOD, _CTX = method, ctx
    wins = prepare_shared(method, spec, fold_months, ctx)

    results: Dict[int, protocol.FoldResult] = {}
    fails: List[int] = []
    todo: List[int] = []
    for month_num in fold_months:
        fdir = protocol.fold_dir_of(ctx.out_dir, wins[month_num])
        if not ctx.force and protocol.fold_done(fdir, ctx.schema):
            fold_result = protocol.load_fold(fdir, ctx.schema)
            if fold_result is not None:
                results[month_num] = fold_result
                print(f"[wfo] {wins[month_num].label} 已完成（同 schema {ctx.schema}），复用", flush=True)
                continue
        todo.append(month_num)
    if not todo:
        return results, fails

    print(f"[wfo] 折串行执行 {len(todo)} 折（折内 step1 的进程池是全仓唯一的并行点）",
          flush=True)
    t_all = time.time()
    for month_num in todo:
        t0 = time.time()
        try:
            results[month_num] = fold_job(month_num)
        except SystemExit as exc:
            fails.append(month_num)
            print(f"[wfo] ❌ {wins[month_num].label} 失败：{exc}", flush=True)
        except Exception as exc:  # noqa: BLE001 — 单折异常不应打断其余折
            fails.append(month_num)
            if os.environ.get("WFO_TRACEBACK"):
                import traceback
                traceback.print_exc()
            print(f"[wfo] ❌ {wins[month_num].label} 异常 {type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"[wfo] ✅ {wins[month_num].label} 结束，{time.time() - t0:.0f}s"
                  f"（累计 {time.time() - t_all:.0f}s）", flush=True)
    return results, fails


def axis_of(wins: Dict[int, protocol.FoldWindow]) -> windows.Span:
    """折窗口集合的全轴区间（`windows.axis_of` 的对象版，日志/溯源用）。"""
    if not wins:
        raise SystemExit("[wfo] 没有折窗口")
    return (min(win_item.train[0] for win_item in wins.values()),
            max(win_item.eval[1] for win_item in wins.values()))


__all__ = ["shared", "set_shared", "prepare_shared", "fold_job", "run_folds", "axis_of"]
