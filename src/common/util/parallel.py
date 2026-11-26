# -*- coding: utf-8 -*-
"""common.util.parallel：**全仓唯一的并行原语**（进程 / 线程两种，都「一步一池」）。

## 两条硬规矩

1. **一步一池**：`pmap` / `tmap` 内部用 `with` 建池、映射、退出即关；**不缓存任何池对象、
   不跨步骤复用**。池只是「某一个步骤内部的一段并行」，不是全局资源。
   （反例：把 `ProcessPoolExecutor` 存进模块级变量或 `state._G` 里长期持有——那会让
   「池在哪个进程里、还活着吗」变成隐式状态，正是要消灭的复杂度。）
2. **worker 必须是模块级函数**：`pmap` 的 worker 要被 pickle 到子进程，闭包 / 局部函数
   一律不行（`tmap` 走线程，可以用局部函数，不受此限）；入参就是「一个元素」，
   出参必须是**小结果**（big panel 不许回传，靠磁盘缓存交换）。

## 用 `pmap` 的一个前提

`pmap` 走 fork：worker 依赖的只读上下文（`s3_single_filter.state._G`，300MB+）靠 COW 继承、
不参与 pickle，所以**没有 fork 的平台直接退回串行并告警**（换 spawn 会让 `_G` 变空 →
静默不预处理）。

**调用 `pmap` 前，主进程不得已初始化 CUDA**：step1 的 worker 在子进程里建 CUDA，父进程若已上卡，
fork 之后子进程建上下文会失败。**全仓只有 step1 这一个调用点涉及 CUDA**，其余 worker 都不碰卡
（step2/3/4 全在主进程内跑，WFO 折也是串行）。

## 并发度缺省值

`DEFAULT_GPU_WORKERS` / `IO_WORKERS` / `DEFAULT_MEMORY_GB` 是**yaml 未写时的缺省值**，
真身在本文件；参与判定的阈值仍然只能写在根 `config/<包名>/*.yaml`。
`single_filter` 的 `workers` / `io_workers` / `memory_gb` **写多少就跑多少**，不做截断。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable, Iterable, List, Sequence

#: `pmap` 未显式给 workers 时的**缺省值**（不是上限）：每个子进程各持一个 CUDA 上下文
#: （≈1.2~1.5GB 显存，含 4 档收益面板 + rank 排序临时量）。24 核机器若按 `cpu_count` 起
#: 24 个进程必爆，所以缺省取 8；yaml 的 `strategy_equity_selection.para.single_filter.workers` 写多少就跑多少（不截断）。
#: **只影响耗时，不影响任何数值。**
DEFAULT_GPU_WORKERS = 8

#: `tmap` 未显式给 workers 时的缺省线程数：pyarrow 读单票文件（读时释放 GIL）。纯 IO，不占显存。
IO_WORKERS = 16

#: 内存缓存预算的缺省值（GB）：**一个数同时管**「筛选面板预装」与「合成因子面板常驻」。
#: 621 个因子 × 16MB/因子 ≈ 10GB，取 12 让它整段装下（装不下就整段不装、回退磁盘）。
DEFAULT_MEMORY_GB = 12.0


def available_mem_bytes() -> int:
    """**可用**物理内存（字节），取不到时按 8GB 估计。

    用途只有两个：算内存缓存预算的缺省、校验 `strategy_equity_selection.para.single_filter.memory_gb` 是否超机器容量。
    不参与任何判定。真身只此一处（`panel_io` 与 `adapter` 都调它）。

    口径（2026-11-08 修正，此前误用 `SC_AVPHYS_PAGES`）：
      ① 首选 `/proc/meminfo::MemAvailable` —— 内核估算的「不触发 swap 的可分配量」，
         含可回收 page cache，是「还能吃下多少」的真实口径；
      ② 次选 `sysconf(SC_AVPHYS_PAGES)` —— 只是**完全空闲页**，不含 page cache，
         在跑过大 IO 的机器上会严重低估（实测 45GB 机器报 8GB），
         使 `memory_gb` 护栏把本该放行的预算判成超限；
      ③ 都取不到按 8GB 兜底（与旧行为一致，不引入新失败路径）。
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as file_handle:
            for line in file_handle:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    if kb > 0:
                        return kb * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 8 * 1024 ** 3


def fork_ctx() -> Any:
    """返回可 `fork` 的 multiprocessing 上下文；平台不支持时返回 None。

    为什么必须是 fork：worker 依赖调用方进程里的只读上下文（`state._G`，300MB+），
    fork 让子进程直接继承，**不参与 pickle**。换 spawn/forkserver 后子进程里那份上下文
    为空，`panel_io._load_panel` 会静默不预处理 —— 宁可退回串行，也不允许口径出错。
    """
    try:
        if "fork" not in mp.get_all_start_methods():
            return None
        return mp.get_context("fork")
    except (ValueError, OSError):        # 极老/受限环境
        return None


def _cuda_initialized() -> bool:
    """父进程是否已初始化 CUDA。

    不主动 `import torch`：纯 CPU 路径（如只算 IC 的体检）不该被拖进 CUDA 依赖，
    所以只看 `sys.modules` 里是否已经加载过 torch。
    """
    mod = sys.modules.get("torch")
    if mod is None:
        return False
    try:
        return bool(mod.cuda.is_initialized())
    except Exception:      # noqa: BLE001  CUDA 不可用/驱动异常都按「未初始化」处理
        return False


def _as_list(items: Iterable) -> List:
    return list(items or [])


def pmap(fn: Callable, items: Sequence, workers: int | None = None,
         what: str = "并行") -> List:
    """**保序**的进程并行映射（一次调用 = 一个池，退出即关）。

    `fn` 必须是模块级函数（可 pickle），只读调用方进程里已就绪的只读上下文；
    **不得在 fn 里初始化 CUDA**，唯一例外见模块头的 step1 说明。

    `workers<=1`、`items` 少于 2 个、或平台无 fork 时**就地串行**（结果一致，只慢不坏）。
    串行分支不再像 2026-11-02 那样「也必须进子进程」——那条规矩是给「主进程永不初始化
    CUDA」服务的；现在 GPU 归调用方独占，子进程只在真并行时才存在。
    """
    items = _as_list(items)
    if not items:
        return []
    n = len(items)
    w = int(workers or 0) or (os.cpu_count() or 4)
    w = max(1, min(w, n))
    if w <= 1:
        return [fn(item) for item in items]
    ctx = fork_ctx()
    if ctx is None:
        print(f"[parallel] ⚠️ 平台不支持 fork：{what} 退回串行"
              "（worker 依赖 fork 继承的只读上下文，换 spawn 会静默不预处理）", flush=True)
        return [fn(item) for item in items]
    # CUDA 与 fork 互斥：父进程已初始化 CUDA 时，fork 出的子进程一碰 CUDA 就抛
    # `Cannot re-initialize CUDA in forked subprocess`（2026-11-13 折内重筛实测 8 折全挂）。
    # 换 spawn 会丢 fork 继承的只读上下文（见 `fork_ctx` 注释），所以这里**显式降级串行**：
    # 结果一致、只慢不坏；不静默——必须打日志，否则「并行配了没生效」查不出来。
    if _cuda_initialized():
        print(f"[parallel] ⚠️ 父进程已初始化 CUDA，{what} 无法 fork 并行 → 显式串行"
              f"（workers={w} 被忽略；这是 CUDA×fork 的硬限制，不是配置错误）", flush=True)
        return [fn(item) for item in items]
    with ProcessPoolExecutor(max_workers=w, mp_context=ctx) as ex:
        return list(ex.map(fn, items, chunksize=1))


def tmap(fn: Callable, items: Sequence, workers: int | None = None,
         what: str = "IO 并行") -> List:
    """**保序**的线程并行映射（IO 专用：pyarrow 读盘释放 GIL，不创建进程、不碰 CUDA）。

    线程池同样「一步一池」，一次调用内建毁。`fn` 可以是局部函数/闭包（线程不 pickle）。
    """
    items = _as_list(items)
    if not items:
        return []
    n = len(items)
    w = int(workers or 0) or IO_WORKERS
    w = max(1, min(w, n))
    if w <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=w) as ex:
        return list(ex.map(fn, items))


_SENTINEL = object()


def tmap_iter(fn: Callable, items: Sequence,
              workers: int | None = None) -> Iterator[Any]:
    """**保序 + 流式**的线程映射：边算边吐，用于「单个结果很大」的 IO 场景
    （如 `data/store/wide_store` 逐票读全历史，一次全物化会多占 1~2GB）。

    在飞任务数限制为 `2 × workers`，因此内存峰值 ≈ `2×workers` 个结果，不是全部。
    """
    items = _as_list(items)
    if not items:
        return
    n = len(items)
    w = int(workers or 0) or IO_WORKERS
    w = max(1, min(w, n))
    if w <= 1:
        for item in items:
            yield fn(item)
        return
    from collections import deque

    with ThreadPoolExecutor(max_workers=w) as ex:
        pending = deque()
        it = iter(items)
        for _ in range(min(n, 2 * w)):
            pending.append(ex.submit(fn, next(it)))
        for _ in range(n):
            yield pending.popleft().result()
            nxt = next(it, _SENTINEL)
            if nxt is not _SENTINEL:
                pending.append(ex.submit(fn, nxt))
