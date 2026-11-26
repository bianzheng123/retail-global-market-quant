# -*- coding: utf-8 -*-
"""取数并发锁：同一时刻只允许一个进程写 data/。

📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/store/_data_lock.py

为什么需要：
  1. 多个 session 会同时跑取数（手工执行或 `src/data/refresh.py` 的按市场抓数编排），`src/data` 各脚本都往同一个
     `data/` 写文件，并发写会造成文件写半截、断点续传状态错乱。
  2. systemd 定时任务 `microcap-live.timer`（18:30）跑 `predict.py` → `data.refresh` 抓数，会与 session 抢同一批文件。

实现：`fcntl.flock` 在 `data/.fetch.lock` 上**非阻塞**加锁（进程级锁，进程退出即自动释放）。
      拿不到锁 → 抛 `DataLockBusy`（`exit_code = 2`），**不排队等待**（等待会让 session 无意义挂起）。

为什么是异常而不是退出码（2026-11-02 去 CLI）：
  取数脚本不再自带命令行入口，改由 `data/refresh.py` 进程内调用。库函数里 `sys.exit` 会直接杀掉
  推理进程，因此锁冲突改为异常；调用方（`refresh.py` / `scripts/fetch.py`）捕获后映射成
  「退出码 2 = 锁被占用」，语义与重构前完全一致。

锁文件放 `data/` 下的三个理由：被 `.gitignore` 忽略（不污染 `git status`）；
副本 worktree 通过 symlink 共享 `data/`，因此锁在副本之间同样生效；与被保护对象同路径，语义清晰。

用法（取数脚本 `run()` 首行）：
    from data.store import _data_lock
    _data_lock.acquire("fetch:kline")

查看锁状态（运维，无命令行入口）：
    python scripts/fetch.py lock-status
"""
import atexit
import datetime as dt
import json
import os
from typing import Any
import threading

try:
    import fcntl
except ImportError:  # 非 POSIX 环境（本项目运行在 Linux/WSL，理论不会走到）
    fcntl = None

_WS = os.path.abspath(__file__)
for _ in range(4):  # _data_lock.py -> store -> data -> src -> 工作区根
    _WS = os.path.dirname(_WS)
LOCK_PATH = os.path.join(_WS, "data", ".fetch.lock")

#: 取数锁被占用的退出码（重构前是 `sys.exit(2)`，调用方按此值跳过该市场）。
LOCK_BUSY_EXIT = 2

#: 进程级**引用计数**（2026-11-10）：同一进程里的多个取数步骤/线程共享同一把锁。
#:
#: 为什么必须改：旧实现每次 `acquire()` 都 `open()` 一个新 fd 并赋给全局 `_fp`，
#: 这会**关掉上一个 fd → 释放上一个锁**，再用新 fd 重新加锁。串行调用时看不出来
#: （每步都打印「已获得取数锁」），但一旦并行，线程 B 的 `acquire` 会静默放掉线程 A 的锁，
#: 表现为「偶发两个人同时写宽表」——那正是这把锁要防的事故。
#: 改成「首个 acquire 真正 flock，后续只计数」后，并行语义才成立。
_fp = None
_depth = 0
_guard = threading.RLock()


class DataLockBusy(RuntimeError):
    """取数锁被占用（等价于原先的退出码 2）。

    `holder` = 锁文件里记录的持有者 JSON 文本（可能为空串）。
    """

    exit_code = LOCK_BUSY_EXIT

    def __init__(self, holder: Any="", path: Any=LOCK_PATH) -> Any:
        self.holder = holder
        self.path = path
        super().__init__(
            "\n[data_lock] 另一个进程正在取数，本次跳过（退出码 %d）。\n"
            "  锁文件: %s\n  持有者: %s\n"
            "  处理: 等它跑完再重试。不要删锁文件强行并发——那正是要防的事故。\n"
            % (LOCK_BUSY_EXIT, path, holder or "（持有者信息不可用）"))


def _holder_info(cmd: Any=None) -> Any:
    return {
        "pid": os.getpid(),
        "cmd": str(cmd or "（未标注）"),
        "since": dt.datetime.now().isoformat(timespec="seconds"),
    }


def acquire(cmd: Any=None) -> Any:
    """获取取数锁（**可重入**：同一进程重复调用只计数，不再重复 flock）。

    `cmd` 只用于在锁文件里留下「谁在取数」的线索（日志/排障），不参与判定。
    拿不到锁抛 `DataLockBusy`（不再 `sys.exit`、不再读 `sys.argv`）。
    """
    global _fp, _depth
    with _guard:
        if _depth > 0:                      # 本进程已持有 → 只计数（并行/嵌套调用的正常路径）
            _depth += 1
            return
        if fcntl is None:
            print("[data_lock] 当前环境不支持 fcntl，跳过加锁（并发写风险自负）", flush=True)
            _depth = 1
            return

        os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
        fp = open(LOCK_PATH, "a+")
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fp.seek(0)
            holder = fp.read().strip()
            fp.close()
            raise DataLockBusy(holder) from None

        _fp = fp
        _depth = 1
        fp.seek(0)
        fp.truncate()
        fp.write(json.dumps(_holder_info(cmd), ensure_ascii=False))
        fp.flush()
        atexit.register(_release_all)
        print("[data_lock] 已获得取数锁 pid=%d -> %s" % (os.getpid(), LOCK_PATH), flush=True)


def release() -> Any:
    """释放一层引用；计数归零才真正解锁并清空持有者信息。"""
    global _fp, _depth
    with _guard:
        if _depth <= 0:
            return
        _depth -= 1
        if _depth > 0:
            return
        _unlock()


def _unlock() -> Any:
    """真正解锁（调用方须已持有 `_guard`）。"""
    global _fp
    fp, _fp = _fp, None
    if fp is None:
        return
    try:
        fp.seek(0)
        fp.truncate()
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        fp.close()
    except Exception:                       # noqa: BLE001  退出路径上的清理失败不改变结果
        pass


def _release_all() -> Any:
    """`atexit` 用：忽略嵌套计数，一次性解锁（进程退出后 flock 本来也会自动释放）。"""
    global _depth
    with _guard:
        if _depth > 0:
            _depth = 1
    release()


def depth() -> int:
    """当前进程的锁引用计数（自检/排障用；0 = 未持有）。"""
    return _depth


def lock_status() -> str:
    """返回锁状态文本（供 `scripts/fetch.py lock-status` 打印）。"""
    if not os.path.exists(LOCK_PATH):
        return "当前无取数锁：%s" % LOCK_PATH
    with open(LOCK_PATH, encoding="utf-8") as file_handle:
        content = file_handle.read().strip()
    return "锁文件: %s\n最近持有者: %s" % (LOCK_PATH, content or "（空，当前无人持有）")
