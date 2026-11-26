# -*- coding: utf-8 -*-
"""取数锁的**可重入性**自检（`data/store/_data_lock.py`）— 不联网、不写业务数据。

为什么必须测：2026-11-10 之前 `acquire()` 每次都 `open()` 一个新 fd 赋给全局 `_fp`，
那会**关掉上一个 fd → 释放上一个锁**。串行调用看不出来，一旦并行就会「线程 B 静默
放掉线程 A 的锁」，表现为两个人同时写宽表。改成进程级引用计数后，本测试锁住这个契约：

  1. 同一线程连续 `acquire()` 两次 → 深度 2，且**第二次不重新 flock**；
  2. `release()` 一次 → 深度降到 1，锁**仍持有**（外部进程拿不到）；
  3. 再 `release()` → 深度 0，锁释放（外部进程能拿到）；
  4. 多线程并发 `acquire()` → 都成功、深度 = 线程内调用总数（不掉锁）。

跑法：`python test/data/test_data_lock.py`（`python test/run_all.py` 也会收）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _WS not in sys.path:
    sys.path.insert(0, _WS)

from data.store import _data_lock as L  # noqa: E402


def _check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        raise AssertionError(f"{name} 失败 {detail}")


def _other_process_can_lock() -> bool:
    """另起一个子进程尝试抢锁：能抢到 = 本进程已释放。"""
    import subprocess

    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from data.store import _data_lock as L\n"
        "try:\n"
        "    L.acquire('probe')\n"
        "    print('FREE')\n"
        "except Exception:\n"
        "    print('BUSY')\n" % _SRC
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return "FREE" in (out.stdout or "")


def case_reentrant():
    print("[1] 同线程可重入 + 计数归零才真释放")
    _check("初始深度 0", L.depth() == 0, str(L.depth()))
    L.acquire("test:first")
    _check("首次 acquire → 1", L.depth() == 1, str(L.depth()))
    L.acquire("test:second")
    _check("再次 acquire → 2（只计数）", L.depth() == 2, str(L.depth()))
    _check("外部进程抢不到（锁仍持有）", _other_process_can_lock() is False)

    L.release()
    _check("release 一次 → 1", L.depth() == 1, str(L.depth()))
    _check("此时外部进程仍抢不到", _other_process_can_lock() is False)

    L.release()
    _check("再 release → 0", L.depth() == 0, str(L.depth()))
    _check("归零后外部进程可抢到", _other_process_can_lock() is True)


def case_threads():
    print("[2] 多线程并发 acquire 不掉锁")
    import threading

    errs = []
    n_threads, per_thread = 4, 3

    def worker():
        try:
            for _ in range(per_thread):
                L.acquire("test:thread")
        except Exception as e:                          # noqa: BLE001
            errs.append(e)

    ths = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    _check("无异常", not errs, str(errs[:1]))
    _check("深度 = 线程数 × 每线程次数",
           L.depth() == n_threads * per_thread, str(L.depth()))
    _check("别的进程抢不到（说明没有中途被放掉）", _other_process_can_lock() is False)

    for _ in range(n_threads * per_thread):
        L.release()
    _check("全部 release 后深度 0", L.depth() == 0, str(L.depth()))
    _check("释放后外部可抢到", _other_process_can_lock() is True)


def main():
    case_reentrant()
    case_threads()
    print("\n全部通过（test/data/test_data_lock.py）")


if __name__ == "__main__":
    main()
