# -*- coding: utf-8 -*-
"""并行原语自检（`src/common/util/parallel.py` 的 `pmap` / `tmap` / `tmap_iter`）。

跑法：`python test/equity_selection/multifactor/test_s3_parallel.py`（本目录不放 `__init__.py`）。

**2026-11-08 重写**：被守的机制变了。旧版守的是「`_parallel_map` 必须在子进程里跑、
主进程永不初始化 CUDA」——那套东西已经整体删除（`s3_single_filter/parallel.py` 不再存在）。
现在的三条契约是：

1. **一步一池**：一次 `pmap` 调用建池、映射、退出即关；**不缓存池对象、不跨调用复用**。
   违反它的典型症状是 `multiprocessing.active_children()` 在返回后仍非空。
2. **fork 继承只读上下文**：worker 靠 fork 的 COW 读到调用方进程里的模块级上下文
   （`state._G` 那 300MB 就是这么过去的），**不参与 pickle** —— 换成 spawn 会静默读空。
3. **异常不吞**：worker 里抛的异常必须原样冒到调用方（否则失败折会被记成「跑完了」）。
"""
import multiprocessing as mp
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util.parallel import pmap, tmap, tmap_iter  # noqa: E402

#: fork 继承自检用：pmap 之前填好，worker 只读。
_SHARED = {"factor": 7}


def square(x: int) -> int:
    """最朴素的模块级 worker（可 pickle）。"""
    return int(x) * int(x)


def whoami(_x: int):
    """返回 (pid, ppid, 读到的共享上下文)。"""
    return os.getpid(), os.getppid(), _SHARED.get("factor")


def boom(_x: int) -> int:
    raise RuntimeError("worker 故意失败")


def plus_one(x: int) -> int:
    return int(x) + 1


def main() -> int:
    fails = []

    def check(name, cond, detail=""):
        print(f"{'✅' if cond else '❌'} {name}{('：' + detail) if detail else ''}", flush=True)
        if not cond:
            fails.append(name)

    me = os.getpid()
    check("空列表直接返回 []", pmap(square, [], 4) == [])
    check("空列表不建池（无存活子进程）", mp.active_children() == [])

    one = pmap(square, [3], 4)
    check("单元素结果正确（就地串行）", one == [9], f"got={one}")
    check("单元素后无存活子进程", mp.active_children() == [])

    many = pmap(square, [1, 2, 3, 4], 2)
    check("并行结果保序且正确", many == [1, 4, 9, 16], f"got={many}")
    check("池退出即关（无存活子进程）", mp.active_children() == [], str(mp.active_children()))

    # 连续两次 pmap：各自建池、各自关闭，worker 进程不是同一批
    a = pmap(whoami, [1, 2], 2)
    b = pmap(whoami, [1, 2], 2)
    check("worker 在子进程里跑（ppid=调用方）", all(r[1] == me for r in a), str(a))
    check("fork 继承到调用方的只读上下文", all(r[2] == 7 for r in a + b), str(a + b))
    check("两次 pmap 不复用同一批进程",
          not (set(r[0] for r in a) & set(r[0] for r in b)),
          f"a={[r[0] for r in a]} b={[r[0] for r in b]}")
    check("两次调用后仍无存活子进程", mp.active_children() == [])

    # 异常必须冒到调用方
    try:
        pmap(boom, [1], 2)
        check("worker 异常被吞（不该发生）", False)
    except RuntimeError as exc:
        check("worker 异常冒到调用方", "故意失败" in str(exc), str(exc))
    check("异常后池已关闭", mp.active_children() == [])

    # 线程池：保序、可用局部函数（不 pickle）、流式入口一致
    base = 100
    check("tmap 保序 + 支持闭包", tmap(lambda v: v + base, [1, 2, 3], 2) == [101, 102, 103])
    check("tmap_iter 保序", list(tmap_iter(lambda v: v * 2, [1, 2, 3], 2)) == [2, 4, 6])
    check("tmap 空列表", tmap(plus_one, [], 4) == [])

    print(("❌ 自检失败：" + "、".join(fails)) if fails else "✅ parallel 自检全部通过",
          flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
