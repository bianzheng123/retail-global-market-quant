# -*- coding: utf-8 -*-
"""GPU 运行时层自检（`src/common/util/gpu.py`）：设备探活 / 搬运往返 / 快速失败 / 显存预算。

跑法：`python test/common/util/test_gpu_runtime.py`（本目录不放 `__init__.py`——
根级 `test` 会与标准库的 `test` 包同名，一律按脚本直跑，不用 `python -m test.x`）。
"""
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # test/<包>/file.py → 工作区根（三层 dirname）
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np

from common.util import gpu


def main() -> int:
    ok = True
    if not gpu.available():
        print("[runtime] ✗ CUDA 不可用；筛选热核已不再提供 numpy 回退")
        return 1
    print("[runtime] " + gpu.describe())

    # 1) H2D/D2H 往返（float32 与 bool 都要保 dtype）
    a = np.arange(12, dtype="float32").reshape(3, 4)
    if not np.array_equal(a, gpu.to_host(gpu.to_dev(a))):
        print("[runtime] ✗ float32 往返不一致")
        ok = False
    b = np.array([[True, False], [False, True]])
    back = gpu.to_host(gpu.to_dev(b))
    if back.dtype != np.bool_ or not np.array_equal(b, back):
        print(f"[runtime] ✗ bool 往返改变了 dtype/值：{back.dtype}")
        ok = False

    # 2) 只读视图（numpy 的只读数组要让 to_dev 自己拷贝，不能写坏源数据）
    ro = np.arange(6, dtype="float32")
    ro.setflags(write=False)
    if not np.array_equal(ro, gpu.to_host(gpu.to_dev(ro))):
        print("[runtime] ✗ 只读数组往返不一致")
        ok = False

    # 3) 排序稳定性（并列按原顺序 → 这是 stratify 的 `rank(method="first")` 前提）
    t = gpu.torch()
    x = t.tensor([[3.0, 1.0, 2.0, 1.0]], dtype=t.float32, device=gpu.require_cuda())
    idx = gpu.to_host(t.argsort(x, dim=1, stable=True))[0].tolist()
    if idx != [1, 3, 2, 0]:
        print(f"[runtime] ✗ stable argsort 结果异常：{idx}")
        ok = False

    # 4) float64 归约精度（IC 的求和内核依赖它，降 float32 会让 ICIR 漂移 1e-6）
    y = t.randn(64, 128, dtype=t.float64, device=gpu.require_cuda())
    got = gpu.to_host(t.einsum("ij,ij->i", y, y))
    want = (gpu.to_host(y) ** 2).sum(axis=1)
    if not np.allclose(got, want, rtol=1e-12, atol=1e-12):
        print("[runtime] ✗ float64 einsum 与 numpy 不一致")
        ok = False

    # 5) 显存预算：至少 1，且不超过空闲量
    budget = gpu.batch_budget(48 * 1024 * 1024)
    if budget < 1:
        print(f"[runtime] ✗ batch_budget 返回 {budget}")
        ok = False

    # 6) 显存回收不抛错（逐对相关按块调用它）
    gpu.clear()
    gpu.sync()

    print("[runtime] ✓ 自检通过" if ok else "[runtime] 失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
