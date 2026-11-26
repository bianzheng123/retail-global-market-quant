# -*- coding: utf-8 -*-
"""CUDA 运行时层：**设备探活 / 张量搬运 / 显存预算 / 无 GPU 快速失败**。

本模块只管「设备这一层」，**不含任何统计算子**——算子跟着领域走，各自待在所属模块里：

| 算子 | 归属 |
|---|---|
| rank IC / 日频 IC 序列 | `common/factor_operator/ic_engine.py` |
| 截面 z-score、Fama–MacBeth 检验（FMB）残差、弥散度 | `common/factor_operator/incremental.py` |
| 分层分组、逐对 Spearman、VIF、堆叠相关 | `common/factor_operator/collinearity.py` + `equity_selection/multifactor/s3_single_filter/stratify.py` |
| **torch 没有现成算子、用 Triton 自研的** | `common/factor_operator/kernels/`（当前只有平均并列名次 `rank.py`） |

自检：`python test/test_gpu_runtime.py`（根目录 `test/`，与实现分离）。

## 为什么 GPU 是**唯一**路径（没有 numpy 回退）

筛选的四步在基线口径下是纯计算/带宽瓶颈（全量 621 候选实测：增量裁决 43.9%、IC 21.8%、
逐对相关 14.0%、分层 12.4%），把这部分做成「CPU/GPU 两套实现」必然出现两份口径、
数值各说一套。所以热核只保留 GPU 实现：**没有 CUDA 就直接报错并给修复命令**，
不静默降级（静默降级 = 让人以为跑的是 GPU 版，实际是另一套数值）。

数据 IO / pandas 索引对齐 / parquet 读写 / CSV 落盘 / 一维 IC 序列统计仍在 CPU：
这些是小数组与 IO，H2D/D2H 传输成本大于收益。

## dtype 策略

| 环节 | dtype | 为什么 |
|---|---|---|
| 排序 / rank | **float32** | 纯比较运算，float32 无损（rank 值 ≤ N < 2^24）；3090 上比 float64 快得多 |
| 求和 / 协方差 / 回归 | **float64** | 3090 的 FP64 只有 FP32 的 1/64，但我们的核是**带宽瓶颈**不是 FLOP 瓶颈（实测 float64 einsum 走 15GB/s 量级，不构成瓶颈），保留 float64 换来「IC 只差 1e-15 级」 |

**明确禁止**把求和改成 float32 换速度：ICIR/NW-t 的漂移会到 1e-6 量级，
足以在 `ic_spearman_abs` / `icir_abs` 这类阈值边界上翻案。

## 用法

```python
from common.util import gpu

dev = gpu.require_cuda()             # 缺 CUDA → SystemExit（含修复命令）
arr = gpu.to_dev(numpy_f32)          # H2D（float32 保持）
out = gpu.to_host(tensor)            # D2H → numpy

with gpu.dev_ctx():                  # 把「首次取设备」的成本挪出热路径
    ...
gpu.describe()                       # 一行设备摘要（写日志）
gpu.vram_free_bytes()                # 剩余显存（批大小护栏用）
gpu.clear()                          # 释放缓存（显存碎片兜底）
```
"""
from __future__ import annotations

import os
from typing import Any

#: 每次分配前留给别的进程的显存余量（bytes）：24GB 卡上留 2GB，
#: 避免把显卡吃满导致 `torch.OutOfMemoryError` 打断整轮筛选。
VRAM_RESERVE_BYTES = 2 * 1024 ** 3

_TORCH = None


def torch() -> Any:
    """惰性导入 torch（未安装时给出**可执行**的修复命令）。"""
    global _TORCH
    if _TORCH is None:
        try:
            import torch as _t
        except ImportError:
            raise SystemExit(
                "[gpu] 未安装 torch（筛选热核依赖 GPU 实现，没有 numpy 回退）。\n"
                "  修复：uv pip install torch --index-url "
                "https://download.pytorch.org/whl/cu124\n"
                "  验证：nvidia-smi && python -c \"import torch; "
                "print(torch.cuda.is_available())\"")
        _TORCH = _t
    return _TORCH


_TRITON = None


def triton() -> Any:
    """惰性导入 triton（缺依赖时给出**可执行**的修复命令）。

    为什么允许缺：Triton 只承担「torch 没有现成算子的那几步」（逐行并列平均 rank），
    是热核的性能实现而不是口径实现——但**生产路径不静默降级**：`triton()` 缺依赖直接报错。
    """
    global _TRITON
    if _TRITON is None:
        try:
            import triton as _t
        except ImportError:
            raise SystemExit(
                "[gpu] 未安装 triton（筛选热核的并列平均 rank 用 Triton 实现）。\n"
                "  修复：uv sync（torch 2.6.0 的 linux wheel 自带 triton==3.2.0）\n"
                "  或：uv pip install triton==3.2.0\n"
                "  验证：python -c \"import triton; print(triton.__version__)\"")
        _TRITON = _t
    return _TRITON


def triton_available() -> bool:
    """Triton 是否可用（只探活，不抛错）。"""
    try:
        return bool(triton().__version__)
    except SystemExit:
        return False


def available() -> bool:
    """CUDA 是否可用（只探活，不抛错；用于日志与「要不要走 GPU」的判断）。"""
    try:
        return bool(torch().cuda.is_available())
    except SystemExit:
        return False


def require_cuda() -> Any:
    """返回计算设备（**唯一设备路径**）；无 CUDA 直接 `SystemExit`（不静默降级）。

    全仓所有上卡的地方（筛选热核 + 回测）都走这里，没有「回测切 CPU」的开关：
    折间串行执行后不存在 fork 后建 CUDA 的场景，因此也不需要任何设备降级判断。
    """
    torch_mod = torch()
    if not torch_mod.cuda.is_available():
        raise SystemExit(
            "[gpu] CUDA 不可用（筛选热核只有 GPU 实现）。排查顺序：\n"
            "  1) nvidia-smi                     # 驱动/显卡是否可见（WSL2 需要 /dev/dxg）\n"
            "  2) python -c \"import torch; print(torch.version.cuda)\"   # wheel 是否带 CUDA\n"
            "  3) 重装：uv pip install --force-reinstall torch "
            "--index-url https://download.pytorch.org/whl/cu124")
    # 单卡契约（2026-11-08）：不再有 `SCREEN_GPU_INDEX`，恒用 0 号卡。
    if torch_mod.cuda.device_count() < 1:
        raise SystemExit("[gpu] 未检测到可用 GPU（nvidia-smi 是否可见？WSL2 需要 /dev/dxg）")
    return torch_mod.device("cuda:0")


def describe() -> str:
    """一行设备摘要（写日志/报告用；无 GPU 时返回原因而不是抛错）。"""
    if not available():
        return "GPU: 不可用"
    torch_mod = torch()
    param_name = torch_mod.cuda.get_device_properties(0)
    free = torch_mod.cuda.mem_get_info()[0] / 1e9
    return (f"GPU: {param_name.name} / {param_name.total_memory / 1e9:.1f}GB"
            f"（空闲 {free:.1f}GB，CUDA {torch_mod.version.cuda}，torch {torch_mod.__version__}）")


# --------------------------------------------------------------------------- #
# 搬运
# --------------------------------------------------------------------------- #
def to_dev(device_index: Any, dtype: Any=None, device: Any=None) -> Any:
    """numpy → 设备张量（`dtype=None` 保持原 dtype；不做隐式 float64 提升）。"""
    torch_mod = torch()
    dev = device or require_cuda()
    if isinstance(device_index, torch_mod.Tensor):
        return device_index.to(dev, dtype=dtype) if dtype is not None else device_index.to(dev)
    if hasattr(device_index, "dtype") and hasattr(device_index, "flags") and not device_index.flags.writeable:
        device_index = device_index.copy()               # torch 不接受只读 numpy 视图（会警告并可能写坏源数据）
    ten = torch_mod.from_numpy(device_index) if hasattr(device_index, "dtype") else torch_mod.as_tensor(device_index)
    if dtype is not None:
        ten = ten.to(dtype)
    return ten.to(dev, non_blocking=False)


def to_host(tensor: Any) -> Any:
    """设备张量 → numpy（拷贝；小数组才这么做，别把大矩阵来回搬）。"""
    torch_mod = torch()
    if not isinstance(tensor, torch_mod.Tensor):
        return tensor
    return tensor.detach().to("cpu").numpy()


def sync() -> Any:
    """等待设备上的计算完成（计时用）。"""
    if available():
        torch().cuda.synchronize()


def clear() -> Any:
    """释放 PyTorch 缓存分配器的显存（显存碎片兜底，不影响已持有的张量）。"""
    if available():
        torch().cuda.empty_cache()


class dev_ctx:
    """设备上下文：`with gpu.dev_ctx():` 把「首次取设备」挪出热路径，并保持调用形态统一。"""

    def __enter__(self) -> Any:
        return require_cuda()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return False


# --------------------------------------------------------------------------- #
# 显存预算
# --------------------------------------------------------------------------- #
def vram_total_bytes() -> int:
    if not available():
        return 0
    return int(torch().cuda.get_device_properties(0).total_memory)


def vram_free_bytes() -> int:
    """当前空闲显存（含缓存分配器已占用的可回收部分）。"""
    if not available():
        return 0
    free, _total = torch().cuda.mem_get_info()
    return int(free)


def batch_budget(per_item_bytes: int, frac: float = 0.6) -> int:
    """按「单因子字节数 × 批大小 ≤ 空闲显存 frac」给出批大小（至少 1）。"""
    per = max(int(per_item_bytes), 1)
    usable = max(vram_free_bytes() - VRAM_RESERVE_BYTES, 0)
    return max(1, int(usable * frac // per))
