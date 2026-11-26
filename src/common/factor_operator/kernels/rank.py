# -*- coding: utf-8 -*-
"""common.factor_operator.kernels.rank：**逐行平均并列名次（average rank）的 Triton 实现**。

替代的是 `ic_engine._rank_axis1_t` 里第 52-67 行那一段 torch 组合：
「连续相等段的起止 → `(start+end)/2` → `scatter` 回原位置」，它要 6 份与输入同尺寸的
float32 临时量 + 3 次扫描 launch；这里压成 1 个 kernel（行内两次 `associative_scan`）。

## 口径（与 torch 组合版**逐位一致**）

```
rank_i = (该并列段在升序中的首位置 + 末位置) / 2
```

* 并列段位置恒为整数 `1..N`，`(start+end)/2` 只可能是整数或 `.5`，float32 精确可表示
  —— 同一个算式在两种实现里给出的 float32 位模式相同。
* 无效位（NaN，或非 `nan_only` 时的 `±inf`）一律写 NaN，**不参与**名次。
* `nan_only` 两条口径的差别只在于「谁算有效」：
  - `nan_only=False`（IC 路径）：只有**有限值**有效，`±inf` 与 `NaN` 都无效；
  - `nan_only=True`（分层/相关路径）：`±inf` 有效，只有 `NaN` 无效。
  两条口径必须分开，写错会让带 `±inf` 的真实面板被静默剔除（实测能差到 1e-3 量级）。

## 为什么排序仍交给 torch

`xs` 与 `order` 由调用方用 `torch.argsort` / `gather` 算好再传进来：CUB 的 radix sort 在
3090 上就是最快路径，手写 bitonic/radix 需要把 N pad 到 2 的幂并做 log²N 段，实测更慢。
本 kernel 只吃掉「并列平均 + 反置换」这段 torch 没有现成算子的部分。

`MAX_BLOCK` 之外的行宽走 `tie_average_rank_torch` 回退（逐位一致的同一算式）。
"""
from __future__ import annotations

from typing import Any
from common.util import gpu

#: 单个 kernel program 的行宽上限（BLOCK = next_pow2(N)）。超过就走 torch 回退：
#: 跨块合并并列段需要额外的一段扫描，而超宽行只出现在旧口径诊断里，不值得为它加复杂度。
MAX_BLOCK = 16384

#: 行内扫描的 warp 数（BLOCK=4096~8192 实测 8 warp 吞吐最好）
NUM_WARPS = 8

try:                                   # triton 由 torch 的 linux wheel 带入；缺失时见 `_kernel()`
    import triton as _triton_mod
    import triton.language as tl
except ImportError:                    # pragma: no cover - 只在没装 triton 的环境触发
    _triton_mod = None
    tl = None


if _triton_mod is not None:

    @_triton_mod.jit
    def _max2(a, b):
        return tl.maximum(a, b)

    # ⚠️ `@triton.jit` 函数**不能**用 `Any` 等非 constexpr 全局做注解
    # （Triton 会报 `Cannot access global variable Any from within @jit'ed function`），
    # 所以下面两个 kernel 的签名保持无注解；Python 侧函数仍可标 `Any`。
    @_triton_mod.jit
    def _tie_avg_kernel(XS, START, ENDREV, N, NAN_ONLY: tl.constexpr,
                        BLOCK: tl.constexpr):
        """每个 program 处理一行（行内已按升序排好）。

        输出两份「并列段起位置」：
          * `START[j]`  = 原序里 j 所在并列段的**首**位置（1-based）；
          * `ENDREV[p]` = 反序 y[p]=x[N-1-p] 里 p 所在并列段的首位置
            （= 原序里 j=N-1-p 所在并列段的**末**位置 e，因为 e = N+1-ENDREV[p]）。

        为什么要反序那一遍：Triton 3.2 的 `associative_scan(..., reverse=True)` 实测
        返回的是**正序**结果（与 CUDA 后端一致性问题），所以后缀扫描必须自己用
        「反序取数 + 正向扫描」等价实现，不能依赖 `reverse=True`。
        无效位（NaN / 非 nan_only 的 ±inf）位置直接写 NaN，由调用方保持 NaN 传播。
        """
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        inside = cols < N
        base = row * N
        pos = (cols + 1).to(tl.float32)

        # ---- 正序：并列段首位置 ----
        x_tile = tl.load(XS + base + cols, mask=inside, other=float("nan"))
        xm1 = tl.load(XS + base + cols - 1, mask=inside & (cols > 0), other=float("nan"))
        if NAN_ONLY:                    # ±inf 算有效，只有 NaN 无效
            ok = inside & (x_tile == x_tile)
        else:                           # 只有有限值有效（inf - inf = NaN，借此排除 ±inf）
            ok = inside & (x_tile == x_tile) & ((x_tile - x_tile) == 0.0)
        eq_prev = ok & (cols > 0) & (x_tile == xm1)
        start = tl.associative_scan(tl.where(ok & ~eq_prev, pos, 0.0), 0, _max2)
        tl.store(START + base + cols, tl.where(ok, start, float("nan")), mask=inside)

        # ---- 反序：同一逻辑作用在原序的并列段末位置 ----
        rc = N - 1 - cols
        y_tile = tl.load(XS + base + rc, mask=inside, other=float("nan"))
        ym1 = tl.load(XS + base + rc + 1, mask=inside & ((rc + 1) < N), other=float("nan"))
        if NAN_ONLY:
            oky = inside & (y_tile == y_tile)
        else:
            oky = inside & (y_tile == y_tile) & ((y_tile - y_tile) == 0.0)
        eq_prev_y = oky & ((rc + 1) < N) & (y_tile == ym1)
        starty = tl.associative_scan(tl.where(oky & ~eq_prev_y, pos, 0.0), 0, _max2)
        tl.store(ENDREV + base + cols, tl.where(oky, starty, float("nan")), mask=inside)


def _kernel() -> Any:
    """返回 Triton kernel（缺 triton 时按 `common.util.gpu` 的口径直接 SystemExit）。"""
    if _triton_mod is None:
        gpu.triton()                   # 抛 SystemExit + 修复命令
    return _tie_avg_kernel


def tie_average_rank_torch(xs: Any, order: Any, *, nan_only: bool) -> Any:
    """torch 组合版（**口径真身**；也用作超宽行的回退）。

    `xs` = 已按行升序的键值（无效位是哨兵：`nan_only` 时为 NaN，否则为 `+inf`），
    `order` = 对应的 `argsort` 置换。返回与 `xs` 同形状的 float32 名次（无效位 NaN）。
    """
    tile_buffer = gpu.torch()
    T, N = xs.shape
    nanf = tile_buffer.tensor(float("nan"), dtype=tile_buffer.float32, device=xs.device)
    inf = tile_buffer.tensor(float("inf"), dtype=tile_buffer.float32, device=xs.device)
    zero = tile_buffer.tensor(0.0, dtype=tile_buffer.float32, device=xs.device)
    sv = ~tile_buffer.isnan(xs) if nan_only else tile_buffer.isfinite(xs)
    pos = tile_buffer.arange(1, N + 1, dtype=tile_buffer.float32, device=xs.device).expand(T, N)
    eq_prev = tile_buffer.zeros((T, N), dtype=tile_buffer.bool, device=xs.device)
    if N > 1:
        eq_prev[:, 1:] = sv[:, 1:] & sv[:, :-1] & (xs[:, 1:] == xs[:, :-1])
    eq_next = tile_buffer.zeros((T, N), dtype=tile_buffer.bool, device=xs.device)
    if N > 1:
        eq_next[:, :-1] = eq_prev[:, 1:]
    is_start = sv & ~eq_prev
    is_end = sv & ~eq_next
    start = tile_buffer.cummax(tile_buffer.where(is_start, pos, zero), dim=1).values
    end = tile_buffer.cummin(tile_buffer.where(is_end, pos, inf).flip(1), dim=1).values.flip(1)
    avg = (start + end) / tile_buffer.tensor(2.0, dtype=tile_buffer.float32, device=xs.device)
    avg = tile_buffer.where(sv, avg, nanf)
    out = tile_buffer.full((T, N), float("nan"), dtype=tile_buffer.float32, device=xs.device)
    out.scatter_(1, order, avg)
    return out


def tie_average_rank(xs: Any, order: Any, *, nan_only: bool) -> Any:
    """`(..., N)` → 同形状 float32 平均并列名次（逐行独立，最后一维为行内轴）。

    行宽 `N > MAX_BLOCK` 时自动改用 `tie_average_rank_torch`（结果逐位相同）。
    """
    tile_buffer = gpu.torch()
    shape = tuple(xs.shape)
    n = int(shape[-1])
    if n == 0:
        return tile_buffer.full(shape, float("nan"), dtype=tile_buffer.float32, device=xs.device)
    if n > MAX_BLOCK:
        return tie_average_rank_torch(xs.reshape(-1, n), order.reshape(-1, n),
                                      nan_only=nan_only).reshape(shape)
    kern = _kernel()
    x2 = xs.reshape(-1, n).contiguous()
    o2 = order.reshape(-1, n).contiguous()
    start = tile_buffer.empty_like(x2)
    endrev = tile_buffer.empty_like(x2)
    blk = max(16, int(_triton_mod.next_power_of_2(n)))
    kern[(x2.shape[0],)](x2, start, endrev, n, nan_only, blk, num_warps=NUM_WARPS)
    # end = N + 1 - start_y[反序位置]；反转回原序后与 start 一起取平均
    end = (float(n) + 1.0) - endrev.flip(-1)
    avg = (start + end) * 0.5
    out = tile_buffer.full_like(x2, float("nan"))
    out.scatter_(1, o2, avg)
    return out.reshape(shape)
