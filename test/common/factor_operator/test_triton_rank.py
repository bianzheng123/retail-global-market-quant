#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Triton 并列平均 rank 的**逐位一致**自检（不是 allclose）。

守的是什么
----------
`common/factor_operator/kernels/rank.py::tie_average_rank` 替代的是
`ic_engine._rank_axis1_t` 里那段 torch 组合（并列段起止 + `(start+end)/2` + 反置换）。
rank 值恒为 `1..N` 整数与 `.5` 半整数，float32 精确可表示，所以两种实现必须**位模式相同**——
一旦这里放宽成 `allclose`，就会掩盖「并列口径」或「±inf 有效性」被改坏。

覆盖的坑（每一条都是本项目踩过的）
----------------------------------
1. `nan_only=False`（IC 路径）：`±inf` 与 `NaN` 都无效（哨兵 `+inf`）；
2. `nan_only=True`（分层/相关路径）：`±inf` 有效，只有 `NaN` 无效（哨兵 NaN）；
3. 大量并列值（真实面板去极值后常见）；
4. 行宽 extremes：`N=1` / `N=2` / `N=13`（BLOCK pad 到 16）/ `N=4227`（真实面板列数）；
5. 超宽行（`N > MAX_BLOCK`）必须走 torch 回退，且结果与 Triton 分支一致。

运行：`python test/common/factor_operator/test_triton_rank.py`（需 CUDA）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.factor_operator.kernels.rank import (  # noqa: E402
    MAX_BLOCK, tie_average_rank, tie_average_rank_torch,
)
from common.util import gpu  # noqa: E402


def _panel(T: int, N: int, seed: int = 0) -> torch.Tensor:
    """构造含 NaN / ±inf / 大量并列值的面板。"""
    rng = np.random.default_rng(seed)
    x = np.round(rng.standard_normal((T, N)).astype("float32"), 1)
    x[rng.random((T, N)) < 0.10] = np.nan
    x[rng.random((T, N)) < 0.02] = np.inf
    x[rng.random((T, N)) < 0.02] = -np.inf
    return torch.from_numpy(x).cuda()


def _sorted_key(x: torch.Tensor, nan_only: bool):
    """与 `_rank_axis1_t` 完全相同的哨兵 + 排序口径。"""
    ok = torch.ones_like(x, dtype=torch.bool) & (
        ~torch.isnan(x) if nan_only else torch.isfinite(x))
    pad = float("nan") if nan_only else float("inf")
    key = torch.where(ok, x, torch.tensor(pad, dtype=torch.float32, device=x.device))
    order = torch.argsort(key, dim=1)
    return torch.gather(key, 1, order), order


def _bitwise_same(a: torch.Tensor, b: torch.Tensor) -> bool:
    both_nan = torch.isnan(a) & torch.isnan(b)
    return bool((both_nan | (a == b)).all().item())


def main() -> int:
    if not gpu.triton_available():
        raise SystemExit("[triton-rank] 环境没有 triton，无法自检")
    torch.manual_seed(0)
    fails = []
    cases = [(7, 13), (2855, 400), (3, 4227), (5, 1), (4, 2), (9, 33), (11, 64)]
    for T, N in cases:
        x = _panel(T, N, seed=T + N)
        for nan_only in (False, True):
            xs, order = _sorted_key(x, nan_only)
            want = tie_average_rank_torch(xs, order, nan_only=nan_only)
            got = tie_average_rank(xs, order, nan_only=nan_only)
            if not _bitwise_same(want, got):
                fails.append(f"T={T} N={N} nan_only={nan_only}")
            print(f"  [rank] T={T:5d} N={N:5d} nan_only={nan_only!s:5s} 逐位一致 "
                  f"{'✓' if _bitwise_same(want, got) else '✗'}", flush=True)

    # 超宽行：Triton 分支受 BLOCK 限制，必须自动回退到 torch 且结果不变
    T, N = 2, MAX_BLOCK + 1
    x = _panel(T, N, seed=7)
    for nan_only in (False, True):
        xs, order = _sorted_key(x, nan_only)
        got = tie_average_rank(xs, order, nan_only=nan_only)
        want = tie_average_rank_torch(xs, order, nan_only=nan_only)
        if got.shape != xs.shape or not _bitwise_same(want, got):
            fails.append(f"超宽行回退 T={T} N={N} nan_only={nan_only}")
    print(f"  [rank] 超宽行回退 N={N}（>MAX_BLOCK={MAX_BLOCK}）"
          f"{'✓' if not fails else '✗'}", flush=True)

    if fails:
        print(f"[triton-rank] ✗ 不一致：{fails}", flush=True)
        return 1
    print("[triton-rank] ✓ 自检通过（两条 nan 口径 × 并列/±inf × 行宽 extremes 逐位一致）",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
