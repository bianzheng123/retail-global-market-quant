# -*- coding: utf-8 -*-
"""common.factor_operator.kernels：**torch 没有现成算子、用 Triton 自研的热核**（中立层）。

## 为什么需要这一层

筛选/择时共用的几个统计核里有三处「torch 组合实现」：平均并列名次（`argsort` + `cummax` +
`cummin` + `scatter_`）、按日按组归约（`scatter_add_`）、逐对 Spearman。它们的共同特点是
**中间量比输入大好几倍**，而 torch 没有单算子能一次表达，只能拼 6~11 个 launch。

Triton 的定位因此是「**把一段 torch 组合压成一个 kernel**」，不是「替代 `argsort`」：
排序仍交给 torch（CUB 的 radix sort 已是 3090 上最快路径，手写 bitonic 只会更慢）。

| 算子 | 替代哪段 torch 组合 | 逐位一致的依据 | 位置 |
|---|---|---|---|
| `tie_average_rank` | 并列段起止 + `(start+end)/2` + 反置换（原 6 份 f32 临时量） | rank 值恒为 `1..N` 与 `.5` 半整数，float32 精确；算式与原实现同形 | `rank.py` |
| `seg_stats` / `rolling_mean` / `longest_opposite_streak` 等 | 稳定性判定的「621 因子 × 3 组 Python 循环」→ 一次矩阵运算 | 归约顺序与 numpy 同形；`NW-t` 直接复用 `ic_engine._nw_t` | `stability.py`（原 `stability_kernels.py`，2026-11-13 按步骤归入 kernels） |

## 规矩

1. **不静默降级**：Triton 缺失直接 `SystemExit`（`common.util.gpu.triton`）——静默回落会让
   「算的是哪份实现」变成不可知的隐变量，与 `util/gpu.py` 的 CUDA 策略一致。
2. **大 N 走 torch 回退**：单个 kernel 的行宽受 BLOCK 限制（`rank.MAX_BLOCK`），超宽的行
   （如旧口径堆叠相关的 `(50, 47 万)`）用回退实现——那是诊断口径，不值得为它写跨块合并扫描。
3. 数值口径一旦要改，必须同时改 `test/common/factor_operator/test_triton_rank.py` 的逐位断言，
   不允许「只改 kernel 不改测试」。
"""
