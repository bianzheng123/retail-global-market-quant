# -*- coding: utf-8 -*-
"""timings.s1_candidates：**因子候选池**（对应选股 s1 的建池）。

因子注册表是独立包 `timings.factors`（2026-11-04，一个类别一个文件）；本目录只有 `pool.py`：
把配置里的「类型 × 参数 × 分位窗口」展开成候选实例（`expand_pool` / `FactorInstance`）。
**本文件不 re-export 任何符号**（2026-11-04 用户决议：阶段目录的 `__init__` 只留说明），
调用方一律 `from timings.s1_candidates.candidate_pool import expand_pool`。
"""
