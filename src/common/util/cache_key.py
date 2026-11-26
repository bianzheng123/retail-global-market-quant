# -*- coding: utf-8 -*-
"""common.util.cache_key：**缓存签名原语**（规范化 JSON → sha1 短签名 + 文件指纹）。

## 为什么单独成一个模块（2026-11-08）

筛选结果缓存（`data/store/screen_cache.py`）与预处理结果磁盘缓存（`data/store/panel_cache.py`）
必须用**同一套**签名与文件指纹算法，否则同一份派生结果在两条路径下会各算各的签名。

两者现在都在 `src/data/store/`，共用本原语；这里只留纯函数，不含任何业务语义。

本模块只依赖标准库（`hashlib`/`json`/`os`）与可选 numpy（`json_default` 处理 ndarray），
**不含任何业务语义**：不认识因子、不认识池、不认识预处理。

## 口径版本闸门不在本模块

`signature(*parts, version=...)` 的 `version` 由调用方传入：
`cache.py` 传自己的 `CACHE_VERSION`、`disk_cache.py` 传 `PREP_CACHE_VERSION`。
两者**必须互相独立**——改筛选口径不该让预处理缓存失效（那只是白丢 10GB），反之亦然。
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Optional


# --------------------------------------------------------------------------- #
# 一、文件指纹
# --------------------------------------------------------------------------- #
def path_stamp(path: str) -> Optional[List[float]]:
    """文件指纹 `[mtime, size]`；文件不存在返回 None（签名里写成 null 也稳定）。"""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [round(float(st.st_mtime), 3), int(st.st_size)]


def stamps(paths: Dict[str, str]) -> Dict[str, Optional[List[float]]]:
    """`{逻辑名: 路径}` → `{逻辑名: [mtime, size]}`（同名不同路径也算不同输入）。"""
    return {str(key_name): None if not field_path else path_stamp(str(field_path)) for key_name, field_path in (paths or {}).items()}


# --------------------------------------------------------------------------- #
# 二、规范化与摘要
# --------------------------------------------------------------------------- #
def canonical(payload: Any) -> str:
    """规范化 JSON（键排序、NaN→null、不可序列化对象降级为 str），用于哈希。

    键排序保证「同一语义的 dict 无论构造顺序如何都得到同一签名」——曾因不排序导致
    同一份配置每次重跑都 miss（缓存形同不存在）。
    """
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=json_default)


def json_default(o: Any) -> Any:
    """ndarray / numpy 标量 / set / tuple 的确定性降级（无法 JSON 化时的兜底）。"""
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return [float(part_item) for part_item in o.ravel()]
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
    except ImportError:  # pragma: no cover - numpy 是硬依赖，这里只是防御
        pass
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=str)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def signature(*parts: Any, version: int = 0) -> str:
    """把若干输入拼成 16 位十六进制签名（`version` 自动参与，口径闸门由调用方给）。"""
    payload = {"v": int(version), "parts": list(parts)}
    return hashlib.sha1(canonical(payload).encode("utf-8")).hexdigest()[:16]


def digest(payload: Any) -> str:
    """任意对象的短摘要（用于「已选前缀」「列集」这类派生键）。"""
    return hashlib.sha1(canonical(payload).encode("utf-8")).hexdigest()[:16]


__all__ = [
    "path_stamp", "stamps", "canonical", "json_default", "signature", "digest",
]
