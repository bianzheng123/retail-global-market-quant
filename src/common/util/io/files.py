# -*- coding: utf-8 -*-
"""common.util.io.files：跨域基础工具（原子落盘、日期格式转换、JSON/parquet 统一读写）。

数据文件已统一迁移为 parquet（`.parquet`），但上层读写语义保持不变：
`load_json/load_any` 返回的仍是 dict / list / DataFrame，`save_json/save_any`
按路径扩展名自动分派，因此历史调用点无需改动。

调用方一律走包入口 `from common.util.io import load_json, read_panel_str`（`util/io/__init__.py`
重导出本模块全部公共名），不要直接 import 本模块。
"""
import os
import json
from typing import Any, Dict, List, Optional, Sequence

from . import parquet_codec

DATA_EXTS = (".parquet", ".json", ".csv")

# --------------------------------------------------------------------------- #
# 进程内只读缓存（`load_json`；2026-11-10）
#
# 为什么要有它：`universe_cn`（4822 期 × 5861 只）这类大清单的 parquet 解码一次约 4.5s，
# 而每日推理链路里 `update_panels` / `live_ic` / `run_live` 会各读一次 —— 同一份文件、
# 同一个进程，读 3 次纯属浪费（实测占推理链路 42s 中的 13s）。
#
# 为什么默认关闭：缓存只对「一次性进程」安全（每天退出），常驻服务/长跑训练进程用它会
# 吃内存且易拿到陈旧数据。因此由入口（根 `predict.py`）显式开启；写盘（`save_json`）
# 会按路径失效该条，所以「先抓数写文件、再读」的顺序不会读到旧值。
# 返回给调用方的是浅拷贝（dict/list 顶层），避免调用方原地修改污染缓存。
_CACHE_ON = False
_CACHE: Dict[str, tuple] = {}
_CACHE_MAX = 128
_CACHE_STAT = {"hit": 0, "miss": 0}


def cache_enable() -> None:
    """开启 `load_json` 的进程内只读缓存（一次性入口用；缺省关闭）。"""
    global _CACHE_ON
    _CACHE_ON = True


def cache_disable() -> None:
    """关闭并清空缓存。"""
    global _CACHE_ON
    _CACHE_ON = False
    _CACHE.clear()


def cache_clear() -> None:
    """清空缓存（不清开关）。"""
    _CACHE.clear()
    _CACHE_STAT.update({"hit": 0, "miss": 0})


def cache_stats() -> Dict[str, Any]:
    """缓存命中统计（排查/自检用）。"""
    return {"enabled": _CACHE_ON, "entries": len(_CACHE), **_CACHE_STAT}


def _cache_get(path: str) -> Any:
    st = os.stat(path)
    rec = _CACHE.get(path)
    if rec is not None and rec[0] == (st.st_mtime_ns, st.st_size):
        _CACHE_STAT["hit"] += 1
        return _copy(rec[1])
    return None


def _cache_put(path: str, payload: Any) -> None:
    import pandas as pd

    if isinstance(payload, pd.DataFrame):        # 面板类不走 JSON 缓存（体积大 + 调用方常原地改）
        return
    _CACHE_STAT["miss"] += 1
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    st = os.stat(path)
    _CACHE[path] = ((st.st_mtime_ns, st.st_size), payload)


def _cache_drop(path: Any) -> None:
    if _CACHE:
        _CACHE.pop(str(path), None)


def _copy(payload: Any) -> Any:
    if isinstance(payload, dict):
        return dict(payload)
    if isinstance(payload, list):
        return list(payload)
    return payload

# 工作区 data 根目录：本文件 = `<repo>/src/common/util/io/files.py`，
# 反推层级 io → util → common → src → 工作区根，共 **4 层** dirname。
_HERE = os.path.dirname(os.path.abspath(__file__))                          # <repo>/src/common/util/io
_WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(                   # <repo>
    os.path.dirname(_HERE))))
DATA_ROOT = os.path.join(_WORKSPACE, "data")


def _in_data_root(path: str) -> bool:
    try:
        ap = os.path.abspath(path)
    except Exception:  # noqa: BLE001
        return False
    return ap.startswith(DATA_ROOT + os.sep) or ap == DATA_ROOT


def _resolve(path: Any, for_write: bool = False) -> str:
    """data/ 目录下的数据文件统一以 parquet 为准。

    - 写：`.json` 路径重定向为 `.parquet`（数据已全量迁移）。
    - 读：优先 `.parquet`，迁移过渡期回退同名 `.json`；都不存在返回 None。
    - data/ 之外的路径（experiment/ 产物等）原样返回，行为不变。
    """
    resolved_path = str(path)
    ext = os.path.splitext(resolved_path)[1].lower()
    if ext not in (".json", ".parquet", ".csv") or not _in_data_root(resolved_path):
        return resolved_path
    stem = resolved_path[: len(resolved_path) - len(ext)]
    pq = stem + ".parquet"
    if for_write:
        return pq
    if os.path.exists(pq):
        return pq
    for alt in (stem + ".json", stem + ".csv"):  # 迁移过渡期回退旧格式
        if os.path.exists(alt):
            return alt
    return pq


def exists(path: Any) -> bool:
    """数据文件是否存在（自动适配 .parquet / .json）。"""
    exists_flag = _resolve(path)
    return os.path.exists(exists_flag) if exists_flag else False


def save_json(payload: Any, path: Any, meta: Any = None) -> None:
    """临时文件 + os.replace 原子写，避免中断损坏已落盘数据。

    data/ 目录下的路径一律写 parquet（结构由 parquet_codec 编解码）。
    meta：溯源元数据（ts_code/source/fetched_at/adjust），仅 parquet 生效。
    """
    path = _resolve(path, for_write=True)
    _cache_drop(path)
    if _is_parquet(path):
        parquet_codec.write(payload, path, meta=meta)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False)
    os.replace(temp_path, path)


def load_json(path: Any, default: Any = None) -> Any:
    resolved_path = _resolve(path)
    if resolved_path is None or not os.path.exists(resolved_path):
        return default
    if _CACHE_ON:
        cached = _cache_get(resolved_path)
        if cached is not None:
            return cached
    payload = (parquet_codec.read(resolved_path, default=default) if _is_parquet(resolved_path)
           else _json_read(resolved_path))
    if _CACHE_ON:
        _cache_put(resolved_path, payload)
        return _copy(payload)
    return payload


def _json_read(resolved_path: str) -> Any:
    with open(resolved_path, encoding="utf-8") as file_handle:
        return json.load(file_handle)


def save_parquet(payload: Any, path: Any, kind: Any = None,
                 meta: Any = None) -> None:
    """显式写 parquet；kind 为空时自动识别结构。"""
    resolved_path = _resolve(path, for_write=True)
    if not _is_parquet(resolved_path):
        resolved_path = os.path.splitext(resolved_path)[0] + ".parquet"
    parquet_codec.write(payload, resolved_path, kind=kind, meta=meta)


def load_parquet(path: Any, default: Any = None,
                 as_frame: bool = False) -> Any:
    """读 parquet；默认还原原结构，as_frame=True 直接返回 DataFrame。"""
    resolved_path = _resolve(path)
    if resolved_path is None or not os.path.exists(resolved_path):
        return default
    return parquet_codec.read(resolved_path, default=default, as_frame=as_frame)


def save_any(payload: Any, path: Any, kind: Any = None,
             meta: Any = None) -> None:
    """按扩展名分派（data/ 下统一 parquet，其余按扩展名）。"""
    resolved_path = _resolve(path, for_write=True)
    if _is_parquet(resolved_path):
        parquet_codec.write(payload, resolved_path, kind=kind, meta=meta)
    else:
        save_json(payload, resolved_path)


def load_any(path: Any, default: Any = None,
             as_frame: bool = False) -> Any:
    """按扩展名分派读取。as_frame=True 时 .parquet 直接返回 DataFrame。"""
    resolved_path = _resolve(path)
    if resolved_path is None or not os.path.exists(resolved_path):
        return default
    if _is_parquet(resolved_path):
        return parquet_codec.read(resolved_path, default=default, as_frame=as_frame)
    with open(resolved_path, encoding="utf-8") as file_handle:
        return json.load(file_handle)


def load_with_meta(path: Any, default: Any = None
                   ) -> tuple[Any, Dict[str, Any]]:
    """读数据 + 溯源元数据，返回 (obj, meta)。

    meta 只存在于 parquet 的 schema metadata 里，非 parquet 一律返回 {}。
    """
    resolved_path = _resolve(path)
    if resolved_path is None or not os.path.exists(resolved_path):
        return default, {}
    if _is_parquet(resolved_path):
        return parquet_codec.read(resolved_path, default=default), parquet_codec.read_meta(resolved_path)
    with open(resolved_path, encoding="utf-8") as file_handle:
        return json.load(file_handle), {}


def save_panel(panel_df: Any, path: Any,
               compression: Any = None) -> None:
    """写因子面板（DataFrame）。data/ 下统一落 parquet，保留 index。

    `compression`：透传给 parquet 写入（缺省沿用底层 `snappy`）。宽表分片用它区分
    冻结片（`zstd`，只写一次）与增量片（`snappy`，每天重写）。
    """
    resolved_path = _resolve(path, for_write=True)
    if not _is_parquet(resolved_path):
        resolved_path = os.path.splitext(resolved_path)[0] + ".parquet"
    if compression:
        parquet_codec.write(panel_df, resolved_path, compression=compression)
    else:
        parquet_codec.write(panel_df, resolved_path)


def read_panel(path: Any, default: Any = None,
               columns: Any = None) -> Any:
    """读因子面板，返回 DataFrame。优先 parquet，迁移过渡期回退 csv。

    `columns`：可选**列裁剪**（parquet 生效，csv 回退路径忽略）。只读命中的列，
    index 列自动并入；表里没有的列不报错，由调用方 `reindex(columns=...)` 补 NaN。
    `columns=None` 时行为与引入该参数前完全一致。
    """
    resolved_path = _resolve(path)
    if resolved_path is None or not os.path.exists(resolved_path):
        return default
    if _is_parquet(resolved_path):
        return parquet_codec.read(resolved_path, default=default, as_frame=True, columns=columns)
    import pandas as pd
    return pd.read_csv(resolved_path, index_col=0)


def load_progress(path: Any) -> Dict[str, Any]:
    """返回 dict；不存在返回 {}。"""
    return load_any(path, {})


def save_progress(payload: Any, path: Any) -> None:
    save_json(payload, path)


def ensure_dir(path: Any) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _is_parquet(path: str) -> bool:
    return os.path.splitext(str(path))[1].lower() == ".parquet"


def list_stems(dir_path: Any, exts: Sequence[str] = DATA_EXTS
               ) -> List[str]:
    """列出目录下数据文件的去扩展名文件名（兼容 .parquet 与 .json）。

    用于替代 `glob("*.json") + basename(f)[:-5]` 这类按 .json 截尾的写法。
    """
    if not os.path.isdir(dir_path):
        return []
    out = []
    for name in os.listdir(dir_path):
        stem, ext = os.path.splitext(name)
        if ext.lower() in exts:
            out.append(stem)
    return out


def list_paths(dir_path: Any, exts: Sequence[str] = DATA_EXTS
               ) -> List[str]:
    """列出目录下数据文件的完整路径。"""
    if not os.path.isdir(dir_path):
        return []
    return [os.path.join(dir_path, n) for n in os.listdir(dir_path)
            if os.path.splitext(n)[1].lower() in exts]


def d2c(date_str: str) -> str:
    """'2019-12-31' -> '20191231'"""
    return date_str.replace("-", "")


def c2d(date_str: str) -> str:
    """'20191231' -> '2019-12-31'"""
    return f"{date_str[0:4]}-{date_str[4:6]}-{date_str[6:8]}"


def zscore(series_value: Any) -> Any:
    """截面 z-score 标准化：dropna 后 (x-mean)/std；std 为 0 或 NaN 时返回全 0。

    回测选股（select_top_generic）与合成因子 IC 共用的通用统计工具。
    实现唯一真身在 `common.factor_operator.s2_preprocess.normalize.cross_zscore`
    （2026-11-13 起与择时同属 `s2_preprocess/`；此处只转发）。**延迟 import**：
    避免 `common.util` ↔ `common.factor_operator` 在包初始化期相互触发。
    """
    from common.factor_operator.s2_preprocess.normalize import cross_zscore
    return cross_zscore(series_value, dropna=True, std_zero="zero")


def read_panel_str(path: Any, default: Any = None,
                   columns: Any = None) -> Any:
    """读因子面板并把 index 转 str（parquet/CSV 读回日期可能变成 int）。

    `columns` 透传给 `read_panel`（列裁剪，`None` = 整表读）。
    """
    panel_df = read_panel(path, default=default, columns=columns)
    panel_df.index = panel_df.index.astype(str)
    return panel_df
