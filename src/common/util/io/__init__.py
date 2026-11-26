# -*- coding: utf-8 -*-
"""common.util.io：跨域 IO 基础工具（原子落盘、parquet 结构编解码、日期转换、产物比对）。

本包是 `src/common/util/` 下的 IO 子包，**与业务无关**：不认任何 `data/` 固定路径（`DATA_ROOT`
只是工作区根 `/data` 的拼接基准），也不 import 任何因子/回测口径。

| 模块 | 职责 |
|---|---|
| `common.util.io`（本文件） | 公共 API 统一入口（重导出 `files` 全部公共名 + `panel_diff` / `parquet_codec` 子模块） |
| `common.util.io.yaml` | YAML 读写（`load_yaml` / `save_yaml`；顶层必须映射） |
| `common.util.io.files` | 路径分派（`data/` 下 `.json` 写重定向 `.parquet`）+ 原子写 + 读写分派 + 日期转换 |
| `common.util.io.parquet_codec` | 11 类结构 ⇄ parquet 的编解码（`codec_kind` 契约的唯一真身） |
| `common.util.io.panel_diff` | 池名单 / 因子面板 / 报告 JSON 的等价比对原语（只比较、不计算） |

调用方一律用包入口，**不要**直接 import 子模块内部：

```python
from common.util.io import load_json, read_panel_str, save_panel
from common.util.io import panel_diff as pdiff
```

依赖方向：本包只依赖标准库、三方库与 `common.*`；`files.zscore` 的实现在
`common.factor_operator.s2_preprocess.normalize`（同层，函数内延迟 import 以避免包初始化期互触发）。
"""
from . import panel_diff, parquet_codec, yaml
from .yaml import load_yaml, save_yaml
from .files import (
    DATA_EXTS,
    DATA_ROOT,
    c2d,
    cache_clear,
    cache_disable,
    cache_enable,
    cache_stats,
    d2c,
    ensure_dir,
    exists,
    list_paths,
    list_stems,
    load_any,
    load_json,
    load_parquet,
    load_progress,
    load_with_meta,
    read_panel,
    read_panel_str,
    save_any,
    save_json,
    save_panel,
    save_parquet,
    save_progress,
    zscore,
)

__all__ = [
    # 子模块
    "panel_diff",
    "parquet_codec",
    "yaml",
    # YAML 读写
    "load_yaml",
    "save_yaml",
    # 常量
    "DATA_EXTS",
    "DATA_ROOT",
    # 通用读写（按路径扩展名分派）
    "save_json",
    "load_json",
    # 进程内只读缓存（一次性入口显式开启）
    "cache_enable",
    "cache_disable",
    "cache_clear",
    "cache_stats",
    "save_any",
    "load_any",
    "load_with_meta",
    "exists",
    # parquet 专用
    "save_parquet",
    "load_parquet",
    # 面板
    "save_panel",
    "read_panel",
    "read_panel_str",
    # 进度（断点续传）
    "load_progress",
    "save_progress",
    # 目录与文件枚举
    "ensure_dir",
    "list_stems",
    "list_paths",
    # 日期
    "d2c",
    "c2d",
    # 通用统计（转发 equity_selection.multifactor.s2_preprocess.zscore）
    "zscore",
]
