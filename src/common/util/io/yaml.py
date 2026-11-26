# -*- coding: utf-8 -*-
"""common.util.io.yaml：**YAML 读写的唯一实现**（纯标准库 + pyyaml，零业务依赖）。

只回答「怎么把 YAML 读成 dict / 怎么写回 YAML」：
  · 顶层必须是映射，否则 `ValueError`（保持调用方可诊断的报错）；
  · 空文件返回 `{}`；
  · `save_yaml` 保持键序（`sort_keys=False`）、UTF-8、两空格缩进、不转义中文；
  · 不做任何字段校验/默认值——链路语义在 `equity_selection/multifactor/config/adapter.py`。

依赖方向：本模块不得 import `equity_selection.multifactor` / `data` / `backtest`。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    """读取 YAML 文件为 dict（顶层必须是映射）。"""
    with open(path, encoding="utf-8") as file_handle:
        yaml_data = yaml.safe_load(file_handle)
    if yaml_data is None:
        yaml_data = {}
    if not isinstance(yaml_data, dict):
        raise ValueError(f"YAML 顶层必须是映射（dict），得到 {type(yaml_data).__name__}: {path}")
    return yaml_data


def save_yaml(yaml_data: Mapping[str, Any], path: str, header: Optional[str] = None) -> str:
    """把 dict 落成 YAML（**键序保持写入顺序**，UTF-8，两空格缩进，中文不转义）。

    `header`：可选的文件头注释（逐行加 `# `），用于策略交付物的出处说明。
    返回绝对路径；父目录不存在时自动创建。
    """
    abs_path = os.path.abspath(str(path))
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    text = yaml.safe_dump(dict(yaml_data), allow_unicode=True, sort_keys=False,
                          default_flow_style=False, indent=2, width=100)
    with open(abs_path, "w", encoding="utf-8") as file_handle:
        if header:
            for line in str(header).splitlines():
                file_handle.write(f"# {line}".rstrip() + "\n")
        file_handle.write(text)
    return abs_path


__all__ = ["load_yaml", "save_yaml"]
