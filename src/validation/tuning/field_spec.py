# -*- coding: utf-8 -*-
"""validation/tuning/field_spec：**字段可调性三分法**（一个 YAML 字段能不能写数组）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/tuning/field_spec.py

`grid_spec` 从本模块导入；注册表 `FIELDS` 与模板校验的读法不变。

三分法
------
| `kind` | 含义 |
|---|---|
| `scalar` | 可写列表 = 同质网格（一次跑多组，逐组一行产出） |
| `set` | 可写列表 = **观测集合**（候选清单 / 板块 / 对照池），不产生变体 |
| `fixed` | 固定值：写列表直接报错，除非 `accepts_list`（列表本身合法）或 `list_ok`（写数组=敏感性分析） |

`note` 是 `fixed` 的理由文案（报错与模板注释共用同一句，改口径只改这里）。
"""
from __future__ import annotations

from dataclasses import dataclass

#: 三个可调性档（**取值与注释照抄原 `grid_spec.py`**：模板标签校验按这些字符串比对）
SCALAR = "scalar"      # 【可调参】：列表 = 网格维
SET = "set"            # 【集合】：单层列表 = 一个集合，嵌套列表 = 网格
FIXED = "fixed"        # 【不可调参】：不参与网格

TAG_SCALAR = "【可调参】"
TAG_SET = "【集合】"
TAG_FIXED = "【不可调参】"

KIND_TAG = {SCALAR: TAG_SCALAR, SET: TAG_SET, FIXED: TAG_FIXED}


@dataclass(frozen=True)
class FieldSpec:
    """一个 YAML 字段的可调性声明。

    block        : 所属块路径（`pool` / `screen.criteria` / `strategy_equity_selection.stop_loss` …）
    name         : 相对该块的键名（**不含** block 前缀，如 `criteria` 块里的 `ic_spearman_abs`）
    kind         : `scalar` / `set` / `fixed`
    note         : `fixed` 的理由（写列表时报错文案直接引用，模板注释也必须写同一句）
    accepts_list : `fixed` 字段里「列表本身就是一个合法单值」的情况（如 `timings` / `tie_break`）
    list_ok      : `fixed` 字段里「列表合法但**不产生变体**」的情况——目前只有
                   `strategy_equity_selection.select.*`：只认第一个值，不并列交付
    homo         : `scalar` 字段里「列表是**同质网格**、不产生异质变体」的情况——目前只有
                   `strategy_equity_selection.para.composite.*`：一次建多套配权面板，共用一份 predict.yaml
    """

    block: str
    name: str
    kind: str
    note: str = ""
    accepts_list: bool = False
    list_ok: bool = False
    homo: bool = False

    @property
    def key(self) -> str:
        return f"{self.block}.{self.name}"

    @property
    def tag(self) -> str:
        return KIND_TAG[self.kind]
