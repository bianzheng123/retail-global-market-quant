# -*- coding: utf-8 -*-
"""benchmark.data_source：基准的**数据源声明**（组合件）+ 通用 loader + 能力矩阵。

## 为什么是「组件」而不是继承

`Index` 是**唯一的一个类**（见 `benchmark/index.py`），基准之间的差异全部靠**组合**表达：
每个 `Index` 持有一个 `IndexDataSource`，把「数据从哪来、怎么补、成分从哪来」写成字段。
没有抽象基类、没有子类，加一条基准 = 在 `config/benchmark/**/*.yaml` 里加一条定义
（2026-11-12 起定义一律在配置里，本包只放算子）。

## 三类基准（`family`）

| family | 谁 | 数据怎么来 | 成分怎么来 |
|---|---|---|---|
| `official` | 沪深300 / 中证500·1000·2000 / 标普500 指数 | 指数公司发布的**指数日线**（tushare `index_daily` / 新浪），按 `path_const + path_template` 读 | **不落盘**（`members_mode=not_stored`）：本层不提供成分 |
| `custom` / `custom_etf` | smallFreeCapLiq / smallcap / smallcap500 及其模拟 ETF | 本地按 yaml 规则逐日建池（`scripts/fetch.py build --benchmark <key>`） | `local_build`：读本地池文件 |
| `runtime` | 当前实验池等权（`pool`） | 不读盘，成分与收益面板由调用方注入 | `runtime_inject` |

`kind` 是**数据形态**（`official_parquet` / `pool_parquet` / `runtime`，被外部按值判断，
不得随意改值），`family` 是**行为分组**（只用于分组、自描述与报错文案）。

## 组件字段（= 类里「指明如何获取数据」的地方）

| 字段 | 含义 |
|---|---|
| `kind` | 数据形态：`official_parquet` / `pool_parquet` / `runtime` |
| `interface` | **源接口名**（`tushare.index_daily` / 本地建池 / 运行时注入） |
| `family` | 行为分组：`official` / `custom` / `custom_etf` / `runtime`（空 = 由 `kind` 推导） |
| `members_mode` | 成分来源：`not_stored` / `local_build` / `runtime_inject`（空 = 由 `kind` 推导） |
| `members_note` | 人话：成分从哪来（报告与报错直接引用） |
| `member_fetch_cmd` | 成分的补数/获取途径（官方指数为空 = 本层不提供） |
| `path_const` | 落盘位置 —— 只写 `data.store.paths` 的**常量名**，不硬编码绝对路径 |
| `path_template` | 目录内的文件名模板（`{code}.parquet`）或固定文件名 |
| `candidates` | **指数日线文件的代码**（`ts_code` / 美股 key），按序探测——**不是成分股**（本层不落成分）；`official` 层取自 yaml 的 `codes`，`custom` 层为空 |
| `loader` | loader 普通函数之一，由组合选择 |
| `fetcher` | 自动补数入口（内部 subprocess 调既有取数脚本，不新写下载实现） |
| `fetch_cmd` | 人可读补数命令（报错文案直接用） |
| `frozen` | 数据已冻结（缺失只报错、不尝试补数；当前注册表无冻结项，字段保留） |
| `note` | 口径备注（`describe()` 输出） |
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

import pandas as pd

from data.store import paths as data_config
from common.util.io import load_json, read_panel_str

# =========================================================================== #
# 一、行为分组与能力矩阵（纯常量 / 纯函数，不参与计算）
# =========================================================================== #
FAMILY_OFFICIAL = "official"
FAMILY_CUSTOM = "custom"
FAMILY_CUSTOM_ETF = "custom_etf"
FAMILY_RUNTIME = "runtime"

MEMBERS_NOT_STORED = "not_stored"
MEMBERS_LOCAL_BUILD = "local_build"
MEMBERS_RUNTIME_INJECT = "runtime_inject"

#: 数据形态 → 行为分组
_KIND_FAMILY = {
    "official_parquet": FAMILY_OFFICIAL,
    "pool_parquet": FAMILY_CUSTOM,
    "runtime": FAMILY_RUNTIME,
}

#: 数据形态 → 成分来源
_KIND_MEMBERS = {
    "official_parquet": MEMBERS_NOT_STORED,
    "pool_parquet": MEMBERS_LOCAL_BUILD,
    "runtime": MEMBERS_RUNTIME_INJECT,
}

#: 数据形态 → 能力矩阵（`etf` 由实例的计算函数补，见 `Index.capabilities()`）
_KIND_CAPS = {
    "official_parquet": {"close": True, "frames": True, "members": False,
                         "returns": True, "nav": True},
    "pool_parquet": {"close": False, "frames": True, "members": True,
                     "returns": True, "nav": True},
    "runtime": {"close": False, "frames": True, "members": True,
                "returns": True, "nav": True},
}


def family_of_kind(kind: str) -> str:
    """数据形态 → 行为分组（未知 kind 原样返回，便于报错定位）。"""
    return _KIND_FAMILY.get(str(kind).strip(), str(kind).strip())


def members_mode_of_kind(kind: str) -> str:
    """数据形态 → 成分来源声明。"""
    return _KIND_MEMBERS.get(str(kind).strip(), MEMBERS_NOT_STORED)


def capabilities_of(kind: str) -> dict:
    """数据形态 → 能力矩阵（不含 `etf`，由实例补）。"""
    return dict(_KIND_CAPS.get(str(kind).strip(), {}))


#: 指数日线宽表保留的列（`data/kline/ashare_daily_index/*.parquet` 的实际列子集）
INDEX_FRAME_COLUMNS = ("open", "high", "low", "close", "vol", "amount")


# =========================================================================== #
# 二、数据源组件
# =========================================================================== #
@dataclass(frozen=True)
class IndexDataSource:
    """一个基准的数据来源声明（组合件，不是继承层次）。"""

    kind: str
    interface: str
    family: str = ""
    members_mode: str = ""
    members_note: str = ""
    member_fetch_cmd: str = ""
    path_const: str = ""
    path_template: str = ""
    candidates: tuple = ()
    loader: Optional[Callable] = None
    fetcher: Optional[Callable] = None
    fetch_cmd: str = ""
    frozen: bool = False
    note: str = ""

    # ---------------- 行为分组 / 成分来源（空则按 kind 推导）----------------
    def effective_family(self) -> str:
        return str(self.family or family_of_kind(self.kind))

    def effective_members_mode(self) -> str:
        return str(self.members_mode or members_mode_of_kind(self.kind))

    # ---- 落盘位置（只引用 data.store.paths 的常量，不在这里定义路径）----
    def path(self, **fmt: Any) -> str:
        """解析落盘路径；`path_const` 为空（运行时注入）时返回空串。"""
        if not self.path_const:
            return ""
        base = getattr(data_config, self.path_const, "")
        if not base:
            raise SystemExit(
                f"[index] data.store.paths 缺常量 {self.path_const!r}"
                f"（路径唯一真身是 src/data/store/paths.py；新增基准请按 "
                f"<KEY>_POOLS / <KEY>_POOL_REPORT / <KEY>_ETF_POOLS / <KEY>_ETF_REPORT 约定登记）")
        return os.path.join(base, self.path_template.format(**fmt)) if self.path_template else base

    def describe(self) -> dict:
        """数据获取声明（`Index.describe()` 直接用；**只增键**，旧键逐字保留）。"""
        return {
            "kind": self.kind,
            "interface": self.interface,
            "path_const": self.path_const,
            "path_template": self.path_template,
            "candidates": list(self.candidates),
            "fetch_cmd": self.fetch_cmd,
            "frozen": bool(self.frozen),
            "family": self.effective_family(),
            "members_mode": self.effective_members_mode(),
            "members_note": self.members_note,
            "member_fetch_cmd": self.member_fetch_cmd,
        }


# =========================================================================== #
# 三、三个 loader（普通函数，挂在 `IndexDataSource.loader` 上由组合选择）
# =========================================================================== #
# 统一签名 `loader(source, ctx)`：`ctx` 只被运行时池用到，其余忽略。
def load_official_close(source: IndexDataSource, ctx: Any = None) -> Any:
    """官方指数日线 → `(close Series, code)`；候选代码按序探测，全部缺失返回 `(None, None)`。

    交易日对齐（`reindex + ffill`）由 `Index.close()` 统一做，loader 只负责「读原始收盘价」。
    """
    for code in source.candidates:
        panel_path = source.path(code=code)
        if not os.path.exists(panel_path):
            continue
        panel_df = read_panel_str(panel_path)
        if "trade_date" in panel_df.columns:
            panel_df = panel_df.set_index(panel_df["trade_date"].astype(str))
        close = panel_df["close"].astype(float) if "close" in panel_df.columns else panel_df.iloc[:, 0].astype(float)
        close = close[~close.index.duplicated(keep="last")].sort_index()
        return close, code
    return None, None


def load_official_frame(source: IndexDataSource, ctx: Any = None) -> Any:
    """官方指数日线 → **量价宽表** `DataFrame`（index=`YYYYMMDD`，列含 OHLCV）；全缺返回 None。

    与 `load_official_close` 同一份文件、同一套去重排序；区别只在「留整表还是只留 close」。
    择时因子（`range_pos` / `atr` 等）依赖 `high/low`，走这里；只依赖 close 的因子仍可走 `close()`。
    """
    for code in source.candidates:
        panel_path = source.path(code=code)
        if not os.path.exists(panel_path):
            continue
        panel_df = read_panel_str(panel_path)
        if "trade_date" in panel_df.columns:
            panel_df = panel_df.set_index(panel_df["trade_date"].astype(str))
        panel_df.index = panel_df.index.astype(str)
        keep = [code_text for code_text in INDEX_FRAME_COLUMNS if code_text in panel_df.columns]
        if "close" not in keep:                       # 没有 close 的表对择时无意义
            continue
        out = panel_df[keep].astype("float64")
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out
    return None


def load_pool_members(source: IndexDataSource, ctx: Any = None) -> dict:
    """基准池名单 `{YYYYMMDD: [ts_code]}`（`data/meta/*.parquet`，由 `load_json` 读）。"""
    return dict(load_json(source.path(), {}) or {})


def load_runtime_pool(source: IndexDataSource, ctx: Any = None) -> Any:
    """运行时池（当前实验池）——不读盘，成分来自调用方传入的 `IndexContext.pools`。"""
    return None if ctx is None else (getattr(ctx, "pools", None) or None)


__all__ = [
    "FAMILY_CUSTOM", "FAMILY_CUSTOM_ETF", "FAMILY_OFFICIAL", "FAMILY_RUNTIME",
    "INDEX_FRAME_COLUMNS", "IndexDataSource",
    "MEMBERS_LOCAL_BUILD", "MEMBERS_NOT_STORED", "MEMBERS_RUNTIME_INJECT",
    "capabilities_of", "family_of_kind",
    "load_official_close", "load_official_frame", "load_pool_members", "load_runtime_pool",
    "members_mode_of_kind",
]
