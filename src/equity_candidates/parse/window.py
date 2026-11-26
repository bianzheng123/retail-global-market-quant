# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/parse/window.py

parse.window：`stock_candidates` 的**市场 / 板块 / 起止窗口**唯一解析（零 IO）。

## 为什么单独一层

「这次要建哪段区间、哪些板块、哪个市场」有三个消费者：
`data/requirements.py::config_spec`（抓数窗口与建池清单）、`equity_selection/multifactor/data_scope.py`（推理侧预热）、
以及策略自身的 `build_pool`。以前三处各读一遍 YAML 的 `market/boards/start/end`，
币种/短名/`all`/`now` 的归一口径稍有出入就会「策略池 533 只、建池清单 4 个板块」这类错配。

现在统一走本模块：**先 `parse_spec` 做完整校验**（未知键、旧键、板块短名、filters、topk 全过一遍），
再把结果压成 `PoolWindow`。调用方只拿四个字段，不再自己解释配置。

## 与 `resolve_end` 的分工

本模块**不解析交易日**：`start` 保持 `YYYYMMDD`，`end` 保持 `YYYYMMDD` / `now` / `null`
（`now` 的落地是数据层的事，见 `pools.resolve.resolve_end`）。这样 `parse/` 仍是零 IO 纯解析。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple

from .candidate_fields import parse_spec


@dataclass(frozen=True)
class PoolWindow:
    """候选股的「市场 + 板块 + 时间轴」视图（策略原始市场名，未映射到数据层）。

    `market` 保留策略侧写法（`us` / `a_share`）；数据层要的 `cn` 映射由调用方做
    （`data/requirements.py::_EARNINGS_MARKET_TO_DATA`），避免本层掺入口径翻译。
    """

    market: str
    boards: Tuple[str, ...]          # 全局板块名（`cn_main` / `us_all` …）
    start: str                       # YYYYMMDD
    end: str                         # YYYYMMDD / now / null

    def to_dict(self) -> dict:
        return {
            "market": self.market,
            "boards": list(self.boards),
            "start": self.start,
            "end": self.end,
        }


def window_of(window_cfg: Mapping[str, Any], *, where: str = "stock_candidates",
              default_start: str = "20100101") -> PoolWindow:
    """`stock_candidates` 块 → `PoolWindow`（唯一入口）。

    走完整 `parse_spec`（字段合法性、板块短名、`end` 不得晚于今天都在那里校验），
    因此调用方拿到的 `boards` 一定是全局名、`end` 一定已归一（`now`/`null`/YYYYMMDD）。
    """
    spec = parse_spec(dict(window_cfg or {}), where=where, default_start=default_start)
    return PoolWindow(market=spec.market, boards=tuple(spec.boards),
                      start=spec.start, end=spec.end)


__all__ = ["PoolWindow", "window_of"]
