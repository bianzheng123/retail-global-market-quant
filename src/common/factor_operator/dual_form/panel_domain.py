# -*- coding: utf-8 -*-
"""common.factor_operator.dual_form.panel_domain：**因子 → 面板数据域**（纯标准库）。

## 为什么需要它

面板按域分批构建（同域共用一份上下文），因此每条因子必须能回答「我的 `fn` 吃哪份
上下文」。这个信息由**计算体自己**给出，不再作为声明字段存在：

1. 工厂产物直接打标：`fn._panel_domain` 由 `factors.runtime.factories._mark` 写入
   （`ln_panel` / `lowprice_panel` → `core`、`behavior_factor` → `behavior`、
   `defensive_factor` → `defensive`）；
2. 价量族（alpha101 系）按 id 前缀识别：这些公式只吃 `open/high/low/close/volume/
   amount/vwap/adv*/cap/returns`，判据是 `id.startswith("alpha")`——用 ctx 键集反推会
   误伤（其中 32 条只读 OHLC，而 `extended` 上下文没有 `returns` / `vwap`，且 close 精度不同）；
3. 其余一律 `extended`（财报 / 风格 / 资金行为共用的一份大上下文）。

## 域与构建器的对应（见 `panels/panel_builder.py`）

`core` / `behavior` / `price_volume` / `extended` / `defensive`，顺序即构建顺序。

## 边界

不 import pandas / numpy、不读盘、不 import 策略层或数据层；只读可调用体上的标记属性。
"""
from __future__ import annotations

from typing import Any, Tuple

#: 面板数据域（顺序 = 构建批次顺序；同域因子共用一份上下文）
PANEL_DOMAINS: Tuple[str, ...] = ("core", "behavior", "price_volume", "extended", "defensive")

#: 未打标的普通公式默认走最大那份上下文
DEFAULT_DOMAIN = "extended"

#: 价量族的 id 前缀（alpha101 系；`core`/`behavior`/`defensive` 由工厂标记覆盖）
PRICE_VOLUME_PREFIX = "alpha"


def domain_of(obj: Any) -> str:
    """`FactorDecl` / `FactorDeclaration` → 面板数据域。

    入参只需有 `.id` 与 `.fn`（两个声明类都有）；工厂标记优先，其次 alpha 前缀。
    """
    fn = getattr(obj, "fn", None)
    marked = getattr(fn, "_panel_domain", None)
    if marked is not None:
        if marked not in PANEL_DOMAINS:
            raise SystemExit(
                f"[panel_domain] {getattr(obj, 'id', '?')} 的工厂标记 "
                f"_panel_domain={marked!r} 不在 {list(PANEL_DOMAINS)}")
        return str(marked)
    if str(getattr(obj, "id", "")).startswith(PRICE_VOLUME_PREFIX):
        return "price_volume"
    return DEFAULT_DOMAIN


def is_factory(obj: Any, name: str) -> bool:
    """该因子的计算体是否由指定工厂产出（`_factory` 形如 `lowprice_panel` / `ln_panel(total_mv)`）。"""
    factory = str(getattr(getattr(obj, "fn", None), "_factory", "") or "")
    return factory.split("(")[0] == name


__all__ = ["DEFAULT_DOMAIN", "PANEL_DOMAINS", "PRICE_VOLUME_PREFIX", "domain_of", "is_factory"]
