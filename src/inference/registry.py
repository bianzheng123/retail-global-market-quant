# -*- coding: utf-8 -*-
"""
registry：**第 3 步的策略模块加载器**（`method` → 模块 / 元数据 / 自检 / 缓存）。

> 库模块（无 CLI、无独立文档小节）：对外契约与「新增策略线」步骤写在
> `s3_strategy.py` 顶部；本文件只是它的加载器实现，改这里不需要同步文档。


## 它属于哪一步

**第 3 步 `s3_strategy` 的内部件**，不单独占链路的一步：

| 调用方 | 用途 |
|---|---|
| `s3_strategy.fetch_request_of / prepare_derived / run_strategy / post_check / stale_hint` | 按 `ref.impl` 取模块 |
| `discover.py` | 交付物的 `method` → 实现模块（`impl_of`） |
| `report.py` | 取 `StrategyMeta.label` 当报告徽章 |

## 为什么要有它（而不是各函数各自 `importlib`）

1. **自检只做一次**：模块第一次加载时跑 `check_strategy_module()`，缺 `STRATEGY` / `fetch_request`
   / `predict` 立刻报错并指出补什么；运行到一半才 `AttributeError` 是最难查的一类故障；
2. **懒加载 + 缓存**：`importlib` 只在真正要跑某条线时才 import 它，避免「只跑 A 股却拉起
   futu 美股依赖链」；
3. **元数据唯一出口**：`kind` / `label` / `max_stock_weight` / `replay` 全从这里取，
   编排层与报告都不必知道具体策略名。

## 策略清单从哪来（2026-11-13 起：**没有登记表**）

旧 `config/inference/lines.yaml` 已删除（用户决议：`config/` 只放几乎不变的事实，而策略清单
随 `predict/` 随时增删）。现在的对应关系：

| 事实 | 真身 |
|---|---|
| 有哪些策略 | `predict/*/predict.yaml`（**目录即登记**，见 `discover.py`） |
| 用哪套推理实现 | 交付物 `strategy_equity_selection.method` → 本文件 `METHOD_IMPL` |
| 跨策略运行事实 | `config/inference/data_ready.yaml`（只剩各市场「最新数据最早可获得时间」） |

`METHOD_IMPL` 与 `common.util.predict_file._METHODS`（method → 交付物校验器）同构：
一个管「怎么跑」，一个管「写得对不对」，都按 `method` 分派。
"""
from __future__ import annotations

from types import ModuleType
from typing import Any, Dict, List, Mapping, Optional

from .s3_strategy import (
    StrategyMeta,
    check_strategy_module,
    meta_of,
)

#: 跨策略运行事实（相对 `config/`）：各市场最新数据最早可获得时间
DATA_READY_FILE = "inference/data_ready.yaml"

#: **method → 推理实现模块**（唯一映射真身；路径相对 `src/`，点分隔）
#:
#: 新增一条策略线 = 在策略包内写 `strategy.py`（含线上入口），**不需要在这里加行**
#: （2026-11-20 起按 `STRATEGY["method"]` 约定式发现，本表只留历史显式覆盖）。
#: ⚠️ `index` 线**故意没有**推理实现：它只做「指数 + 单资产择时」的研究/回测，
#: 没有每日持仓信号可发；把它的交付物放进 `predict/` 会在发现阶段直接报错。
METHOD_IMPL: Dict[str, str] = {
}

#: 已通过自检的模块缓存（impl → module）
_CACHE: Dict[str, ModuleType] = {}
#: 自检失败的模块（impl → 问题清单；避免每次调用重复跑自检并重复报同一批错）
_BAD: Dict[str, List[str]] = {}


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
def load_params() -> Dict[str, Any]:
    """读 `inference/data_ready.yaml`（唯一通道 `common.util.params.load`）。

    只装**跨策略的运行事实**（当前 = 各市场数据就绪时间），由 `trigger.check_units` 消费。
    策略清单不在这里：那是 `predict/` 目录本身。
    """
    from common.util import params as util_params

    return dict(util_params.load(DATA_READY_FILE))


def params_source() -> str:
    """参数文件溯源串（相对仓库根，供报告脚注 / 日志）。"""
    from common.util import params as util_params

    return util_params.source_of(DATA_READY_FILE)


def impl_of(method: str) -> str:
    """交付物的 `strategy_equity_selection.method` → 实现模块路径。

    未登记 / 空值 → `SystemExit` 并列出可用 method（**不静默跳过**：`predict/` 下的
    每个目录都必须能跑，否则线上会静默少一条信号）。
    """
    method_name = str(method or "").strip().lower()
    if not method_name:
        raise SystemExit(
            "[inference.registry] 交付物缺 strategy_equity_selection.method，无法确定用哪套推理实现\n"
            f"  已登记：{sorted(METHOD_IMPL)}；其余按约定 `equity_selection.<method>.strategy`")
    impl = METHOD_IMPL.get(method_name)
    if impl:
        return impl
    # 约定式发现（2026-11-20 起）：新策略只要把「策略实现 + 线上入口」写在
    # `equity_selection/<包>/strategy.py`，**不需要在任何登记表里加行**。
    # 这是「策略写好就上线」的机械保证：登记表每加一行都是一次漏改的机会。
    conventional = f"equity_selection.{method_name}.strategy"
    from importlib.util import find_spec

    try:
        # `find_spec` 在**父包不存在**时会抛 ModuleNotFoundError（不是返回 None）：
        # `method` 与目录名不同名时（earnings_trend / earnings_event）就是这条路径。
        if find_spec(conventional) is not None:
            return conventional
    except ModuleNotFoundError:
        pass
    # 目录名 ≠ method 的情况（`earnings_trend` 住在 `earnings_event/`）：扫一遍
    # `equity_selection/*/strategy.py`，读模块自报的 `STRATEGY["method"]`。
    # 只在上面两条都落空时触发，结果缓存；不进热路径。
    discovered = _scan_strategy_modules().get(method_name)
    if discovered:
        return discovered
    raise SystemExit(
        f"[inference.registry] method={method_name!r} 没有推理实现\n"
        f"  · 约定路径：`src/equity_selection/<包>/strategy.py`，模块需暴露 "
        f"`STRATEGY['method'] = {method_name!r}`（以及 fetch_request / predict）\n"
        f"  · 历史显式登记：{sorted(METHOD_IMPL)}\n"
        f"  · index 线只做研究/回测，没有每日信号入口，不要发布到 predict/")


#: 扫描结果缓存（`method → 模块路径`）；进程内一次即可，模块增删要重启。
_STRATEGY_SCAN: Dict[str, str] = {}


def _scan_strategy_modules() -> Dict[str, str]:
    """扫 `equity_selection/*/strategy.py`，按模块自报的 `STRATEGY["method"]` 建索引。

    为什么需要它：目录名与交付物 `method` 未必同名（`earnings_trend` 住在
    `earnings_event/`）。让**模块自己声明身份**比维护一张映射表安全——表加一行就是一次漏改。
    """
    if _STRATEGY_SCAN:
        return _STRATEGY_SCAN
    import importlib
    import pkgutil

    from importlib.util import find_spec

    import equity_selection

    for info in pkgutil.iter_modules(equity_selection.__path__):
        name = f"equity_selection.{info.name}.strategy"
        try:
            # 只对**包**找子模块：`equity_selection` 下还有 `guard.py` 这类单文件模块，
            # 对它们调 `find_spec("…​.strategy")` 会抛「__path__ not found」。
            if find_spec(name) is None:
                continue
            module = importlib.import_module(name)
        except (Exception, SystemExit):                    # noqa: BLE001  单线导入失败不连坐
            continue
        meta = getattr(module, "STRATEGY", None)
        if isinstance(meta, dict):
            method_key = str(meta.get("method") or "").strip().lower()
            if method_key:
                _STRATEGY_SCAN[method_key] = name
    return _STRATEGY_SCAN


# --------------------------------------------------------------------------- #
# 模块加载
# --------------------------------------------------------------------------- #
def load(impl: str) -> ModuleType:
    """`impl`（模块路径）→ 模块对象；首次加载即自检，接口不全直接报错。"""
    name = str(impl or "").strip()
    if not name:
        raise SystemExit(
            "[inference.registry] 策略没有实现模块（impl）\n"
            f"  修复：在 src/inference/registry.py 的 METHOD_IMPL 里把 method 指到该线的 strategy.py")
    if name in _CACHE:
        return _CACHE[name]
    if name in _BAD:
        raise SystemExit(_missing_message(name, _BAD[name]))

    from importlib import import_module

    try:
        module = import_module(name)
    except ImportError as e:
        raise SystemExit(
            f"[inference.registry] 策略实现模块不存在：{name}（{e}）\n"
            f"  修复：确认 METHOD_IMPL 的值拼写正确、模块在 src/ 下"
            f"（相对 src/ 的路径，用点分隔）") from e

    problems = check_strategy_module(module)
    if problems:
        _BAD[name] = problems
        raise SystemExit(_missing_message(name, problems))
    _CACHE[name] = module
    return module


def _missing_message(impl: str, problems: List[str]) -> str:
    return (f"[inference.registry] 策略模块 {impl} 接口不完整（第 3 步无法调用）：\n  - "
            + "\n  - ".join(problems)
            + "\n  契约见 src/inference/s3_strategy.py 顶部「策略模块契约」。")


def meta(impl: str) -> StrategyMeta:
    """该实现模块的元数据（`kind` / `label` / 杠杆上限 / 是否支持复现 / 优先级）。"""
    return meta_of(load(impl))


def is_loaded(impl: str) -> bool:
    """模块是否已通过自检并缓存（只读查询，不触发加载）。"""
    return str(impl or "").strip() in _CACHE


def check(impl: str) -> List[str]:
    """只做自检、不抛异常（自检脚本用）：返回问题清单。"""
    try:
        load(impl)
    except SystemExit as e:
        return [str(e)]
    return []


def clear_cache() -> None:
    """清空模块缓存（测试用；生产进程一次性，不需要）。"""
    _CACHE.clear()
    _BAD.clear()


__all__ = [
    "METHOD_IMPL", "DATA_READY_FILE", "check", "clear_cache", "impl_of", "is_loaded",
    "load", "load_params", "meta", "params_source",
]
