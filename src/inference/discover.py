# -*- coding: utf-8 -*-
"""
discover：**今天要跑哪几条策略**（产第 3 步的输入 `StrategyRef`）。

> 库模块（无独立文档小节）：发现规则与 `--strategy` 语义写在
> `docs/01_运维/运维与运行手册.md` 的 `inference/orchestrator.py` 小节（§1.1 统一推理层）。


## 一段话

扫 `predict/*/predict.yaml`：**目录即登记**——目录在 = 该策略参与推理，删目录 = 下线，
不需要改任何配置（2026-11-13 起 `config/inference/lines.yaml` 已删除：`config/` 只放
几乎不变的事实，而策略清单随 `predict/` 随时变）。

每个交付物回答两个问题，都由代码推出来：

| 问题 | 依据 |
|---|---|
| 用哪套推理实现 | `strategy_equity_selection.method` → `registry.METHOD_IMPL` |
| 服务哪个市场 | `stock_candidates.market` → `collection` 指向的池 yaml 的 `market` → `boards` → 缺省 `cn`（标 `market_inferred`） |

**本模块不认识任何具体策略**：只认交付物的字段与 `METHOD_IMPL` 这份映射。

## 报错策略（不静默跳过）

`predict/` 下的每个目录都必须能跑：交付物读不出 / 缺 `method` / 该方法没有推理实现
（如 `index` 线）/ 与同目录名冲突 → **直接 `SystemExit` 并列出目录与可选实现**。
静默跳过会让「今天少了一条线上信号」变成没人看得见的事故。

## 默认运行（写死，不占配置位）

`python predict.py` 无参 = `DEFAULT_STRATEGY`（A 股线上策略，三入口共用同一个常量）。
改名重发后必须同步改这个常量，否则 18:30 那轮会**报错**（不会静默跑空）。

## `--strategy` 的三种写法

1. 策略名（= `predict/` 下的目录名）；
2. 交付物路径（`predict/<名>/predict.yaml`，绝对或相对工作区根）；
3. 空 → 全部（`resolve_targets`）/ 默认那一条（`resolve_default`）。

**找不到就报错并列清单**，不静默回退到「全部」——那会在调试单条策略时误跑全量并覆盖产物。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from data.store import paths as data_config

from . import registry
from .registry import load_params, params_source
from .s3_strategy import StrategyRef

#: **无参 `python predict.py` 跑哪一条**（用户决议：字面写死，不再有 `default` 配置位）。
#:
#: 三入口（`predict.py` / `scripts/predict_replay.py` / `scripts/predict_holdings.py`）共用
#: 这一个常量。**策略改名重发后必须同步改这里**，否则 18:30 那轮会报「策略不存在」。
#: 为什么不用「全部 A 股策略」自动筛：用户明确要求无参跑的就是这一条（可审计、可预测）。
DEFAULT_STRATEGY = "A股_低流动池_M3_三因子_周频10只"


@dataclass
class Registry:
    """一次发现的结果（含参数来源，供报告脚注与 `--list` 展示）。"""

    root: str
    refs: List[StrategyRef] = field(default_factory=list)
    params_source: str = ""
    notes: List[str] = field(default_factory=list)

    def by_name(self, name: str) -> Optional[StrategyRef]:
        for ref_item in self.refs:
            if ref_item.name == name:
                return ref_item
        return None

    def names(self) -> List[str]:
        return [ref_item.name for ref_item in self.refs]

    def markets(self) -> List[str]:
        out: List[str] = []
        for ref_item in self.refs:
            if ref_item.market and ref_item.market not in out:
                out.append(ref_item.market)
        return out

    def impls(self) -> List[str]:
        out: List[str] = []
        for ref_item in self.refs:
            if ref_item.impl and ref_item.impl not in out:
                out.append(ref_item.impl)
        return out


def _resolve(path: str) -> str:
    """相对路径按工作区根解析（与入口同一基准）。"""
    path_text = str(path or "").strip()
    if not path_text:
        return ""
    return path_text if os.path.isabs(path_text) else os.path.join(data_config.WORKSPACE, path_text)


def _delivery_files(root_dir: str) -> List[str]:
    """`<root>/*/predict.yaml`（排序，保证发现顺序稳定）。"""
    out: List[str] = []
    if not os.path.isdir(root_dir):
        return out
    for name in sorted(os.listdir(root_dir)):
        path = os.path.join(root_dir, name, "predict.yaml")
        if os.path.isfile(path):
            out.append(path)
    return out


# --------------------------------------------------------------------------- #
# 交付物 → 市场（尽力而为：推不出就标「推断」，不阻断发现）
# --------------------------------------------------------------------------- #
def _probe_market(rec: Mapping[str, Any]) -> str:
    """从交付物的候选域推市场：`market` → `collection` 指向的池 → `boards` → 空串。

    推市场必须尽力而为：发现阶段一旦被池解析带崩，整轮推理连「哪条策略坏了」都报不出来
    ——报错留给该条策略的 `predict`（会被标成 `failed` 并写明原因）。
    """
    sc = rec.get("stock_candidates") or {}
    if not isinstance(sc, Mapping):
        return ""
    mkt = str(sc.get("market") or "").strip().lower()
    if mkt:
        return mkt

    coll = str(sc.get("collection") or "").strip()
    if coll:
        try:
            from common.util import params as util_params

            pool = util_params.load(f"equity_candidates/{coll}.yaml") or {}
            mkt = str((pool or {}).get("market") or "").strip().lower()
            if mkt:
                return mkt
        except SystemExit:                              # 池 yaml 不在/缺 market → 交给下一档
            pass
        except Exception:                               # noqa: BLE001  发现阶段只做尽力而为
            pass

    boards = tuple(sc.get("boards") or ())
    if boards:
        try:
            from data.contract.board import BOARD_MARKET, normalize_boards

            for b in normalize_boards(boards):
                module_name = BOARD_MARKET.get(b)
                if module_name:
                    return str(module_name).lower()
        except Exception:                               # noqa: BLE001
            pass
    return ""


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, data_config.WORKSPACE)
    except ValueError:
        return path


def _ref_of_delivery(path: str) -> StrategyRef:
    """一个交付物文件 → 一条 `StrategyRef`（name = 目录名）。"""
    from common.util import predict_file as pf

    try:
        rec = pf.load_predict(path, deep=False)          # 只读顶层块，方法级校验留给该条策略
        method = pf.method_of(rec)
    except SystemExit as e:
        raise SystemExit(
            f"[inference.discover] 交付物不可用：{_rel(path)}\n  {e}") from e

    impl = registry.impl_of(method)                      # 未登记 method → 直接报错
    name = os.path.basename(os.path.dirname(os.path.abspath(path)))
    market = _probe_market(rec)
    return StrategyRef(
        name=name,
        impl=impl,
        market=market or "cn",
        config=os.path.abspath(path),
        result_dir=os.path.dirname(os.path.abspath(path)),
        source=_rel(path),
        market_inferred=not market,
    )


# --------------------------------------------------------------------------- #
# 发现
# --------------------------------------------------------------------------- #
def discover(root: Optional[str] = None) -> Registry:
    """发现 `predict/` 下的全部线上策略（目录即登记）。

    `root`：`predict/` 目录（缺省 `data.store.paths.WORKSPACE/predict`）。
    同名策略只保留一条并记 `notes`——同名会让产物互相覆盖，必须让用户看见。
    """
    root_dir = os.path.abspath(root or os.path.join(data_config.WORKSPACE, "predict"))
    reg = Registry(root=root_dir, params_source=params_source())

    refs: List[StrategyRef] = []
    for path in _delivery_files(root_dir):
        refs.append(_ref_of_delivery(path))

    seen: Dict[str, str] = {}
    kept: List[StrategyRef] = []
    for ref_item in refs:
        if ref_item.name in seen:
            reg.notes.append(
                f"策略名重复：{ref_item.name}（{seen[ref_item.name]} 与 {ref_item.impl}）——只保留先发现的一条")
            continue
        seen[ref_item.name] = ref_item.impl
        kept.append(ref_item)
    reg.refs = kept

    inferred = [ref_item.name for ref_item in kept if ref_item.market_inferred]
    if inferred:
        reg.notes.append(
            "以下策略没声明 market（交付物缺 market 且池/板块推不出），本轮按推断值处理："
            + "、".join(inferred) + "；补齐后重跑可消除该推断")
    if not kept:
        reg.notes.append(
            f"{root_dir} 下没有策略交付物：发布 python scripts/publish.py <实验目录>"
            f"（产物 = predict/<策略名>/predict.yaml）")
    return reg


# --------------------------------------------------------------------------- #
# 选择
# --------------------------------------------------------------------------- #
def resolve_targets(selector: Optional[str] = None, *,
                    reg: Optional[Registry] = None) -> List[StrategyRef]:
    """把 `--strategy` 解析成 refs（空 = 全部）。三种写法见模块 docstring。"""
    reg = reg or discover()
    sel = str(selector or "").strip()
    if not sel:
        if not reg.refs:
            raise SystemExit("[inference] " + (reg.notes[-1] if reg.notes else "没有可跑的策略"))
        return list(reg.refs)

    # 1) 路径写法
    path = _resolve(sel)
    if os.path.exists(path):
        abspath = os.path.abspath(path)
        for ref_item in reg.refs:
            for cand in (ref_item.config, ref_item.result_dir):
                if cand and os.path.abspath(cand) == abspath:
                    return [ref_item]
        raise SystemExit(
            f"[inference] 路径 {path} 存在，但不是 predict/ 下的策略交付物\n"
            f"  现有配置：{[ref_item.config for ref_item in reg.refs if ref_item.config] or '（无）'}\n"
            f"  策略配置固定放在 predict/<策略名>/predict.yaml 下（发布：python scripts/publish.py）")

    # 2) 策略名写法
    ref = reg.by_name(sel)
    if ref is not None:
        return [ref]
    raise SystemExit(
        f"[inference] 未知策略 {sel!r}\n"
        f"  现有策略：{reg.names() or '（无）'}\n"
        f"  新增策略：python scripts/publish.py <实验目录>（落到 predict/<策略名>/predict.yaml）")


def resolve_default(reg: Optional[Registry] = None) -> List[StrategyRef]:
    """**无参运行**的解析入口：固定跑 `DEFAULT_STRATEGY` 那一条。

    入口层（`predict.py` / `scripts/predict_replay.py` / `scripts/predict_holdings.py`）共用。
    找不到就报错并列出 `predict/` 现有策略——**不静默回退到全部**，也不猜「第一条」。
    """
    reg = reg or discover()
    if not reg.refs:
        raise SystemExit("[inference] " + (reg.notes[-1] if reg.notes else "没有可跑的策略"))
    ref = reg.by_name(DEFAULT_STRATEGY)
    if ref is None:
        raise SystemExit(
            f"[inference] 默认策略 {DEFAULT_STRATEGY!r} 不在 {_rel(reg.root)} 下\n"
            f"  现有策略：{reg.names()}\n"
            f"  默认策略写死在 src/inference/discover.py::DEFAULT_STRATEGY——"
            f"策略改名重发后必须同步改它（或用 --strategy 点名）")
    return [ref]


def list_rows(reg: Registry) -> List[Dict[str, Any]]:
    """`--list` 的机读行（CLI 负责排版打印）。"""
    return [dict(ref_item.describe()) for ref_item in reg.refs]


__all__ = [
    "DEFAULT_STRATEGY", "Registry", "discover",
    "list_rows", "load_params", "params_source", "resolve_default", "resolve_targets",
]
