# -*- coding: utf-8 -*-
"""common.factor_operator.dual_form.catalog：**统一因子库的装载、校验与面板计划**（中立层）。

因子真身：`config/factor_library/*.py`（20 份选股子类）+ `config/factor_library/timing/*.py`
（13 份择时类别），每个模块暴露 `FACTS = {因子 id: FactorDecl(...)}`。本模块做五件事：

1. 枚举目录、逐模块装载（`params.py_facts`，按 mtime/size 签名缓存、并登记读过的文件）；
2. 校验声明契约（`FactorDecl.validate`：字段类型、取值域、`category` 与文件名一致、
   id 全局唯一、两侧不同时为空）；
3. 校验「双形态 ⇒ 公式已下沉中立层」：两侧都可跑的 id 必须在
   `common.factor_operator.factors.FORMULAS` 登记（选股与择时共用同一份实现）；
4. 给出三个视图：`equity_view()` / `timing_view()` / `dual_ids()`（返回 dict，
   与迁移前结构一致，消费者零改动）；
5. `panel_plan(fids)`：由声明的 `inputs` / `lookback_days` 与 `panel_domain.domain_of`
   算出**纯声明的面板计划**（要哪些数据集、预热多少天、按域怎么分组、要不要建
   capital/财务面板）。

## 为什么 `panel_plan` 不造面板

`src/common/**` 不得 import 数据层（`scripts/smoke.py` 第 19 项层边界）。造面板与
共享缓存归策略层的 `equity_selection.multifactor.factors.panels.board.FactorBoard`；
本模块只出计划，不读盘。

## 迁移期兼容（临时）

`config/factor_library/` 里的 `.yaml` 与 `.py` 会共存一段时间：`.yaml` 是尚未迁移的
旧条目，`.py` 是已迁移的新声明。**同一 fid 两处同时出现即硬失败**（防止双写漂移）。
全部迁移完成后 `.yaml` 与 `_lib_files` 的 yaml 分支一并删除，不留兼容层。

## 边界

* 不 import 任何策略线：`params`（装载）、`decl`（契约）、`common.vocab`（词表）、
  `common.factor_operator.factors`（公式登记）都在本层。
* 不校验 `TimingSpec.params` 的键集是否等于 `fn` 签名——那需要择时注册表；由择时侧
  装载期校验（`timings/factors/factor_registry.py`），静态校验在 `scripts/check_factor_library.py`。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from common.factor_operator import factors as _formulas
from common.factor_operator.dual_form import panel_domain as _panel_domain
from common import vocab as _vocab
from common.factor_operator.dual_form.decl import FactorDecl as _FactorDecl
from common.util import params as _params

#: 相对 `config/` 的目录
LIB_DIR_REL = "factor_library"
#: 择时独属子目录
TIMING_SUBDIR = "timing"

#: 条目键集（恰好）
ENTRY_KEYS: Tuple[str, ...] = ("category", "equity_selection", "timing")
#: 选股块键集（恰好）
EQUITY_KEYS: Tuple[str, ...] = ("winsorize", "size_neutralize", "industry_neutralize")
WINSORIZE_KEYS: Tuple[str, ...] = ("enabled", "k")
SIZE_NEUTRALIZE_KEYS: Tuple[str, ...] = ("enabled", "min_n")
INDUSTRY_NEUTRALIZE_KEYS: Tuple[str, ...] = ("enabled", "min_group")
#: 择时块键集（恰好）
TIMING_KEYS: Tuple[str, ...] = ("category", "params", "preprocess")
TIMING_PREPROCESS_KEYS: Tuple[str, ...] = ("norm", "winsorize")
NORM_KEYS: Tuple[str, ...] = ("enabled", "window", "min_periods")


@dataclass(frozen=True)
class Entry:
    """一条因子登记（已解析、已校验）。"""

    fid: str
    category: str
    equity_selection: Optional[Mapping[str, Any]]
    timing: Optional[Mapping[str, Any]]
    path: str
    #: 新声明（`.py` 来源才有值；迁移期 `.yaml` 来源为 None）
    decl: Optional[_FactorDecl] = None

    @property
    def is_dual(self) -> bool:
        """两侧都可跑（公式必须已下沉中立层）。"""
        return self.equity_selection is not None and self.timing is not None

    @property
    def lookback_days(self) -> int:
        """预热交易日（只有新声明能给；`.yaml` 来源一律 0，调用方应改用 `panel_plan`）。"""
        return int(self.decl.lookback_days) if self.decl is not None else 0

    def describe(self) -> str:
        sides = " + ".join(side for side, block in
                           (("equity_selection", self.equity_selection), ("timing", self.timing))
                           if block is not None)
        return f"{self.fid}［{self.category}］{sides}"


# --------------------------------------------------------------------------- #
# 一、小工具
# --------------------------------------------------------------------------- #
def _fail(path: str, message: str) -> None:
    raise SystemExit(f"[factor_library] {path}：{message}")


def _exact_keys(block: Any, keys: Tuple[str, ...], *, path: str, where: str) -> Mapping[str, Any]:
    if not isinstance(block, Mapping):
        _fail(path, f"{where} 必须是映射（键集恰好 {list(keys)}），得到 {type(block).__name__}")
    lack = [key for key in keys if key not in block]
    extra = [key for key in block if key not in keys]
    if lack or extra:
        _fail(path, f"{where} 键集必须恰好 {list(keys)}（缺 {lack} / 多 {extra}）")
    return block


def _flag(value: Any, *, path: str, where: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, f"{where} 必须是布尔 true/false，得到 {value!r}")
    return value


def _number(value: Any, *, path: str, where: str, minimum: float,
            integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, f"{where} 必须是数字，得到 {value!r}")
    if integer and int(value) != value:
        _fail(path, f"{where} 必须是整数，得到 {value!r}")
    number = int(value) if integer else float(value)
    if number < minimum:
        _fail(path, f"{where} 不能小于 {minimum:g}，得到 {value!r}")
    return number


def _resolve_equity(block: Mapping[str, Any], *, path: str) -> Dict[str, Any]:
    _exact_keys(block, EQUITY_KEYS, path=path, where="equity_selection")
    wins = _exact_keys(block["winsorize"], WINSORIZE_KEYS, path=path, where="equity_selection.winsorize")
    size = _exact_keys(block["size_neutralize"], SIZE_NEUTRALIZE_KEYS, path=path,
                       where="equity_selection.size_neutralize")
    ind = _exact_keys(block["industry_neutralize"], INDUSTRY_NEUTRALIZE_KEYS, path=path,
                      where="equity_selection.industry_neutralize")
    out = {
        "winsorize": {
            "enabled": _flag(wins["enabled"], path=path, where="winsorize.enabled"),
            "k": _number(wins["k"], path=path, where="winsorize.k", minimum=0.0),
        },
        "size_neutralize": {
            "enabled": _flag(size["enabled"], path=path, where="size_neutralize.enabled"),
            "min_n": int(_number(size["min_n"], path=path, where="size_neutralize.min_n",
                                 minimum=0.0, integer=True)),
        },
        "industry_neutralize": {
            "enabled": _flag(ind["enabled"], path=path, where="industry_neutralize.enabled"),
            "min_group": int(_number(ind["min_group"], path=path,
                                     where="industry_neutralize.min_group", minimum=2.0,
                                     integer=True)),
        },
    }
    if not out["industry_neutralize"]["enabled"] and out["industry_neutralize"]["min_group"] < 2:
        _fail(path, "industry_neutralize.min_group 必须 ≥ 2（单成员组去均值会把该股票抹成 0）")
    return out


def _resolve_timing(block: Mapping[str, Any], *, path: str) -> Dict[str, Any]:
    _exact_keys(block, TIMING_KEYS, path=path, where="timing")
    pre = _exact_keys(block["preprocess"], TIMING_PREPROCESS_KEYS, path=path, where="timing.preprocess")
    norm = _exact_keys(pre["norm"], NORM_KEYS, path=path, where="timing.preprocess.norm")
    wins = _exact_keys(pre["winsorize"], WINSORIZE_KEYS, path=path,
                       where="timing.preprocess.winsorize")
    min_periods = norm["min_periods"]
    if isinstance(min_periods, str):
        if min_periods != "auto":
            _fail(path, f"timing.preprocess.norm.min_periods 只接受 auto 或整数，得到 {min_periods!r}")
        min_periods_out: Any = "auto"
    else:
        min_periods_out = int(_number(min_periods, path=path,
                                      where="timing.preprocess.norm.min_periods",
                                      minimum=2.0, integer=True))
    params = block["params"]
    if not isinstance(params, Mapping):
        _fail(path, f"timing.params 必须是映射（无参数写 {{}}），得到 {type(params).__name__}")
    return {
        "category": str(block["category"]).strip(),
        "params": dict(params),
        "preprocess": {
            "norm": {
                "enabled": _flag(norm["enabled"], path=path, where="norm.enabled"),
                "window": int(_number(norm["window"], path=path, where="norm.window",
                                      minimum=2.0, integer=True)),
                "min_periods": min_periods_out,
            },
            "winsorize": {
                "enabled": _flag(wins["enabled"], path=path, where="timing.winsorize.enabled"),
                "k": _number(wins["k"], path=path, where="timing.winsorize.k", minimum=0.0),
            },
        },
    }


# --------------------------------------------------------------------------- #
# 二、装载
# --------------------------------------------------------------------------- #
def _lib_files() -> List[Tuple[str, bool, str]]:
    """`[(绝对路径, 是否 timing 子目录, 来源类型)]`，升序，便于稳定报错顺序。

    来源类型：`"py"` = 已迁移的因子声明模块；`"yaml"` = 迁移期残留的旧条目。
    `_` 开头的模块（`_decl.py` / `_ops.py`）是辅助模块，不是因子库。
    """
    root = os.path.join(_params.config_root(), LIB_DIR_REL)
    if not os.path.isdir(root):
        raise SystemExit(
            f"[factor_library] 缺配置目录 {root}\n"
            f"  修复：新建 config/{LIB_DIR_REL}/，至少 1 份子类模块（见 docs/03_策略研究/训练_配置与执行链路.md）")
    out: List[Tuple[str, bool, str]] = []
    for in_timing_dir, directory in ((False, root),
                                     (True, os.path.join(root, TIMING_SUBDIR))):
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            if not os.path.isfile(path) or name.startswith("_"):
                continue
            if name.endswith(".py"):
                out.append((path, in_timing_dir, "py"))
            elif name.endswith(".yaml"):
                out.append((path, in_timing_dir, "yaml"))
    if not out:
        raise SystemExit(f"[factor_library] {root} 下没有任何因子库模块")
    return out


def _signature() -> Tuple[Tuple[str, int, int], ...]:
    return tuple((path, os.stat(path).st_mtime_ns, os.stat(path).st_size)
                 for path, _, _ in _lib_files())


_CACHE: Dict[str, Any] = {"sig": None, "entries": None}


def _register(entries: Dict[str, Entry], *, key: str, category: str,
              equity: Optional[Dict[str, Any]], timing: Optional[Dict[str, Any]],
              rel: str, decl: Optional[_FactorDecl]) -> None:
    """登记一条因子（唯一入口：id 唯一 + 双形态必须有中立层实现）。"""
    if key in entries:
        raise SystemExit(
            f"[factor_library] {rel}::{key}：id 全局唯一，但已在 {entries[key].path} 登记过\n"
            f"  修复：迁移完成一个因子后，删掉它残留的 `.yaml` 条目（同一 id 只允许一处）")
    if equity is not None and timing is not None and not _formulas.has(key):
        _fail(f"{rel}::{key}",
              "两侧都可跑（双形态）⇒ 公式必须下沉到 "
              "common/factor_operator/factors 并在 FORMULAS 登记；"
              f"当前未登记（已登记 {_formulas.ids()}）")
    entries[key] = Entry(fid=key, category=category, equity_selection=equity,
                         timing=timing, path=rel, decl=decl)


def load(force: bool = False) -> Dict[str, Entry]:
    """全量装载（进程内按目录签名缓存；任一文件 mtime/size 变化即重读）。"""
    signature = _signature()
    if not force and _CACHE["entries"] is not None and _CACHE["sig"] == signature:
        return dict(_CACHE["entries"])
    entries: Dict[str, Entry] = {}
    for path, in_timing_dir, kind in _lib_files():
        rel = os.path.relpath(path, _params.config_root())
        stem = os.path.splitext(os.path.basename(path))[0]
        if kind == "py":
            for fid, decl_obj in _params.py_facts(rel).items():
                key = str(fid)
                if not isinstance(decl_obj, _FactorDecl):
                    _fail(f"{rel}::{key}",
                          f"FACTS 的值必须是 FactorDecl，得到 {type(decl_obj).__name__}")
                if decl_obj.id != key:
                    _fail(f"{rel}::{key}",
                          f"FACTS 的键 {key!r} 与 decl.id={decl_obj.id!r} 不一致（键必须等于 id）")
                decl_obj.validate(stem=stem, in_timing_dir=in_timing_dir,
                                  where=f"{rel}::{key}")
                _register(entries, key=key, category=decl_obj.category,
                          equity=None if decl_obj.equity is None else decl_obj.equity.to_table(),
                          timing=None if decl_obj.timing is None else decl_obj.timing.to_table(),
                          rel=rel, decl=decl_obj)
            continue
        # 迁移期：尚未迁到 `.py` 的旧 YAML 条目
        for fid, block in _params.load(rel).items():
            key = str(fid)
            _exact_keys(block, ENTRY_KEYS, path=f"{rel}::{key}", where="条目")
            category = str(block["category"]).strip()
            if category != stem:
                _fail(f"{rel}::{key}", f"category={category!r} 必须等于文件名 {stem!r}")
            equity_block = block["equity_selection"]
            timing_block = block["timing"]
            if equity_block is None and timing_block is None:
                _fail(f"{rel}::{key}", "equity_selection 与 timing 不能同时为 null（该因子两侧都跑不了）")
            if equity_block is None and not in_timing_dir:
                _fail(f"{rel}::{key}",
                      "equity_selection: null 只允许出现在 timing/ 下（市场级独属因子）")
            _register(entries, key=key, category=category,
                      equity=None if equity_block is None else _resolve_equity(
                          equity_block, path=f"{rel}::{key}"),
                      timing=None if timing_block is None else _resolve_timing(
                          timing_block, path=f"{rel}::{key}"),
                      rel=rel, decl=None)
    _CACHE["sig"] = signature
    _CACHE["entries"] = dict(entries)
    return entries


def reset_cache() -> None:
    """测试用：清掉进程内缓存。"""
    _CACHE["sig"] = None
    _CACHE["entries"] = None


def entry(fid: str) -> Entry:
    """取一条登记；未知 id 直接报错并给相近候选。"""
    entries = load()
    key = str(fid)
    found = entries.get(key)
    if found is None:
        near = [candidate for candidate in entries if candidate.startswith(key[:4])][:5]
        raise SystemExit(
            f"[factor_library] 未知因子 id {fid!r}（共 {len(entries)} 个）"
            + (f"；相近的：{near}" if near else "")
            + "\n  修复：在 config/factor_library/<子类>.yaml 里登记该因子（逐因子全显式）")
    return found


def has(fid: str) -> bool:
    return str(fid) in load()


def ids() -> List[str]:
    return sorted(load())


# --------------------------------------------------------------------------- #
# 三、面板计划（纯声明，不读盘）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PanelPlan:
    """一批因子的面板计划（由声明算出，不含任何 IO）。

    * `needs`：本批依赖的数据集并集；
    * `by_domain`：`数据域 → 因子 id 列表`（同域共用一份上下文）；
    * `warm_days`：本批最大预热天数；
    * `needs_capital` / `needs_financial`：是否要构建 capital / 财务点-in-time 面板。
    """

    needs: FrozenSet[str]
    by_domain: Mapping[str, Tuple[str, ...]]
    warm_days: int
    needs_capital: bool
    needs_financial: bool

    def domains(self) -> Tuple[str, ...]:
        """按固定顺序给出要用到的域（`core → behavior → price_volume → extended → defensive`）。"""
        return tuple(domain for domain in _panel_domain.PANEL_DOMAINS if domain in self.by_domain)


def panel_plan(fids: Sequence[str]) -> PanelPlan:
    """一批因子 → 面板计划（唯一入口；替代散落在 panel_builder 里的交集判断）。

    要求这批因子**都已迁移为 `.py` 声明**（`inputs` / `lookback_days` 是计划的输入）。
    迁移期残留的 `.yaml` 条目没有这两项，出现即硬失败并指出是哪些 id。
    """
    rows = load()
    by_domain: Dict[str, List[str]] = {}
    needs: set = set()
    warm_days = 0
    missing: List[str] = []
    unregistered: List[str] = []
    for fid in fids:
        key = str(fid)
        row = rows.get(key)
        if row is None:
            missing.append(key)
            continue
        decl = row.decl
        if decl is None:
            unregistered.append(key)
            continue
        if decl.equity is None:
            raise SystemExit(
                f"[factor_library] {key} 不可选股（equity=None），不能进选股面板计划")
        by_domain.setdefault(_panel_domain.domain_of(decl), []).append(key)
        needs.update(decl.inputs)
        warm_days = max(warm_days, int(decl.lookback_days))
    if missing:
        raise SystemExit(f"[factor_library] panel_plan 收到未登记的因子：{sorted(missing)[:8]}")
    if unregistered:
        raise SystemExit(
            f"[factor_library] 这些因子还没迁到 config/factor_library/*.py"
            f"（缺 inputs / lookback_days / source）：{sorted(unregistered)[:8]}\n"
            f"  修复：把它们的 `.yaml` 条目迁成 `.py` 声明后再调 panel_plan")
    return PanelPlan(
        needs=frozenset(needs),
        by_domain={domain: tuple(items) for domain, items in by_domain.items()},
        warm_days=int(warm_days),
        needs_capital=bool(needs & _vocab.CAPITAL_INPUT_DATASETS),
        needs_financial=bool(needs & _vocab.FINANCIAL_INPUT_DATASETS),
    )


# --------------------------------------------------------------------------- #
# 四、视图
# --------------------------------------------------------------------------- #
def equity_view() -> Dict[str, Dict[str, Any]]:
    """`fid → equity_selection 口径`（只含可用于选股的因子）。"""
    return {fid: row.equity_selection for fid, row in load().items()
            if row.equity_selection is not None}


def timing_view() -> Dict[str, Dict[str, Any]]:
    """`fid → timing 口径`（含根目录双形态 + timing/ 独属）。"""
    return {fid: row.timing for fid, row in load().items() if row.timing is not None}


def equity_ids() -> List[str]:
    return sorted(equity_view())


def timing_ids() -> List[str]:
    return sorted(timing_view())


def dual_ids() -> List[str]:
    return sorted(fid for fid, row in load().items() if row.is_dual)


def timing_only_ids() -> List[str]:
    return sorted(fid for fid, row in load().items()
                  if row.timing is not None and row.equity_selection is None)


def preprocess_snapshot() -> Dict[str, Dict[str, Any]]:
    """选股侧逐因子口径快照（进预处理磁盘缓存的 base 签名）。"""
    return equity_view()


def needs_size() -> bool:
    """整表是否有任因子开市值中性（决定要不要装配 lnmv 面板）。"""
    return any(block["size_neutralize"]["enabled"] for block in equity_view().values())


def needs_industry() -> bool:
    """整表是否有任因子开行业中性（决定要不要装配行业码面板）。"""
    return any(block["industry_neutralize"]["enabled"] for block in equity_view().values())


def describe() -> str:
    """一行可读摘要（启动日志用）。"""
    rows = load()
    equity = sum(1 for row in rows.values() if row.equity_selection is not None)
    timing = sum(1 for row in rows.values() if row.timing is not None)
    dual = sum(1 for row in rows.values() if row.is_dual)
    n_size = sum(1 for row in rows.values()
                 if row.equity_selection and row.equity_selection["size_neutralize"]["enabled"])
    n_ind = sum(1 for row in rows.values()
                if row.equity_selection and row.equity_selection["industry_neutralize"]["enabled"])
    return (f"因子库：{len(rows)} 条（选股 {equity} / 择时 {timing} / 双形态 {dual}）"
            f" · 市值中性开 {n_size} · 行业中性开 {n_ind}")


__all__ = ["ENTRY_KEYS", "EQUITY_KEYS", "Entry", "PanelPlan", "TIMING_KEYS", "describe",
           "dual_ids", "entry", "equity_ids", "equity_view", "has", "ids", "load",
           "needs_industry", "needs_size", "panel_plan", "preprocess_snapshot",
           "reset_cache", "timing_ids", "timing_only_ids", "timing_view"]
