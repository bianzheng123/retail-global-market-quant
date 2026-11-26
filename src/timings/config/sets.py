# -*- coding: utf-8 -*-
"""timings.config.sets：**择时因子库 = 统一因子库的择时视图**（2026-11-19 重写）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: timings/config/sets.py

## 真身在哪

`config/factor_library/**`（`timing != null` 的条目）。装载与键集校验在
`common.factor_operator.dual_form.catalog`；本模块只做三件事：

1. 把 catalog 的择时视图与 `FACTOR_REGISTRY` 对齐（双向覆盖、参数键集恰好相等）；
2. 派生两个**机械口径**的具名集合：
   * `all`   = 全部已登记的择时因子（= `FACTOR_REGISTRY` ∩ catalog）
   * `ohlcv` = `needs ⊆ PRICE_NEEDS` 的子集；
3. 给候选展开提供 `{factor, factor_params}`，并暴露逐因子的
   `params_of` / `norm_window_of` / `preprocess_of`。

## 为什么不再有 `config/timings/sets.yaml`

2026-11-19 用户决议：择时因子与选股因子进同一个因子库、同名同 id、逐因子全显式。
参数（`params`）与分位窗口（`norm_window`）现在写在每个因子的 `timing` 块里，
`sets.yaml` 整份删除，**不做兼容读取**。
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

from common.factor_operator.dual_form import catalog as lib
from timings.factors import FACTOR_REGISTRY, PRICE_NEEDS, check_params

#: 缺省分位窗口（仅用于报告/日志的缺省回显；真身是每个因子 `timing.preprocess.norm.window`）
DEFAULT_NORM_WINDOW: int = 252

#: **机械口径库**：成员不手写，直接从 catalog 择时视图 ∩ 注册表派生
DERIVED_SETS: Tuple[str, ...] = ("all", "ohlcv")

_SET_NOTES: Dict[str, str] = {
    "all": "全部已登记的择时因子（catalog::timing_view ∩ FACTOR_REGISTRY）",
    "ohlcv": "只依赖量价 6 列（needs ⊆ PRICE_NEEDS）的择时因子",
}


class TimingSet(NamedTuple):
    """一个具名因子库（择时视图的一行）。"""

    name: str
    note: str
    members: Tuple[Dict, ...]
    norm_window: int

    @property
    def factors(self) -> Tuple[str, ...]:
        return tuple(member_item["factor"] for member_item in self.members)


_SETS: Optional[Dict[str, TimingSet]] = None


def _err(msg: str) -> SystemExit:
    return SystemExit(
        f"[timings.sets] {msg}\n"
        f"  真身：config/factor_library/**（每个因子的 timing 块）；"
        f"集合由 catalog 择时视图机械派生，不接受手写成员")


def params_of(fid: str) -> Dict[str, Any]:
    """该择时因子的参数（键集必须与 `@register(params=...)` 恰好相等）。"""
    timing = lib.entry(fid).timing
    if timing is None:
        raise _err(f"因子 {fid!r} 在因子库里没有 timing 块（不可用于择时）")
    return dict(timing["params"])


def norm_window_of(fid: str) -> int:
    """该择时因子的滚动分位窗口（`timing.preprocess.norm.window`）。"""
    timing = lib.entry(fid).timing
    if timing is None:
        raise _err(f"因子 {fid!r} 在因子库里没有 timing 块（不可用于择时）")
    return int(timing["preprocess"]["norm"]["window"])


def preprocess_of(fid: str) -> Dict[str, Any]:
    """该择时因子的预处理口径 `{norm, winsorize}`（`timings/s2_preprocess/normalize.apply_preprocess` 消费）。"""
    timing = lib.entry(fid).timing
    if timing is None:
        raise _err(f"因子 {fid!r} 在因子库里没有 timing 块（不可用于择时）")
    return dict(timing["preprocess"])


def _derive_members(name: str) -> List[Dict]:
    """按定义从 catalog ∩ 注册表派生成员（保注册表插入序，日志/报告可比）。"""
    ids = [fid for fid in FACTOR_REGISTRY if lib.has(fid) and lib.entry(fid).timing is not None]
    if name == "ohlcv":
        ids = [fid for fid in ids if set(FACTOR_REGISTRY[fid].needs) <= set(PRICE_NEEDS)]
    out: List[Dict] = []
    for fid in ids:
        out.append({"factor": fid, "factor_params": params_of(fid)})
    return out


def load_sets() -> Dict[str, TimingSet]:
    """装载两个机械口径库（进程内缓存）。"""
    global _SETS
    if _SETS is not None:
        return _SETS
    out: Dict[str, TimingSet] = {}
    for name in DERIVED_SETS:
        members = _derive_members(name)
        out[name] = TimingSet(name=name, note=_SET_NOTES[name],
                             members=tuple(members), norm_window=DEFAULT_NORM_WINDOW)
    _SETS = out
    return out


def reset_cache() -> None:
    """测试用：清掉进程内缓存（配置改动后重载）。"""
    global _SETS
    _SETS = None


def set_names() -> Tuple[str, ...]:
    return tuple(sorted(load_sets()))


def get_set(name: str) -> TimingSet:
    key = str(name or "").strip().lower()
    sets = load_sets()
    if key not in sets:
        raise _err(f"未知因子库 {name!r}；可用：{list(set_names())}。"
                   f"要自定义因子清单请写内联 `candidates`（不再支持手写具名库）")
    return sets[key]


def is_set_token(token: Any) -> bool:
    """是否形如 `set:<库名>`（前缀大小写不敏感、`set:` 后必须非空）。"""
    head, sep, token_value = str(token or "").strip().partition(":")
    return bool(sep) and head.strip().lower() == "set" and bool(token_value.strip())


def expand_token(token: Any, *, where: str = "candidates") -> List[Dict]:
    """`set:<库名>` → 成员字典列表（每项 `{factor, factor_params}`，参数逐条校验）。"""
    _, _, name = str(token or "").strip().partition(":")
    ts = get_set(name)
    out: List[Dict] = []
    for member_item in ts.members:
        fid = member_item["factor"]
        spec = FACTOR_REGISTRY.get(fid)
        if spec is None:
            raise _err(f"{where}: 库 {ts.name} 的成员 {fid!r} 不在因子注册表（改名或已下线？）")
        check_params(spec, member_item["factor_params"])
        out.append({"factor": fid, "factor_params": dict(member_item["factor_params"])})
    return out


def validate_sets() -> List[str]:
    """静态自检（供 `scripts/check_factor_library.py` / smoke 复用）；空列表 = 全绿。

    检查项：
      a) 注册表 ⇄ 因子库择时视图双向覆盖（漏登记 = 不可用于择时，多登记 = 孤儿）；
      b) 每个因子的 `params` 键集与 `@register(params=...)` 恰好相等；
      c) `all` / `ohlcv` 的成员与机械口径一致（ohlcv = needs ⊆ PRICE_NEEDS）；
      d) `norm.window >= 2`、`winsorize.k >= 0` 由 catalog 装载期保证，此处只查一致性。
    """
    problems: List[str] = []
    try:
        sets = load_sets()
    except SystemExit as exc:
        return [str(exc)]

    timing_ids = set(lib.timing_ids())
    registry_ids = set(FACTOR_REGISTRY)
    missing = sorted(registry_ids - timing_ids)
    extra = sorted(timing_ids - registry_ids)
    if missing:
        problems.append(f"因子库漏登记这些择时因子（timing 块缺失）：{missing[:8]}"
                        f"（共 {len(missing)} 个）")
    if extra:
        problems.append(f"因子库登记了注册表里不存在的择时因子：{extra[:8]}")

    for fid in sorted(registry_ids & timing_ids):
        try:
            check_params(FACTOR_REGISTRY[fid], params_of(fid))
        except SystemExit as exc:
            problems.append(f"{fid}: 参数不符：{exc}")
        norm = int(lib.entry(fid).timing["preprocess"]["norm"]["window"])
        if norm < 2:
            problems.append(f"{fid}: norm.window={norm} 必须 ≥ 2")

    all_set = sets.get("all")
    if all_set is None:
        problems.append("缺 `all` 库")
    else:
        gap = sorted(timing_ids - set(all_set.factors))
        over = sorted(set(all_set.factors) - timing_ids)
        if gap:
            problems.append(f"库 all 漏了 {gap[:8]}（共 {len(gap)} 个）")
        if over:
            problems.append(f"库 all 多了 {over[:8]}")

    price_set = sets.get("ohlcv")
    expected_price = {fid for fid in (registry_ids & timing_ids)
                      if set(FACTOR_REGISTRY[fid].needs) <= set(PRICE_NEEDS)}
    if price_set is None:
        problems.append("缺 `ohlcv` 库")
    else:
        got = set(price_set.factors)
        if expected_price - got:
            problems.append(f"库 ohlcv 漏了 {sorted(expected_price - got)[:8]}")
        if got - expected_price:
            problems.append(f"库 ohlcv 多了不满足 needs ⊆ PRICE_NEEDS 的因子：{sorted(got - expected_price)[:8]}")
    return problems


def describe_set(name: str) -> str:
    """一行摘要（日志/报告用）：库名 / 因子数 / 覆盖类别 / 分位窗口真身。"""
    ts = get_set(name)
    cats = sorted({FACTOR_REGISTRY[member_item["factor"]].category
                   for member_item in ts.members if member_item["factor"] in FACTOR_REGISTRY})
    windows = sorted({norm_window_of(member_item["factor"]) for member_item in ts.members})
    return (f"set:{ts.name}｜因子 {len(ts.members)} 个｜覆盖 {len(cats)} 类 {cats}"
            f"｜分位窗口 {windows}（逐因子，真身 config/factor_library）")


__all__ = [
    "DEFAULT_NORM_WINDOW", "DERIVED_SETS", "TimingSet", "describe_set", "expand_token",
    "get_set", "is_set_token", "load_sets", "norm_window_of", "params_of", "preprocess_of",
    "reset_cache", "set_names", "validate_sets",
]
