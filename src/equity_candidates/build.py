# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/build.py

equity_candidates.build：候选池的**唯一构建入口**（策略无关）。

## 分工

| 层 | 负责 |
|---|---|
| 本模块 | 声明 → 调用 → 包装：把 `CandidatesSpec` 交给 `equity_candidates.resolve.resolve_pool`，再把逐日名单包成 `CandidatePool`，并算出「市值口径」的元信息（字段名 / 取值日 / 是否含前视 / 是否快照退化） |
| `equity_candidates.resolve` | 逐日数值实现（板块池并集、上市退市、ST、次新、`filters` 掩码、`topk` 排序），唯一一份口径 |

**数值实现已在本包**（2026-11-11 从 `src/equity_candidates/` 迁入）：ST/次新的交易日口径、`t-1` 取值、
`filters` 宽表切片全在 `equity_candidates/resolve.py`，`benchmark/custom/pool_rules.py` 的基准指数也复用它——
全仓只有这一份口径。`src/data/` 只负责下载 / 存储位置 / 新鲜度与一致性，不再持有池口径，
也不再 import 本包。

## 时点（关键）

- `cn`：板块池是**逐日宽表**，池每天按 **t-1** 市值/条件重算 → **无前视**。
- `us` / `hk`：板块池是**单行快照**（当前只有 `20261109` 一天）→ 逐日语义退化成
  「每天同一份名单」，`meta["snapshot_degraded"]=True`，且当快照日晚于 `start` 时
  `meta["mv_lookahead"]=True`（用未来市值选了历史池，报告必须标注）。
"""
from __future__ import annotations
from equity_candidates.parse.filters import filters_for_yaml

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import pandas as pd

from . import resolve as pools

from .pool_types import CandidatePool
from .pool_spec import PoolSpec
from data.contract.board import market_of_boards
from equity_candidates.parse.candidate_fields import CandidatesSpec, describe, parse_spec


def _meta_of(spec: Any, by_day: Mapping[str, Tuple[str, ...]],
             n_codes: int, market: str = "") -> Dict[str, Any]:
    """池口径元信息（日志 / `metrics.json` / HTML 报告共用同一份，避免各写一遍）。

    `spec` 可以是 `CandidatesSpec`（原始块解析结果）或 `PoolSpec`（冻结口径，**无 `market` 字段**，
    由调用方按板块反查后作为 `market=` 传入）。
    """
    market = str(market or getattr(spec, "market", "") or "")
    days = sorted(str(day_text) for day_text in by_day)
    mv_date = days[-1] if days else ""
    # 美股 2026-11-12 起有逐日市值面板（`meta/us_mv_panel`：SEC 股本按公告日 × 不复权收盘），
    # 与 A 股同一口径；只有面板缺失时才退回「单行清单快照」（那时才算 snapshot_degraded）。
    panel_multi = False
    if market == "us":
        try:
            from . import resolve as _rp
            _panel = _rp.us_mv_panel()
            panel_multi = _panel is not None and len(_panel.index) > 1
        except Exception:                                        # noqa: BLE001 读不到就按快照判定
            panel_multi = False
    snapshot_degraded = market != "cn" and not panel_multi
    # 逐日 t-1 永远「用上一交易日及之前」的数据 → 无前视；
    # 只有快照退化市场可能拿「比回测起点更晚」的市值选历史池。
    mv_lookahead = bool(snapshot_degraded and mv_date and mv_date > spec.start)
    return {
        "market": market,
        "boards": list(spec.boards),
        "topk": spec.topk,
        "filters": filters_for_yaml(spec.filters),
        "exclude_st": bool(spec.exclude_st),
        "exclude_new_days": spec.exclude_new_days,
        # 次新的时间单位随市场的数据形态：cn 有交易日历 → 交易日；us/hk 只有清单里的 list_date
        # （没有逐日「上市日序列」）→ 自然日。与市值面板无关（2026-11-12 起美股市值已逐日）
        "new_days_basis": ("trade_day" if market == "cn" else "natural_day"),
        "start": spec.start,
        "end": spec.end,
        "label": spec.label,
        "n_codes": int(n_codes),
        "n_days": len(days),
        # 市值口径三件套：字段 / 取值日 / 是否前视
        "mv_field": "total_mv",
        "mv_date": mv_date,
        "mv_lookahead": mv_lookahead,
        "snapshot_degraded": snapshot_degraded,
        # 市值面板来源（美股逐日面板 / A 股估值宽表 / 港美快照）；报告据此写口径
        "mv_source": ("us_mv_panel（SEC 股本按公告日 × 不复权收盘；derived 兜底见 meta/us_mv_panel_report）"
                      if panel_multi else ("board_pools 单行清单快照" if snapshot_degraded
                                           else "宽表 mv_total_mv（逐日）")),
    }


def _as_pool_spec(spec: Any, *, where: str = "stock_candidates",
                  default_start: str = "20070104") -> Any:
    """任意入参 → `CandidatesSpec` / `PoolSpec`（**已解析的视图不再二次解析**）。

    为什么需要它（2026-11-15 实测缺陷）：线上链路把池定义以 `resolve.spec_dict()` 的
    **解析后视图**（全局板块名 + 落盘单位 `filters` + 内部恒定 `point_in_time`）传下来，
    旧实现把它当 YAML 原块再喂给 `parse_spec` → 在 `SPEC_KEYS` 校验处炸
    「含未知字段 ['point_in_time']」。视图与 YAML 是两层，不能往返解析。

    判据：`point_in_time` 只存在于**解析后视图**（YAML 字段 2026-10-28 已删除、内部恒 `t-1`）。
    """
    if isinstance(spec, (CandidatesSpec, PoolSpec)):
        return spec
    if isinstance(spec, Mapping) and "point_in_time" in spec:
        from . import resolve as pools

        return PoolSpec(**pools.spec_dict(spec))
    return parse_spec(spec, where=where, default_start=default_start)


def build_pool(spec: Any, *, trade_days: Optional[Sequence[str]] = None,
               days: Optional[Iterable[str]] = None,
               stock_list: Optional[Mapping] = None,
               st_flags: Optional[Mapping] = None,
               verbose: bool = True,
               where: str = "stock_candidates",
               default_start: str = "20070104") -> CandidatePool:
    """构建候选池：`CandidatesSpec`（或原始 dict）→ `CandidatePool`。

    参数
      `spec`         `CandidatesSpec`，或一份 YAML 的 `stock_candidates` 映射（会先走 `parse_spec`）
      `trade_days`   A 股交易日历（缺省读 `meta/trade_cal`）
      `days`         只解析指定交易日（推理侧单日选股用；`t-1` 会额外带上前一交易日）
      `stock_list` / `st_flags`  注入用（缺省读盘，测试可传假数据）
      `verbose`      是否打印池摘要（默认打印一次，便于回看「这次用的什么池」）

    ⚠️ 不做任何静默降级：板块池缺失/为空、`filters` 宽表读不到、`topk` 非法，一律 `SystemExit`。
    """
    spec = _as_pool_spec(spec, where=where, default_start=default_start)
    if isinstance(spec, PoolSpec):
        # 冻结口径（配置层缓存的就是它）：**不二次解析**；`PoolSpec` 没有 `market` 字段，
        # 由全局板块名反查（一个池只属于一个市场）
        market = market_of_boards(tuple(spec.boards))
    else:
        market = str(spec.market)

    raw = pools.resolve_pool(spec, trade_days=trade_days, stock_list=stock_list,
                             st_flags=st_flags, days=days)
    by_day: Dict[str, Tuple[str, ...]] = {
        str(day_text): tuple(str(code_text) for code_text in codes) for day_text, codes in (raw or {}).items()}
    codes = tuple(sorted({code_text for codes in by_day.values() for code_text in codes}))
    meta = _meta_of(spec, by_day, len(codes), market=market)

    if verbose:
        print(f"[equity-candidates] 池 {market}｜{describe(spec)}｜"
              f"{meta['n_days']} 个交易日、并集 {len(codes)} 只", flush=True)
        if meta["snapshot_degraded"]:
            print(f"[equity-candidates] ⚠️ {market} 板块池是单行快照（{meta['mv_date']}）："
                  f"逐日口径退化为「每天同一份名单」"
                  + ("；快照日晚于回测起点 → **含市值前视**，结论须标注"
                     if meta["mv_lookahead"] else ""), flush=True)
    return CandidatePool(market=market, codes=codes, by_day=by_day, meta=meta)


def snapshot_mv(spec: Any, *, verbose: bool = False) -> Any:
    """`{ts_code: 总市值}` —— 板块池**最新一天**（us/hk 即快照日）的市值。

    只用于「辅助排序」（如 `screen.rank.by=mid_cap` 的市值甜蜜区）与报告展示，
    **不参与成员判定**（成员由 `build_pool` 逐日算出）。缺市值/非正值的票不出现。
    """
    from . import resolve as pools

    spec = _as_pool_spec(spec, where="stock_candidates")
    out = {}
    for b in spec.boards:
        try:
            panel = pools.load_base(b)
        except SystemExit:
            if verbose:
                print(f"[equity-candidates] ⚠️ 板块 {b} 无池文件，snapshot_mv 跳过", flush=True)
            continue
        if panel.empty:
            continue
        row = panel.astype("float64").ffill().iloc[-1]
        for code, mv in row.items():
            if pd.notna(mv) and float(mv) > 0:
                out[str(code)] = max(out.get(str(code), 0.0), float(mv))
    return out


__all__ = ["build_pool", "snapshot_mv"]
