# -*- coding: utf-8 -*-
"""📌 文档同步点: docs/01_运维/训练运行_建池与因子面板.md @ DOC-ANCHOR: equity_candidates/fetch/codes.py

**按市场取「该抓哪些股票」的唯一口径**（2026-11-07 新增）。

## 存在的理由

抓数范围在过去有三份互不一致的实现，各写各的：

  · `fetch_data.kline_universe()`：`union_codes` ∪ 线上策略并集（∪ `universe_cn` 兜底）；
  · `fetch_fundamental`：只读**静态**的 `meta/union_codes`（历史指数池并集）；
  · `fetch_capital_flow`：同样只读 `union_codes`。

后果（2026-11-07 实测）：`data/fundamental/ashare_finance/` 只覆盖 97.6% 的活跃股——
**112 只当日有 K 线的股票压根没有财务文件**，直接让 `f_f_score` / `f_roe` 这类
「9 项全齐才出分」的质量因子在池内缺失 11.7%。这不是数据源的问题，是清单没覆盖。

`union_codes` 是**历史池并集**（`scripts/fetch.py build` 才重写），新股上市后不会自动进清单；
因此凡是「按股票抓、且每只成本不低」的采集任务，都必须用本模块的并集口径：
**基准池并集 ∪ 线上策略实际用到的股票 ∪ 全市场名单**（后者只在并集为空时兜底）。

## 依赖方向

本模块属 `equity_candidates`（股票集合层，2026-11-11 从 `src/equity_candidates/` 迁入），
**不得 module 级 import 任何策略包**——线上策略代码并集通过**函数内延迟 import**
`equity_selection.multifactor.predict.registry` 取得，失败时打印原因并降级（不静默）。

**`data/` 不再 import 本模块**（用户 2026-11-11 决议：严格隔离）：抓数名单由编排层
`equity_candidates/fetch/ingest.py` 算好后，以 `codes=` 参数传给各采数脚本；采数脚本缺省时
只按「数据层自身上界 = `union_codes ∪ universe_cn`」兜底并打印口径（宁多抓不漏数）。

## 2026-11-13：`fetch_codes` 改为「不再隐式回退全市场」

判定顺序（详见函数 docstring）：给了名单就只归一 → 名单为空但有声明板块 → **按板块成员**
（`board_members`，不越板块）→ 线上（`online=True`）为空 → **硬失败** → 手工入口要全市场
必须显式 `allow_universe=True`。这样「策略说抓主板+创业板」不会被 universe 悄悄扩成
「主板+创业板+科创+北交」，`ret_panel` / 因子面板的列轴也才能与写入范围对齐。
"""
from __future__ import annotations

import os
from typing import Iterable, List, Optional, Set, Tuple

from data.store import paths as config
from common.util.io import load_json

#: 市场 -> ts_code 后缀（A 股 6 位数字 + 交易所后缀；港美由各自清单定义，不在此判断）
_CN_SUFFIX = (".SH", ".SZ", ".BJ")


def is_cn(code: str) -> bool:
    """A 股 ts_code 判定（后缀口径；港美代码不带这三个后缀）。"""
    return str(code).strip().upper().endswith(_CN_SUFFIX)


def live_codes(verbose: bool = True) -> Set[str]:
    """线上策略实际用到的股票并集（`predict/` 登记的策略 × 各自板块池）。

    延迟 import 策略包：`data → equity_selection.multifactor` 是**禁止**的模块级依赖，
    但「线上要抓哪些票」这项事实天然由策略侧定义，只能函数内取。
    """
    try:
        from equity_selection.multifactor.predict import registry as live_registry
        paths = live_registry.discover()
        if not paths:
            return set()
    except (Exception, SystemExit) as e:    # noqa: BLE001
        if verbose:
            print(f"[codes] ⚠️ predict/ 策略发现失败（{type(e).__name__}: {str(e)[:160]}）——"
                  f"降级为基准池并集", flush=True)
        return set()

    # **逐份策略取并集**，坏一份不拖垮全部（2026-11-07）：`registry.codes()` 在遇到
    # 旧口径板块名（裸 `main`/`gem`，来自 pack 前的 predict.yaml）时走的是
    # `board.normalize_boards_in` 的 `SystemExit`。一份过期快照不该让所有策略的
    # 抓数范围一起消失，更不能静默——坏的那份点名告警。
    good: Set[str] = set()
    bad = []
    for path_item in paths:
        try:
            good |= {str(stock_code) for stock_code in live_registry.codes([path_item])}
        except (Exception, SystemExit) as e:   # noqa: BLE001
            bad.append((os.path.basename(os.path.dirname(path_item)), str(e).split("\n")[0][:120]))
    if bad and verbose:
        print(f"[codes] ⚠️ 以下线上策略快照的 pool 口径不可解析，已跳过（抓数范围会少这几只对应池）："
              + "；".join(f"{n}（{why}）" for n, why in bad), flush=True)
    return good


def union_codes() -> Set[str]:
    """基准池并集（`meta/union_codes.parquet`，由 `scripts/fetch.py build` 重写）。"""
    return {str(stock_code) for stock_code in (load_json(config.UNION_CODES, []) or [])}


def board_codes(market: str = "cn", boards: Any = None) -> Set[str]:
    """声明板块的成员并集（`meta/board_pools/<board>.parquet` 的列）；缺失返回空集。"""
    try:
        from .. import resolve as pools_mod

        return set(pools_mod.board_union_codes(market, boards))
    except SystemExit:
        return set()


def active_codes(market: str = "cn", *, boards: Any = None,
                 verbose: bool = True) -> List[str]:
    """该市场**应当采集**的 ts_code 并集（排序返回）。

    `boards` 给定时并上这些板块的成员并集（覆盖「面板列轴」；2026-11-15 起不再有
    全市场名单，`universe_codes` 已删除）。
    """
    codes: Set[str] = union_codes()
    live = live_codes(verbose=verbose)
    if live:
        codes |= live
    if boards or not codes:
        codes |= board_codes(market, boards)
    if market == "cn":
        codes = {stock_code for stock_code in codes if is_cn(stock_code)}
    if verbose:
        src = ["基准池并集"]
        if live:
            src.append("线上策略缓存")
        if boards:
            src.append(f"板块 {'∪'.join(boards)} 成员")
        print(f"[codes] {market} 数据上界 {len(codes)} 只（{' ∪ '.join(src)}）"
              f"——这是**兜底/手工全量**口径，不是线上抓数名单（线上按票名单见"
              f"`predict.registry.pool_codes`，写入范围见池 boards）", flush=True)
    return sorted(codes)


def filter_market(codes: Iterable[str], market: str = "cn") -> List[str]:
    """把任意代码集合按市场过滤（`cn` 用后缀判定，其它市场原样返回）。"""
    if market != "cn":
        return sorted({str(stock_code) for stock_code in codes if str(stock_code).strip()})
    return sorted({str(stock_code) for stock_code in codes if is_cn(stock_code)})


def board_members(boards: Iterable[str], *, verbose: bool = True) -> List[str]:
    """**按声明的板块**取成员（票名单为空时的兜底口径，2026-11-13）。

    为什么不是「全市场」：策略 `stock_candidates.boards: [main, gem]` 就是抓数范围的
    上界（`kline` / `mv` 写盘也按同一组板块裁列）。票名单为空时若回退全市场，
    「抓数跟着策略走」当场失效，且这种回退在日志里只体现为一行数量差，事后极难发现。

    实现：读基础板块池的列并集（`data/meta/board_pools/<board>.parquet`），池缺失时
    返回空（由调用方决定报错或显式全市场兜底）。**不做跨板块扩写**。
    """
    out: set = set()
    used: List[str] = []
    for b in boards or ():
        try:
            from .. import resolve as pools_mod

            cols = [str(stock_code) for stock_code in pools_mod.load_base(str(b)).columns]
        except (SystemExit, Exception):                 # noqa: BLE001 池缺失不静默扩范围
            continue
        if cols:
            out.update(cols)
            used.append(f"{b} {len(cols)}")
    if verbose:
        if out:
            print(f"[codes] 未收到按票名单 → 按声明板块成员兜底：{'；'.join(used)} → "
                  f"{len(out)} 只（不回退全市场）", flush=True)
        else:
            print("[codes] ⚠️ 未收到按票名单，且声明板块的板块池读不到成员"
                  "（先跑 `python scripts/fetch.py build --config <策略配置>`）", flush=True)
    return sorted(out)


def fetch_codes(markets: Optional[Iterable[str]] = None,
                codes: Optional[Iterable[str]] = None, *,
                boards: Optional[Iterable[str]] = None,
                online: bool = False,
                allow_universe: bool = False,
                verbose: bool = True) -> Tuple[str, ...]:
    """本次**按票抓数名单**（通用口径，2026-11-13 重写）。

    判定顺序（**不再隐式回退全市场**）：

    1. `codes` 非空 → 只做归一（去空白 / 大写 / 去重）。名单由策略声明派生
       （`pool_codes`：候选池历史并集 ∪ 当日成员），调用方给什么就是什么；
    2. `codes` 为空且声明了 `boards` → `board_members(boards)`（**声明范围的上界**）；
    3. `codes` 为空且 `online=True` → 硬失败：线上不允许「说不清抓什么票」；
    4. `codes` 为空、无 `boards`、`allow_universe=True`（手工全量入口）→
       `active_codes(boards=None)`（基准池并集 ∪ 线上策略 ∪ 已建成板块池成员）并打印口径；
    5. 其余 → `active_codes()`；仍为空则硬失败（2026-11-15：没有全市场名单可兜底了）。

    参数 `markets` 只用于兜底时判定市场（`cn` / `hk` / `us`）。
    """
    out = {str(stock_code).strip().upper() for stock_code in (codes or ()) if str(stock_code).strip()}
    mkts = {str(market_name).strip().lower() for market_name in (markets or ())}
    if out:
        return tuple(sorted(out))

    if boards:
        got = board_members(boards, verbose=verbose)
        if got:
            return tuple(got)
        if online:
            raise SystemExit(
                "[codes] 线上抓数名单为空，且声明板块的板块池读不到成员（不允许回退全市场）。\n"
                f"  boards = {list(boards)}\n"
                "  修复：python scripts/fetch.py build --config <策略配置>（或先补板块池）")

    if online:
        raise SystemExit(
            "[codes] 线上抓数名单为空（策略未声明 codes，也没有可兜底的 boards）。\n"
            "  线上不允许隐式回退全市场：请在策略的 fetch_request 里声明候选池（boards 或 codes）。")

    if allow_universe and (not mkts or "cn" in mkts):
        if verbose:
            print("[codes] 手工全量入口：按「基准池 ∪ 线上策略 ∪ 已建成板块池」兜底（显式开关）",
                  flush=True)
        return tuple(sorted(active_codes("cn", boards=None, verbose=verbose)))

    base = set()
    for market_name in (mkts or {"cn"}):
        base |= set(active_codes(market_name, boards=None, verbose=verbose))
    if base:
        return tuple(sorted(base))
    raise SystemExit(
        "[codes] 抓数名单为空且无可用兜底（全市场名单已于 2026-11-15 下线）。\n"
        "  修法：在策略 fetch_request 里声明 boards，或先建基础板块池：\n"
        "    python scripts/fetch.py build --boards cn_main,cn_gem --config <策略配置>")
