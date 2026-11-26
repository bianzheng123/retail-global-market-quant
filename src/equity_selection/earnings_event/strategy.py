# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/earnings_event/strategy.py

strategy：**美股财报事件线的策略实现（唯一一份）**——回测与线上共用同一次「跑当日决策」。

## 本线的决策在哪

不在适配层，而在 `equity_selection.earnings_event.daily.run_daily()`：它按事件表推进状态机
（买 / 加仓档 / 减 / 卖），把结果写 `advice.json`。因此 `inference()` = **调一次 `run_daily`
并读回它自己的产物**；回测入口（`event_run.backtest()`）与线上入口（`src/inference` 第 3 步）
走的是同一个函数，不存在「线上重新实现一遍选股」。

## 口径（2026-11-20 统一后）

| 字段 | 口径 |
|---|---|
| `holdings[日][i][1]` | **持仓内相对权重**（Σ≈1）= `picks[i].weight / Σweight` |
| `stock_weight` | 该期**股票总仓位** = `Σ picks.weight`（>1 = 融资，本线上限 `pyramid.max_gross` = 1.5x） |

上游 `advice.json` 的 `picks[*].weight` 本来就是**占总资产**，所以这里做一次拆分：
相对权重给 `holdings`、总仓位给 `stock_weight`；桥再乘回去，与改造前逐位相同。

## 候选域守卫（2026-11-13 口径，2026-11-20 从适配层搬进来）

线上建议必须落在**该建议信号日**的候选成员内：`picks ⊆ members(advice_asof) ∪ 上一期 picks`。
候选域取 `predict.yaml::stock_candidates` 的**信号日当日成员**（逐日 PIT，条件取 t-1）；
结转豁免的证据来自同目录 `advice_history.jsonl` 里 `asof` 之前最近一期。越界即 `SystemExit`
（编排层转 failed），**不做静默剔除**——静默剔除会让「口径被破坏」看不见。

## 线上接口（模块级，`src/inference` 按约定加载）

`src/inference/registry.py` 约定：`method` → `equity_selection.<包>/strategy.py`，
并要求模块暴露 `STRATEGY` / `fetch_request` / `predict`（可选 `prepare` / `post_check` /
`stale_hint`）。本模块即满足该契约，**因此不再有 per-line 的 `inference_api.py`**。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

from common.error.market import MarketFeedNotReady
from common.util import predict_api
from structs.strategy.strategy import Selection, StockSelectionStrategy

#: 策略元数据（第 3 步读它；字段含义见 `src/inference/s3_strategy.py::StrategyMeta`）
STRATEGY: Dict[str, Any] = {
    "method": "earnings_trend",      # 与 predict.yaml 的 method 对齐（目录名是 earnings_event）
    "kind": "us_earnings",
    "label": "美股财报",
    "market": "us",
    "max_stock_weight": 1.5,         # 与 `pyramid.max_gross` 缺省一致（1.5x 杠杆）
    "replay": False,                 # `advice.json` 只有一份快照，无法按历史日重算
    "priority": 100,
}

#: 口径标记（报告脚注用）
ENTRY = "equity_selection.earnings_event.daily.run_daily"

#: 本线依赖的美股抓数步骤（`data/refresh.py::_market_steps("us")` 的步骤名）
FETCH_STEPS = ("stock_list", "kline_raw_hfq", "kline_adj", "us_shard_sync")


def _rel(path: str) -> str:
    """相对仓库根的路径（唯一实现 `common.util.predict_api.rel_to_workspace`）。"""
    return predict_api.rel_to_workspace(path)


def _us_names() -> Dict[str, str]:
    """美股代码 → 名称（`data/meta/us_stock_list`，列式；读不到返回空 dict）。"""
    try:
        from data.store import paths as data_config
        from common.util.io import load_json

        rec = load_json(data_config.US_STOCK_LIST, None) or {}
        codes = rec.get("ts_code") if isinstance(rec, dict) else None
        names = rec.get("name") if isinstance(rec, dict) else None
        if codes and names and len(codes) == len(names):
            return {str(stock_code): str(name or "") for stock_code, name in zip(codes, names)}
    except Exception:                                   # noqa: BLE001 - 名称只影响人读展示
        return {}
    return {}


def _us_pool_codes() -> List[str]:
    """美股按票名单（`meta/us_pool_codes`，市值前 N 快照）。

    行为等价约束（2026-11-13）：**显式声明现状名单**，不缩小到 `stock_candidates.topk`
    的 30 只——事件候选域靠「全期并集」扫描，收窄名单会改变信号。
    """
    try:
        from data.store import paths as data_config
        from common.util.io import load_json

        rec = load_json(data_config.US_POOL_CODES, None) or {}
        return [str(stock_code) for stock_code in (rec.get("ts_code") or []) if str(stock_code).strip()]
    except Exception:                                   # noqa: BLE001 读不到交给上层报错
        return []


class EarningsEventStrategy(StockSelectionStrategy):
    """财报后趋势确认（事件驱动、逐票加仓档）· 一组参数 = 一个实例。"""

    name = "earnings_trend"

    STEPS = (
        (1, "events", "取财报事件表"),
        (2, "confirm", "财报后趋势确认"),
        (3, "pyramid", "加仓档与退出"),
    )

    def __init__(self, config: Any, params: Mapping[str, Any], folder: Any = None) -> None:
        super().__init__(config, params, folder)
        self._advice: Optional[Dict[str, Any]] = None
        self._selection: Optional[Selection] = None

    @property
    def params(self) -> Mapping[str, Any]:
        return dict(self._params)

    def fit(self, sample: Any, view: Any) -> "EarningsEventStrategy":
        return self

    # ------------------------------------------------------------------ #
    # 决策：跑一次 run_daily 并读回产物
    # ------------------------------------------------------------------ #
    def inference(self, sample: Any, view: Any) -> Dict[str, Any]:
        """跑一次当日决策（`run_daily(send=False)`）并读回它落盘的 `advice.json`。

        `run_daily` 的契约是「写 `advice.json` + 返回退出码」，所以显式分三态：
        `rc == 2` → 行情不可用（`MarketFeedNotReady`，编排层记 failed）；
        `rc != 0` → 其它失败（原样抛）；`rc == 0` → 读回快照。
        **不允许**在 `rc != 0` 时返回空持仓——那会把「今天跑失败了」伪装成「今天空仓」。
        """
        if self._advice is not None:
            return self._advice
        from equity_selection.earnings_event import daily

        cfg_path = self._cfg_path()
        if not os.path.exists(cfg_path):
            raise SystemExit(
                f"[earnings] 参数真身不存在：{cfg_path}\n"
                f"  修复：python scripts/publish.py <实验目录> --name <策略名>")
        rc = daily.run_daily(cfg_path=cfg_path, result_dir=self._result_dir(),
                             send=False, preview=False, refresh=False)
        if rc == 2:
            raise MarketFeedNotReady(
                "美股行情不可用（run_daily 返回 2：本地无可用行情）\n"
                "  修复：python scripts/fetch.sh build → 再 python predict.py --strategy <策略名>")
        if rc != 0:
            raise RuntimeError(f"[earnings] run_daily 返回非零退出码 {rc}")
        advice = daily.load_advice(self._result_dir())
        if not str(advice.get("asof") or ""):
            raise SystemExit(f"[earnings] advice.json 缺 asof（{self._result_dir()}）：尚未产生过建议")
        self._advice = advice
        return advice

    def selection(self, sample: Any, view: Any) -> Selection:
        """`picks` → `Selection`：相对权重（Σ≈1）+ 总仓位（= Σpicks.weight，可 >1）。"""
        if self._selection is not None:
            return self._selection
        advice = self.inference(sample, view)
        asof = str(advice.get("asof") or "")
        picks = [item for item in (advice.get("picks") or ()) if item.get("code")]
        self._guard(picks, advice, asof)

        gross = float(sum(float(item.get("weight") or 0.0) for item in picks))
        rows: Tuple[Tuple[str, float], ...] = ()
        if picks and gross > 0:
            rows = tuple((str(item["code"]), float(item.get("weight") or 0.0) / gross)
                         for item in picks)
        self._selection = Selection(dates=(asof,) if asof else (),
                                    holdings={asof: rows} if asof else {},
                                    stock_weight=gross if asof else 1.0)
        return self._selection

    # ------------------------------------------------------------------ #
    # 候选域守卫（原 `inference_api.predict` 的同名逻辑，2026-11-20 搬入）
    # ------------------------------------------------------------------ #
    def _guard(self, picks: List[Mapping[str, Any]], advice: Mapping[str, Any], asof: str) -> None:
        if not picks:
            return
        from common.util import predict_file as pf
        from equity_candidates import EquityCandidates
        from equity_selection.earnings_event import config_view as et_spec
        from equity_selection.earnings_event import daily as et_daily
        from equity_selection.guard import require_within_scope

        # 先校验原始 YAML：`load_spec` 会用 DEFAULTS 把缺 `stock_candidates` 的旧交付物
        # 补成 us/all——不先拦，守卫会拿「全美股」当候选域，等于没有守卫。
        pf.load_predict(self._cfg_path(), deep=True)
        spec = et_spec.load_spec(self._cfg_path())
        # 成员按**池代表日**复算（池由市值面板驱动，可能落后行情 1~3 个交易日）
        scope_day = str(advice.get("pool_day") or "").strip() or asof
        scope = EquityCandidates().members(
            dict(spec.get("stock_candidates") or {}), scope_day,
            where=f"{self.label or self.name} 交付物 stock_candidates")
        carry = et_daily.prev_picks_before(
            et_daily.load_history(self._result_dir()), asof)
        require_within_scope([str(item["code"]) for item in picks], scope, asof=scope_day,
                             where=f"{self.label or self.name} 线上建议", allow=carry)

    # ------------------------------------------------------------------ #
    def _cfg_path(self) -> str:
        """构造时传的就是参数真身路径（`predict/<策略>/predict.yaml` 或 `<实验>/predict.yaml`）。"""
        raw = str(self.config or "").strip()
        return os.path.abspath(raw) if raw else ""

    def _result_dir(self) -> str:
        """交付物同级的 `result/`（`advice.json` / `advice_history.jsonl` 的落点）。"""
        cfg_path = self._cfg_path()
        if not cfg_path:
            raise SystemExit("[earnings] 缺参数真身路径：无法定位 result/")
        return os.path.join(os.path.dirname(cfg_path), "result")


# --------------------------------------------------------------------------- #
# 第 1 步：这条线要什么数据（线上接口）
# --------------------------------------------------------------------------- #
def fetch_request(ref: Any) -> Dict[str, Any]:
    """美股日线四步 + **显式两维范围**（市场/板块/票/区间）。

    2026-11-13 起必须声明维度（市场/板块/票/区间），否则抓数层无法区分
    「策略真的要全清单」与「推导失败静默回退全市场」。这里声明的就是**现状口径**。
    """
    path = str(getattr(ref, "config", "") or "")
    boards: List[str] = []
    window = None
    benches = None
    attrs = {"kline/us_daily": {}}
    if path:
        try:
            from common.util.io import load_yaml
            from equity_candidates.parse.window import window_of

            doc = load_yaml(path) or {}
            sc = doc.get("stock_candidates") or {}
            if sc:
                win = window_of(sc, where=f"{path} 的 stock_candidates", default_start="20070101")
                boards = list(win.boards)
                window = (win.start, "now" if str(win.end or "").lower() in ("", "now", "null")
                          else str(win.end))
            # 中立层（不是多因子线）：三条策略线互不引用，见 smoke 第 19 项。
            from benchmark.scope import bench_scope_of

            b, _codes = bench_scope_of(doc, market="us")
            benches = tuple(b)
        except (Exception, SystemExit) as e:            # noqa: BLE001 推导失败 → 不裁剪
            print(f"[scope] 美股财报线两维范围推导失败（{type(e).__name__}: {e}）→ 用现状名单",
                  flush=True)
            benches = None
    return {
        "markets": ["us"],
        "boards": boards,
        "codes": _us_pool_codes(),
        "steps": list(FETCH_STEPS),
        "window": window,
        "attrs": attrs,
        "benches": benches,
    }


def _strategy_of(ref: Any) -> EarningsEventStrategy:
    """交付物 → 策略实例（参数从 `predict.yaml` 的 `para` 展开）。"""
    cfg_path = str(getattr(ref, "config", "") or "")
    if not cfg_path:
        raise SystemExit("[earnings] StrategyRef 缺 config（predict.yaml 路径）")
    from common.util.io import load_yaml

    doc = load_yaml(cfg_path) or {}
    para = dict((doc.get("strategy_equity_selection") or {}).get("para") or {})
    return EarningsEventStrategy(cfg_path, para or {"variant": "default"},
                                 folder=getattr(ref, "result_dir", None))


# --------------------------------------------------------------------------- #
# 第 2/3 步：派生数据 + 出信号
# --------------------------------------------------------------------------- #
def prepare(data: Any, ref: Any, *, fetch: bool = True) -> List[str]:
    """跑 `run_daily`（**不发信**）；`fetch=False`（只读复现）时跳过，保持上一期快照。"""
    if not fetch:
        return []
    _strategy_of(ref).inference(None, None)
    return ["美股每日信号已重算（不抓数、统一层发信）"]


def predict(data: Any, ref: Any, *, asof: Optional[str] = None) -> Dict[str, Any]:
    """出「目标持仓 + 总仓位」（**唯一实现**：走 `Selection`，不做第二套归一）。

    `asof`：本线**不支持按历史日重算**——`advice.json` 是单快照，拿今天的快照冒充历史信号
    会直接产出错误结论。因此只允许「指定日 == 快照日」。
    """
    from common.util import predict_file as pf

    cfg_path = str(getattr(ref, "config", "") or "")
    pf.load_predict(cfg_path, deep=True)
    strategy = _strategy_of(ref)
    sel = strategy.selection(None, None)
    advice_asof = sel.dates[0] if sel.dates else ""
    want = str(asof) if asof not in (None, "") else ""
    if want and want != advice_asof:
        raise SystemExit(
            f"[earnings] {getattr(ref, 'name', '')} 不支持按历史日复现：advice.json 只有一份快照"
            f"（asof={advice_asof}），没有 {want} 当日产物。\n"
            f"  能做的：① 复现 {advice_asof}（--date {advice_asof}）；"
            f"② 看 result/signal_{advice_asof}.json 的历史归档")

    gross = float(sel.gross_of(advice_asof)) if advice_asof else 0.0
    names = _us_names()
    holdings: List[Dict[str, Any]] = []
    rows = sorted(sel.holdings.get(advice_asof) or (), key=lambda pair: -float(pair[1]))
    for code, rel_weight in rows:
        position = float(rel_weight) * gross
        if position <= 0:
            continue
        holdings.append({
            "rank": len(holdings) + 1,
            "code": code,
            "name": names.get(code, ""),
            "position": position,
            "extras": {"level": 0},
        })

    cash_weight = 1.0 - gross
    notes: List[str] = ["美股线每日都可能调仓（买/加/减/卖），成交按 T+1 开盘；无「换仓日」概念"]
    if cash_weight < 0:
        notes.append(f"现金仓位 {cash_weight:.1%} = 融资买入（杠杆 {gross:.2f}x，"
                     f"上限由 pyramid.max_gross 决定）；股票总仓位 {gross:.1%}")
    else:
        notes.append(f"股票总仓位 {gross:.1%} ｜ 现金仓位 {cash_weight:.1%}")
    if holdings and not any(item["name"] for item in holdings):
        notes.append("美股名称清单缺失（data/meta/us_stock_list），持仓只显示代码；"
                     "跑 `python scripts/fetch.sh us-list` 可补齐名称")

    return predict_api.holdings_payload(
        asof=advice_asof,
        holdings=holdings,
        stock_weight=gross,
        notes=notes,
        is_rebalance=None,                               # 每日都可能动，无周期概念
        rebalance={"mode": "daily", "mode_desc": "每日（T+1 开盘执行）",
                   "today": advice_asof, "is_rebalance": None,
                   "prev_rebalance": None, "next_rebalance": None,
                   "next_rebalance_estimated": False},
        provenance={
            "entry": ENTRY,
            "cfg_path": _rel(cfg_path),
            "result_dir": _rel(str(getattr(ref, "result_dir", "") or "")),
            "advice_asof": advice_asof,
            "stock_weight": round(gross, 6),
            "selection": "strategy.selection（相对权重 × stock_weight）",
        },
    )


def stale_hint(ref: Any) -> str:
    """补数命令：按线上交付物（`predict.yaml` 的池定义与时间轴）补美股区间数据。"""
    config_name = str(getattr(ref, "config", "") or "")
    return f"python scripts/fetch.sh build --config {_rel(config_name)}"


__all__ = ["ENTRY", "FETCH_STEPS", "STRATEGY", "EarningsEventStrategy",
           "fetch_request", "predict", "prepare", "stale_hint"]
