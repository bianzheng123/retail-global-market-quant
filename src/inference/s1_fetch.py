# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md @ DOC-ANCHOR: inference/s1_fetch.py

s1_fetch：**【第 1 步 · 增量抓数】**

## 一句话

把「每条策略声明要什么数据」（`FetchRequest`）合并去重成一张抓数计划，交给唯一抓数入口
`equity_candidates.fetch.ingest.refresh()` 执行，返回机读摘要 `FetchReport`。

## 它在链路里的位置

| 位置 | 谁 | 说明 |
|---|---|---|
| **输入** | 第 3 步 `s3_strategy.fetch_request_of(ref)` | 每条策略的 `FetchRequest` |
| **输出** | `FetchReport` | 抓了几步 / 被裁哪些步 / 失败 / 最慢步骤 |
| **下游** | `orchestrator` | 汇总进 `RunReport.fetch`，CLI 打印 |

本模块**不认识任何具体策略**：`FetchRequest` 是唯一入参，策略名不出现在这里。

## 合并规则（宁多抓不漏数）

- `markets` / `boards` / `codes` / `live_codes`：并集去重保序；
- `steps`：**任一请求为空 → 整个不裁剪**（空 = 该策略没声明裁剪范围，按市场默认步骤表全跑）；
  全部非空 → 并集。这条规则是「省时间不能拿正确性换」的落地：说不清就全跑。
- `window`：多请求取「最早起点 ~ 最晚终点」；全部为空则不带窗口（线上每日链路就是这条）。

## 为什么 `fetch()` 不返回数据

第 1 步只负责**把数字抓到落盘**；读数字是第 2 步 `s2_data.DataContext` 的事。两者分开才能让
「抓数只写、读数据只读」这条边界可机械检查（也才能在复现时复用同一份已落盘数据）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _uniq(values: Iterable[Any]) -> Tuple[str, ...]:
    """去空白 / 转大写以外的保序去重（`codes` 由抓数层统一归一，这里只保证不重复）。"""
    out: List[str] = []
    for item_value in values or ():
        code_text = str(item_value or "").strip()
        if code_text and code_text not in out:
            out.append(code_text)
    return tuple(out)


def _uniq_upper(values: Iterable[Any]) -> Tuple[str, ...]:
    """代码专用：去空白 + 大写 + 保序去重。"""
    out: List[str] = []
    for item_value in values or ():
        code_text = str(item_value or "").strip().upper()
        if code_text and code_text not in out:
            out.append(code_text)
    return tuple(out)


# --------------------------------------------------------------------------- #
# 第 1 步的输入：策略要什么数据
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FetchRequest:
    """**第 1 步的输入**：一条策略声明「我要什么数据」。

    由第 3 步的策略模块 `fetch_request(ref) -> dict` 产生（策略侧不 import 本模块，
    按字段名返回 dict 即可，本类的 `from_dict` 负责归一）。

    | 字段 | 含义 | 谁消费 |
    |---|---|---|
    | `markets` | 涉及市场（`cn` / `hk` / `us`）；只给市场不给板块 = 该市场全部板块 | `refresh.plan` |
    | `boards` | 全局板块名（`cn_main` / `us_all` …），决定建哪些板块池 | 池步骤 |
    | `codes` | 按票采集的名单（`600519.SH` / `AAPL`） | kline / fundamental / capital_flow |
    | `steps` | 需要的步骤名（空 = 不裁剪，按市场默认表全跑） | `refresh.plan(needs=)` |
    | `live_codes` | 线上策略并集（数据体检口径，缺省 = `codes`） | `verify` |
    | `window` | 严格区间 `(start, end)`；空 = 不按窗口 | 支持窗口的步骤 |
    | `attrs` | **属性维度** `{数据集 id: {子集参数: 取值}}`（如只要财务 `fina` 表） | 采集步骤 kwargs |
    | `benches` | 自建指数声明（None=未声明 / () = 不建 / 非空 = 按声明建） | `bench_pools` |
    """

    markets: Tuple[str, ...] = ()
    boards: Tuple[str, ...] = ()
    codes: Tuple[str, ...] = ()
    steps: Tuple[str, ...] = ()
    live_codes: Tuple[str, ...] = ()
    window: Optional[Tuple[str, str]] = None
    attrs: Optional[Mapping[str, Mapping[str, Any]]] = None
    benches: Optional[Tuple[str, ...]] = None

    @classmethod
    def from_dict(cls, raw: Optional[Mapping[str, Any]]) -> "FetchRequest":
        """策略侧返回的 dict → 本类（缺字段按空处理，非法字段名直接报错）。"""
        rec = dict(raw or {})
        known = {"markets", "boards", "codes", "steps", "live_codes", "window",
                 "attrs", "benches"}
        unknown = set(rec) - known
        if unknown:
            raise SystemExit(
                f"[inference.s1_fetch] FetchRequest 出现未知字段 {sorted(unknown)}"
                f"（可选 {sorted(known)}）")
        win = rec.get("window")
        window: Optional[Tuple[str, str]] = None
        if win not in (None, "", ()):
            pair = tuple(str(window_item or "").strip() for window_item in win)          # type: ignore[arg-type]
            if len(pair) != 2 or not all(pair):
                raise SystemExit(
                    f"[inference.s1_fetch] window 必须是 (start, end) 两个 YYYYMMDD，收到 {win!r}")
            window = (pair[0], pair[1])
        raw_attrs = rec.get("attrs")
        attrs = None
        if raw_attrs is not None:
            if not isinstance(raw_attrs, Mapping):
                raise SystemExit(
                    f"[inference.s1_fetch] attrs 必须是映射（数据集 id → 子集参数），收到 {raw_attrs!r}")
            attrs = {str(key_name): dict(item_value or {}) for key_name, item_value in raw_attrs.items()}
        raw_benches = rec.get("benches")
        benches = None if raw_benches is None else tuple(_uniq(raw_benches))
        return cls(
            markets=_uniq(str(market_name).strip().lower() for market_name in (rec.get("markets") or ())),
            boards=_uniq(rec.get("boards") or ()),
            codes=_uniq_upper(rec.get("codes") or ()),
            steps=_uniq(rec.get("steps") or ()),
            live_codes=_uniq_upper(rec.get("live_codes") or ()),
            window=window,
            attrs=attrs,
            benches=benches,
        )

    def is_empty(self) -> bool:
        """没有声明任何范围（市场 / 板块 / 代码全空）→ 这一步无事可做。"""
        return not (self.markets or self.boards or self.codes)


# --------------------------------------------------------------------------- #
# 第 1 步的输出：抓数摘要
# --------------------------------------------------------------------------- #
@dataclass
class FetchReport:
    """**第 1 步的输出**：抓数结果摘要（机读；人读打印由 `summary_lines()` 给）。

    `skipped` 非空表示本次**没有抓数**（`--no-fetch` / 没有需求），与「抓了 0 步」不是一回事。
    """

    skipped: str = ""
    steps: int = 0
    done: int = 0
    boards: List[str] = field(default_factory=list)
    n_codes: int = 0
    dropped: List[str] = field(default_factory=list)
    timings: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[Dict[str, Any]] = field(default_factory=list)
    skipped_markets: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.skipped:
            out["skipped"] = self.skipped
            return out
        out.update({
            "boards": list(self.boards),
            "n_codes": int(self.n_codes),
            "steps": int(self.steps),
            "done": int(self.done),
            "dropped": list(self.dropped),
            "timings": list(self.timings),
            "failures": list(self.failures),
            "skipped_markets": list(self.skipped_markets),
            "warnings": list(self.warnings),
        })
        return out

    def summary_lines(self) -> List[str]:
        """给人看的几行（由编排层追加进 `RunReport.notes`，与 CLI 打印内容同源）。"""
        if self.skipped:
            return [f"抓数：{self.skipped}"]
        out: List[str] = []
        if self.skipped_markets:
            out.append(f"取数锁被占用，以下市场跳过抓数、复用已落盘数据："
                       f"{'、'.join(self.skipped_markets)}")
        for fail_item in self.failures:
            detail = f"：{fail_item['error']}" if fail_item.get("error") else ""
            out.append(f"抓数失败：{fail_item.get('market')}·{fail_item.get('step')}"
                       f"（exit={fail_item.get('exit_code')}）{detail}")
        ok = sorted((timing_item for timing_item in self.timings if timing_item.get("status") == "ok"),
                    key=lambda timing_item: -float(timing_item.get("seconds") or 0))[:5]
        if ok:
            total = sum(float(timing_item.get("seconds") or 0) for timing_item in self.timings)
            out.append("抓数最慢 5 步：" + "、".join(
                f"{timing_item['step']}={timing_item['seconds']}s" for timing_item in ok) + f"（合计 {total:.1f}s）")
        return out


# --------------------------------------------------------------------------- #
# 合并
# --------------------------------------------------------------------------- #
def merge_requests(requests: Sequence[FetchRequest]) -> FetchRequest:
    """多条策略的数据需求 → 一条合并需求（并集；`steps` 任一条为空则不裁剪）。"""
    reqs = [request_item for request_item in (requests or ()) if isinstance(request_item, FetchRequest)]
    if not reqs:
        return FetchRequest()

    markets: List[str] = []
    boards: List[str] = []
    codes: List[str] = []
    live: List[str] = []
    steps: List[str] = []
    step_unbounded = False
    window: Optional[Tuple[str, str]] = None
    attrs: Optional[Dict[str, Dict[str, Any]]] = {}
    benches: Optional[List[str]] = []

    for request_item in reqs:
        for market_name in request_item.markets:
            if market_name not in markets:
                markets.append(market_name)
        for b in request_item.boards:
            if b not in boards:
                boards.append(b)
        for stock_code in request_item.codes:
            if stock_code not in codes:
                codes.append(stock_code)
        for stock_code in (request_item.live_codes or request_item.codes):
            if stock_code not in live:
                live.append(stock_code)
        if not request_item.steps:
            # 任一条没声明步骤 = 它需要「市场默认步骤表全跑」→ 整体不裁剪（宁多抓）
            step_unbounded = True
        else:
            for code_text in request_item.steps:
                if code_text not in steps:
                    steps.append(code_text)
        if request_item.window:
            s0, e0 = request_item.window
            if window is None:
                window = (s0, e0)
            else:
                window = (min(window[0], s0), max(window[1], e0))
        # 属性维度：任一策略未声明 → 整体未声明（不裁剪，宁多抓）
        if request_item.attrs is None:
            attrs = None
        elif attrs is not None:
            from equity_candidates.fetch.plan import merge_attrs

            attrs = merge_attrs([attrs, request_item.attrs])
        # 自建指数：任一未声明 → 未声明；否则取并集（空 = 明确不建）
        if request_item.benches is None or benches is None:
            benches = None
        else:
            for b in request_item.benches:
                if b not in benches:
                    benches.append(b)

    return FetchRequest(
        markets=tuple(markets),
        boards=tuple(boards),
        codes=tuple(codes),
        steps=() if step_unbounded else tuple(steps),
        live_codes=tuple(live),
        window=window,
        attrs=attrs,
        benches=(None if benches is None else tuple(benches)),
    )


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #
def fetch(requests: Sequence[FetchRequest], *,
          notes: Optional[List[str]] = None,
          progress: Optional[Any] = None) -> FetchReport:
    """按合并后的需求抓数（**唯一执行入口**：`equity_candidates.fetch.ingest.refresh`）。

    `notes`：人读提示的追加目标（被裁步骤、锁占用、最慢步骤）。编排层传 `RunReport.notes`
    进来即可；本函数同时把它们放一份进 `FetchReport`，供机读产物与 CLI 使用。

    `progress`（2026-11-15）：`inference.progress.StageLogger`。抓数这一段在推理链里是
    两个阶段——**1/4 构建基础板块池**（`pools` 步）与 **2/4 抓取数据**（其余步）；
    给了它就按 `[推理 k/4]` / `[抓数 i/n]` 逐行打印，`None` = 零输出（复现链路）。
    """
    note = notes if notes is not None else []
    merged = merge_requests(requests)
    if merged.is_empty():
        return FetchReport(skipped="没有策略声明数据需求（markets / boards / codes 全空）")

    import importlib

    from data import refresh as refresh_mod
    from equity_candidates.fetch import ingest as ec_ingest

    # 用 import_module 而不是 `from ... import plan`：`equity_candidates.fetch.plan` 是**子模块**，
    # 但父包的 `__init__` 历史上有同名函数，`from` 形式会拿到函数（2026-11-13 踩过）。
    plan_mod = importlib.import_module("equity_candidates.fetch.plan")

    # `boards` 非空时让抓数层从板块反推市场（与改造前逐位一致）；只给市场时才显式传，
    # 避免「板块只声明了 cn_main 却被 markets 扩成全部 A 股板块」。
    markets = None if merged.boards else (merged.markets or None)

    # **先 plan 后抓**（2026-11-13）：两维计划先落盘 + 打印 + 过 gate，再执行。
    # `online=True`：票名单为空 / 推导不出 → 在联网前硬失败（不静默回退全市场）。
    fetch_plan = plan_mod.build_plan(
        markets=markets,
        boards=merged.boards or None,
        codes=merged.codes or None,
        live_codes=merged.live_codes or None,
        window=merged.window,
        attrs=merged.attrs,
        benches=merged.benches,
        needs=(merged.steps or None),
        lazy_weekly=True,          # 与 refresh() 的每日口径一致（周频步骤由 lazy.due 判到期）
        online=True,
        sources={"range": "策略 fetch_request（markets/boards/codes）",
                 "attrs": "策略因子 inputs（由 data_scope 推导）",
                 "benches": "策略 timings.bench / primary_benchmark"},
    )
    plan_mod.print_plan(fetch_plan)
    try:
        plan_path = fetch_plan.save()
        note.append(f"抓数计划：{plan_path}")
    except Exception as e:                              # noqa: BLE001  落盘失败不阻断抓数
        note.append(f"抓数计划落盘失败（{type(e).__name__}: {e}）")
    if fetch_plan.degraded:
        # 线上出现降级说明「说不清抓什么」——宁可当天不出信号，也不拿不确定的范围抓数。
        raise SystemExit(
            "抓数计划存在降级项，已中止（联网前）：「%s」\n"
            "  修法：在策略 fetch_request 里显式声明 boards / codes（见 "
            "equity_candidates/fetch/plan.py 的 degraded 说明）"
            % "；".join(fetch_plan.degraded))

    # ---- 进度：阶段 1（建池，`pools` 步）/ 阶段 2（其余抓数步骤） --------------------
    step_names = [code_text.name for code_text in fetch_plan.steps]
    rest = [n for n in step_names if n != "pools"]
    state = {"stage2": False, "i": 0}

    def _on_step(i: int, n: int, step: Any) -> None:
        if progress is None or step.name == "pools":
            return                      # 建池那一步由阶段 1 的 start/done 收口，不打子行
        if not state["stage2"]:
            state["stage2"] = True
            if "pools" in step_names:
                progress.done(1)        # 池步骤已跑完 → 阶段 1 收口
            progress.start(2, f"{len(rest)} 步")
        state["i"] += 1
        progress.step(state["i"], len(rest), refresh_mod.label_of(step.name))

    if progress is not None:
        if "pools" in step_names:
            progress.start(1, "∪".join(merged.boards) if merged.boards else "")
        else:
            progress.skip(1, "本次计划无池步骤")

    fetch_result = ec_ingest.refresh(plan=fetch_plan, needs=(merged.steps or None),
                            lazy_weekly=True, on_step=_on_step if progress else None) or {}

    if progress is not None:
        if "pools" in step_names and not state["stage2"]:
            progress.done(1)            # 池是最后一步的极端情形
        if state["stage2"]:
            progress.done(2)
        else:
            progress.skip(2, "本次无抓数步骤")

    rep = FetchReport(
        steps=int(fetch_result.get("steps") or 0),
        done=int(fetch_result.get("done") or 0),
        boards=list(merged.boards),
        n_codes=len(merged.codes),
        dropped=list(fetch_result.get("dropped") or []),
        timings=list(fetch_result.get("timings") or []),
        failures=list(fetch_result.get("failures") or []),
        skipped_markets=list(fetch_result.get("skipped_markets") or []),
        warnings=list(fetch_result.get("warnings") or []),
    )
    note.extend(rep.summary_lines())
    return rep


__all__ = ["FetchRequest", "FetchReport", "fetch", "merge_requests"]
