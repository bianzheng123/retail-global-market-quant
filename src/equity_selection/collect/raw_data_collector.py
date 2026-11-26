# -*- coding: utf-8 -*-
"""equity_selection/collect/raw_data_collector：**原始数据采集**（只抓原始数据，不建因子面板）。

📌 文档同步点: docs/02_开发infra/模块_策略框架与择时.md @ DOC-ANCHOR: equity_selection/collect/raw_data_collector.py

一句话
----
按 `stock_candidates` 声明的**市场 / 板块 / 区间**把原始数据抓齐：行情 / 元数据 / 财务 / 事件 /
指数 / 板池 / 收益宽表。**只抓数据**，不建因子面板、不训练、不写报告。

抓什么只由 `stock_candidates` 决定
--------------------------------
市场 / 板块 / 区间 / 表 / 步骤全部从配置解析（`parse` → `data.requirements.ConfigSpec`），
不接受策略侧提示，因此本模块**不 import 任何策略包**（`scripts/smoke.py` 第 19 项）。
`needs=None`（未按字段裁剪）= 保守全跑，宁多抓、不漏数。

异常口径
--------
抓数过程中的失败（某市场 / 某数据集抓不到、断点、前后不一致）**一律 `log.warning` 后继续**，
收尾打一行「完成 N 步 / 失败 M 处」。采集器**不抛异常**（配置本身不合法除外）：问题由下游
真正用到时再暴露，采集阶段只负责「能抓多少抓多少 + 留下可追溯的日志」。

输入输出
--------
`collect(scope=None)` → 失败处数（`int`，0 = 全成功）；`scope=None` 时先自己 `parse()`。
`calendar()` → 交易日历（升序 `YYYYMMDD`），切分段的输入。

谁调用它
--------
`Inference.fetch()`（线上每日推理第 1 步）；`train.py` 训练前采集 / `scripts/fetch.py build`
共用同一份 `equity_candidates.fetch.ingest.build_plan()/refresh()`。线上补数走 `data.refresh`。
"""
from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import Any, Dict, Mapping, Optional, Tuple

from common.error.errors import ConfigError
from common.util.io import load_json, load_yaml

log = logging.getLogger(__name__)

#: 无论 `needs` 怎么裁都要跑的**结构性步骤**：池 / 宽表 / 基准是「建」的对象本身，
#: 与因子 / 择时的数据需求无关。
STRUCTURAL_STEPS: Tuple[str, ...] = (
    "meta", "pools", "kline", "mv", "ret", "index",
    "status", "wide_store", "verify",
)


class RawDataCollector:
    """原始数据采集：**按 `stock_candidates` 的范围把原始数据抓齐**（不建因子面板）。

    职责
    ----
    ① 解析范围：从 `stock_candidates` 得到市场 / 板块 / 区间 / 表 / 抓数步骤（`parse`）
    ② 抓原始数据：行情 / 元数据 / 财务 / 事件 / 指数 / 板池与收益宽表（`collect`）
    ③ 打日志：每步 `info`；异常 `warning` 后继续；收尾一行「完成 N 步 / 失败 M 处」

    谁调用它
        `Inference.fetch()`；`train.py`（训练前采集）/ `scripts/fetch.py build` 共用同一实现。

    明确不做什么
        不接收策略侧取数需求、不按因子 / 择时需求裁剪步骤、不建因子面板、不训练、不写报告、
        **不抛异常**（采集期异常只进日志 + 计入失败处数）。
    """

    def __init__(self, config_path: str) -> None:
        """`config_path` = 一份 `train.yaml`（或只带 `stock_candidates` 的采集配置）。"""
        raw = str(config_path or "").strip()
        if not raw:
            raise ConfigError("[RawDataCollector] 需要配置路径（train.yaml）")
        path = os.path.abspath(raw)
        if not os.path.exists(path):
            raise ConfigError(f"[RawDataCollector] 配置不存在：{raw}")
        self.config_path = path
        self._scope: Any = None
        self._doc: Optional[Dict[str, Any]] = None
        self._calendar: Optional[Tuple[str, ...]] = None
        self._last: Optional[Mapping[str, Any]] = None

    # ------------------------------------------------------------------ #
    # ① 解析候选股范围
    # ------------------------------------------------------------------ #
    def parse(self) -> Any:
        """读 `stock_candidates` → `data.requirements.ConfigSpec`（市场/板块/区间/表/步骤）。

        只做**策略无关**的结构解析：因子清单 / 财务表 / 步骤集合都由配置自己声明，
        本类不注入任何策略侧需求。
        """
        if self._scope is not None:
            return self._scope
        from data import requirements as req_mod

        doc = self._load_doc()
        spec = req_mod.config_spec(self.config_path, doc=doc)

        benches: Optional[Tuple[str, ...]] = None
        idx_codes: Tuple[str, ...] = ()
        try:
            from benchmark.scope import bench_scope_of

            benches, idx_codes = bench_scope_of(doc, market=spec.market or "cn")
        except SystemExit as exc:
            log.warning("[collect] 基准推导失败（%s）→ 按历史缺省处理 bench_pools", exc)

        attrs: Dict[str, Dict[str, Any]] = {k: dict(attr_value) for k, attr_value in (spec.attrs or {}).items()}
        if idx_codes:
            from equity_candidates.fetch.plan import merge_attrs

            ds = req_mod.ATTR_DATASETS.get(("index", spec.market or "cn"))
            if ds:
                attrs = merge_attrs([attrs, {ds: {"codes": tuple(idx_codes)}}]) or attrs

        self._scope = replace(spec, attrs=attrs, benches=benches)
        return self._scope

    # ------------------------------------------------------------------ #
    # ② 抓原始数据
    # ------------------------------------------------------------------ #
    def collect(self, scope: Any = None) -> int:
        """按 `scope` 抓原始数据（建池 + 抓数 + 收益宽表 + 基准池），返回失败处数。

        单步失败只 `log.warning`，不中断、不抛异常。
        """
        from equity_candidates.fetch import ingest as ec_ingest

        spec = scope if scope is not None else self.parse()
        market = str(getattr(spec, "market", "") or "")
        boards = tuple(str(b) for b in (getattr(spec, "boards", ()) or ()))
        window = (str(getattr(spec, "start", "") or ""), str(getattr(spec, "end", "") or ""))

        # 市场清单：板块前缀 + 配置市场（与 `scripts/fetch.py build` 同一口径）
        markets = tuple(sorted({b.split("_")[0] for b in boards})) if boards else ()
        if market and market not in markets:
            markets = tuple(sorted(set(markets) | {market}))
        from data.freshness import session as session_guard

        session_guard.guard(markets or ("cn",), reason="RawDataCollector.collect")

        needs = getattr(spec, "needs", None)
        benches = getattr(spec, "benches", None)
        if needs is not None:
            structural = set(STRUCTURAL_STEPS)
            if benches is None or len(benches or ()) > 0:
                structural.add("bench_pools")
            needs = frozenset(set(needs) | structural)

        log.info("[collect] 开始：%s（结构性步骤 %d 个必跑）", self.config_path,
                 len(STRUCTURAL_STEPS))
        plan = ec_ingest.build_plan(
            markets=(market,) if market else None,
            boards=list(boards) or None,
            needs=needs,
            include_weekly=True,
            window=window if (window[0] and window[1]) else None,
            attrs=getattr(spec, "attrs", None),
            benches=benches,
            allow_universe=True,
            sources={"range": f"策略配置 {os.path.basename(self.config_path)}（stock_candidates）",
                     "attrs": "stock_candidates 声明（无策略侧注入）",
                     "benches": "strategy_timings.bench / backtest.primary_benchmark"},
        )
        ec_ingest.print_fetch_plan(plan)
        try:
            plan_path = str(plan.save())
            print(f"[collect] 抓数计划 JSON {plan_path}", flush=True)
        except Exception as exc:                          # noqa: BLE001 计划落盘失败不阻断
            print(f"[collect] ⚠️ 计划落盘失败：{type(exc).__name__}: {exc}", flush=True)

        steps = tuple(str(getattr(step_item, "name", step_item)) for step_item in (plan.steps or ()))
        refresh_result = ec_ingest.refresh(plan=plan, needs=needs, include_weekly=True, lazy_weekly=False)
        failures = tuple(refresh_result.get("failures") or ())
        for item in failures:
            log.warning("[collect] 失败：%s", item)
        done = int(refresh_result.get("done") or 0)
        log.info("[collect] 完成 %d 步 / 失败 %d 处（市场 %s，区间 %s）",
                 done, len(failures), market or "—", "~".join(window))
        self._last = {"market": market, "boards": boards, "window": window,
                      "steps": steps, "done": done, "failures": failures}
        return len(failures)

    # ------------------------------------------------------------------ #
    # 交易日历（切分段的输入）
    # ------------------------------------------------------------------ #
    def calendar(self) -> Tuple[str, ...]:
        """交易日历（升序 `YYYYMMDD`；进程内缓存一次）。"""
        if self._calendar is None:
            from data.store import paths as config

            self._calendar = tuple(str(trade_date) for trade_date in (load_json(config.TRADE_CAL, []) or []))
            if not self._calendar:
                raise SystemExit(
                    f"[collect] 交易日历为空：{config.TRADE_CAL} 缺失或未刷新；"
                    "先跑 python scripts/fetch.py fetch-data --task meta")
        return self._calendar

    def __str__(self) -> str:
        """一行可读摘要：市场 · 板块 · 区间 · 步骤数（未采集时给配置路径与解析结果）。"""
        rep = self._last
        if rep is None:
            try:
                spec = self.parse()
            except SystemExit as exc:
                return f"RawDataCollector · 解析失败（{exc}）"
            return (f"RawDataCollector · {getattr(spec, 'market', '') or '—'}"
                    f" · 板块 {list(getattr(spec, 'boards', ()) or ()) or '—'}"
                    f" · {getattr(spec, 'start', '') or '?'}~{getattr(spec, 'end', '') or '?'}"
                    f" · 未采集")
        boards = "/".join(str(b) for b in (rep.get("boards") or ())) or "—"
        window = "~".join(str(window_item) for window_item in (rep.get("window") or ())) or "—"
        return (f"RawDataCollector · {rep.get('market') or '?'} · 板块 {boards}"
                f" · {window} · {len(rep.get('steps') or ())} 步"
                f" · 完成 {rep.get('done')} / 失败 {len(rep.get('failures') or ())}")

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _load_doc(self) -> Dict[str, Any]:
        """读配置树并把 A 股 `stock_candidates: {collection: <名>}` 展开成内联池块。"""
        if self._doc is not None:
            return self._doc
        from equity_selection.config.pool_ref import expand_pool_ref

        doc = load_yaml(self.config_path)
        if not isinstance(doc, dict):
            raise SystemExit(f"[collect] {self.config_path} 不是映射结构（train.yaml 顶层必须是块）")
        if "stock_candidates" in doc:
            doc["stock_candidates"] = expand_pool_ref(
                doc.get("stock_candidates"),
                where=f"{self.config_path} 的 stock_candidates", strict=False)
        self._doc = doc
        return doc


__all__ = ["STRUCTURAL_STEPS", "RawDataCollector"]
