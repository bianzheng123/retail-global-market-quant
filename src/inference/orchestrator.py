# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md @ DOC-ANCHOR: inference/orchestrator.py

orchestrator：**把四步流程串起来 + 失败隔离**（唯一无副作用内核）。

## 一段话

发现策略 → ① 按需求抓数 → ② 造 `DataContext` → ③④ 逐条 `run_strategy` + `finalize`
→ 返回 `RunReport`。**本模块不落盘、不打印、不发信**（那三件事在 `output` / `report` /
根 `predict.py` 薄壳里），这样将来加 HTTP 服务时，接口层直接调本函数即可，
不会有「一次请求写三个文件」的副作用。

## 失败隔离（与 2026-11-07 之前的旧链路的关键差异）

- **单条**策略的任何异常（`SystemExit` / `MarketDataUnavailable` / 池为空 / 数据缺失）→ 只把该条
  标 `failed`，`error` 里写原因与可复制的修复命令（2026-11-13 起没有 `stale` 第三态）；
- 其余策略照常出信号；只有**全部失败**时 CLI 才非零退出（与旧语义兼容）。

## 本模块不认识任何具体策略

抓数需求、数据准备、信号计算、宽表守卫、补数命令全部由策略模块提供
（`fetch_request` / `prepare` / `predict` / `post_check` / `stale_hint`）。
这里只有「通用四步 + 失败隔离」这一份实现。
"""
from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from common.error.market import MarketDataUnavailable
from . import registry as registry_mod
from . import s1_fetch, s2_data, s3_strategy, s4_position
from .contract import (
    SCHEMA_VERSION,
    STATUS_FAILED,
    StrategySignal,
    failed_signal,
    status_counts,
)
from .discover import Registry
from .discover import discover
from .discover import load_params
from .discover import resolve_targets as resolve_strategy_refs
from .s3_strategy import StrategyRef


@dataclass
class RunReport:
    """一轮统一推理的汇总（**机读**；人读渲染见 `report.py`）。"""

    run_date: str
    generated_at: str
    markets: List[str] = field(default_factory=list)
    signals: List[StrategySignal] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    params_source: str = ""
    fetch: Dict[str, Any] = field(default_factory=dict)
    #: 策略名 → 该策略的落盘目录（= `StrategyRef.result_dir`）。
    #: 只给 `output.py` 用，不进机读产物（机读产物里的路径在 `provenance` 内）。
    output_dirs: Dict[str, str] = field(default_factory=dict)

    # ---- 便捷查询 ----
    def counts(self) -> Dict[str, int]:
        return status_counts(self.signals)

    def has_failures(self) -> bool:
        return any(signal_item.status == STATUS_FAILED for signal_item in self.signals)

    def all_failed(self) -> bool:
        return bool(self.signals) and all(signal_item.status == STATUS_FAILED for signal_item in self.signals)

    def by_strategy(self, name: str) -> Optional[StrategySignal]:
        for signal_item in self.signals:
            if signal_item.strategy == name:
                return signal_item
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "run_date": self.run_date,
            "generated_at": self.generated_at,
            "markets": list(self.markets),
            "counts": self.counts(),
            "params_source": self.params_source,
            "fetch": dict(self.fetch),
            "notes": list(self.notes),
            "signals": [signal_item.to_dict() for signal_item in self.signals],
        }


# --------------------------------------------------------------------------- #
# 单条策略：第 3、4 步
# --------------------------------------------------------------------------- #
def _failed(ref: StrategyRef, meta: Any, error: str, *,
            status: str = STATUS_FAILED,
            exc: Optional[BaseException] = None) -> StrategySignal:
    """构造一条失败/过期信号（带上策略自己声明的人读标签，报告才不用认识具体策略）。

    `exc`：原始异常。策略侧可能抛 `equity_candidates.SignalBlocked`（带 `kind` /
    `prev_advice`），这里把两者写进 `provenance`——失败邮件靠它区分「今天本来就不该有新信号」
    与「程序/口径异常」，不需要在邮件层再猜文案（2026-11-13 用户口径）。
    """
    kind = str(getattr(meta, "kind", "") or "unknown")
    label = str(getattr(meta, "label", "") or kind)
    sig = failed_signal(ref.name, kind, market=ref.market, error=error)
    sig.status = status
    sig.provenance.setdefault("label", label)
    sig.provenance.setdefault("market_inferred", bool(ref.market_inferred))
    fkind = str(getattr(exc, "kind", "") or "")
    if fkind:
        sig.provenance["failure_kind"] = fkind
    prev = getattr(exc, "prev_advice", None)
    if prev:
        sig.provenance["prev_advice"] = dict(prev)
    return sig


def _run_one(ref: StrategyRef, payload: s2_data.DataContext,
             params: Mapping[str, Any], *, fetch: bool,
             now: Optional[_dt.datetime], notes: List[str],
             progress: Any = None) -> StrategySignal:
    """跑一条策略（第 3 步 + 第 4 步），任何异常都转成该条信号的状态。

    `progress`（`inference.progress.StageLogger`）：推理链的 **3/4 计算因子** 与
    **4/4 计算候选股** 两段在这里埋点；`None` = 零输出。
    """
    try:
        meta = registry_mod.meta(ref.impl)
    except SystemExit as e:                             # 实现模块缺失 / 接口不全
        return _failed(ref, None, str(e))

    stage = {"cur": 3}
    try:
        if progress is not None:
            progress.start(3, "补齐因子面板 + 在线 IC")
        prepared = s3_strategy.prepare_derived(ref, payload, fetch=bool(fetch))
        for n in prepared:
            notes.append(f"{ref.name}：{n}")
        if prepared:
            payload.clear_cache()                          # 派生数据写完，旧切片可能已过期
        if progress is not None:
            progress.done(3)
            progress.start(4, "池内筛选 → 打分 → 取前 N")
        stage["cur"] = 4
        result = s3_strategy.run_strategy(ref, payload, asof=(payload.asof or None))
        if progress is not None:
            progress.done(4, f"{ref.name} {len(result.holdings)} 只")
    except SystemExit as e:
        if progress is not None:
            progress.fail(stage["cur"], str(e))
        return _failed(ref, meta, str(e), exc=e)
    except Exception as e:                              # noqa: BLE001  单条失败不影响其余
        # 「今天没有可靠数据」≠ 策略坏了：异常族在 `common/error/market.py`，
        # 一次 isinstance 判定即可（不再按模块级属性名嗅探）。
        # 2026-11-13 起两态：没有可执行数据也归 `failed`（error 里保留原因与补数命令）。
        if progress is not None:
            progress.fail(stage["cur"], f"{type(e).__name__}: {e}")
        if isinstance(e, MarketDataUnavailable):
            return _failed(ref, meta, str(e), exc=e)
        return _failed(ref, meta, f"{type(e).__name__}: {e}", exc=e)

    return s4_position.finalize(result, ref, meta, params=params, now=now)


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def run_daily_signals(*, market: str = "all", strategy: Optional[str] = None,
                      fetch: bool = True, params: Optional[Mapping[str, Any]] = None,
                      registry: Optional[Registry] = None, root: Optional[str] = None,
                      now: Optional[_dt.datetime] = None,
                      asof: Optional[str] = None,
                      refs: Optional[Sequence[StrategyRef]] = None,
                      progress: Any = None) -> RunReport:
    """跑一轮统一推理，返回 `RunReport`（**无落盘 / 无打印 / 无发信**）。

    `market`：`all` / `cn` / `hk` / `us`——按策略市场过滤（先解析 `strategy` 再过滤）。
    `strategy`：策略名或配置路径（语义同 `discover.resolve_targets`）。
    `refs`：**已解析好的策略列表**（`predict.py` 用 `discover.resolve_default` / `resolve_targets` 得到后直接传入，
      与 `strategy` 二选一）。这样「默认只跑一个策略」的语义由入口层决定，内核不重复猜。
    `fetch`：是否抓数（False = 只用已落盘数据；`scripts/predict_replay.py` 走这条路）。
    `asof`：**按指定交易日复现**（缺省 = 数据里最新一天）；透传给第 3 步的 `predict(asof=)`。
    `now`：注入当前时刻（自检用；缺省按市场时区取真实时间）。
    `progress`：`inference.progress.StageLogger`（推理四阶段进度）；`None` = 零输出，
      内核契约「无打印」不变（打印只由入口决定）。
    """
    path_text = dict(params) if params is not None else load_params()
    reg = registry if registry is not None else discover(root)
    refs = list(refs) if refs is not None else resolve_strategy_refs(strategy, reg=reg)

    report = RunReport(
        run_date=_dt.datetime.now().strftime("%Y%m%d"),
        generated_at=_dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        params_source=reg.params_source,
    )
    report.notes.extend(reg.notes)

    if market and str(market).lower() != "all":
        wanted = {market_name.strip().lower() for market_name in str(market).split(",") if market_name.strip()}
        kept = [run_item for run_item in refs if (run_item.market or "cn") in wanted]
        dropped = [run_item.name for run_item in refs if run_item not in kept]
        if dropped:
            report.notes.append(f"按市场 {sorted(wanted)} 过滤，跳过：{'、'.join(dropped)}")
        refs = kept
    report.markets = sorted({(run_item.market or "cn") for run_item in refs})
    for run_item in refs:
        report.output_dirs[run_item.name] = run_item.result_dir or os.path.dirname(run_item.config)

    # ① 抓数：需求来自各策略（本层不认识具体策略）
    if fetch:
        try:
            requests = [s3_strategy.fetch_request_of(run_item) for run_item in refs]
            report.fetch = s1_fetch.fetch(requests, notes=report.notes,
                                          progress=progress).to_dict()
        except SystemExit as e:
            report.notes.append(f"抓数未执行：{e}")
            report.fetch = {"skipped": f"抓数未执行：{e}"}
        except Exception as e:                          # noqa: BLE001  继续用已落盘数据
            report.notes.append(f"抓数异常（继续用已落盘数据）：{type(e).__name__}: {e}")
            report.fetch = {"skipped": f"抓数异常：{type(e).__name__}: {e}"}
    else:
        report.fetch = {"skipped": "--no-fetch：不抓数，只用已落盘数据"}
        if progress is not None:
            progress.skip(1, "--no-fetch")
            progress.skip(2, "--no-fetch")

    # ①′ 抓数写完盘 → **立刻作废门槛面板缓存**（2026-11-24 事故的直接堵漏点）。
    # 为什么：抓数计划阶段为算「按票名单」会先解一次池（`fetch_request` → `pool_codes`），
    # 那一刻盘上只有到上一交易日的数据，`resolve._METRIC_CACHE` 会把「截至昨日」的门槛
    # 矩阵缓存住；写盘后若仍命中该缓存，当日（t-1 口径）掩码整列为空 → 误报「当日池为空」。
    # 缓存本身按磁盘戳自校验（`wide_meta.field_stamp`），这里再主动清一次，省掉一次重算。
    try:
        from equity_candidates import resolve as pools_mod

        pools_mod.clear_metric_cache()
    except Exception as e:                              # noqa: BLE001  清缓存失败不影响推理
        report.notes.append(f"清门槛面板缓存失败（不影响本轮）：{type(e).__name__}: {e}")

    # ② 给数字：只读上下文（asof 之后不可见）
    payload = s2_data.build_data_context(refs, asof=asof, options=path_text)

    # ③④ 逐条：失败隔离
    for ref in refs:
        report.signals.append(
            _run_one(ref, payload, path_text, fetch=bool(fetch), now=now, notes=report.notes,
                     progress=progress))

    if not report.signals:
        report.notes.append("本次没有可跑的线上策略（predict/ 下需要有 <策略名>/predict.yaml）")
    return report


__all__ = ["RunReport", "run_daily_signals"]
