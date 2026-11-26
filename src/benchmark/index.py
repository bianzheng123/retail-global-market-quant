# -*- coding: utf-8 -*-
"""benchmark.index：基准的**唯一一个类** `Index`（不使用抽象基类、不使用子类）。

## 设计（2026-11-02 用户指定，2026-11-12 扩展）

> 「你就实现一个类，不要搞抽象基类，使用组合而不是继承来实现不同指数的行为。
>   并且类里面需要指明如何数据的获取。」

因此本模块只有 `Index` 一个类，基准之间的差异全部由**两个组合件**决定：

| 组合件 | 类型 | 决定什么 |
|---|---|---|
| `source: IndexDataSource` | dataclass（`benchmark/data_source.py`） | **数据怎么获取**：源接口名 / 落盘路径（引用 `data.store.paths` 常量）/ 候选代码 / loader / 补数入口 / 成分来源声明 |
| `compute: Callable` | 模块级纯函数（`benchmark/returns.py`） | **怎么算日收益**：收盘到收盘 / 池等权 / 周调仓 ETF |

**定义在配置里、算子在这里**（2026-11-12 用户决议）：有哪些基准、叫什么名字、抓哪些代码、
自建指数的门槛与守卫阶梯，全部在 `config/benchmark/{official_index.yaml, custom/*.yaml}`；
本包只保留「读配置 → 校验 → 造实例 → 算收益」。

新增一条基准 = 改配置（官方指数加一列表项；自建指数加一个 `custom/<名>.yaml`），**不改这里一行**。

## 统一接口（三类基准语义一致，调用方不再靠 kind 猜）

```
idx = benchmark.get("hs300")
idx.family                            # official / custom / custom_etf / runtime
idx.capabilities()                    # {close, frames, members, returns, nav, etf} 布尔矩阵
idx.spec()                            # {family, data{...}, members{mode,note,fetch_cmd}, compute{name,params}}
idx.close(trade_days)                 # (收盘价 Series, 实际代码)；非官方指数返回 (None, None)
idx.frames(trade_days)                # 量价宽表 DataFrame(open/high/low/close/vol/amount)
idx.members()                         # 逐日成分 {YYYYMMDD: [...]}；官方指数返回 {}（strict=True 报错说明）
idx.returns(trade_days, start, ctx)   # {日期: 日收益}
idx.nav(trade_days, start, ctx)       # {日期: 复利净值}（由 returns 复利的唯一实现）
idx.describe(ctx)                     # 数据来源 + 成分来源 + 能力矩阵 + 规模/覆盖度
idx.data_hint()                       # 缺数据时的完整报错文案（来源接口 + 补数命令）
```

## `members()` 的三族语义（2026-11-12 统一）

| family | 行为 |
|---|---|
| `custom` / `custom_etf` | 读本地池文件；缺文件且 `strict=True` → `SystemExit(data_hint())` |
| `runtime` | 不落盘：`members()` 直接报错并提示传 `IndexContext(pools=...)` |
| `official` | **本层不提供成分**：返回 `{}`；`strict=True` 报错说明「事实源=指数日线，官方指数不落成分」 |

## `strict` / `allow_fetch` 语义

| 调用方 | `strict` | 缺数据时 |
|---|---|---|
| 回测 / 训练（`s6_backtest`、`s5_composite/fit.py`） | `True` | 自动补数一次 → 仍缺则 `SystemExit` + `data_hint()` |
| 线上推理（`predict/predict.py`） | `False` | 返回 `None` / `{}`，调用方降级（择时退化为满仓）**且默认不联网** |

`allow_fetch` 缺省按 `strict` 推导（`strict=True` 才允许补数）；显式传 `False` 或设
`INDEX_AUTO_FETCH=0` 可全局关闭自动补数（`scripts/smoke.py` / `dev_check.py` 等校验路径必须关）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from benchmark.returns import OHLCV_COLUMNS
from benchmark.data_source import (
    MEMBERS_LOCAL_BUILD, MEMBERS_NOT_STORED, MEMBERS_RUNTIME_INJECT,
    IndexDataSource, capabilities_of, load_official_frame,
)
from benchmark.auto_fetch import fetch_enabled


@dataclass
class IndexContext:
    """计算基准所需的运行时数据（只有 `runtime` 会用到，自建指数的量价代理也会读 `panels`）。

    · `pools`      当天生效的池名单（`runtime` = 当前实验池等权用）
    · `ret_panel`  A 股日收益宽表（池等权用）
    · `panels`     逻辑名 → 全市场量价宽表（`open/high/low/close/vol/amount`，日期 × 股票）。
      **非空** → 自建指数产出「保形代理量价」（价格水平仍用净值，日内形状借成分等权聚合）；
      **空 / None** → 保持 close-only（线上 `predict` 链路、`strict=False` 降级路径）。
      由调用方装载（`data.store.wide_store`）后注入 —— `benchmark` 层不 import 采集层。
    """

    pools: Optional[dict] = None
    ret_panel: Optional[pd.DataFrame] = None
    panels: Optional[Mapping[str, pd.DataFrame]] = None


def proxy_ohlcv_frame(frame: pd.DataFrame, agg: pd.DataFrame) -> pd.DataFrame:
    """把成分聚合价「保形映射」到净值上（`_frames_from_returns` 的数学核心，可单测）。

    `frame`：含 `close`（= 指数复利净值）的 DataFrame，index = 交易日；
    `agg`：`benchmark.returns.aggregate_ohlcv` 的输出（成分等权聚合价 + 求和量能）。
    返回六列 `open/high/low/close/vol/amount`；**`close` 逐位不变**（基准收益口径不动）。
    """
    nav = frame["close"].astype("float64")
    ref = agg["close"].astype("float64").mask(agg["close"] == 0)   # 0 → 缺数，防 inf
    out = frame.copy()
    out["high"] = nav * (agg["high"] / ref)
    out["low"] = nav * (agg["low"] / ref)
    out["open"] = nav.shift(1) * (agg["open"] / ref.shift(1))
    # 首个有效日没有 prev：退化为「当日形状」（nav × open/close）
    out["open"] = out["open"].fillna(nav * (agg["open"] / ref))
    # 保序修正：high/low 与 close 的有效样本集合可能不同（个别票某列缺数），均值后偶尔
    # 出现 high 略低于 close 的千分之几 —— 拉回定义域，避免 range_pos > 1 之类的越界。
    # NaN 会原样传播（`np.maximum` 不 skipna）。
    close_v = out["close"].to_numpy()
    out["high"] = pd.Series(np.maximum(out["high"].to_numpy(), close_v),
                            index=out.index, dtype="float64")
    out["low"] = pd.Series(np.minimum(out["low"].to_numpy(), close_v),
                           index=out.index, dtype="float64")
    out["vol"] = agg["vol"]
    out["amount"] = agg["amount"]
    return out[list(OHLCV_COLUMNS)]


@dataclass(frozen=True)
class Index:
    """一个对照基准（官方指数 / 自建池指数 / 运行时池）。"""

    key: str                            # 配置取值（`backtest.benchmark_pool` / `backtest.timing_bench`）
    label: str                          # 中文展示名（报告与结果 json 用，逐字沿用现行文案）
    market: str                         # "cn" / "us"
    source: IndexDataSource             # 组合件①：数据怎么获取
    compute: Callable                   # 组合件②：日收益怎么算
    # 人话构造口径：自建指数/模拟 ETF 从 `config/benchmark/custom/<名>.yaml` 的 `description`
    # 透传过来，报告「§1 口径与边界」原样注入；官方指数留空。
    # **不参与计算、不进 `describe()`**（结果 json 的键集合保持不变）。
    description: str = ""

    # ------------------------------------------------------------------ #
    # 行为分组 / 能力矩阵 / 统一自描述（2026-11-12）
    # ------------------------------------------------------------------ #
    @property
    def family(self) -> str:
        """行为分组：`official` / `custom` / `custom_etf` / `runtime`。"""
        return self.source.effective_family()

    def capabilities(self) -> dict:
        """能力矩阵（供报告与报错文案用，调用方不必再判 `source.kind`）。"""
        caps = capabilities_of(self.source.kind)
        caps["etf"] = bool(getattr(self.compute, "etf_params", None))
        # 运行时池的成分只能由调用方注入，独立调用 `members()` 拿不到 → 声明为 False
        if self.source.effective_members_mode() == MEMBERS_RUNTIME_INJECT:
            caps["members"] = False
        return caps

    def spec(self) -> dict:
        """统一自描述：行为分组 + 数据怎么来 + 成分怎么来 + 收益怎么算。

        报告、`scripts/fetch.py index-list`、报错文案都读它；**口径只在这里汇总一次**。
        """
        etf = getattr(self.compute, "etf_params", None)
        if etf:
            compute = {"name": "etf_weekly", "params": dict(etf)}
        elif self.source.kind == "official_parquet":
            compute = {"name": "official_close", "params": {}}
        else:
            compute = {"name": "pool_equal_weight", "params": {}}
        return {
            "family": self.family,
            "data": {
                "kind": self.source.kind,
                "interface": self.source.interface,
                "path_const": self.source.path_const,
                "path_template": self.source.path_template,
                "candidates": list(self.source.candidates),
                "fetch_cmd": self.source.fetch_cmd,
                "frozen": bool(self.source.frozen),
                "note": self.source.note,
            },
            "members": {
                "mode": self.source.effective_members_mode(),
                "note": self.source.members_note,
                "fetch_cmd": self.source.member_fetch_cmd,
            },
            "compute": compute,
        }

    # ------------------------------------------------------------------ #
    # 数据来源（对外可读：报告/结果文件要能说清「这条线是哪来的」）
    # ------------------------------------------------------------------ #
    def path(self, code: Optional[str] = None) -> str:
        """落盘路径；官方指数按候选代码解析（缺省取第一个候选）。"""
        if self.source.kind == "official_parquet":
            code_text = code or (self.source.candidates[0] if self.source.candidates else "")
            return self.source.path(code=code_text)
        return self.source.path()

    def available(self) -> bool:
        """数据是否已落盘（**不触发补数**、不读大文件）。"""
        kind = self.source.kind
        if kind == "runtime":
            return False
        if kind == "official_parquet":
            return any(os.path.exists(self.source.path(code=code_text)) for code_text in self.source.candidates)
        path_text = self.path()
        return bool(path_text) and os.path.exists(path_text)

    def describe(self, ctx: Optional[IndexContext] = None, *, strict: bool = False) -> dict:
        """数据来源 + 成分来源 + 能力矩阵 + 规模/覆盖度（写进结果 json 与报告标注）。

        **只增键不改键**：`kind` / `interface` / `path` / `path_const` / `frozen` / `etf` /
        `n_dates` / `last_date` / `n_members` 逐字保留（历史结果 json 与报告消费它们）。
        """
        out = {"key": self.key, "label": self.label, "market": self.market,
               "available": self.available(), "path": self.path(),
               "family": self.family, "capabilities": self.capabilities(),
               "members": self.spec()["members"],
               **self.source.describe()}
        # 模拟 ETF：调仓单位 / 成本率等口径由计算函数自带（`compute.etf_params`），
        # 结果文件与报告据此说明「这条线扣了多少成本」，不让口径只活在代码里。
        etf = getattr(self.compute, "etf_params", None)
        if etf:
            out["etf"] = dict(etf)
        if self.source.kind == "pool_parquet" and out["available"]:
            members = self.members(strict=strict, allow_fetch=False)
            last = max(members) if members else ""
            out.update(n_dates=len(members), last_date=last,
                       n_members=len(members.get(last, [])) if last else 0)
        return out

    def data_hint(self) -> str:
        """缺数据时的完整说明（来源接口 → 期望文件 → 试过的代码 → 补数命令）。"""
        source_obj = self.source
        if source_obj.kind == "runtime":
            return (f"[index] 缺对照基准 {self.key}（{self.label}）：{source_obj.interface}\n"
                    f"  该基准不读盘，调用时必须传 IndexContext(pools=...)："
                    f"idx.returns(days, start, IndexContext(pools=pools, ret_panel=ret_panel))")
        lines = [f"[index] 缺对照基准 {self.key}（{self.label}）：{source_obj.interface}"]
        if self.path():
            lines.append(f"  期望文件：{self.path()}")
        if source_obj.candidates:
            lines.append(f"  试过代码：{list(source_obj.candidates)}")
        if source_obj.frozen:
            lines.append("  ⚠️ 该数据集已冻结（不再刷新），无法自动补数；"
                         "请从备份恢复该文件，或改 backtest.benchmark_pool 用别的基准")
        elif source_obj.fetch_cmd:
            lines.append(f"  补数命令：{source_obj.fetch_cmd}")
        if not source_obj.fetcher:
            lines.append(f"  自动补数：未登记取数接口（{source_obj.interface} 需人工处理）")
        elif not fetch_enabled():
            lines.append("  自动补数：已关闭（环境变量 INDEX_AUTO_FETCH=0）")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # 数据装配（含自动补数）
    # ------------------------------------------------------------------ #
    def _ok(self, payload: Any) -> bool:
        kind = self.source.kind
        if kind == "official_parquet":
            return (payload is not None and payload[0] is not None and len(payload[0]) > 0)
        if kind in ("pool_parquet", "runtime"):
            return bool(payload)
        return payload is not None and len(payload) > 0

    def _load(self, days: Optional[Sequence[str]], ctx: Optional[IndexContext]) -> Any:
        payload = self.source.loader(self.source, ctx) if self.source.loader else None
        if self.source.kind == "official_parquet" and payload is not None:
            close, code = payload
            if close is not None and days is not None:
                close = close.reindex(list(days)).ffill()
            payload = (close, code)
        return payload

    def _can_fetch(self, allow_fetch: Optional[bool], strict: bool) -> bool:
        if allow_fetch is None:
            allow_fetch = bool(strict)
        return bool(allow_fetch) and bool(self.source.fetcher) \
            and not self.source.frozen and fetch_enabled()

    def _payload(self, days: Optional[Sequence[str]], ctx: Optional[IndexContext],
                 *, strict: bool, allow_fetch: Optional[bool]) -> Any:
        payload = self._load(days, ctx)
        if self._ok(payload):
            return payload
        if self._can_fetch(allow_fetch, strict):
            if self.source.fetcher():                            # 只尝试一次，不重试
                payload = self._load(days, ctx)
                if self._ok(payload):
                    return payload
        if strict:
            raise SystemExit(self.data_hint())
        return None

    # ------------------------------------------------------------------ #
    # 对外：成分 / 收盘价 / 日收益 / 净值 / 量价帧
    # ------------------------------------------------------------------ #
    def members(self, *, strict: bool = False, allow_fetch: Optional[bool] = None) -> dict:
        """逐日成分 `{YYYYMMDD: [ts_code]}` —— **三族统一语义**（见模块 docstring 表）。

        · 自建指数：读本地池文件（缺文件 `strict=True` → `SystemExit(data_hint())`）；
        · 运行时池：不落盘，直接报错并提示传 `IndexContext(pools=...)`；
        · 官方指数：**本层不提供成分**，返回 `{}`；`strict=True` 时报错说明事实源是指数日线。
        """
        mode = self.source.effective_members_mode()
        if mode == MEMBERS_LOCAL_BUILD:
            payload = self._payload(None, None, strict=strict, allow_fetch=allow_fetch)
            return payload or {}
        if mode == MEMBERS_RUNTIME_INJECT:
            raise SystemExit(
                f"[index] {self.key}（{self.label}）是运行时池：成分不落盘。\n"
                f"  调用方须传 IndexContext(pools=...)："
                f"idx.returns(days, start, IndexContext(pools=pools, ret_panel=ret_panel))")
        # not_stored：官方指数
        if strict:
            raise SystemExit(
                f"[index] {self.key}（{self.label}）不提供成分：官方指数的事实源只有指数日线"
                f"（{self.source.interface}），本项目**不落盘、不重建**官方指数成分"
                f"（2026-11-12 用户决议）。\n"
                f"  需要逐日成分请改用自建指数（config/benchmark/custom/*.yaml）"
                f"或调用方自己的候选池。")
        return {}

    def close(self, trade_days: Optional[Sequence[str]] = None, *,
              strict: bool = True, allow_fetch: Optional[bool] = None) -> Any:
        """官方指数收盘价 `(Series, code)`（对齐 `trade_days` 前向填充）；池类返回 `(None, None)`。"""
        if self.source.kind != "official_parquet":
            return None, None
        payload = self._payload(trade_days, None, strict=strict, allow_fetch=allow_fetch)
        if payload is None:
            return None, None
        return payload[0], payload[1]

    def frames(self, trade_days: Optional[Sequence[str]] = None, *,
               strict: bool = True, allow_fetch: Optional[bool] = None,
               ctx: Optional[IndexContext] = None) -> Any:
        """择时因子的**量价宽表**入口 `DataFrame`。

        两类对象、两种精度：

        | kind | 可用列 | 说明 |
        |---|---|---|
        | `official_parquet` | open/high/low/close/vol/amount | 官方指数日线（对齐 `trade_days` 前向填充） |
        | `pool_parquet` / `runtime` | 只有 `close`；**ctx.panels 非空时六列齐全（保形代理）** | 自建指数没有自己的报价：日收益 → 复利净值（`close`，逐位不变），其余列由成分等权聚合的形状映射而来。必须传 `ctx = IndexContext(pools=…, ret_panel=…)` |

        自建指数在 `ctx.panels` 为空时使用依赖 high/low/vol 的因子，`timings.context.col()` 会当场报错并列出可用因子。
        """
        kind = self.source.kind
        if kind in ("pool_parquet", "runtime"):
            return self._frames_from_returns(trade_days, ctx=ctx, strict=strict,
                                             allow_fetch=allow_fetch)
        if kind != "official_parquet":
            raise SystemExit(
                f"[index] {self.key} 没有量价宽表（kind={kind}），不能作为择时对象。\n"
                "  可选：hs300 / zz500 / zz1000 / zz2000 / spx（OHLCV）或 "
                "smallFreeCapLiq / smallcap / smallcap500（只有 close）。\n"
                "  模拟 ETF（*_etf）只作对照基准，不参与择时（2026-11-13 起写死）")

        def _get() -> Any:
            panel_df = load_official_frame(self.source, None)
            if panel_df is not None and trade_days is not None:
                panel_df = panel_df.reindex(list(trade_days)).ffill()
            return panel_df

        panel_df = _get()
        if panel_df is not None and len(panel_df):
            return panel_df
        if self._can_fetch(allow_fetch, strict):
            if self.source.fetcher() and (panel_df := _get()) is not None and len(panel_df):
                return panel_df
        if strict:
            raise SystemExit(self.data_hint())
        return None

    def _frames_from_returns(self, trade_days: Any, *, ctx: Any, strict: bool, allow_fetch: Any) -> Any:
        """池类指数 → 量价帧（`close` = 指数复利净值；其余列可选「保形代理」）。

        ## 两种模式

        | `ctx.panels` | 返回列 | 说明 |
        |---|---|---|
        | 空 / None | `close` | 只有净值（历史行为，逐位不变） |
        | 非空 | `open/high/low/close/vol/amount` | 见下方「保形代理」 |

        `ctx.panels` 为空时依赖 high/low/vol 的因子在 `TimingContext.col()` 当场报错
        （这是线上 `predict` 链路的现状：只装配官方指数，不装载全市场宽表）。

        ## 保形代理（2026-11-06）

        自建指数没有自己的报价，但**成分有**。调用方把全市场宽表注入 `ctx.panels` 后，
        这里用「价格水平 = 净值、日内形状 = 成分等权聚合计价」合成六列::

            close_t  = nav_t                                     # 逐位不变（基准收益口径不动）
            high_t   = nav_t     × agg_high_t / agg_close_t
            low_t    = nav_t     × agg_low_t  / agg_close_t
            open_t   = nav_{t-1} × agg_open_t / agg_close_{t-1}
            vol_t / amount_t = Σ 成分（求和）

        个股恒有 `high ≥ close ≥ low`，等权均值保序 → 指数上同样成立，`atr`/`range_pos`/
        `dmi`/`kdj` 不会算出荒谬值。**close 仍是「每日成分等权再平衡、无成本」的复利净值**
        （`equal_weight_pool_returns`），不是聚合收盘价 —— 所以 `smallFreeCapLiq` 作为基准 /
        超额分母的历史结论不受影响。

        未覆盖的交易日（指数开始之前 / 缺收益）保持 NaN（= 预热期，落 `default_pos`），
        不填 0（填 0 会让净值走平，滚动分位把它当成真实信息）。聚合价缺数据时对应列同样
        为 NaN，因子走 `default_pos` 兜底，绝不伪造。
        """
        if ctx is None:
            raise SystemExit(
                f"[index] {self.key}（kind={self.source.kind}）没有量价表，"
                "只能用「日收益 → 复利净值」装成量价帧，调用时必须传指数上下文：\n"
                "  idx.frames(days, ctx=IndexContext(pools=pools, ret_panel=ret_panel))\n"
                "  要 open/high/low/vol/amount 还需在 ctx.panels 注入全市场量价宽表\n"
                "  （见 benchmark/custom/panel_columns.py::OHLCV_PANELS）；官方宽基（hs300/zz500/zz1000/zz2000）不需要 ctx")
        days = [str(day_text) for day_text in (trade_days or [])]
        if not days:
            raise SystemExit(
                f"[index] {self.key}.frames() 需要显式传 trade_days（自建指数没有独立交易日历）")
        rets = self.returns(days, days[0], ctx, strict=strict, allow_fetch=allow_fetch)
        if not rets:
            if strict:
                raise SystemExit(self.data_hint())
            return None
        source_obj = pd.Series(rets, dtype="float64").reindex(pd.Index(days))
        nav = (1.0 + source_obj.fillna(0.0)).cumprod()
        nav[source_obj.isna()] = float("nan")          # 未覆盖日 → NaN（预热/缺数据，不伪造平盘）
        frame = pd.DataFrame({"close": nav}, index=pd.Index(days))
        panels = getattr(ctx, "panels", None)
        if panels:
            return self._proxy_ohlcv(frame, days, ctx, panels)
        return frame

    def _proxy_ohlcv(self, frame: pd.DataFrame, days: Any, ctx: Any, panels: Any) -> pd.DataFrame:
        """把成分聚合价「保形映射」到净值上（口径见 `_frames_from_returns`）。"""
        from benchmark.returns import aggregate_ohlcv

        agg = aggregate_ohlcv(getattr(ctx, "pools", None) or {}, days, panels)
        return proxy_ohlcv_frame(frame, agg)

    def returns(self, trade_days: Sequence[str], start: str,
                ctx: Optional[IndexContext] = None, *,
                strict: bool = True, allow_fetch: Optional[bool] = None) -> Dict[str, float]:
        """日收益 `{日期: 日收益}`（`start` 之前的日期不出）。"""
        payload = self._payload(trade_days, ctx, strict=strict, allow_fetch=allow_fetch)
        if payload is None:
            return {}
        return self.compute(list(trade_days), start, payload, ctx, self.key)

    def nav(self, trade_days: Sequence[str], start: str,
            ctx: Optional[IndexContext] = None, *,
            strict: bool = True, allow_fetch: Optional[bool] = None) -> Dict[str, float]:
        """复利净值 `{日期: 净值}`（由 `returns` 复利，唯一实现）。"""
        rets = self.returns(trade_days, start, ctx, strict=strict, allow_fetch=allow_fetch)
        nav: Dict[str, float] = {}
        acc = 1.0
        for table_name in sorted(rets):
            acc *= 1.0 + float(rets[table_name])
            nav[table_name] = acc
        return nav


__all__ = ["Index", "IndexContext", "proxy_ohlcv_frame"]
