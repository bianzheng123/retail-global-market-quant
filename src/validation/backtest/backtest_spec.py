# -*- coding: utf-8 -*-
"""validation.backtest.backtest_spec：回测**配置的唯一入口**（`BacktestSpec`）。

设计边界：本模块只有常量与配置校验，**不 import torch / pandas / data**，
可被任意脚本（含无 GPU 环境）安全导入——真正的设备检查发生在
`validation.backtest.panel.MarketPanel` 构造时，不是 import 时（保证 `scripts/smoke.py`
的 import 面检查在无卡机器上仍能通过）。

## 杠杆口径（2026-11-02 用户决议）

  · `allow_leverage=False`（缺省）→ 有效门限恒为 **1.0**，`max_leverage` 不生效；
  · `allow_leverage=True` → 有效门限 = `max_leverage`（缺省 **1.5**，A 股两融 1:1 更宽松的保守档）；
  · 融资成本：**借款额 = max(0, 总仓位 − 1)**，按 `margin_rate / 252` 逐日计提；
    `margin_rate` 是**固定常量**（`config/validation/backtest/engine.yaml::leverage.margin_rate`，
    A 股 8% / 美股 7.8%），实验不可覆盖（2026-11-13 起 `backtest.margin_rate` 已注销）；
  · **不做强平、不做保证金维持比例**——超限只做「等比缩放目标权重 + 告警日志」，不中断回测。

## 为什么超限是「缩放 + 告警」而不是报错

用户 2026-11-02 明确要求：`目标权重和 > 门限` 时 **log 提醒并按比例降低杠杆**。
等比缩放（`w_i × k`，`k = 门限 / Σw`）保持组合内部相对结构不变，是「不改变策略意图的
最小修正」；报错会让整条网格因为个别交易日的一组权重报废，不符合批量回测的使用方式。

## 配置文件

`from_mapping()` 读 `train.yaml` 的 `backtest` 块（字段字典见
`experiment/keep/train_template/equity_selection/`）；`from_yaml()` 供独立回测脚本读一份小 yaml
（文件可整份就是 backtest 块，也可带 `backtest:` 子块）。


📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/backtest/backtest_spec.py
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Mapping, Optional

from common.util.spec_base import SpecBlock

# 常量真身在 `validation.backtest.params`（唯一读 `config/validation/backtest/{engine,targets}.yaml` 的模块）；
# 本模块只 re-export，保持 `from validation.backtest.backtest_spec import MAX_LEVERAGE` 等旧调用可用。
from validation.backtest.params import (MAX_LEVERAGE, NO_TRADE_BAND,  # noqa: F401
                                        margin_rate_for)

#: 合法成交口径（`fill_at`）。
#:
#: 四档的差别是「**信号日 → 执行日** 的偏移」+「成交价」两个维度：
#:
#: | 口径 | 执行日 | 成交价 | 当日收益归属 |
#: |---|---|---|---|
#: | `next_open`（缺省） | 信号日 + 1 | 开盘价 | 隔夜段旧仓、日内段新仓 |
#: | `same_close` | **信号日**（偏移 0） | 收盘价 | 全天旧仓，收盘后调仓 |
#: | `breakout_close` | 信号日 + 1 | 收盘价 | 全天旧仓，收盘后调仓 |
#: | `intraday` | 信号日 + 1 | 盘中触发价 | 逐票分价 |
#:
#: ⚠️ `same_close` 是 **MOC 假设**（收盘价成交）：信号仍只用不晚于信号日的数据，
#: 因此**无信息泄漏**，但实盘无法在盘中确知收盘价 → **禁止用于 `predict/` 实盘路径**，
#: 换仓日判定遇到它会直接报错（见 `equity_selection/multifactor/predict/predict.py`）。
FILL_AT_CHOICES = ("next_open", "same_close", "breakout_close", "intraday")

#: 执行日偏移的**唯一定义处**：`0` = 执行日就是信号日，`1` = 下一交易日。
#:
#: 为什么要集中一张表：成交价（`fills/`）与执行日（`calendar/`）分属两个模块，
#: 曾经出现「成交价改成收盘、执行日仍 +1」的错位（同一档位两种含义）。任何新增口径
#: 必须同时在这里登记，`IterationCalendar(exec_offset=...)` 只消费这张表。
EXEC_OFFSET = {"next_open": 1, "same_close": 0, "breakout_close": 1, "intraday": 1}

#: 合法仓位实现方式（`position_mode`）
POSITION_MODE_CHOICES = ("rebalance", "scale_returns")
#: 合法空目标语义（`empty_target`）
EMPTY_TARGET_CHOICES = ("noop", "liquidate")


def _as_bool(raw_value: Any, key: str) -> bool:
    """配置里的「是/否」：接受 bool / 0/1 / 常见字符串（YAML 里手写 'false' 也能懂）。"""
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, (int, float)):
        return bool(raw_value)
    spec_item = str(raw_value).strip().lower()
    if spec_item in ("1", "true", "yes", "y", "on"):
        return True
    if spec_item in ("0", "false", "no", "n", "off", ""):
        return False
    raise SystemExit(f"[validation.backtest.backtest_spec] {key}={raw_value!r} 不是布尔值（写 true / false）")


def _as_float(raw_value: Any, key: str, lo: float, hi: float) -> float:
    try:
        spec_item = float(raw_value)
    except (TypeError, ValueError):
        raise SystemExit(f"[validation.backtest.backtest_spec] {key}={raw_value!r} 不是数字")
    if not (lo <= x <= hi):
        raise SystemExit(f"[validation.backtest.backtest_spec] {key}={x} 越界：应在 [{lo}, {hi}] 之间")
    return x


@dataclass(frozen=True)
class StopLossSpec(SpecBlock):
    """`strategy.stop_loss`：个股止损（**只在回测执行**，实盘需人工）。"""

    enabled: Annotated[bool | list[bool] | None, "开关；写 [false, true] = 关/开两档成网格"] = None
    pct: Annotated[float | list[float] | None, "单边跌幅阈值（如 0.08）；写数组=网格"] = None
    mode: Annotated[str | None,
                    "止损口径：ma_break / fixed_pct / ma_break_or_fixed（财报支线用）"] = None
    fixed_pct: Annotated[float | None,
                         "强制单票止损幅度（收盘较入场价亏损达到该比例即平仓）"] = None





@dataclass(frozen=True)
class UsCostSpec(SpecBlock):
    """`backtest.us_cost`：美股按笔成本模型（真身 `config/validation/backtest/cost.yaml::us_brokers`）。"""

    broker: Annotated[str | None, "券商模型：futu（唯一实现）"] = None
    slippage_bps: Annotated[float | None, "滑点（单边 bp）"] = None


@dataclass(frozen=True)
class BacktestSpec:
    """回测配置（不可变；用 `replace(spec, cost=...)` 派生变体，便于 batch 网格）。

    字段分组：
      成本与杠杆 : cost / allow_leverage / max_leverage / margin_rate
      成交与仓位 : fill_at / fill_to_full / empty_target / position_mode
      风险       : stop_loss / delist_recovery / no_trade_band
      现金腿     : cash_cost
      输出       : collect_trades / verbose
    """

    # ---- 配置面（train.yaml 的 `backtest` 块；执行态只读、不参与记账）----
    benchmark_pool: Optional[Any] = None   # 对照组（pool / smallFreeCapLiq / hs300 …，可多选）
    primary_benchmark: Optional[str] = None  # 主要比较基准（超额的分母）
    timing_bench: Optional[Any] = None     # 择时信号绑定的周期载体（信号输入，不是对照组）
    us_cost: Optional[UsCostSpec] = None   # 美股按笔成本模型（只对 market=us 生效）
    account_size: Optional[float] = None   # 账户规模（美元）：单笔金额 = account_size / n_holdings
    stop_fill: Optional[str] = None        # 止损成交时刻：next_open / intraday

    # ---- 成本与杠杆 ----
    cost: float = 0.002                    # 对称单边费率（`cost.resolve_cost` 的结果）
    #: 逐项成本计划（2026-11-03）：`{comm_rate, reg_rate, stamp_rate, min_commission, ...}`。
    #: 非 None 时引擎走**逐票计费**（买卖分离 + 单笔最低佣金），`cost` 仅作展示/兼容。
    cost_plan: Optional[dict] = None
    allow_leverage: bool = False           # 是否允许总仓位 > 1（False 时门限视作 1.0）
    max_leverage: float = MAX_LEVERAGE     # 总仓位上限（超限 → 等比缩放 + 告警）
    # 融资年化利率（借款额逐日计息）。**生产路径一律由 `from_mapping(market=…)` 注入
    # config/validation/backtest/engine.yaml::leverage.margin_rate（按市场分档）**；
    # 这里的 0.0 只服务「直接构造」的测试/引擎内部调用（实验配置里写 margin_rate 已是未知字段）。
    margin_rate: float = 0.0

    # ---- 成交与仓位 ----
    #: 成交口径（`FILL_AT_CHOICES`）：缺省 `next_open` = 信号日收盘出信号、**次日开盘**成交。
    #: `same_close` = 信号日当天收盘成交（MOC 假设，仅回测可用，见常量处说明）。
    fill_at: str = "next_open"
    fill_to_full: bool = True              # 买不进的权重是否摊给当日可买标的
    empty_target: str = "noop"             # noop（当日无信号）| liquidate（全部平仓）
    position_mode: str = "rebalance"       # rebalance（真实调仓）| scale_returns（旧口径收益乘数）

    # ---- 风险 ----
    #: 个股止损：既可写数值（累计跌幅），也可写 `StopLossSpec` 块（`{enabled, pct, ...}`）；
    #: `__post_init__` 把它**归一成数值**（块里 `enabled: false` / 无 `pct` → None），
    #: 引擎因此只认一个数值口径（止损模式的完整语义留给止损片）。
    stop_loss: Optional[Any] = None
    delist_recovery: float = 0.0           # 退市回收率：0=归零，1=按成本全额收回
    no_trade_band: float = NO_TRADE_BAND   # |Δw| 低于此值不交易（0 = 关闭）

    # ---- 现金腿 ----
    cash_cost: bool = True                 # 资金进出停泊资产是否计一次换手成本

    # ---- 输出 ----
    collect_trades: bool = True            # 是否组装 trade_log（batch 大网格可关掉省内存）
    verbose: bool = True

    # ------------------------------------------------------------------ #
    # 派生值
    # ------------------------------------------------------------------ #
    @property
    def effective_max_leverage(self) -> float:
        """实际生效的总仓位门限：未开杠杆恒为 1.0（`max_leverage` 被忽略）。"""
        return float(self.max_leverage) if self.allow_leverage else 1.0

    @property
    def effective_margin_rate(self) -> float:
        """实际生效的融资年化利率：未开杠杆恒为 0（不留「隐性融资成本」）。"""
        return float(self.margin_rate) if self.allow_leverage else 0.0

    def exec_offset(self) -> int:
        """执行日相对信号日的偏移（`0` = 当天成交，`1` = 下一交易日）。

        由 `fill_at` 唯一推导（见 `EXEC_OFFSET`）；`IterationCalendar` 只消费它，
        **不允许**在别处再写一份「哪档是 +0、哪档是 +1」的分支。
        """
        return int(EXEC_OFFSET[self.fill_at])

    # ------------------------------------------------------------------ #
    # 构造 / 校验
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        """启动期校验：非法枚举值/越界数值**在这里就失败**，不要等到回测跑到一半。

        `stop_loss` 同时接受数值与 `StopLossSpec` 块：块在这里**归一成数值**，
        避免引擎里出现「有时是 float、有时是 block」的分支。
        """
        sl = self.stop_loss
        if sl is not None and not isinstance(sl, (int, float)):
            # 先读属性（`SpecBlock` 直接构造时 `_present` 为空，`.get()` 会返回 None），
            # 再退回映射读法（纯 dict 形式的配置）。
            enabled = getattr(sl, "enabled", None)
            pct = getattr(sl, "pct", None)
            if isinstance(sl, Mapping):
                enabled = sl.get("enabled", enabled)
                pct = sl.get("pct", pct)
            if enabled is None:
                enabled = True
            if isinstance(enabled, (list, tuple)):
                enabled = bool(enabled[0]) if enabled else True
            if isinstance(pct, (list, tuple)):
                pct = pct[0] if pct else None
            object.__setattr__(self, "stop_loss", None if (enabled is False or pct is None)
                               else float(pct))
        if self.fill_at not in FILL_AT_CHOICES:
            raise SystemExit(f"[validation.backtest.backtest_spec] fill_at={self.fill_at!r} 非法"
                             f"（可选 {list(FILL_AT_CHOICES)}）")
        if self.position_mode not in POSITION_MODE_CHOICES:
            raise SystemExit(f"[validation.backtest.backtest_spec] position_mode={self.position_mode!r} 非法"
                             f"（可选 {list(POSITION_MODE_CHOICES)}）")
        if self.empty_target not in EMPTY_TARGET_CHOICES:
            raise SystemExit(f"[validation.backtest.backtest_spec] empty_target={self.empty_target!r} 非法"
                             f"（可选 {list(EMPTY_TARGET_CHOICES)}）")
        if not (0.0 <= float(self.cost) < 1.0):
            raise SystemExit(f"[validation.backtest.backtest_spec] cost={self.cost} 越界：单边费率应在 [0, 1)")
        if not (1.0 <= float(self.max_leverage) <= 5.0):
            raise SystemExit(f"[validation.backtest.backtest_spec] max_leverage={self.max_leverage} 越界："
                             f"应在 [1.0, 5.0]（1.0 = 不加杠杆；A 股两融上限 2.0）")
        if not (0.0 <= float(self.margin_rate) <= 1.0):
            raise SystemExit(f"[validation.backtest.backtest_spec] margin_rate={self.margin_rate} 越界："
                             f"年化利率应在 [0, 1]（如 0.08 = 8%）")
        if not (0.0 <= float(self.delist_recovery) <= 1.0):
            raise SystemExit(f"[validation.backtest.backtest_spec] delist_recovery={self.delist_recovery} 越界："
                             f"应在 [0, 1]（0 = 退市即归零）")
        if not (0.0 <= float(self.no_trade_band) < 1.0):
            raise SystemExit(f"[validation.backtest.backtest_spec] no_trade_band={self.no_trade_band} 越界："
                             f"应在 [0, 1)（0 = 关闭）")
        if self.stop_loss is not None:
            sl = float(self.stop_loss)
            if not (0.0 < sl < 1.0):
                raise SystemExit(f"[validation.backtest.backtest_spec] stop_loss={self.stop_loss} 越界："
                                 f"应为 (0, 1) 的正数（累计跌幅），或 None 关闭")

    # ------------------------------------------------------------------ #
    # 从配置构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_mapping(cls, spec_cfg: Optional[Mapping[str, Any]], *,
                     market: str = "cn", **overrides: Any) -> "BacktestSpec":
        """从 `train.yaml` 的 `backtest` 块（或任意 mapping）构造。

        只认本类字段 + `cost` 的档位写法（`'0.2%'` / `'structured'` / 数字）。
        未出现的键用缺省值；未知键**不报错**（`backtest` 块里还有 `split_ratio` /
        `benchmark_pool` / `timing_bench` 等消费方在别处的字段）。

        `market`：取融资年化利率用（`cn` 8% / `us` 7.8%，真身
        `config/validation/backtest/engine.yaml::leverage.margin_rate`）。实验**不能**覆盖该值
        （`backtest.margin_rate` 已从字段注册表注销），但本方法仍接受显式传入（引擎级测试用）。
        """
        from validation.backtest import cost as cost_mod

        spec_cfg = dict(spec_cfg or {})
        kwargs: dict[str, Any] = {}
        if spec_cfg.get("cost") is not None:
            kwargs["cost"] = cost_mod.resolve_cost(spec_cfg.get("cost"))
        if spec_cfg.get("allow_leverage") is not None:
            kwargs["allow_leverage"] = _as_bool(spec_cfg.get("allow_leverage"), "allow_leverage")
        if spec_cfg.get("max_leverage") is not None:
            kwargs["max_leverage"] = _as_float(spec_cfg.get("max_leverage"), "max_leverage", 1.0, 5.0)
        if spec_cfg.get("margin_rate") is not None:
            kwargs["margin_rate"] = _as_float(spec_cfg.get("margin_rate"), "margin_rate", 0.0, 1.0)
        else:
            kwargs["margin_rate"] = margin_rate_for(market)
        if spec_cfg.get("no_trade_band") is not None:
            kwargs["no_trade_band"] = _as_float(spec_cfg.get("no_trade_band"),
                                                "no_trade_band", 0.0, 1.0)
        if spec_cfg.get("stop_loss") is not None:
            raw_sl = spec_cfg.get("stop_loss")
            if not isinstance(raw_sl, (int, float, str)):
                kwargs["stop_loss"] = raw_sl          # 块形式：交给 `__post_init__` 归一
            else:
                kwargs["stop_loss"] = _as_float(raw_sl, "stop_loss", 1e-6, 1.0)
        for key in ("benchmark_pool", "primary_benchmark", "timing_bench",
                    "account_size", "stop_fill"):
            if spec_cfg.get(key) is not None:
                kwargs[key] = spec_cfg.get(key)
        if spec_cfg.get("us_cost") is not None:
            raw_us = spec_cfg.get("us_cost")
            kwargs["us_cost"] = (raw_us if isinstance(raw_us, UsCostSpec)
                                 else UsCostSpec.from_mapping(raw_us))
        if spec_cfg.get("position_mode") is not None:
            kwargs["position_mode"] = str(spec_cfg.get("position_mode")).strip().lower()
        if spec_cfg.get("fill_at") is not None:
            kwargs["fill_at"] = str(spec_cfg.get("fill_at")).strip().lower()
        if spec_cfg.get("empty_target") is not None:
            kwargs["empty_target"] = str(spec_cfg.get("empty_target")).strip().lower()
        if spec_cfg.get("fill_to_full") is not None:
            kwargs["fill_to_full"] = _as_bool(spec_cfg.get("fill_to_full"), "fill_to_full")
        if spec_cfg.get("cash_cost") is not None:
            kwargs["cash_cost"] = _as_bool(spec_cfg.get("cash_cost"), "cash_cost")
        if spec_cfg.get("delist_recovery") is not None:
            kwargs["delist_recovery"] = _as_float(spec_cfg.get("delist_recovery"),
                                                  "delist_recovery", 0.0, 1.0)
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str) -> "BacktestSpec":
        """读一份 yaml 配置（整份即 backtest 块，或带 `backtest:` 子块）。"""
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise SystemExit(f"[validation.backtest.backtest_spec] {path} 顶层不是字典")
        block = raw.get("backtest") if isinstance(raw.get("backtest"), dict) else raw
        return cls.from_mapping(block)

    def derive(self, **changes: Any) -> "BacktestSpec":
        """派生一份变体（batch 网格里每个样本一份 spec）。"""
        return replace(self, **changes)

    def __str__(self) -> str:
        """一行配置摘要：成本 · 杠杆 · 成交 · 空目标 · 止损（写日志用，便于从日志复现）。

        → 原名 `describe()`
        """
        lev = (f"杠杆≤{self.effective_max_leverage:.2f}x / 融资年化 "
               f"{self.effective_margin_rate:.2%}") if self.allow_leverage else "不加杠杆"
        band = f" / band {self.no_trade_band:.2%}" if self.no_trade_band > 0 else ""
        stop = f" / 止损 {float(self.stop_loss):.1%}" if self.stop_loss else ""
        if self.cost_plan:
            path_text = self.cost_plan
            cost_txt = (f"成本逐项 佣金 {path_text['comm_rate']:.4%}（单笔最低 {path_text['min_commission']:.0f} 元）"
                        f" + 规费 {path_text['reg_rate']:.5%} + 卖出印花税 {path_text['stamp_rate']:.3%}"
                        f"（对称等效 {self.cost:.4%}）")
        else:
            cost_txt = f"成本单边 {self.cost:.4%}"
        return (f"{cost_txt} / {lev} / 成交 {self.fill_at} / "
                f"{'摊满' if self.fill_to_full else '留现金'} / 空目标 {self.empty_target}"
                f"{stop}{band}")


__all__ = ["BacktestSpec", "margin_rate_for", "MAX_LEVERAGE", "NO_TRADE_BAND",
           "FILL_AT_CHOICES", "EXEC_OFFSET", "POSITION_MODE_CHOICES",
           "EMPTY_TARGET_CHOICES"]
