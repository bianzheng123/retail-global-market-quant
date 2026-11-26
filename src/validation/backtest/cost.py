# -*- coding: utf-8 -*-
"""
backtest.cost：交易税费/成本口径的唯一真身（通用回测能力；**一个类 + 工厂**）。

`CostModel.of(option, market="a_share"|"us", per_order=...)` 决定口径：
  · `ashare_flat`        —— A 股单边费率档位（0.1% / 0.2% / 0.3% / 0.5%，历史对照）
  · `ashare_structured`  —— A 股结构化口径（佣金 + 印花税/2 + 过户费，历史对照）
  · `ashare_itemized`    —— A 股逐项精确（默认）
  · `us_per_order`       —— 美股按笔模型（**美股唯一口径：富途证券香港**）
引擎只吃 `side_rate()` 一个单边费率浮点；`describe()` 供落盘。

成本属于**回测过程**，任何模型（多因子 / 择时 / 行业轮动 / 组合）回测都要扣成本，
故放在通用回测框架 `src/validation/backtest/`，而不是因子侧 `src/equity_selection/multifactor/`。

A 股三种模式：
  1. 单边成本率档位 `COST_OPTIONS`：0.1% / 0.2% / 0.3% / 0.5%（历史对照档）。
  2. 结构化口径 `STRUCTURED_COST`：佣金 + 印花税（仅卖出）+ 过户费（双向），
     由 `effective_structured_cost()` 合成单边等效费率（已被 itemized 取代）。
  3. 逐项精确 `ASHARE_ITEMIZED`（默认）：佣金 + 每笔最低 + 印花税 + 三项规费。

`resolve_cost()` 统一解析：None→默认档、档位名→数值、'structured'→结构化、数字→原样。

**市场口径分离**：A 股用 `COST_OPTIONS` / `resolve_cost`（含印花税）；
美股**只**用按笔模型 `resolve_us_cost`（券商佣金含每笔最低 + SEC/FINRA 卖出规费 + 滑点，
按账户规模折算）。2026-11-05 起下线美股扁平比例档（`US_COST_OPTIONS` / `resolve_cost_us`）
与 IBKR / 零佣金券商档——**美股只支持富途**（`us_brokers.futu`），旧写法出现即报错。

设计边界：
  - **纯常量 + 纯函数**：不 import pandas/numpy，不读盘、不依赖 `data.store.paths`，
    可被任意回测脚本安全导入。
  - 回测引擎 `validation.backtest.engine.Backtester` 只吃一个单边费率浮点 `cost`，
    本模块负责「把档位/结构化口径解析成浮点」，不改引擎核心。
"""
from __future__ import annotations

from typing import Any, Union

# 费率真身 = 根 `config/validation/backtest/cost.yaml`（2026-11-03 起；本文件不再写死任何数字）
from common.util import params as _params

_COST = _params.load("validation/backtest/cost.yaml")

# 单边成本率档位（默认 0.2%，与 `docs/03_策略研究/需求与约束.md`「交易成本口径」一致）
COST_OPTIONS = dict(_COST["a_share_flat"])
DEFAULT_COST = str(_COST["default_a_share"])

# 结构化口径：佣金 + 印花税（仅卖出）+ 过户费（双向）。
# `min_commission` 为单笔最低佣金（元），对 10 万本金组合远低于 0.2%，
# 不参与「单边等效费率」合成（沿用用户 2026-10-26 决策）。
STRUCTURED_COST = dict(_COST["a_share_structured"])


def effective_structured_cost() -> float:
    """结构化口径合成「单边等效成本率」（**历史对照口径**，已被 itemized 取代）。

    买入 = commission + transfer_fee；卖出 = commission + transfer_fee + stamp_duty_sell；
    单边等效 ≈ commission + transfer_fee + stamp_duty_sell / 2。
    缺陷（2026-11-03 修正）：漏经手费/证管费、把印花税对称化、忽略单笔最低 5 元。
    """
    sc = STRUCTURED_COST
    return sc["commission"] + sc["transfer_fee"] + sc["stamp_duty_sell"] / 2.0


# --------------------------------------------------------------------------- #
# A 股「逐项精确」成本（2026-11-03 起默认口径）
# --------------------------------------------------------------------------- #
# 与美股 `us_order_cost` / `us_side_bps` 同构：都是「比例佣金 + 每笔最低 + 卖出侧额外规费」。
# 差异：A 股卖出侧多一道印花税（0.05%，2023-08 起减半），且规费是三项目（过户/经手/证管）。
ASHARE_ITEMIZED = dict(_COST["a_share_itemized"])


def _itemized_cfg(cost_cfg: Any=None) -> dict:
    """合并传入的费率覆盖（不校验未知键——调用方是内部配置）。"""
    out = dict(ASHARE_ITEMIZED)
    out.update({param_name: param_value for param_name, param_value in dict(cost_cfg or {}).items() if param_value is not None})
    return out


def ashare_reg_rate(cost_cfg: Any=None) -> float:
    """双向规费合计（过户费 + 经手费 + 证管费），买卖同率。"""
    fee_cfg = _itemized_cfg(cost_cfg)
    return (float(fee_cfg["transfer_fee"]) + float(fee_cfg["handling_fee"])
            + float(fee_cfg["supervision_fee"]))


def ashare_order_cost(notional: Any, side: str = "buy", cost_cfg: Any=None) -> dict:
    """单笔 A 股订单的费用拆分（元）。

    · 佣金 = max(成交额 × commission, min_commission) —— **每笔最低 5 元**；
    · 双向规费 = 成交额 × (过户费 + 经手费 + 证管费)；
    · 印花税 = 成交额 × 0.05%，**仅卖出**。

    返回 `{commission, reg_fee, stamp, total, bps, notional, side, min_hit}`，
    `bps = total / notional × 1e4`；`notional <= 0` 时全 0。
    """
    notional = float(notional)
    side = str(side).lower()
    if side not in ("buy", "sell"):
        raise ValueError(f"side 只能是 buy/sell，实际 {side!r}")
    if notional <= 0:
        return {"commission": 0.0, "reg_fee": 0.0, "stamp": 0.0, "total": 0.0,
                "bps": 0.0, "notional": notional, "side": side, "min_hit": False}
    fee_cfg = _itemized_cfg(cost_cfg)
    comm = notional * float(fee_cfg["commission"])
    min_comm = float(fee_cfg["min_commission"])
    min_hit = comm < min_comm
    comm = max(comm, min_comm)
    reg = notional * ashare_reg_rate(fee_cfg)
    stamp = notional * float(fee_cfg["stamp_duty_sell"]) if side == "sell" else 0.0
    total = comm + reg + stamp
    return {"commission": round(comm, 6), "reg_fee": round(reg, 6),
            "stamp": round(stamp, 6), "total": round(total, 6),
            "bps": round(total / notional * 1e4, 4),
            "notional": round(notional, 2), "side": side, "min_hit": bool(min_hit)}


def ashare_side_bps(capital: float = 100000.0, n_legs: int = 20, cost_cfg: Any=None) -> dict:
    """「`capital` 账户 + 同时持有 `n_legs` 只」→ 买卖两侧的有效 bps。

    单笔金额 = capital / n_legs（等权）；返回 `{buy_bps, sell_bps, flat_bps, min_hit_ratio,
    notional, n_legs, capital, detail}`。`flat_bps = (buy_bps + sell_bps) / 2` 只用于
    兼容「引擎单一标量费率」的旧路径与报告展示；**精确计费走 `plan()`**。
    """
    notional = float(capital) / max(int(n_legs), 1)
    buy = ashare_order_cost(notional, side="buy", cost_cfg=cost_cfg)
    sell = ashare_order_cost(notional, side="sell", cost_cfg=cost_cfg)
    flat = (buy["bps"] + sell["bps"]) / 2.0
    hits = int(bool(buy["min_hit"])) + int(bool(sell["min_hit"]))
    return {"buy_bps": buy["bps"], "sell_bps": sell["bps"], "flat_bps": round(flat, 4),
            "min_hit_ratio": round(hits / 2.0, 4),
            "notional": round(notional, 2), "n_legs": int(n_legs),
            "capital": float(capital),
            "detail": {"buy": buy, "sell": sell}}


def ashare_cost_plan(capital: float = 100000.0, cost_cfg: Any=None) -> dict:
    """引擎用的权重层成本计划（`BacktestSpec.cost_plan`）。

    引擎按权重记账、不持有绝对金额，故把「单笔最低佣金」折算成**权重阈值**：

    · `min_comm_w = min_commission / capital`（10 万 → 0.005%）；
      单笔 `|Δw| × comm_rate < min_comm_w` 时按 `min_comm_w` 收佣金（等价「不足 5 元按 5 元」）；
    · `comm_rate` 佣金比例；`reg_rate` 双向规费；`stamp_rate` 仅卖出。
    `capital` 随净值增长而变大时，阈值等比缩小（引擎传入当日净值即可）。
    """
    fee_cfg = _itemized_cfg(cost_cfg)
    cap = max(float(capital), 1.0)
    return {"model": "itemized",
            "comm_rate": float(fee_cfg["commission"]),
            "min_comm_w": float(fee_cfg["min_commission"]) / cap,
            "reg_rate": ashare_reg_rate(fee_cfg),
            "stamp_rate": float(fee_cfg["stamp_duty_sell"]),
            "min_commission": float(fee_cfg["min_commission"]),
            "capital": cap}


def resolve_cost(option: Union[str, float, int, None] = None) -> float:
    """统一解析单边成本率。

    - None                     -> `DEFAULT_COST`（2026-11-03 起 = `itemized`）
    - '0.1%'/'0.2%'/'0.3%'/'0.5%' -> COST_OPTIONS 对应值（历史对称档）
    - 'itemized'               -> 逐项口径的**对称等效值**（仅供旧标量路径/展示；精确计费走
                                  `resolve_cost_plan()`）
    - 'structured'             -> 结构化口径合成（已废弃，仅供历史对照）
    - float/int                -> 原样返回（数值直传）
    - 其它字符串               -> 抛 ValueError
    """
    if option is None:
        option = DEFAULT_COST
    if isinstance(option, (int, float)):
        return float(option)
    key = str(option).strip()
    if key in COST_OPTIONS:
        return COST_OPTIONS[key]
    low = key.lower()
    if low == "itemized":
        return ashare_side_bps()["flat_bps"] / 1e4
    if low == "structured":
        return effective_structured_cost()
    raise ValueError(f"未知成本档位 {option!r}，可选 {sorted(COST_OPTIONS)} / 'itemized' / 'structured'")


def resolve_cost_plan(option: Union[str, float, int, None] = None,
                      capital: float = 100000.0) -> Union[dict, None]:
    """解析成**引擎用的成本计划**：`itemized` → 四参数 dict；其它口径 → None（旧标量路径）。

    `capital` 是「单笔最低佣金折成权重阈值」的基数（引擎传当日净值，保证随规模增长同步）。
    """
    if option is None:
        option = DEFAULT_COST
    if isinstance(option, (int, float)):
        return None
    if str(option).strip().lower() != "itemized":
        return None
    return ashare_cost_plan(capital=capital)


def resolve_margin_rate(option: Union[str, float, int, None] = None,
                        market: str = "cn") -> float:
    """解析**融资年化利率**（杠杆借款的逐日计息口径）。

    None                 -> `config/validation/backtest/engine.yaml::leverage.margin_rate[market]`
                            （按市场分档：cn 8% / us 7.8%）
    '8%' / '0.08' / 0.08 -> 对应小数比率
    其它                 -> 越界（不在 [0, 1]）或非法值直接抛 ValueError

    本函数只管「利率」这一件事：是否允许杠杆、门限多少在 `validation.backtest.backtest_spec.BacktestSpec`
    （`allow_leverage` / `max_leverage`）。两者分开是因为利率可以随市场变，
    而「允不允许借钱」是策略层面的开关。**利率是固定常量**（2026-11-13）：实验不可覆盖。
    """
    from validation.backtest.params import margin_rate_for

    if option is None:
        return float(margin_rate_for(market))
    if isinstance(option, (int, float)):
        rate_value = float(option)
    else:
        key = str(option).strip()
        if key.endswith("%"):
            rate_value = float(key[:-1]) / 100.0
        else:
            rate_value = float(key)
    if not (0.0 <= rate_value <= 1.0):
        raise ValueError(f"融资年化利率 {option!r} 越界：应为 [0, 1]（如 0.08 = 8%）")
    return rate_value


# --------------------------------------------------------------------------- #
# 美股口径（无印花税、无过户费；**唯一模型 = 富途按笔**，2026-11-05 起）
# --------------------------------------------------------------------------- #
# 美股**没有印花税**，故不能复用 A 股 STRUCTURED_COST；也不再提供扁平比例档
# （`us_flat` / `resolve_cost_us` 已于 2026-11-05 下线），只有按笔模型一条路径。
#
# 费率来源（2026-10 检索）：
#   · 富途证券（香港）美股：佣金 $0.0049/股（每笔最低 $0.99）
#     + 平台使用费 $0.005/股（每笔最低 $1.00）→ 单笔合计最低 $1.99
#     （https://www.futuhk.com/hans/support/topic283）
#   · SEC Section 31：$20.60 / $1,000,000 卖出额（=0.206 bp），**2026-04-04 起生效**
#   · FINRA TAF：$0.000195/股（仅卖出），最低 $0.01、最高 $9.79，**2026-01-01 起生效**
#   · 滑点/半价差：大盘股与 ETF 约 1–2 bp/边（默认 2 bp，保守）
#
# 为什么必须按笔算：**每笔最低佣金**在小额单上是硬成本。1 万美金账户、N=10 时单笔只有
# $1,000（≈5 股 @ $200），两项最低佣金合计 $1.99 ≈ 16 bp，是扁平 5 bp 假设的三倍——
# 这正是小账户多持仓最容易被忽略的隐性成本。
US_BROKERS = {param_name: dict(param_value) for param_name, param_value in _COST["us_brokers"].items()}
US_REG_FEES = dict(_COST["us_reg_fees"])
_US_DEFAULTS = dict(_COST["us_defaults"])
#: 美股默认券商（真身 `config/validation/backtest/cost.yaml::us_defaults.broker`，唯一档 `futu`）
DEFAULT_US_BROKER = str(_US_DEFAULTS["broker"])
DEFAULT_US_SLIPPAGE_BPS = float(_US_DEFAULTS["slippage_bps"])
DEFAULT_US_PRICE = float(_US_DEFAULTS["price"])       # 股价假设（只影响「股数 → 按股佣金」）
DEFAULT_US_ACCOUNT = float(_US_DEFAULTS["account"])   # 用户口径：1 万美金账户

def _broker_cfg(broker: Any) -> Any:
    """取券商费率档；未知名字直接报错并列出可选档。"""
    key = str(broker)
    cost_cfg = US_BROKERS.get(key)
    if cost_cfg is not None:
        return cost_cfg
    raise ValueError(f"未知美股券商档 {key!r}，可选 {sorted(US_BROKERS)}")


def us_order_cost(notional: Any, price: Any=DEFAULT_US_PRICE, side: Any="buy",
                  broker: Any=DEFAULT_US_BROKER, slippage_bps: Any=DEFAULT_US_SLIPPAGE_BPS) -> Any:
    """单笔美股订单的美元成本拆分（美股无印花税；唯一券商 = 富途）。

    · 佣金 = max(min_order, 股数 × per_share) + max(min_order2, 股数 × per_share2)
      —— 富途「佣金」与「平台使用费」**各自**有每笔最低，合计最低 $1.99；
      `max_pct`（按成交额上限）富途缺省不启用；
    · 滑点 = 成交额 × slippage_bps / 1e4（买卖都收）；
    · SEC Section 31 = 卖出额 × 0.206 bp（**仅卖出**）；
    · FINRA TAF = 卖出股数 × $0.000195，clamp 到 [0.01, 9.79]（**仅卖出**）。

    返回 `{commission, slippage, sec, taf, total, bps, shares, notional, side, broker}`，
    `bps = total / notional × 1e4`。
    """
    notional = float(notional)
    if notional <= 0:
        return {"commission": 0.0, "slippage": 0.0, "sec": 0.0, "taf": 0.0, "total": 0.0,
                "bps": 0.0, "shares": 0.0, "notional": notional, "side": side, "broker": broker}
    cost_cfg = _broker_cfg(broker)
    side = str(side).lower()
    if side not in ("buy", "sell"):
        raise ValueError(f"side 只能是 buy/sell，实际 {side!r}")

    shares = notional / max(float(price), 1e-9)
    commission = shares * cost_cfg["per_share"]
    if cost_cfg["min_order"]:
        commission = max(commission, float(cost_cfg["min_order"]))
    if cost_cfg.get("per_share2") is not None:
        # 第二项费用（富途平台使用费），同样有各自的最低收费
        _c2 = shares * float(cost_cfg["per_share2"])
        if cost_cfg.get("min_order2"):
            _c2 = max(_c2, float(cost_cfg["min_order2"]))
        commission += _c2
    if cost_cfg["max_pct"]:
        commission = min(commission, notional * float(cost_cfg["max_pct"]))
    slippage = notional * float(slippage_bps) / 1e4
    sec = taf = 0.0
    if side == "sell":
        sec = notional * US_REG_FEES["sec_per_dollar_sell"]
        taf = min(max(shares * US_REG_FEES["taf_per_share_sell"], US_REG_FEES["taf_min"]),
                  US_REG_FEES["taf_max"])
    total = commission + slippage + sec + taf
    return {"commission": round(commission, 6), "slippage": round(slippage, 6),
            "sec": round(sec, 6), "taf": round(taf, 6), "total": round(total, 6),
            "bps": round(total / notional * 1e4, 4), "shares": round(shares, 4),
            "notional": round(notional, 2), "side": side, "broker": broker}


def us_side_bps(account_size: Any=DEFAULT_US_ACCOUNT, n_legs: Any=10, price: Any=DEFAULT_US_PRICE,
                broker: Any=DEFAULT_US_BROKER, slippage_bps: Any=DEFAULT_US_SLIPPAGE_BPS) -> Any:
    """把「$account_size 账户 + 同时持有 n_legs 只」折算成单边有效 bps。

    单笔金额 = account_size / n_legs（等权）。返回 `{buy_bps, sell_bps, flat_bps, detail}`，
    `flat_bps = (buy_bps + sell_bps) / 2` 作为回测引擎的单一单边费率
    （`Backtester` 只吃一个浮点，买卖差异在这里取平均）。
    """
    notional = float(account_size) / max(int(n_legs), 1)
    buy = us_order_cost(notional, price=price, side="buy", broker=broker,
                        slippage_bps=slippage_bps)
    sell = us_order_cost(notional, price=price, side="sell", broker=broker,
                         slippage_bps=slippage_bps)
    flat = (buy["bps"] + sell["bps"]) / 2.0
    return {"buy_bps": buy["bps"], "sell_bps": sell["bps"], "flat_bps": round(flat, 4),
            "notional": round(notional, 2), "n_legs": int(n_legs), "broker": broker,
            "account_size": float(account_size), "price": float(price),
            "slippage_bps": float(slippage_bps),
            "detail": {"buy": buy, "sell": sell}}


def resolve_us_cost(cfg_block: Any=None, account_size: Any=DEFAULT_US_ACCOUNT, n_legs: Any=10) -> Any:
    """按笔模型统一入口：配置块 → `us_side_bps()` 结果（**美股唯一成本路径**）。

    `cfg_block` 可为 None（默认富途 + 2bp 滑点），或形如::

        {"broker": "futu", "slippage_bps": 2.0, "price_assumption": 200.0}

    `broker` 可省略（缺省 `DEFAULT_US_BROKER` = `futu`）；旧名 `futu_hk` 与 IBKR /
    零佣金档已于 2026-11-05 下线，出现即报错并附迁移提示。
    """
    cost_cfg = dict(cfg_block or {})
    unknown = set(cost_cfg) - {"broker", "slippage_bps", "price_assumption"}
    if unknown:
        raise ValueError(f"backtest.us_cost 有未知键 {sorted(unknown)}"
                         f"（可选 broker / slippage_bps / price_assumption）")
    return us_side_bps(account_size=account_size, n_legs=n_legs,
                       price=float(cost_cfg.get("price_assumption", DEFAULT_US_PRICE)),
                       broker=str(cost_cfg.get("broker") or DEFAULT_US_BROKER),
                       slippage_bps=float(cost_cfg.get("slippage_bps", DEFAULT_US_SLIPPAGE_BPS)))

def us_cost_plan(cost_block: Any=None, capital: Any=None) -> dict:
    """`us_side_bps()` 结果 → `BacktestSpec.cost_plan`（引擎逐票逐笔计费）。

    为什么必须有这一步（2026-11-06 复现修复）：`us_side_bps()` 返回的 `flat_bps`
    是「**$1 万账户 / 8 只持仓**」时折算出来的单边费率（18.06 bp），它只在账户仍是 1 万美金时成立。
    净值涨到 10 万以后每笔金额变大，「每笔最低佣金」早已不是约束，真实 bps 会掉到 1~2 bp；
    用 18.06 bp × 换手去近似，会把成本拖累从实际约 2pp/年 高估到 7pp/年
    （实测：同一策略、同一参数，扁平口径年化 19.43% vs 逐笔口径 23.8%）。

    引擎的逐票模型（`simulator._itemized_cost`）按「每笔金额 × 费率，且不低于每笔最低佣金」
    逐笔收取，这才是与历史结论（每笔最低 $1.99、14 年合计约 $3,474）同口径的实现。

    返回键与 `BacktestSpec.cost_plan` 契约一致：
    `comm_rate`（比例佣金，按每股费率 ÷ 股价折算）/ `reg_rate`（滑点 + 卖出规费）/
    `stamp_rate`（美股无）/ `min_commission`（每笔最低合计）/ `capital`（账户本金）。
    """
    cb = dict(cost_block or {})
    broker = str(cb.get("broker") or DEFAULT_US_BROKER)
    cost_cfg = _broker_cfg(broker)
    price = float(cb.get("price") or DEFAULT_US_PRICE)
    per_share = float(cost_cfg["per_share"]) + float(cost_cfg.get("per_share2") or 0.0)
    min_comm = float(cost_cfg.get("min_order") or 0.0) + float(cost_cfg.get("min_order2") or 0.0)
    slip = float(cb.get("slippage_bps", DEFAULT_US_SLIPPAGE_BPS) or 0.0) / 1e4
    return {
        # 每股佣金 + 平台费 → 比例（按假定股价折算；对实际股价偏离只影响「按股计费」的近似）
        "comm_rate": per_share / max(price, 1e-9),
        # 滑点双向 + SEC 卖出规费（`_itemized_cost` 双向收取，买入侧高估 <0.3bp，可接受）
        "reg_rate": slip + float(US_REG_FEES["sec_per_dollar_sell"]),
        "stamp_rate": 0.0,
        "min_commission": min_comm,
        "capital": float(capital or cb.get("account_size") or DEFAULT_US_ACCOUNT),
        "broker": broker,
        # 只对「清仓 / 建仓」计最低佣金：小额账户里 1% 的再平衡微调也会触发 $1.99，
        # 而历史口径（FINDINGS：873 笔 round trip × 2 边 × $1.99 = $3,474）不含微调。
        "orders_only": True,
    }


# --------------------------------------------------------------------------- #
# 成本模型（唯一类）：工厂 of() 决定口径，私有方法承载算式
# --------------------------------------------------------------------------- #
class CostModel:
    """成本模型（唯一类）：`of()` 工厂 + `side_rate()` / `describe()`。"""

    KINDS = ("ashare_flat", "ashare_structured", "ashare_itemized", "us_per_order")

    def __init__(self, kind: str, option: Any=None, *, per_order: Any=None,
                 account_size: float = DEFAULT_US_ACCOUNT, n_legs: int = 10,
                 capital: float = 100000.0) -> None:
        self.kind = str(kind)
        self.option = option
        self.per_order = dict(per_order or {})
        self.account_size = float(account_size)
        self.n_legs = int(n_legs)
        #: A 股账户本金（元）：把「单笔最低佣金」折算成权重阈值 / 算等效 bps 用
        self.capital = float(capital)

    # ------------------------------------------------------------------ #
    @classmethod
    def of(cls, option: Any=None, *, market: str = "a_share", per_order: Any=None,
           account_size: float = DEFAULT_US_ACCOUNT, n_legs: int = 10,
           capital: float = 100000.0) -> "CostModel":
        """工厂：按市场与配置决定口径。

        · `market="us"`：**只走 `us_per_order`**（富途按笔）；传 `option`（扁平档/数字）
          直接报错——美股扁平比例口径已于 2026-11-05 下线。
        · A 股：`option=None` 或 `'itemized'` → **逐项精确（默认）**；档位名/数字 → 扁平；
          `'structured'` → 旧结构化口径（仅供历史对照）。
        · `option` 为**裸 callable** = 自定义单边费率函数 `fn() -> float`（小数，如 0.003），
          包装成 `_CallableCostModel` 薄壳——敏感性实验不必改 `src/` 继承类。
        """
        if callable(option):
            return _CallableCostModel(option)
        market_name = str(market or "a_share").strip().lower()
        if market_name in ("us", "us_share", "usa"):
            if option is not None:
                raise ValueError(
                    f"美股不再支持扁平成本口径（收到 option={option!r}）："
                    "2026-11-05 起美股只保留富途按笔模型，请改用 backtest.us_cost"
                    "（可选键 broker / slippage_bps / price_assumption，broker 缺省 futu）")
            return cls("us_per_order", None, per_order=per_order, account_size=account_size,
                       n_legs=n_legs, capital=capital)
        if option is None:
            option = DEFAULT_COST
        low = str(option).strip().lower()
        if low == "itemized":
            return cls("ashare_itemized", option, n_legs=n_legs, capital=capital)
        if low == "structured":
            return cls("ashare_structured", option)
        return cls("ashare_flat", option)

    # ------------------------------------------------------------------ #
    def side_rates(self) -> tuple:
        """买卖两侧比例费率 `(buy, sell)`（不含最低佣金）；扁平口径两者相同。"""
        if self.kind == "ashare_itemized":
            reg = ashare_reg_rate()
            fee_cfg = _itemized_cfg()
            buy = float(fee_cfg["commission"]) + reg
            return buy, buy + float(fee_cfg["stamp_duty_sell"])
        side_rate = self.side_rate()
        return side_rate, side_rate

    def plan(self, capital: Union[float, None] = None) -> Union[dict, None]:
        """引擎用的成本计划：`itemized` → 四参数；其它口径 → None（走旧标量费率）。"""
        if self.kind != "ashare_itemized":
            return None
        return ashare_cost_plan(capital=self.capital if capital is None else capital)

    def side_rate(self) -> float:
        """单边费率（旧标量路径的入口；`itemized` 返回买卖均值）。"""
        if self.kind == "ashare_itemized":
            return ashare_side_bps(capital=self.capital, n_legs=self.n_legs)["flat_bps"] / 1e4
        if self.kind == "ashare_structured":
            return effective_structured_cost()
        if self.kind == "us_per_order":
            return us_side_bps(account_size=self.account_size, n_legs=self.n_legs,
                               price=float(self.per_order.get("price_assumption",
                                                               DEFAULT_US_PRICE)),
                               broker=str(self.per_order.get("broker") or DEFAULT_US_BROKER),
                               slippage_bps=float(self.per_order.get("slippage_bps",
                                                                     DEFAULT_US_SLIPPAGE_BPS))
                               )["flat_bps"] / 1e4
        return resolve_cost(self.option)

    def describe(self) -> dict:
        """落盘摘要：扁平口径给 `single_side_bps`；按笔/逐项口径给完整拆分。"""
        if self.kind == "ashare_itemized":
            cb = ashare_side_bps(capital=self.capital, n_legs=self.n_legs)
            return {"model": "itemized", "capital": self.capital, **cb,
                    "plan": self.plan()}
        if self.kind == "us_per_order":
            cb = us_side_bps(account_size=self.account_size, n_legs=self.n_legs,
                             price=float(self.per_order.get("price_assumption",
                                                             DEFAULT_US_PRICE)),
                             broker=str(self.per_order.get("broker") or DEFAULT_US_BROKER),
                             slippage_bps=float(self.per_order.get("slippage_bps",
                                                                   DEFAULT_US_SLIPPAGE_BPS)))
            return {"model": "per_order", **cb}
        return {"model": "flat", "single_side_bps": round(float(self.side_rate()) * 1e4, 4)}

    def __repr__(self) -> str:
        return f"CostModel({self.kind!r}, side_rate={self.side_rate():.4%})"


class _CallableCostModel(CostModel):
    """鸭子类型薄壳：把自定义单边费率函数挂到 `side_rate()` / `side_rates()`。

    `fn() -> float`（小数，如 0.003 = 0.3%），买卖同价、无最低佣金；签名不符由
    Python 原生 `TypeError` 暴露。`plan()` 返回 None（callable 走标量费率，不进逐项计划）。
    """

    def __init__(self, fn: Any) -> None:
        super().__init__("callable", None)
        self._fn = fn

    def side_rate(self) -> float:
        return float(self._fn())

    def side_rates(self) -> tuple:
        side_rate = self.side_rate()
        return side_rate, side_rate

    def plan(self, capital: Any=None) -> Any:
        return None

    def describe(self) -> dict:
        return {"model": "callable", "single_side_bps": round(float(self.side_rate()) * 1e4, 4)}

    def __repr__(self) -> str:
        return f"CostModel(callable={getattr(self._fn, '__name__', '?')})"


def resolve_model(option: Any = None,
                  **kwargs: Any) -> CostModel:
    """`CostModel.of(...)` 的函数式入口。"""
    return CostModel.of(option, **kwargs)


__all__ = [
    "CostModel", "resolve_model",
    "COST_OPTIONS", "DEFAULT_COST", "STRUCTURED_COST", "effective_structured_cost",
    "resolve_cost", "resolve_margin_rate",
    # A 股逐项精确口径（2026-11-03 起默认）
    "ASHARE_ITEMIZED", "ashare_reg_rate", "ashare_order_cost", "ashare_side_bps",
    "ashare_cost_plan", "resolve_cost_plan",
    "US_BROKERS", "US_REG_FEES", "DEFAULT_US_BROKER", "DEFAULT_US_SLIPPAGE_BPS",
    "DEFAULT_US_PRICE", "DEFAULT_US_ACCOUNT", "us_order_cost", "us_side_bps",
    "resolve_us_cost", "us_cost_plan",
]
