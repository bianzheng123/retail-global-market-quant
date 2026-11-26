# -*- coding: utf-8 -*-
"""timings.block：顶层 `strategy_timings` 的**唯一契约**（解析 / 展开 / 档位校验）。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR:timings/block.py

## 这份配置是什么（2026-11-11）

择时研究从 `train.yaml::strategy_timings.items` 独立成**顶层块**，并整体取代已下线的
`timings.yaml`（`timings.py` 入口一并删除）：

```yaml
strategy_timings:
  items:                       # 档位列表；1 档启用 = 单跑，多档启用 = 滚动样本外选档
    - enabled: false
      signal: null
      params: {}
      bench: null
    - enabled: true
      signal: composite        # 三选一：composite（多因子合成，含 params.screen 因子池 + 七步筛选）
      params: {...}            #         levels（多档布尔规则）/ dual_ma（双均线，只用 close）
      bench: null              # null = 策略自己的对象；或基准注册表里的 key
```

## 为什么 `items` 包一层

`grid_spec` 的块模型要求「块 = 映射」（`_dims()` 按块前缀递归下钻），顶层直挂列表
会让字段注册表与模板扫描都要特判；`items` 与 `stock_candidates.filters` 同形
（`FIXED + accepts_list` = 「结构本身是列表」），校验零特例。

## 三条纪律

1. **档位只认四个键**（`enabled` / `signal` / `params` / `bench`）——多余键直接报错，
   防止旧平铺写法（`ma_fast` / `above_pos`）静默失效；
2. **展开只有一个实现**：`s5_composite.variants.expand_timings`（`params` 里的标量列表
   展开成网格；`buckets` / `factors` / `screen` 是整份声明，不拆开）；
3. **档数上限**：`MAX_ITEMS`。WFO 逐折逐档评估，超过上限直接报错，不静默截断。
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

#: 顶层块名与「档位列表」的键名
BLOCK = "strategy_timings"
ITEMS = "items"

#: 档位允许的键（唯一声明处；模板校验与运行期校验都读它）
TIMING_ITEM_KEYS: tuple[str, ...] = ("enabled", "signal", "params", "bench")

#: 展开后的档数上限（原 `equity_selection.earnings_event.config_view.MAX_TIMING_VARIANTS`，语义不变）
MAX_ITEMS = 60

#: 缺省档位（不择时）
DEFAULT_ITEMS: tuple[dict, ...] = (
    {"enabled": False, "signal": None, "params": {}, "bench": None},
)


def _where(where: str) -> str:
    return where or "train.yaml"


def items_of(block: Optional[Mapping], where: str = "") -> list[dict]:
    """取出 `strategy_timings.items`（缺块 = 缺省一档「不择时」）。

    非法写法一律硬报错：旧的裸列表、`strategy_timings.items`、未知键都给出改法。
    """
    if block is None:
        return [dict(item_dict) for item_dict in DEFAULT_ITEMS]
    if not isinstance(block, Mapping):
        raise SystemExit(
            f"{_where(where)} 的 `{BLOCK}` 必须是映射，形如 `{BLOCK}: {{{ITEMS}: [...]}}`，"
            f"得到 {type(block).__name__}。\n"
            f"  （择时档位列表本身挂在 `{ITEMS}` 之下，不是顶层直挂列表。）")
    extra = sorted(key_name for key_name in block if key_name != ITEMS)
    if extra:
        raise SystemExit(
            f"{_where(where)} 的 `{BLOCK}` 出现未知键 {extra}；只允许 `{ITEMS}`"
            f"（档位内部的键是 {list(TIMING_ITEM_KEYS)}，写在每个列表项里）。")
    raw = block.get("items")
    if raw is None:
        return [dict(item_dict) for item_dict in DEFAULT_ITEMS]
    if not isinstance(raw, (list, tuple)) or not raw:
        raise SystemExit(
            f"{_where(where)} 的 `{BLOCK}.{ITEMS}` 必须是非空列表（至少一档，"
            f"不择时写 `- {{enabled: false}}`），得到 {raw!r}。")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise SystemExit(
                f"{_where(where)} 的 `{BLOCK}.{ITEMS}[{i}]` 必须是映射"
                f"（{list(TIMING_ITEM_KEYS)}），得到 {type(item).__name__}")
        bad = sorted(key_name for key_name in item if key_name not in TIMING_ITEM_KEYS)
        if bad:
            raise SystemExit(
                f"{_where(where)} 的 `{BLOCK}.{ITEMS}[{i}]` 出现未知键 {bad}；"
                f"只接受 {list(TIMING_ITEM_KEYS)}。\n"
                f"  旧平铺写法（ma_fast / ma_slow / above_pos / below_pos）已删除，"
                f"参数请写进 `params`。")
        out.append(dict(item))
    return out


def expand(items: Sequence[Mapping]) -> list[dict]:
    """档位 → 变体列表（`params` 里的标量列表展开成网格）。"""
    from timings.s5_composite.variants import expand_timings

    return expand_timings(list(items or []))


def enabled_of(variants: Iterable[Mapping]) -> list[dict]:
    """展开结果里启用的档（`enabled: false` 归一成 `none` 变体，这里过滤掉）。"""
    return [dict(block_value) for block_value in (variants or []) if block_value.get("enabled")]


def validate(items: Sequence[Mapping], market: Optional[str] = None,
             needs: Optional[Sequence[str]] = None, where: str = "") -> None:
    """运行期校验：档数上限 + 信号注册表 + 基准白名单 + 因子市场/依赖。

    `market` / `needs` 由调用方给（择时对象的可用性随策略线不同）：
      * 多因子 / 财报：对象是池内等权净值（`needs ⊆ {close, nav}`）；
      * index：对象是指数本身（可能带 OHLCV，`needs` 由 `Index` 能力决定）。
    """
    from benchmark import timing_bench_choices          # 延迟 import：避免 index → timings 反向环
    from timings import FACTOR_NAMES, FACTOR_REGISTRY, SIGNAL_REGISTRY, build_signal

    variants = expand(items)
    if len(variants) > MAX_ITEMS:
        raise SystemExit(
            f"{_where(where)} 的 `{BLOCK}.{ITEMS}` 展开后 {len(variants)} 档 > 上限 {MAX_ITEMS}"
            f"（滚动 WFO 逐折逐档评估；请减少数组取值或拆实验）")
    benches = set(timing_bench_choices())
    need_set = set(needs) if needs is not None else None
    for block_value in enabled_of(variants):
        label = block_value.get("label")
        at = f"{_where(where)} 的 {BLOCK}[{label}]"
        bench = str(block_value.get("bench") or "")
        if bench and bench not in benches:
            raise SystemExit(
                f"{at}.bench={bench!r} 不可用：空（null）= 策略自身对象；"
                f"或基准注册表 key {sorted(benches)}")
        sig = str(block_value.get("signal") or "")
        if sig not in SIGNAL_REGISTRY:
            raise SystemExit(
                f"{at}.signal={sig!r} 不可用（只接受 {list(SIGNAL_REGISTRY)}）。\n"
                f"  单因子 = 只放一个因子的合成：signal: composite + "
                f"params.factors: [{{factor: …, factor_params: {{…}}, weight: 1.0}}]")
        params = dict(block_value.get("params") or {})
        try:
            signal_obj = build_signal(sig, params)
        except SystemExit as e:
            raise SystemExit(f"{at} 参数不合法：{e}") from None
        # 因子级市场可用性 + 择时对象列白名单
        bad_mkt, bad_need = [], []
        for j, item in enumerate(params.get("factors") or []):
            name = str((item or {}).get("factor") or "")
            fspec = FACTOR_REGISTRY.get(name)
            if fspec is None:            # build_signal 已校验存在；这里防御
                bad_mkt.append(f"{name}（未知因子，可选 {list(FACTOR_NAMES)}）")
                continue
            if market and str(market) not in fspec.markets:
                bad_mkt.append(f"{name}（仅 {list(fspec.markets)} 可用）")
            miss = [n for n in fspec.needs if need_set is not None and n not in need_set]
            if miss:
                bad_need.append(f"{name}（需要 {miss}）")
        if bad_mkt:
            raise SystemExit(f"{at} 的因子在 market={market} 下不可用：{bad_mkt}")
        if bad_need:
            raise SystemExit(
                f"{at} 的因子依赖超出择时对象能力：{bad_need}；"
                f"该对象只提供 {sorted(need_set)}")
        # 权重方案：主配置只允许 equal（学权重属于 index 多档研究，定稿时写死进 weight）
        scheme = str(getattr(signal_obj, "weight_scheme", "equal"))
        if scheme != "equal":
            raise SystemExit(
                f"{at}.params.weight_scheme={scheme!r} 在主配置不可用："
                f"max_icir 需要训练窗学权重；定稿请把权重写死进 "
                f"factors[i].weight，并把 weight_scheme 设为 equal")


__all__ = [
    "BLOCK", "ITEMS", "TIMING_ITEM_KEYS", "MAX_ITEMS", "DEFAULT_ITEMS",
    "items_of", "expand", "enabled_of", "validate",
]
