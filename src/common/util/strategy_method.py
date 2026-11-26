# -*- coding: utf-8 -*-
"""strategy_method：`strategy_equity_selection` 的**方法名与字段边界唯一真身**。

📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR:common/util/strategy_method.py

## 一句话

配置里 `strategy_equity_selection.method` 决定「这是哪一类策略」，
**公共字段**三种方法同名同义，**方法专属字段**一律写在 `para` 子块里：

```yaml
strategy_equity_selection:
  method: earnings_trend | multifactor | index
  rebalance_frequency: ...
  n_holdings: ...
  holding_weight: ...
  position_cap: ...
  hold_buffer: ...
  stop_loss: {...}
  select: {...}
  para:                     # ← 只有这一块随 method 变化
    events: {...}           # earnings_trend
    confirm: {...}
    ...
strategy_timings:           # ← 择时研究独立成顶层块（schema 在 src/timings/block.py）
  items: [...]
```

## 为什么单独一个模块

多因子线（`equity_selection.multifactor`）与财报线（`equity_selection.earnings_event`）**互不 import**（红线 3），
但两边都要回答同一个问题：「这个 method 允许在 `para` 里写哪些键」。把答案放这里，
两条线共用一份常量，就不会出现「一条线认、另一条线不认」的漂移。

本模块**只做字段名边界判定**，不做数值/数据契约校验（那些属于各策略线的语义层）。
"""
from __future__ import annotations

from typing import Mapping, Tuple

#: 三条策略线（配置里的取值，顺序即文档/报错文案里的展示顺序）
METHODS: Tuple[str, ...] = ("earnings_trend", "multifactor", "index")

#: 公共字段：三条线**同名同义、固定不变**，只能写在 `strategy_equity_selection` 直下
COMMON_KEYS: Tuple[str, ...] = (
    "method",
    "rebalance_frequency",
    "n_holdings",
    "holding_weight",
    "position_cap",
    "hold_buffer",
    "stop_loss",
    "select",
)

#: 方法专属字段的容器名（`strategy_equity_selection.para`）
PARA = "para"

#: method → 允许出现在 `para` 下的键（子块或标量）
METHOD_PARA_KEYS: Mapping[str, Tuple[str, ...]] = {
    # 财报事件：事件源 / 同日排序 / 价格确认 / 选股阶段空闲资金 / 金字塔加仓 / 目标波动
    "earnings_trend": ("events", "rank", "confirm", "cash", "pyramid", "vol_target"),
    # 多因子：②预处理 → ③单因子 → ④多因子 → ⑤合成
    "multifactor": ("seed", "preprocess", "single_filter", "group_filter", "composite"),
    # 大盘：**没有 para 子块**（2026-11-18）：要买哪条指数由顶层
    #   `stock_candidates: {kind: index, collection: <指数名>}` 唯一给出，
    #   再在 `para.index.key` 里写一遍就是「同一事实两处写」。写任何 para 键都报错。
    "index": (),
}

def _where(where: str) -> str:
    return where or "train.yaml"


def parse_method(block: Mapping | None, where: str = "") -> str:
    """取出并校验 `method`（缺 / 非法一律报错，列出三种合法取值）。"""
    if not isinstance(block, Mapping):
        raise SystemExit(
            f"{_where(where)} 缺 `strategy_equity_selection` 块（必须是映射）。\n"
            f"  三条策略线：{list(METHODS)}；写法见 experiment/keep/train_template/equity_selection/")
    method = block.get("method")
    if method in (None, ""):
        raise SystemExit(
            f"{_where(where)} 的 strategy_equity_selection 缺 `method`（必填）：\n"
            f"  取值：earnings_trend（财报驱动趋势）"
            f" / multifactor（多因子）/ index（大盘买入持有）\n"
            f"  为什么必填：三条策略线的配置结构不同（方法专属字段在 `para` 下），"
            f"靠 method 而不是靠「猜有哪些键」分派。")
    method_name = str(method).strip()
    if method_name not in METHODS:
        raise SystemExit(
            f"{_where(where)} 的 strategy_equity_selection.method={method!r} 非法；"
            f"只允许 {list(METHODS)}。")
    return method_name


def para_of(block: Mapping | None, where: str = "") -> dict:
    """取 `para` 子块（缺省空映射；写成非映射直接报错）。"""
    raw = block.get("para") if isinstance(block, Mapping) else None
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise SystemExit(
            f"{_where(where)} 的 strategy_equity_selection.para 必须是映射"
            f"（方法专属字段的容器），得到 {type(raw).__name__}")
    return dict(raw)


def validate_block(block: Mapping | None, where: str = "") -> str:
    """校验 `strategy_equity_selection` 的**字段边界**，返回 method。

    三件事（错误文案必须能直接照抄改法）：

    1. `method` 缺失/非法 → 列出三条策略线；
    2. 块直下出现未知键 → 区分「方法专属键写到了 para 之外」与「纯拼错」；
    3. `para` 内出现其它方法的专属键 → 列出本 method 在 para 内可用的键。
    """
    method = parse_method(block, where)
    block = dict(block or {})
    allowed_top = set(COMMON_KEYS) | {PARA}
    allowed_para = set(METHOD_PARA_KEYS[method])

    unknown_top = sorted(k for k in block if k not in allowed_top)
    if unknown_top:
        misplaced = [k for k in unknown_top if k in set().union(*METHOD_PARA_KEYS.values())]
        hint = ""
        if misplaced:
            hint = (f"\n  {misplaced} 是**方法专属字段**，请写进 "
                    f"`strategy_equity_selection.para` 之下（method={method} 时可用 "
                    f"{sorted(allowed_para)}）。")
        raise SystemExit(
            f"{_where(where)} 的 strategy_equity_selection 出现未知键 {unknown_top}。\n"
            f"  公共字段（三种方法共用）= {list(COMMON_KEYS)}；\n"
            f"  方法专属字段 = {PARA}.<键>，method={method} 时可用 {sorted(allowed_para)}。"
            f"{hint}")

    para = para_of(block, where)
    unknown_para = sorted(k for k in para if k not in allowed_para)
    if unknown_para:
        detail = ""
        owners = [method_name for method_name, keys in METHOD_PARA_KEYS.items()
                  if any(k in keys for k in unknown_para) and method_name != method]
        if owners:
            detail = f"\n  这些键属于 {owners}：`para` 的内容随 method 变化，写之前先确认方法名。"
        raise SystemExit(
            f"{_where(where)} 的 strategy_equity_selection.para 里出现 method={method} "
            f"不可用的键 {unknown_para}；\n"
            f"  method={method} 时 para 只允许 {sorted(allowed_para)}。"
            f"{detail}\n"
            f"  公共字段（{list(COMMON_KEYS)}）不要写进 para。")
    return method


__all__ = [
    "METHODS", "COMMON_KEYS", "PARA", "METHOD_PARA_KEYS",
    "parse_method", "para_of", "validate_block",
]
