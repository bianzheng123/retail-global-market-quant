# -*- coding: utf-8 -*-
"""timings.s5_composite.levels：**多档位仓位表**（有序布尔规则 → 仓位）。

**库模块**（无可执行入口）：被 `timings/s5_composite/signals.LevelsTiming` 与
`timings/s5_composite/rule_learn.py` import，不在文档锚点扫描范围内
（`scripts/smoke.py::_ANCHOR_SKIP`）。

## 结构

```text
levels = (
  Level(pos=0.0, dnf=<最严重的条件>),   # 首个命中优先
  Level(pos=0.5, dnf=<较轻的条件>),
  Level(pos=1.0, dnf=None),              # 无条件兜底（必须是最后一条）
)
```

顺序即**严重度**：越靠前的档越严重、仓位越低（`pos` 严格递增）。
为什么不用 `buckets`：`buckets` 分档的是**单一标量**，而这里每个档的条件是**各自独立的
布尔表达式**（"趋势破位且流动性枯竭" vs "仅波动率高"），无法压成一个数再分档。

## 求值语义（缺数据不猜）

逐档扫描：某档条件为 True → 取该档 `pos` 并停止；某档条件为 NaN（缺数据）→
**该日仓位 NaN**（无法判定是否命中更高优先级档），由仓位层落到 `default_pos`；
全部为 False → 取兜底档。NaN 出现在已命中之后不影响结果（已决定就不再猜）。

## 嵌套一致性

档位条件是**学习器构造性保证**嵌套的（`C_{i+1} = C_i OR 新增项`，见 `rule_learn`）；
本模块只提供 `expr.implies` 供审计/测试断言，不在解析期强制——手写配置可能出现
交叉条件（部分重叠），只要用户明确知道"首档命中优先"就是合法语义。
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from timings.s5_composite import expr as _expr

#: `levels[i]` 允许的键（`pos` 必填；`of` 除末档外必填）
LEVEL_KEYS = ("pos", "of")

#: 一条档位规则
Level = NamedTuple("Level", [("pos", float), ("dnf", object)])


def _err(where: str, msg: str) -> SystemExit:
    return SystemExit(f"[timings] {where}: {msg}")


def _pos_of(raw: Any, where: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _err(where, f"pos 必须是数值（0~1），收到 {raw!r}")
    pos_value = float(raw)
    if not (0.0 <= pos_value <= 1.0):
        raise _err(where, f"pos={pos_value:g} 越界：仓位只能落在 [0, 1]（不使用杠杆）")
    return pos_value


def parse_levels(raw: Any, *, where: str = "params.levels", norm_window: int,
                 limits: Optional[Mapping] = None) -> tuple:
    """解析 `params.levels` → `tuple[Level, ...]`（构造期校验，越界/顺序/缺档当场报错）。

    规则（全部硬约束）：

    * 非空列表，档数 ∈ [2, `max_levels`]；
    * `pos` 必须**严格递增**（顺序 = 严重度，越严重仓位越低）；
    * 末档**不带** `of`（无条件兜底）；其余档必须有 `of`；
    * `of` 走 `expr.parse`（与/或/非 + 阈值化），同一个 `norm_window` 决定分位口径。
    """
    lim = _expr._limits(limits)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise _err(where, "必须是非空列表，例如 "
                          "[{pos: 0.0, of: {op: cmp, ...}}, {pos: 1.0}]")
    n = len(raw)
    max_levels = int(lim["max_levels"])
    if n > max_levels:
        raise _err(where, f"档数 {n} 超过 max_levels={max_levels}"
                          "（真身 config/timings/gates.yaml::s5_rule_learn）；"
                          "档位越多每档事件越少，实测 3 档已接近样本上限")
    # 单档只允许是「无条件兜底档」= 固定仓位：这是**学习器没学到条件**时的合法产物
    # （2026-11-07：交付链路逐折学习会返回「只剩兜底」的档位表，若这里硬报错，
    #  一折学不出规则就会把整条链路打挂——正确行为是「这一折不择时」）。
    # 手写配置写单档仍会在下面被 `末档必须是无条件兜底` 等规则约束（语义明确，不是静默降级）。
    if n < 2 and not (n == 1 and isinstance(raw[0], Mapping) and "of" not in raw[0]):
        raise _err(where, "至少两档（一个条件档 + 一个兜底档）；只有一档时必须是**无条件兜底档**"
                          "（`{pos: 1.0}` = 固定仓位，由学习器「没学到条件」时产出）")
    out = []
    last_pos = None
    for i, item in enumerate(raw):
        w = f"{where}[{i}]"
        if not isinstance(item, Mapping):
            raise _err(w, f"必须是映射 {{pos, of}}，收到 {type(item).__name__}")
        extra = [k for k in item if k not in LEVEL_KEYS]
        if extra:
            raise _err(w, f"出现未知键 {extra}；只接受 {list(LEVEL_KEYS)}")
        if "pos" not in item:
            raise _err(w, "缺 pos（该档命中后的仓位）")
        pos = _pos_of(item["pos"], w)
        if last_pos is not None and not (pos > last_pos):
            raise _err(w, f"pos={pos:g} 必须严格大于上一档 {last_pos:g}"
                          "（顺序 = 最严重 → 最轻，仓位必须递增）")
        last_pos = pos
        if i == n - 1:
            if "of" in item:
                raise _err(w, "末档必须是无条件兜底（不要写 of）：否则「全部条件不成立」"
                              "时就没有仓位定义")
            out.append(Level(pos=pos, dnf=None))
            continue
        if "of" not in item:
            raise _err(w, f"第 {i} 档缺 of（只有末档可以无条件兜底）")
        out.append(Level(pos=pos, dnf=_expr.parse(item["of"], where=f"{w}.of",
                                                  norm_window=int(norm_window), limits=lim)))
    return tuple(out)


def eval_levels(levels: Sequence[Level], columns: Any, index: Any=None) -> pd.Series:
    """档位表 → 仓位值序列（0~1，NaN = 缺数据无法判定）。

    `columns` 可以是 `pd.DataFrame`（列 = 实例 label）或 `{label: Series}`。
    实现是**按档向量化**（每档一次掩码写入），不含逐日 Python 循环。
    """
    item_index = _expr._index_of(columns, index)
    n = len(item_index)
    out = np.full(n, np.nan, dtype="float64")
    decided = np.zeros(n, dtype=bool)      # 已由更高优先级档决定
    blocked = np.zeros(n, dtype=bool)      # 更高优先级档缺数据 → 整日 NaN
    open_mask = ~decided & ~blocked
    for lv in levels:
        if lv.dnf is None:
            out[open_mask] = float(lv.pos)
            decided |= open_mask
            open_mask = ~decided & ~blocked
            continue
        member_item = _expr.eval_dnf(lv.dnf, columns, item_index).to_numpy(dtype="float64")
        hit = (member_item == 1.0) & open_mask
        if hit.any():
            out[hit] = float(lv.pos)
            decided |= hit
        unknown = np.isnan(member_item) & open_mask
        if unknown.any():
            blocked |= unknown
        open_mask = ~decided & ~blocked
        if not open_mask.any():
            break
    return pd.Series(out, index=item_index, dtype="float64")


def describe_levels(levels: Sequence[Level]) -> str:
    """人话描述（日志 / 报告 / 变体名统一走这里）。"""
    parts = []
    for lv in levels:
        if lv.dnf is None:
            parts.append(f"其余→{lv.pos:.0%}")
        else:
            parts.append(f"{_expr.describe_dnf(lv.dnf)}→{lv.pos:.0%}")
    return " / ".join(parts)


def levels_summary(levels: Sequence[Level], max_len: int = 40) -> str:
    """档位表摘要（进变体名：档数 + 首个条件摘要，保证不同规则不撞名）。"""
    head = f"{len(levels)}档"
    first = next((lv for lv in levels if lv.dnf is not None), None)
    if first is None:
        return head
    tail = _expr.dnf_summary(first.dnf, max_len=max(8, max_len - len(head)))
    return (head + ":" + tail)[:max_len]


def to_params(levels: Sequence[Level]) -> list:
    """档位表 → 可直接粘回 `params.levels` 的配置（冻结闭环）。

    学出来的规则用它落盘，定稿时粘进 `train.yaml` 即可复现，不依赖学习器。
    字面量自带 `factor / params_key`，所以冻结不需要额外传实例表。
    """
    out = []
    for lv in levels:
        if lv.dnf is None:
            out.append({"pos": float(lv.pos)})
        else:
            out.append({"pos": float(lv.pos), "of": _expr.to_condition(lv.dnf)})
    return out


def apply_min_hold(value: "pd.Series", n: int) -> "pd.Series":
    """**仓位最小持有期**：仓位一旦变化就锁定 `n` 个交易日（`n <= 1` 原样返回）。

    为什么需要它（2026-11-07 首次实跑的教训）：多档位 + 日频判定会让仓位在
    「0 ↔ 0.5 ↔ 1」之间反复跳，实测年均**单边换手 22.6 倍**，按 0.2% 单边成本
    就是约 4.5%/年——把规则本身的 α（回归 α +2.6%/年）整段吃掉。
    持有期是最直接的刹车：`n = 5`（= 执行周期 `rebalance_days`）约把切换次数压到 1/n。

    语义细节（每一条都有单测）：

    * **只在「变了」的时候锁定**：锁定期内即便规则给出别的仓位也维持原仓位，到期后取当日规则仓位；
    * `NaN`（该日规则算不出仓位）**既不算变化、也不解锁**：保持当前仓位继续锁，
      缺数据日的兜底仍由收尾层 `default_pos` 负责（这里不猜）；
    * 序列开头就是 NaN 时输出仍是 NaN（交给收尾层兜底），不把首日 NaN 当成一次切换。

    为什么是 Python 循环而不是向量化：T ≈ 4000（单指数十三年）、每折只调一次，
    开销毫秒级；而「锁定 n 日」是带状态的顺序决策，向量化要么写不出、要么用
    `cummax` 之类的技巧把语义弄糊（本项目 prefer 可读且可测）。**它不在热路径上**
    （不进因子层 / 分位矩阵层，也不按股票 × 交易日展开）。
    """
    series_value = pd.Series(value, dtype="float64")
    lock = int(n)
    if lock <= 1 or series_value.empty:
        return series_value
    vals = series_value.to_numpy(dtype="float64")
    out = np.empty_like(vals)
    cur = np.nan
    hold = 0
    for i, level_value in enumerate(vals):
        if np.isfinite(level_value):
            if not np.isfinite(cur):
                # 首个有效值：直接采纳。**不计入锁定期** —— 建仓不是「切换」，
                # 若这里开始计时，序列开头的真实信号会被无谓地推迟 n 天。
                cur, hold = float(level_value), 0
            elif float(level_value) != cur and hold <= 0:
                cur, hold = float(level_value), lock          # 允许切换，重新计时
        out[i] = cur
        if hold > 0:
            hold -= 1
    return pd.Series(out, index=series_value.index, dtype="float64")


__all__ = [
    "LEVEL_KEYS", "Level", "apply_min_hold", "describe_levels", "eval_levels",
    "levels_summary", "parse_levels", "to_params",
]
