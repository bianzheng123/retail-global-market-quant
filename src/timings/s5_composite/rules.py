# -*- coding: utf-8 -*-
"""timings.s5_composite.rules：**规则层**——把 0~1 的合成信号映射成仓位（sigmoid / linear / 分档）。

**库模块**（无可执行入口）：被 `timings/s5_composite/signals.py` 与 `plan.py` import，
不在文档锚点扫描范围内（`scripts/smoke.py::_ANCHOR_SKIP`）。

## 分档语义（有序、首个匹配优先、末条兜底）

```yaml
buckets:
  - {lt: 0.3, pos: 0.0}      # 因子处于近一年 30% 分位以下 → 空仓
  - {lt: 0.7, pos: 0.5}      # 30%~70% 分位 → 半仓
  - {pos: 1.0}               # 其余（≥70% 分位）→ 满仓
```

规则按书写顺序**首个命中即止**，所以：

* 不需要写区间端点（`0.3~0.7` 由「第一条没命中、第二条命中」自然表达），也就不会出现
  区间重叠 / 断档的配置错误；
* **最后一条必须是兜底档**（只写 `pos`，不带比较符）——否则「没命中任何档」的情况就没有
  仓位定义；
* 比较符只用 `< / <= / > / >=`（不用 `eq`：分位是连续量，等于阈值几乎不会发生，
  写了只会让配置看起来精确、实际无效）；
* 非兜底档必须是**同族且单调**：`lt/le` 阈值递增，或 `gt/ge` 阈值递减——顺序一乱，
  「首个匹配」就成了随机行为，这里直接报错。

## 缺值

分位为 NaN（预热不足 / 因子全缺数据）→ `default_pos`，**不参与任何比较**。
理由：给 NaN 落「第一个档」等于把「不知道」当成「看空」，会在样本头几年制造假信号。

## 越界

`pos` 必须落在 `[0, 1]`：择时只决定「用多少比例的钱」，不用杠杆
（见 `docs/03_策略研究/需求与约束.md`「不使用杠杆」）。要「低波动时不减仓」写 `pos: 1.0`。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

#: 比较符（词表属代码：改了要同步 `parse_buckets` 的分派与文档）
OPS = ("lt", "le", "gt", "ge")

#: 每个比较符的比较函数
_CMP = {
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
}

#: 比较符 → 展示符号（日志/报告用，避免出现 `lt 0.3` 这种半英文）
_SYM = {"lt": "<", "le": "≤", "gt": ">", "ge": "≥"}

#: 比较符 → 单调方向族（`lt/le` 阈值必须递增，`gt/ge` 必须递减）
_FAMILY = {"lt": "lt", "le": "lt", "gt": "gt", "ge": "gt"}


class Bucket(NamedTuple):
    """一个档位：命中 `pct <op> value` 就取仓位 `pos`；`op=None` 表示兜底档。"""

    op: str | None
    value: float | None
    pos: float

    def text(self) -> str:
        return "其余" if self.op is None else f"分位 {_SYM[self.op]} {self.value:g}"


def _pos_of(raw: Any, where: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SystemExit(f"[timings] {where}.pos 必须是数值（0~1），收到 {raw!r}")
    pos_value = float(raw)
    if not (0.0 <= pos_value <= 1.0):
        raise SystemExit(
            f"[timings] {where}.pos={pos_value} 越界：择时仓位只能落在 [0, 1]（不使用杠杆）。\n"
            "  要「不降仓」写 pos: 1.0；要「空仓」写 pos: 0.0")
    return pos_value


def parse_buckets(raw: Any) -> tuple[Bucket, ...]:
    """校验并解析分档规则 → `tuple[Bucket, ...]`（构造期失败，不留到回测中途）。"""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise SystemExit(
            "[timings] params.buckets 必须是非空列表，例如 "
            "[{lt: 0.3, pos: 0.0}, {pos: 1.0}]（末条必须是兜底档）")
    allowed = set(OPS) | {"pos"}
    out: list[Bucket] = []
    family: set[str] | None = None
    last_cut: float | None = None
    for i, item in enumerate(raw):
        where = f"params.buckets[{i}]"
        if not isinstance(item, Mapping):
            raise SystemExit(f"[timings] {where} 必须是映射（如 {{lt: 0.3, pos: 0.5}}）")
        extra = [key_name for key_name in item if key_name not in allowed]
        if extra:
            raise SystemExit(f"[timings] {where} 出现未知键 {extra}；只接受 {sorted(allowed)}")
        if "pos" not in item:
            raise SystemExit(f"[timings] {where} 缺 pos（该档命中后取多少仓位）")
        pos = _pos_of(item["pos"], where)
        ops = [key_name for key_name in item if key_name in OPS]
        if len(ops) > 1:
            raise SystemExit(f"[timings] {where} 同时写了多个比较符 {ops}：一档只判一个条件")
        if not ops:                                  # 兜底档
            if i != len(raw) - 1:
                raise SystemExit(
                    f"[timings] {where} 是不带比较符的兜底档，但它不是最后一档："
                    "兜底档只能写在末尾（否则它后面的档永远命中不到）")
            out.append(Bucket(None, None, pos))
            continue
        op = ops[0]
        raw_value = item[op]
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise SystemExit(f"[timings] {where}.{op} 必须是数值（分位阈值，0~1），收到 {raw_value!r}")
        raw_value = float(raw_value)
        fam = _FAMILY[op]
        if family is None:
            family = fam
        elif family != fam:
            raise SystemExit(
                f"[timings] {where} 比较符族与前面的档不一致（前面用 {'/'.join(sorted(family))}，"
                f"本档用 {op}）：同一份 buckets 只能朝一个方向单调")
        if last_cut is not None:
            ok = raw_value > last_cut if op in ("lt", "le") else raw_value < last_cut
            if not ok:
                raise SystemExit(
                    f"[timings] {where} 阈值 {raw_value:g} 顺序错误：{'lt/le' if op in ('lt', 'le') else 'gt/ge'} "
                    f"档必须单调（上一档 {last_cut:g}）。首个匹配优先，顺序错等于规则随机")
        last_cut = raw_value
        out.append(Bucket(op, raw_value, pos))
    if out[-1].op is not None:
        raise SystemExit(
            "[timings] params.buckets 末条必须是兜底档（只写 pos，不带比较符），"
            "否则「没命中任何条件」时没有仓位定义")
    return tuple(out)


def apply_buckets(pct: pd.Series, buckets: Sequence[Bucket], default_pos: float) -> pd.Series:
    """分位序列 → 仓位序列（首个匹配优先；NaN → `default_pos`）。

    实现是**按档向量化**（每档一次布尔掩码赋值，档数 ≤ 十几），不含逐日 Python 循环；
    倒序写入让「先写的档」优先级更高，与 `parse_buckets` 的顺序语义严格一致。
    """
    dp = float(default_pos)
    if not (0.0 <= dp <= 1.0):
        raise SystemExit(
            f"[timings] default_pos={default_pos} 越界：只能落在 [0, 1]（不使用杠杆）")
    series_value = pd.Series(pct, dtype="float64")
    vals = series_value.to_numpy(dtype="float64")
    valid = np.isfinite(vals)
    out = np.full(vals.size, dp, dtype="float64")
    for b in reversed(list(buckets)):
        if b.op is None:
            out[valid] = float(b.pos)
        else:
            hit = valid & _CMP[b.op](vals, float(b.value))
            out[hit] = float(b.pos)
    return pd.Series(out, index=series_value.index, dtype="float64")


def describe_buckets(buckets: Sequence[Bucket], default_pos: float) -> str:
    """人话描述（日志 / 结果表 / 报告统一走这里）。"""
    parts = []
    for b in buckets:
        if b.op is None:
            parts.append(f"其余→{b.pos:.0%}")
        else:
            parts.append(f"{b.text()}→{b.pos:.0%}")
    return " / ".join(parts) + f" / 缺值→{float(default_pos):.0%}"


# --------------------------------------------------------------------------- #
# sigmoid：0~1 信号 → 0~1 仓位（2026-11-04 用户口径：**先 sigmoid、再 buckets 取整**）
# --------------------------------------------------------------------------- #
#: `sigmoid` 块允许的键（`k` 斜率 / `center` 中心）
SIGMOID_KEYS = ("k", "center")


def parse_sigmoid(raw: Any) -> dict | None:
    """校验 `params.sigmoid`：`{k: 正数, center: 0~1}`；`None` / 空 = 不做 sigmoid（恒等）。

    为什么不给缺省：`k` 直接决定「半仓区有多宽」，属实验可调参量（真身
    `strategy_timings.items[i].params.sigmoid`）；代码给个默认值会让不同实验的仓位不可比。
    """
    if raw in (None, {}, []):
        return None
    if not isinstance(raw, Mapping):
        raise SystemExit(
            f"[timings] params.sigmoid 必须是映射 {{k, center}}，收到 {type(raw).__name__}；"
            "不想做 sigmoid 就不写这个键（= 恒等映射）")
    extra = [key_name for key_name in raw if key_name not in SIGMOID_KEYS]
    if extra:
        raise SystemExit(f"[timings] params.sigmoid 出现未知键 {extra}；只接受 {list(SIGMOID_KEYS)}")
    missing = [key_name for key_name in SIGMOID_KEYS if key_name not in raw or raw[key_name] is None]
    if missing:
        raise SystemExit(
            f"[timings] params.sigmoid 缺键 {missing}；必须写全 {{k: 斜率, center: 中心}}"
            "（如 {k: 8.0, center: 0.5}）")
    key_name = float(raw["k"])
    center = float(raw["center"])
    if not (key_name > 0):
        raise SystemExit(f"[timings] params.sigmoid.k={key_name:g} 必须 > 0（k 越大、半仓区越窄）")
    if not (0.0 <= center <= 1.0):
        raise SystemExit(
            f"[timings] params.sigmoid.center={center:g} 越界：应落在 [0, 1]"
            "（0.5 = 合成信号的中位处给半仓）")
    return {"k": key_name, "center": center}


def apply_sigmoid(values: Any, sigmoid: Any) -> pd.Series:
    """0~1 信号 → 0~1 仓位：`1/(1+exp(-k×(x−center)))`；`sigmoid=None` 原样返回（恒等）。

    NaN 透传（预热 / 缺数据仍落 `default_pos`），指数项做数值截断避免 `exp` 溢出告警。
    """
    series_value = pd.Series(values, dtype="float64")
    if not sigmoid:
        return series_value
    slope_value = float(sigmoid["k"])
    center_value = float(sigmoid["center"])
    value_array = series_value.to_numpy(dtype="float64")
    z = np.clip(-slope_value * (value_array - center_value), -500.0, 500.0)
    out = 1.0 / (1.0 + np.exp(z))
    return pd.Series(out, index=series_value.index, dtype="float64")


def describe_sigmoid(sigmoid: Any) -> str:
    """人话描述（日志 / 报告口径块）。"""
    if not sigmoid:
        return "无 sigmoid（恒等映射）"
    return f"sigmoid k={float(sigmoid['k']):g} center={float(sigmoid['center']):g}"


# --------------------------------------------------------------------------- #
# linear：0~1 信号 → 0~1 仓位（连续线性映射，2026-11-07 用户口径）
# --------------------------------------------------------------------------- #
#: `linear` 块允许的键（`cap_lo` 仓位下限）
LINEAR_KEYS = ("cap_lo",)


def parse_linear(raw: Any) -> dict | None:
    """校验 `params.linear`：`{cap_lo: 0~1}`；`None` / 空 = 不做线性映射。

    语义：`pos = cap_lo + (1 − cap_lo) × score`（score 越高越看多 → 仓位越高）。

    与 `sigmoid` 的区别：sigmoid 是 S 形（中段陡、两端平），**linear 是整段等斜率**，
    因此「每恶化一分位、减多少仓位」是常数 —— 研究结论是这种连续小步减仓在
    小市值池上的效果（回撤 −30% vs 满仓 −54%）明显好于「0/1 分档」，
    而 0/1 分档等价于 `cap_lo=0` + 单阈值 buckets。

    为什么不给缺省：`cap_lo` 直接决定「最坏情况的底仓」，属实验可调参量
    （真身 `strategy_timings.items[i].params.linear`）；代码给默认值会让不同实验不可比。
    """
    if raw in (None, {}, []):
        return None
    if not isinstance(raw, Mapping):
        raise SystemExit(
            f"[timings] params.linear 必须是映射 {{cap_lo}}，收到 {type(raw).__name__}；"
            "不想做线性映射就不写这个键（= 恒等映射）")
    extra = [key_name for key_name in raw if key_name not in LINEAR_KEYS]
    if extra:
        raise SystemExit(f"[timings] params.linear 出现未知键 {extra}；只接受 {list(LINEAR_KEYS)}")
    if "cap_lo" not in raw or raw["cap_lo"] is None:
        raise SystemExit(
            "[timings] params.linear 缺键 cap_lo；必须写 {{cap_lo: 下限}}（如 {{cap_lo: 0.3}}）")
    cap_lo = float(raw["cap_lo"])
    if not (0.0 <= cap_lo <= 1.0):
        raise SystemExit(
            f"[timings] params.linear.cap_lo={cap_lo:g} 越界：应落在 [0, 1]"
            "（0 = 最坏情况可空仓；1 = 不做减仓）")
    return {"cap_lo": cap_lo}


def apply_linear(values: Any, linear: Any) -> pd.Series:
    """0~1 信号 → 0~1 仓位：`cap_lo + (1−cap_lo)×x`；`linear=None` 原样返回（恒等）。

    NaN 透传（预热 / 缺数据仍落 `default_pos`）。
    """
    series_value = pd.Series(values, dtype="float64")
    if not linear:
        return series_value
    code_text = float(linear["cap_lo"])
    item = series_value.to_numpy(dtype="float64")
    return pd.Series(code_text + (1.0 - code_text) * item, index=series_value.index, dtype="float64")


def describe_linear(linear: Any) -> str:
    """人话描述（日志 / 报告口径块）。"""
    if not linear:
        return "无 linear（信号直接落分档）"
    code_text = float(linear["cap_lo"])
    return f"linear cap_lo={code_text:.0%}（仓位 = {code_text:.0%} + {1 - code_text:.0%}×分位）"


__all__ = [
    "LINEAR_KEYS", "OPS", "SIGMOID_KEYS", "Bucket", "apply_buckets", "apply_linear",
    "apply_sigmoid", "describe_buckets", "describe_linear", "describe_sigmoid",
    "parse_buckets", "parse_linear", "parse_sigmoid",
]
