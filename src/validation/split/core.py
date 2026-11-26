# -*- coding: utf-8 -*-
"""validation.split：**数据集划分的底层实现**（纯日期计算，零因子依赖、零策略依赖）。

> **2026-11-11 起本模块降为内部实现**：对外唯一入口是 `validation.tuning.split_plan`
> （`by_ratio` / `by_years` / `confirm` / `fold_plan`）。除 `validation/tuning/split_plan.py` 外，
> **任何地方都不许直接 import 本模块**——否则又会出现「第二个地方定义怎么切段」。

## 两套切分，各有用途（2026-11-23 起）

| 函数 | 段数 | 用途 |
|---|---|---|
| `split_plan`（按**比例** `"7:3"` / `"6:2:2"`） | 2 或 3 | **定权/筛选内部切分**（s3 `single_filter.split_ratio`、s5 `composite.split_ratio`），不是滚动折 |
| `split_plan_by_months` / `split_plan_by_years` | **2（train + eval）** | 滚动折与终测的折内切分；`eval` 的角色由外层 `EvalUnit.role` 给出 |
| `tail_holdout_plan` | **2（train + eval）** | 训练段内部尾部留一段评估（原 `three_way_plan`，s4 折外确认） |

滚动折的月度口径与 `validation.wfo.windows.month_spans` 同构（折锚在折月、整段锚在轴末端），
因此「一折的两段」与「整段一次切分」是同一套几何。

## 比例取整规则（写死，可复现）

    counts[i] = floor(ratio[i] × 总年数)   （前 k-1 段）
    counts[-1] = 总年数 − Σ counts[:-1]     （最后一段吸收余数）

每段至少 1 年；年数不够切 k 段时**开跑前报错**，不做静默兜底。

## 预热（`warmup`，2026-11-07 用户决议：按段归属）

W 由调用方（因子域 `factors.warmup.warmup_of`）**全自动**算好传入，本模块不推导：

| 段 | 预热来源 | 有效评估区间 |
|---|---|---|
| train | **训练段自身前 W 天**（`in_block_head`，段内） | `train_days[W:]`，前 W 天不进任何统计 |
| eval  | **训练段尾部 W 天**（`prev_block_tail`，落在评估段之前） | 整个 eval 段 |

`W >= len(train_days)` 直接报错，绝不静默降级。

**依赖红线**：本模块不得 import `equity_selection.multifactor.*` / `data.*` / `timings.*` /
`equity_selection.earnings_event.*` / `index.*`，也不得 import `validation.backtest.portfolio` / `facade`。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: 预热来源枚举（结构性约定）：训练段只能用段内头部，评估段只能用训练段尾部
WARMUP_IN_BLOCK = "in_block_head"
WARMUP_PREV_TAIL = "prev_block_tail"

#: 折内两段名（顺序即时间顺序）
SEGMENTS_2 = ("train", "eval")
#: 定权/筛选内部按比例切分的段名（**不是折**，见模块 docstring 的表）
SEGMENTS_3 = ("train", "valid", "test")


# --------------------------------------------------------------------------- #
# 一、比例解析（定权/筛选内部切分用）
# --------------------------------------------------------------------------- #
def parse_ratio(spec: Any) -> Tuple[float, ...]:
    """比例 → 归一化小数元组。

    支持三种写法（YAML 里推荐字符串，可读性最好）：
      · `"7:3"`     → `(0.7, 0.3)`（两段）
      · `"6:2:2"`   → `(0.6, 0.2, 0.2)`（三段，定权内部用）
      · `0.7`（数字）→ `(0.7, 0.3)`（等价写法）

    冒号支持中英文（`：`），也接受 `"70:30"` 这类整数比（按总和归一）。
    段数只允许 2 或 3，其余直接报错。
    """
    if isinstance(spec, bool):
        raise SystemExit(f"[validation.split] split_ratio={spec!r} 非法（布尔不是比例）")
    if isinstance(spec, (int, float)):
        parsed_ratio = float(spec)
        if not (0.0 < parsed_ratio < 1.0):
            raise SystemExit(
                f"[validation.split] split_ratio={spec!r} 非法：数字形态应落在 (0, 1) 内"
                "（0.7 = 训练 70% / 测试 30%）；也可直接写字符串 '7:3' / '6:2:2'")
        return (parsed_ratio, 1.0 - parsed_ratio)

    txt = str(spec or "").strip().replace("：", ":")
    if not txt:
        raise SystemExit("[validation.split] split_ratio 为空：应写 '7:3' 或 '6:2:2'")
    parts = [part_text.strip() for part_text in txt.split(":")]
    if any(not part_text for part_text in parts):
        raise SystemExit(f"[validation.split] split_ratio={spec!r} 有空的段（检查冒号）")
    try:
        vals = tuple(float(part_text) for part_text in parts)
    except ValueError:
        raise SystemExit(
            f"[validation.split] split_ratio={spec!r} 不是比例：应写 '7:3'（两段）"
            "或 '6:2:2'（三段）")
    if len(vals) not in (2, 3):
        raise SystemExit(
            f"[validation.split] split_ratio={spec!r} 有 {len(vals)} 段：只支持 2 段"
            "或 3 段（定权内部切分）")
    if any(ratio_value <= 0 for ratio_value in vals):
        raise SystemExit(f"[validation.split] split_ratio={spec!r} 每段比例必须为正数")
    total = sum(vals)
    return tuple(ratio_value / total for ratio_value in vals)


def partition_names(ratio: Any) -> Tuple[str, ...]:
    """比例 → 段名元组（2 段 = train/test，3 段 = train/valid/test）。"""
    return SEGMENTS_3 if len(parse_ratio(ratio)) == 3 else ("train", "test")


# --------------------------------------------------------------------------- #
# 二、按自然年切段（唯一实现）
# --------------------------------------------------------------------------- #
def split_counts(n_years: int, ratio: Any) -> Dict[str, int]:
    """总年数 + 比例 → 每段年数（`floor` 前段、余数归最后一段、每段 ≥ 1）。"""
    parts = parse_ratio(ratio)
    names = partition_names(ratio)
    n = int(n_years)
    if n < len(parts):
        raise SystemExit(
            f"[validation.split] 只有 {n} 个自然年，切不出 {len(parts)} 段"
            f"（split_ratio={ratio!r}）：请拉长 stock_candidates.start~end，"
            "或改用两段比例")
    counts = [int(math.floor(part_text * n)) for part_text in parts]
    counts[-1] = n - sum(counts[:-1])
    short = [(nm, count) for nm, count in zip(names, counts) if count < 1]
    if short:
        raise SystemExit(
            f"[validation.split] split_ratio={ratio!r} 在 {n} 个自然年上切出空段 {short}"
            f"（按 floor 取整后某段为 0 年）；请调整比例或拉长区间")
    return dict(zip(names, counts))


def year_partition(years: Sequence[str], ratio: Any) -> Dict[str, List[str]]:
    """年份集合 → `{"train": [年…], "valid": […]?, "test": […]}`（自然年闭区间、时间顺序）。"""
    ys = sorted({str(year_text)[:4] for year_text in (years or ())})
    if not ys:
        raise SystemExit("[validation.split] 年份集合为空，无法划分数据集")
    counts = split_counts(len(ys), ratio)
    out: Dict[str, List[str]] = {}
    i = 0
    for name, part_count in counts.items():
        out[name] = ys[i:i + part_count]
        i += part_count
    return out


def day_partition(trade_days: Sequence[str], ratio: Any) -> Dict[str, List[str]]:
    """交易日 → 按年份归并后的分段（交易日闭区间、升序）。"""
    days = [str(trade_date) for trade_date in (trade_days or ())]
    if not days:
        raise SystemExit("[validation.split] 交易日为空，无法划分数据集"
                         "（检查 stock_candidates.start/end 与交易日历）")
    part = year_partition([trade_date[:4] for trade_date in days], ratio)
    out: Dict[str, List[str]] = {}
    for name, ys in part.items():
        keep = set(ys)
        seg = [trade_date for trade_date in days if trade_date[:4] in keep]
        if not seg:
            raise SystemExit(
                f"[validation.split] {name} 段（年份 {'~'.join([ys[0], ys[-1]])}）"
                "在交易日历里没有数据")
        out[name] = seg
    return out


def split_plan(trade_days: Sequence[str], split_ratio: Any,
               warmup: int = 0, who: str = "") -> dict:
    """**定权/筛选内部**的比例切分（2 段或 3 段）+ 按段归属的预热窗口。

    ⚠️ 这不是滚动折：滚动折与终测的两段切分见 `split_plan_by_months` / `tail_holdout_plan`。
    本函数服务 `strategy_equity_selection.para.single_filter.split_ratio` 与
    `...para.composite.split_ratio`（s3/s5 内部怎么分训练与检验）。

    返回 dict：`mode / ratio / partition / split_i / n_train / n_valid / n_test /
    train_days / valid_days / test_days / *_range / *_warmup_* / train_eff_* /
    panel_days / warmup / warmup_source`。
    """
    tag = f"[{who}] " if who else ""
    days: List[str] = [str(trade_date) for trade_date in trade_days]
    if not days:
        raise SystemExit(f"{tag}交易日为空，无法划分训练/测试段"
                         "（检查 stock_candidates.start/end 与 trade_cal）")

    ratio = str(split_ratio).strip() if isinstance(split_ratio, str) else split_ratio
    parts = day_partition(days, ratio)
    names = partition_names(ratio)
    missing = [nm for nm in names if nm not in parts]
    if missing:
        raise SystemExit(f"{tag}内部错误：划分缺段 {missing}（names={names}）")

    train_days = parts["train"]
    test_days = parts["test"]
    valid_days = parts.get("valid", [])
    train_range = [train_days[0], train_days[-1]]
    test_range = [test_days[0], test_days[-1]]
    valid_range = [valid_days[0], valid_days[-1]] if valid_days else []

    warm = max(0, int(warmup or 0))

    def _too_short(seg: str, n: int) -> SystemExit:
        return SystemExit(
            f"{tag}预热 {warm} 天装不进 {seg} 段（该段只有 {n} 天）：\n"
            f"  · 训练段 = 段内前 {warm} 天预热（不参与 IC / 选参 / 学权重）→ 需要 > {warm} 天；\n"
            f"  修正方向：① 拉长 stock_candidates.start~end；② 调整切分比例"
            f"（当前 {ratio!r}）；③ 改用 lookback 更短的因子（W 由因子定义自动推导）。\n"
            f"  区间：train {train_range} / valid {valid_range or '（两段无验证段）'} / "
            f"test {test_range}")

    if warm >= len(train_days):
        raise _too_short("训练", len(train_days))
    train_warm = train_days[:warm]
    train_eff = train_days[warm:]
    if not train_eff:
        raise _too_short("训练", len(train_days))

    if valid_days and warm >= len(valid_days):
        raise _too_short("验证", len(valid_days))
    valid_warm = train_days[-warm:] if (valid_days and warm) else []
    if valid_days:
        test_warm = valid_days[-warm:] if warm else []
        test_warm_from = "valid"
    else:
        test_warm = train_days[-warm:] if warm else []
        test_warm_from = "train"

    ordered = [("train", train_range)]
    if valid_range:
        ordered.append(("valid", valid_range))
    ordered.append(("test", test_range))
    for (k1, a), (k2, b) in zip(ordered, ordered[1:]):
        if not a[1] < b[0]:
            raise SystemExit(f"{tag}内部错误：{k1} 段 {a} 与 {k2} 段 {b} 重叠/未相邻")
    if train_warm and not (train_warm[0] >= train_range[0] and train_warm[-1] <= train_range[1]):
        raise SystemExit(f"{tag}内部错误：训练段预热 {train_warm[0]}~{train_warm[-1]} "
                         f"越出训练段 {train_range}")
    if valid_warm and valid_range and not valid_warm[-1] < valid_range[0]:
        raise SystemExit(f"{tag}内部错误：验证段预热 {valid_warm[-1]} 未落在验证段 "
                         f"{valid_range[0]} 之前")
    if test_warm and not test_warm[-1] < test_range[0]:
        raise SystemExit(f"{tag}内部错误：测试段预热 {test_warm[-1]} 未落在测试段 "
                         f"{test_range[0]} 之前")

    mode = "three_way" if len(names) == 3 else "two_way"
    return {
        "mode": mode,
        "ratio": ratio,
        "partition": year_partition([trade_date[:4] for trade_date in days], ratio),
        "split_i": int(len(train_days)),
        "n_train": len(train_days),
        "n_valid": len(valid_days),
        "n_test": len(test_days),
        "n_train_eff": len(train_eff),
        "train_days": train_days,
        "valid_days": valid_days,
        "test_days": test_days,
        "train_range": train_range,
        "valid_range": valid_range,
        "test_range": test_range,
        "train_warmup_days": train_warm,
        "train_warmup_range": [train_warm[0], train_warm[-1]] if train_warm else [],
        "train_eff_days": train_eff,
        "train_eff_range": [train_eff[0], train_eff[-1]],
        "valid_warmup_days": valid_warm,
        "valid_warmup_range": [valid_warm[0], valid_warm[-1]] if valid_warm else [],
        "test_warmup_days": test_warm,
        "test_warmup_range": [test_warm[0], test_warm[-1]] if test_warm else [],
        "panel_days": list(days),
        "warmup": warm,
        "warmup_source": {"train": WARMUP_IN_BLOCK,
                          "valid": WARMUP_PREV_TAIL if valid_days else "",
                          "test": WARMUP_PREV_TAIL,
                          "test_from": test_warm_from},
    }


# --------------------------------------------------------------------------- #
# 三、两段折切分（滚动折 / 终测 / 尾部 holdout，唯一实现）
# --------------------------------------------------------------------------- #
def _assemble_plan(days: Sequence[str], train_days: Sequence[str],
                   eval_days: Sequence[str], warmup: int, ratio: str,
                   partition: Dict[str, Sequence[str]], tag: str,
                   role: str) -> dict:
    """两段交易日 → 统一计划 dict（含预热归属）。

    `split_plan_by_years` / `split_plan_by_months` / `tail_holdout_plan` 只在
    「怎么挑出两段」上不同，预热归属与返回结构**必须逐键一致**，因此共用本函数。
    `role` 由调用方给出（`valid` / `test`），本函数只原样记录。
    """
    W = max(int(warmup or 0), 0)
    if not train_days:
        raise SystemExit(f"{tag}训练段为空")
    if not eval_days:
        raise SystemExit(f"{tag}评估段为空")
    if W >= len(train_days):
        raise SystemExit(
            f"{tag}预热 {W} 天装不进训练段（该段只有 {len(train_days)} 天）："
            f"train {train_days[0]}~{train_days[-1]}")
    train_warm = list(train_days[:W])
    train_eff = list(train_days[W:])
    eval_warm = list(train_days[-W:]) if W else []
    if eval_warm and not eval_warm[-1] < eval_days[0]:
        raise SystemExit(f"{tag}评估段预热 {eval_warm[-1]} 未落在评估段 {eval_days[0]} 之前")

    train_range = [train_days[0], train_days[-1]]
    eval_range = [eval_days[0], eval_days[-1]]
    if not train_range[1] < eval_range[0]:
        raise SystemExit(f"{tag}内部错误：train 段 {train_range} 与 eval 段 {eval_range} 重叠")
    return {
        "role": str(role),
        "ratio": ratio,
        "partition": {k: sorted(partition_days) for k, partition_days in partition.items()
                      if partition_days},
        "split_i": len(train_days),
        "n_train": len(train_days),
        "n_eval": len(eval_days),
        "n_train_eff": len(train_eff),
        "train_days": list(train_days),
        "eval_days": list(eval_days),
        "train_range": train_range,
        "eval_range": eval_range,
        "train_warmup_days": train_warm,
        "train_warmup_range": [train_warm[0], train_warm[-1]] if train_warm else [],
        "train_eff_days": train_eff,
        "train_eff_range": [train_eff[0], train_eff[-1]],
        "eval_warmup_days": eval_warm,
        "eval_warmup_range": [eval_warm[0], eval_warm[-1]] if eval_warm else [],
        "panel_days": sorted(set(train_days) | set(eval_days)),
        "warmup": W,
        "warmup_source": {"train": WARMUP_IN_BLOCK,
                          "eval": WARMUP_PREV_TAIL if eval_warm else ""},
    }


def split_plan_by_years(trade_days: Sequence[str], train_years: Optional[int],
                        eval_years: int, warmup: int = 0, who: str = "",
                        role: str = "test") -> dict:
    """**按年数、轴末端锚定**的两段切分（训练段内 CV 诊断 / 折外确认用）。

        eval  = 最后 `eval_years` 个自然年
        train = eval 之前的 `train_years` 个自然年
                （`train_years=None` → **扩窗**：轴起点到 eval 之前全部年份）
    """
    tag = f"[{who}] " if who else ""
    days = [str(trade_date) for trade_date in (trade_days or ())]
    if not days:
        raise SystemExit(f"{tag}split_plan_by_years: 交易日为空")
    expanding = train_years is None
    ty = 0 if expanding else max(int(train_years), 1)
    ey = max(int(eval_years), 1)
    years = sorted({trade_date[:4] for trade_date in days})
    need = ty + ey
    if len(years) < need:
        raise SystemExit(
            f"{tag}split_plan_by_years: 只有 {len(years)} 个自然年，装不下 "
            f"train {ty} + eval {ey} = {need} 年（数据轴 {years[0]}~{years[-1]}）；"
            f"请拉长 stock_candidates.start~end 或减小 split 年数")

    eval_set = set(years[-ey:])
    tr_set = set(years[:-ey] if expanding else years[-need:-ey])

    def _take(ys: Sequence[str]) -> List[str]:
        return [trade_date for trade_date in days if trade_date[:4] in ys]

    eval_days = _take(eval_set)
    train_days = _take(tr_set)
    if not train_days or not eval_days:
        raise SystemExit(f"{tag}split_plan_by_years: train/eval 段为空（years={years}）")
    ratio = f"expanding:{ey}y" if expanding else f"{ty}y:{ey}y"
    return _assemble_plan(days, train_days, eval_days, warmup, ratio,
                          {"train": tr_set, "eval": eval_set}, tag, role)


def split_plan_by_months(trade_days: Sequence[str], train_months: Optional[int],
                         eval_months: int, warmup: int = 0, who: str = "",
                         role: str = "test") -> dict:
    """**按月数、轴末端锚定**的两段切分（2026-11-23 起滚动折与终测的唯一口径）。

        eval  = 最后 `eval_months` 个自然月
        train = eval 之前 `train_months` 个自然月
                （`train_months=None` → **扩窗**：轴起点到 eval 之前全部月份）

    这正是 `validation.wfo.windows.month_spans` 的口径（折锚在折月、整段锚在轴末端），
    因此「一折的两段」与「整段一次切分」是同一套几何。`role` 由调用方给出。
    """
    from validation.wfo.windows import ym_of_day

    tag = f"[{who}] " if who else ""
    days = [str(trade_date) for trade_date in (trade_days or ())]
    if not days:
        raise SystemExit(f"{tag}split_plan_by_months: 交易日为空")
    expanding = train_months is None
    ty = 0 if expanding else max(int(train_months), 1)
    ey = max(int(eval_months), 1)
    months = sorted({ym_of_day(trade_date) for trade_date in days})
    need = ty + ey
    if len(months) < need:
        raise SystemExit(
            f"{tag}split_plan_by_months: 只有 {len(months)} 个自然月，装不下 "
            f"train {ty} + eval {ey} = {need} 月"
            f"（数据轴 {months[0]}~{months[-1]}）；"
            f"请拉长 stock_candidates.start~end 或减小 split 月数")

    eval_set = set(months[-ey:])
    tr_set = set(months[:-ey] if expanding else months[-need:-ey])

    def _take(ym_set: Sequence[int]) -> List[str]:
        return [trade_date for trade_date in days if ym_of_day(trade_date) in ym_set]

    eval_days = _take(eval_set)
    train_days = _take(tr_set)
    if not train_days or not eval_days:
        raise SystemExit(f"{tag}split_plan_by_months: train/eval 段为空（months={months}）")
    ratio = f"expanding:{ey}m" if expanding else f"{ty}m:{ey}m"
    return _assemble_plan(days, train_days, eval_days, warmup, ratio,
                          {"train": tr_set, "eval": eval_set}, tag, role)


def tail_holdout_plan(trade_days: Sequence[str], eval_years: int = 1,
                      warmup: int = 0, who: str = "confirm") -> dict:
    """训练段内部**尾部留一段评估**（原 `three_way_plan`，s4 折外确认用）。

    与 `split_plan` 的分工：`split_plan` 按比例把全区间切成多段；本函数只把
    给定区间的尾部 `eval_years` 个自然年切出来作评估段（`role="valid"`），
    其余为训练段。预热口径与其它切分一致（训练段内前 W 天预热、评估段取训练段尾部 W 天）。
    """
    days = [str(trade_date) for trade_date in trade_days]
    if not days:
        raise SystemExit(f"[{who}] tail_holdout_plan: 交易日为空")
    years = sorted({trade_date[:4] for trade_date in days})
    ey = max(int(eval_years), 1)
    if len(years) < ey + 2:
        raise SystemExit(
            f"[{who}] tail_holdout_plan: 训练段只有 {len(years)} 个自然年，"
            f"切不出 {ey} 年 eval + 至少 2 年 train；请改用 "
            "strategy_equity_selection.para.group_filter.confirm.mode=wfo 或延长 stock_candidates.start")
    eval_set = set(years[-ey:])
    eval_days = [trade_date for trade_date in days if trade_date[:4] in eval_set]
    train_days = [trade_date for trade_date in days if trade_date[:4] not in eval_set]
    if not train_days or not eval_days:
        raise SystemExit(f"[{who}] tail_holdout_plan: train/eval 为空（years={years}）")
    plan = _assemble_plan(days, train_days, eval_days, warmup, f"tail:{ey}y",
                          {"train": set(years[:-ey]), "eval": eval_set}, f"[{who}] ", "valid")
    plan["eval_years"] = ey
    return plan


# --------------------------------------------------------------------------- #
# 四、输出
# --------------------------------------------------------------------------- #
def describe(plan: dict) -> str:
    """一行可读的计划摘要（写日志用）。两段与比例切分都适用。"""
    warm = int(plan.get("warmup") or 0)
    if warm:
        warm_text = (f"预热 {warm} 天：训练段内前 {warm} 天"
                     f"（有效区间 {plan['train_eff_range'][0]}~{plan['train_eff_range'][1]}）")
        eval_warm = plan.get("eval_warmup_range") or plan.get("test_warmup_range")
        if eval_warm:
            warm_text += f"；评估段预热取训练段尾部 {eval_warm[0]}~{eval_warm[-1]}"
    else:
        warm_text = "无预热"
    if "eval_days" in plan:
        seg = [f"训练段 {plan['train_range'][0]}~{plan['train_range'][1]}（{plan['n_train']} 天）",
               f"{plan.get('role') or 'eval'} 段 {plan['eval_range'][0]}~{plan['eval_range'][1]}"
               f"（{plan['n_eval']} 天）"]
    else:
        seg = [f"训练段 {plan['train_range'][0]}~{plan['train_range'][1]}（{plan['n_train']} 天）"]
        if plan.get("valid_range"):
            seg.append(f"验证段 {plan['valid_range'][0]}~{plan['valid_range'][1]}"
                       f"（{plan['n_valid']} 天）")
        seg.append(f"测试段 {plan['test_range'][0]}~{plan['test_range'][1]}（{plan['n_test']} 天）")
    return (" / ".join(seg) + f"；{warm_text}；"
            f"ratio={plan['ratio']!r}")


def plan_summary(plan: dict) -> dict:
    """JSON 友好的计划摘要（落 `composite_report.json` / `backtest_microcap.json` 用）。"""
    if "eval_days" in plan:
        return {
            "role": str(plan.get("role") or ""),
            "ratio": str(plan["ratio"]),
            "partition": {k: list(partition_days)
                          for k, partition_days in (plan.get("partition") or {}).items()},
            "train_range": list(plan["train_range"]),
            "eval_range": list(plan["eval_range"]),
            "n_train": plan["n_train"],
            "n_eval": plan["n_eval"],
            "n_train_eff": int(plan.get("n_train_eff") or plan["n_train"]),
            "train_eff_range": list(plan.get("train_eff_range") or plan["train_range"]),
            "warmup_days": int(plan["warmup"]),
            "train_warmup_range": list(plan.get("train_warmup_range") or []),
            "eval_warmup_range": list(plan.get("eval_warmup_range") or []),
            "warmup_source": dict(plan.get("warmup_source") or {}),
        }
    return {
        "mode": plan.get("mode", "two_way"),
        "split_ratio": str(plan["ratio"]),
        "partition": {k: list(partition_days)
                      for k, partition_days in (plan.get("partition") or {}).items()},
        "train_range": list(plan["train_range"]),
        "valid_range": list(plan.get("valid_range") or []),
        "test_range": list(plan["test_range"]),
        "n_train": plan["n_train"],
        "n_valid": int(plan.get("n_valid") or 0),
        "n_test": plan["n_test"],
        "n_train_eff": int(plan.get("n_train_eff") or plan["n_train"]),
        "train_eff_range": list(plan.get("train_eff_range") or plan["train_range"]),
        "warmup_days": int(plan["warmup"]),
        "train_warmup_range": list(plan.get("train_warmup_range") or []),
        "valid_warmup_range": list(plan.get("valid_warmup_range") or []),
        "test_warmup_range": list(plan.get("test_warmup_range") or []),
        "warmup_source": dict(plan.get("warmup_source") or {}),
    }


__all__ = ["WARMUP_IN_BLOCK", "WARMUP_PREV_TAIL", "SEGMENTS_2", "SEGMENTS_3",
           "parse_ratio", "partition_names", "split_counts", "year_partition",
           "day_partition", "split_plan", "split_plan_by_years", "split_plan_by_months",
           "tail_holdout_plan", "describe", "plan_summary"]
