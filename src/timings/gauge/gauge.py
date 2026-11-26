# -*- coding: utf-8 -*-
"""timings.gauge.gauge：**小微盘温度计**（只读看板：把市场状态量摊平成 0~100 的温度刻度）。

📌 文档同步点: docs/01_运维/训练运行_择时与财报事件.md @ DOC-ANCHOR: timings/gauge/gauge.py

**库模块**（无可执行入口）：入口只有 `scripts/gauge.py`（`src/` 禁 CLI，红线 11）。
阈值真身 `config/timings/gauge.yaml`（本模块的 `load_spec` 是唯一装载点）。

## 它回答什么问题

「市场现在在干什么、小微盘有多脆」——**不回答「该不该买卖」**：

| 输出 | 含义 | 不做什么 |
|---|---|---|
| 四维温度（流动性/信用、赔率、拥挤度、脆弱度） | 每个指标在 `norm.main` 日窗口里的滚动分位（0~100），维度内等权、维度间按配置权重合成总分 | 不产出仓位、不接 `strategy_timings` |
| 红黄绿风险灯 | 按 `lights.{cold_below,hot_above}` 绝对分位断点切三色 | 灯**不承担解释力**——「这档有没有用」只看校准表 |
| 相对强弱温度 | 同一因子在微盘与沪深300 上各自的滚动分位相减，再取一次分位 → 0~100（>50 偏小盘） | 不改 `TimingContext` 通道、不新增「第二条指数序列」 |
| 历史校准表 | 温度五档 → 未来 `horizon` 日「波动放大 / 跌停潮 / 深回撤」的条件概率、基准率、lift、Wilson 95%CI | lift < 1 的档位必须标「无解释力」，不许读成反向信号 |

## 三条设计约束（越界即返工）

1. **口径唯一**：所有指标一律调用 `timings.factors` 注册表里的纯函数，本模块**不复制任何因子公式**；
   唯一新增的派生是 `m1_ppi_gap`（`TimingContext` 里，两个已对齐同比相减）。
2. **温度用原始值方向，不用注册表的 `direction`**：注册表的 `direction` 语义是「越大越看多」，
   而温度要的是「越大越热/越脆」。两者不是一回事（拥挤度在注册表里是 +1「活跃度」，
   在温度计里是「热」，方向只是恰好一致）。因此配置里每个指标自带 `hot_when: high|low`，
   本模块直接调 `spec.fn(ctx, **params)` 拿**原始值**，不经过 `compute()` 的方向归一。
3. **相对表只允许载体私有量**：宏观/信用/宽度/拥挤度是**全市场共享列**，在微盘与沪深300 上
   取值完全相同，相减恒为 0。配进去会产出「看起来在动、实际无信息」的假相对信号，
   `load_spec` 与 `_relative_panel` 各拦一次（配置层 + 运行期双重保险）。

## 时点（前视）口径

* 本模块所有读数 `value[t]` 只用 **t 日收盘及之前**的信息：宏观走 `MACRO_LAGS`（45 天保守平移，
  由 `TimingContext` 统一做，本模块不再 ffill）；滚动分位窗口右端含 t，不做任何 `shift`。
* 温度计**不产出仓位**，所以没有 `signals.position_series` 的那一次 `shift(1)`；
  「t 日温度」= 「t 日收盘后看到的状态」，看板上标注的 `asof` 就是这个 t。
* 校准表里的未来标签**只用于事后统计**（`close.rolling(h).min().shift(-h)` 那一套），
  不回流到任何当日读数——`test/timings/test_gauge.py` 用「截断重算」反证这一点。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common.util import params as _params
from timings.factors import FACTOR_REGISTRY
from timings.factors.factor_registry import check_params, get_factor, instance_label
from timings.s2_preprocess.asset_series import MIN_DAYS, load_target
from timings.s2_preprocess.normalize import rolling_pct
from timings.s2_preprocess.timing_context import TimingContext

#: 阈值配置文件（相对 `config/`；真身 `config/timings/gauge.yaml`）
SPEC_FILE = "timings/gauge.yaml"

#: `hot_when` 的合法取值（`high` = 原始值越大越热，`low` = 原始值越大越冷/越安全）
HOT_WHENS: Tuple[str, ...] = ("high", "low")

#: **载体私有**的依赖：只有这些通道在两个载体上取值不同，相减才有意义
PRIVATE_NEEDS: Tuple[str, ...] = ("open", "high", "low", "close", "vol", "amount",
                                  "nav", "valuation")

#: 三色灯（`hot` = 红、`warm` = 黄、`cold` = 绿）
LIGHTS: Tuple[str, ...] = ("cold", "warm", "hot")


# --------------------------------------------------------------------------- #
# 一、配置装载与校验（唯一入口）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TargetSpec:
    """`load_target` 需要的最小配置面（只有 index / start / end 三个字段）。"""

    index: str
    start: str = ""
    end: str = ""


def _fail(msg: str) -> None:
    """配置错误统一出口（带文件位置与修复提示，不静默回落）。"""
    raise SystemExit(f"[gauge] {msg}\n  配置文件：config/{SPEC_FILE}")


def _check_items(items: Any, where: str, *, relative: bool) -> List[dict]:
    """校验 `items`：因子必须已注册、参数恰好齐全、`hot_when` 合法；相对表另外要求载体私有。"""
    if not isinstance(items, (list, tuple)) or not items:
        _fail(f"{where} 必须是非空列表（至少一个指标）")
    out: List[dict] = []
    for i, item in enumerate(items):
        tag = f"{where}[{i}]"
        if not isinstance(item, Mapping):
            _fail(f"{tag} 必须是映射 {{factor, params, hot_when}}，收到 {type(item).__name__}")
        extra = [k for k in item if k not in ("factor", "params", "hot_when", "label")]
        if extra:
            _fail(f"{tag} 出现未知键 {extra}；只接受 ['factor', 'params', 'hot_when', 'label']")
        name = item.get("factor")
        if not name:
            _fail(f"{tag}.factor 必填（可选 {sorted(FACTOR_REGISTRY)}）")
        fspec = get_factor(name)                     # 未知名 → 现场报错并列出可选
        fparams = check_params(fspec, item.get("params") or {})
        hot_when = str(item.get("hot_when") or "").strip().lower()
        if hot_when not in HOT_WHENS:
            _fail(f"{tag}.hot_when 必须 ∈ {list(HOT_WHENS)}（high = 原始值越大越热），收到 {hot_when!r}")
        if relative:
            private = [n for n in fspec.needs if n in PRIVATE_NEEDS]
            if not private:
                _fail(
                    f"{tag}.factor={name} 的依赖 {list(fspec.needs)} 全是全市场共享列"
                    "（macro/breadth/crowding/credit/futures）：两个载体的取值完全相同，"
                    "分位相减恒为 0。相对表只允许载体私有量（close/high/low/vol/amount/nav/valuation）")
            note = str(item.get("note") or (
                f"含共享通道 {[n for n in fspec.needs if n not in PRIVATE_NEEDS]}，相减后自动抵消"
                if any(n not in PRIVATE_NEEDS for n in fspec.needs) else ""))
        else:
            note = str(item.get("note") or "")
        out.append({"factor": fspec.name, "label": str(item.get("label") or fspec.label),
                    "params": fparams, "hot_when": hot_when, "note": note})
    return out


def load_spec(path: str = "") -> dict:
    """装 `config/timings/gauge.yaml` 并做结构校验（缺键/多键/值域一律报错）。

    返回**归一化后**的 dict（纯数据，不含 DataFrame），供 `build_temperature` 直接消费。
    校验口径与全项目一致：参数必须与因子注册表的 `params` **恰好相等**（缺/多都报错），
    维度权重之和必须为 1（否则总分会被权重和悄悄缩放）。
    """
    raw = _params.load(path or SPEC_FILE)
    if not isinstance(raw, Mapping):
        _fail("顶层必须是映射")
    allowed = ("asset", "peer", "start", "norm", "lights", "dimensions",
               "relative", "calibration", "bsadf", "out")
    extra = [k for k in raw if k not in allowed]
    if extra:
        _fail(f"出现未知顶层键 {extra}；只接受 {list(allowed)}")

    asset = dict(raw.get("asset") or {})
    peer = dict(raw.get("peer") or {})
    for key, block in (("asset", asset), ("peer", peer)):
        if not block.get("index"):
            _fail(f"`{key}.index` 必填（如 zz1000 / zz2000 / hs300 / smallFreeCapLiq）")
        unknown = [k for k in block if k not in ("index", "label")]
        if unknown:
            _fail(f"`{key}` 出现未知键 {unknown}；只接受 ['index', 'label']")
    if asset["index"] == peer["index"]:
        _fail(f"`asset.index` 与 `peer.index` 不能相同（{asset['index']}）：相对温度需要两个不同载体")

    norm = dict(raw.get("norm") or {})
    for key in ("windows", "main", "min_periods", "max_stale_days"):
        if key not in norm:
            _fail(f"`norm.{key}` 必填")
    windows = [int(w) for w in norm["windows"]]
    if not windows or min(windows) < 20:
        _fail(f"`norm.windows`={windows} 非法：每档必须 ≥ 20 个交易日")
    if int(norm["main"]) not in windows:
        _fail(f"`norm.main`={norm['main']} 必须在 `norm.windows`={windows} 里（明细表按这三档展示）")
    mp = int(norm["min_periods"])
    if mp < 2 or mp > min(windows):
        _fail(f"`norm.min_periods`={mp} 必须落在 [2, {min(windows)}]（不小于 2、不超过最短窗口）")
    stale = int(norm["max_stale_days"])
    if stale < 0:
        _fail(f"`norm.max_stale_days`={stale} 必须 ≥ 0（0 = 只接受当日有值）")

    lights = dict(raw.get("lights") or {})
    cold, hot = float(lights.get("cold_below", np.nan)), float(lights.get("hot_above", np.nan))
    if not (0 < cold < hot < 100):
        _fail(f"`lights` 非法：要求 0 < cold_below({cold}) < hot_above({hot}) < 100")

    dims_raw = raw.get("dimensions") or {}
    if not isinstance(dims_raw, Mapping) or not dims_raw:
        _fail("`dimensions` 必须是非空映射（维度名 → {label, weight, items}）")
    dims: List[dict] = []
    for name, block in dims_raw.items():
        if not isinstance(block, Mapping):
            _fail(f"`dimensions.{name}` 必须是映射")
        unknown = [k for k in block if k not in ("label", "weight", "items")]
        if unknown:
            _fail(f"`dimensions.{name}` 出现未知键 {unknown}；只接受 ['label', 'weight', 'items']")
        weight = float(block.get("weight", np.nan))
        if not (0.0 < weight <= 1.0):
            _fail(f"`dimensions.{name}.weight`={weight} 非法：必须 ∈ (0, 1]")
        dims.append({"name": str(name), "label": str(block.get("label") or name),
                     "weight": weight,
                     "items": _check_items(block.get("items"), f"dimensions.{name}.items",
                                           relative=False)})
    total_w = sum(d["weight"] for d in dims)
    if abs(total_w - 1.0) > 1e-6:
        _fail(f"维度权重之和 {total_w:.6f} ≠ 1：总分会被权重和悄悄缩放，请先把权重配平")

    relative = dict(raw.get("relative") or {})
    rel_items = _check_items(relative.get("items"), "relative.items", relative=True)
    unknown = [k for k in relative if k != "items"]
    if unknown:
        _fail(f"`relative` 出现未知键 {unknown}；只接受 ['items']")

    calib = dict(raw.get("calibration") or {})
    for key in ("horizon", "buckets", "min_n", "labels"):
        if key not in calib:
            _fail(f"`calibration.{key}` 必填")
    if int(calib["horizon"]) < 2:
        _fail(f"`calibration.horizon`={calib['horizon']} 必须 ≥ 2 个交易日")
    buckets = int(calib["buckets"])
    if buckets < 2:
        _fail(f"`calibration.buckets`={buckets} 必须 ≥ 2（单档无法比较）")
    labels = dict(calib["labels"])
    for key in ("vol_ratio", "limit_down", "deep_dd"):
        if key not in labels:
            _fail(f"`calibration.labels.{key}` 必填（三个标签缺一个校准表就不完整）")
    for key, block in labels.items():
        if "threshold" not in (block or {}):
            _fail(f"`calibration.labels.{key}.threshold` 必填")

    bsadf = dict(raw.get("bsadf") or {})
    if bool(bsadf.get("enabled")):
        _fail("`bsadf.enabled: true` 尚未实现（全历史计算与日更冲突，见 config 注释）；"
              "要开先实现 _bsadf_series 并报单次耗时")
    out = dict(raw.get("out") or {})
    if not out.get("dir"):
        _fail("`out.dir` 必填（相对 `data/`）")

    return {
        "asset": {"index": str(asset["index"]), "label": str(asset.get("label") or asset["index"])},
        "peer": {"index": str(peer["index"]), "label": str(peer.get("label") or peer["index"])},
        "start": str(raw.get("start") or ""),
        "norm": {"windows": windows, "main": int(norm["main"]), "min_periods": mp,
                 "max_stale_days": stale},
        "lights": {"cold_below": cold, "hot_above": hot},
        "dimensions": dims,
        "relative": {"items": rel_items},
        "calibration": {"horizon": int(calib["horizon"]), "buckets": buckets,
                        "min_n": int(calib["min_n"]),
                        "labels": {str(k): {kk: (float(vv) if isinstance(vv, (int, float))
                                                   and not isinstance(vv, bool) else vv)
                                            for kk, vv in (v or {}).items()}
                                   for k, v in labels.items()}},
        "out": {"dir": str(out["dir"]), "html_subdir": str(out.get("html_subdir") or "html")},
    }


# --------------------------------------------------------------------------- #
# 二、装配与逐指标取值
# --------------------------------------------------------------------------- #
def _target(index: str, start: str, asof: str) -> Any:
    """装配一个载体（官方指数 / 自建池指数由 `load_target` 分派；缺数据它自己报修复命令）。"""
    target = load_target(TargetSpec(index=str(index), start=str(start or ""), end=str(asof or "")))
    if len(target.days) < MIN_DAYS:
        raise SystemExit(
            f"[gauge] 载体 {index} 只有 {len(target.days)} 个交易日（< {MIN_DAYS}）："
            "滚动分位跑不出结论，请把 `start` 提前或换更长的指数数据")
    return target


def _context(target: Any) -> TimingContext:
    """按载体装配 `TimingContext`（八类通道一次给全，缺的通道由因子自己报错）。"""
    return TimingContext(
        target.days, bench_frames=target.frames, nav=target.nav, bench_key=target.key,
        valuation=target.valuation, breadth_path=target.breadth_path)


def _raw_series(ctx: TimingContext, item: Mapping) -> pd.Series:
    """某个指标的**原始值**序列（不走 `compute()` 的方向归一，理由见模块 docstring 第 2 条）。"""
    fspec = get_factor(str(item["factor"]))
    values = fspec.fn(ctx, **dict(item["params"]))
    return pd.Series(values, dtype="float64").reindex(
        pd.Index([str(day) for day in ctx.trade_days]))


def _pct_of(raw: pd.Series, windows: Sequence[int], min_periods: int) -> Dict[int, pd.Series]:
    """原始值 → 各窗口滚动分位（0~1；样本不足处 NaN，**不填 0.5**）。"""
    return {int(w): rolling_pct(raw, int(w), min_periods=int(min_periods)) for w in windows}


def _heat(pct: float, hot_when: str) -> float:
    """分位 → 温度（0~100）：`hot_when=high` 直接取分位，`low` 取 1−分位。"""
    if pct is None or not np.isfinite(pct):
        return float("nan")
    return float(pct) * 100.0 if hot_when == "high" else (1.0 - float(pct)) * 100.0


def _light(value: float, lights: Mapping) -> str:
    """温度 → 三色灯（`cold` 绿 / `warm` 黄 / `hot` 红）。"""
    if value is None or not np.isfinite(value):
        return ""
    if value >= float(lights["hot_above"]):
        return "hot"
    if value <= float(lights["cold_below"]):
        return "cold"
    return "warm"


def _unavailable_reason(raw: pd.Series, pct: pd.Series, item: Mapping, min_periods: int,
                        carrier: str) -> str:
    """缺值原因（写进看板，不静默降级）：区分「通道没有数据」与「预热不足」。"""
    if raw.notna().sum() == 0:
        needs = list(get_factor(str(item["factor"])).needs)
        return f"数据缺失：needs={needs} 在载体 {carrier} 上全为空（见 docs/01_运维/数据_数据集清单_目录级.md 对应数据集）"
    if pct.notna().sum() == 0:
        return f"预热不足：分位窗口需至少 {int(min_periods)} 个有效样本，当前不足"
    return "当日无值（数据断点，如两融 20261023 腰斩行已被时序上下文剔除）"


#: 每个落盘通道的**探针列**（判「这个通道到今天还有没有数据」用；取任一列有值即算新鲜）
_CHANNEL_PROBE: Dict[str, Tuple[str, ...]] = {
    "valuation": ("pe_ttm", "pb", "turnover_rate"),
    "credit": ("credit_spread", "gov_10y"),
    "breadth": ("adv_dec_ratio", "limit_down_ratio"),
    "crowding": ("amount_top5pct_share", "amount_hhi"),
    "futures": ("IF", "IC"),
}


def _channel_last_day(ctx: TimingContext, need: str, asof: str, trade_days: Sequence[str],
                      cache: Dict[str, str]) -> str:
    """某落盘通道在 `<= asof` 的最后一个有数据的交易日（"" = 没有数据）。

    为什么必须做这一步：因子的滚动均值会把「末端几天没数据」抹平——
    例如 `credit_spread_level(window=60)` 用 `rolling(60, min_periods=30)`，
    信用数据停更 5 天后它**照样能算出值**（用前 55 天的样本），看板上就会显示成
    「数据截至今天」。真正的数据截止日必须由**通道本身**回答，不能由因子输出推断。
    """
    if need in cache:
        return cache[need]
    getter = {"valuation": ctx.valuation_value, "credit": ctx.credit_value,
              "breadth": ctx.breadth_value, "crowding": ctx.crowding_value,
              "futures": ctx.futures_value}.get(need)
    cols = _CHANNEL_PROBE.get(need)
    best = ""
    if getter is not None and cols:
        upto = [d for d in trade_days if d <= asof]
        for col in cols:
            for day in reversed(upto):
                try:
                    if getter(col, day) is not None:
                        best = max(best, day)
                        break
                except SystemExit:                 # 该列名不在通道白名单 → 跳过
                    break
    cache[need] = best
    return best


def _clip_to_channel(raw: pd.Series, ctx: TimingContext, item: Mapping, asof: str,
                     trade_days: Sequence[str], cache: Dict[str, str]) -> Tuple[pd.Series, str]:
    """把因子序列**截断到通道最后一个有数据的日子**（宏观除外：月频滞后已由 MACRO_LAGS 内含）。

    返回（截断后的序列, 通道最后有效日）。截断后 `_last_valid` 才能报出真实的「数据截至」。
    """
    needs = [n for n in get_factor(str(item["factor"])).needs if n in _CHANNEL_PROBE]
    if not needs:
        return raw, ""
    last = min(_channel_last_day(ctx, n, asof, trade_days, cache) or "99999999" for n in needs)
    if last == "99999999":
        return raw, ""
    return raw.where(pd.Index(raw.index) <= last), last


def _last_valid(series: pd.Series, asof: str,
                trade_days: Sequence[str]) -> Tuple[Optional[float], int, str]:
    """`<= asof` 的**最后一个有效值**及其落后天数（交易日口径）。

    为什么要这一步：口径类数据（信用利差 / 指数估值）的落盘末端常比行情晚几天
    （实测 2026-11-17：`credit_spread` 到 20261105、`index_dailybasic` 到 20261104）。
    温度计是「描述当前状态」而非「当日撮合信号」，因此取最近可用值并在看板上标明
    **数据截至日**与落后天数；落后超过 `norm.max_stale_days` 的状态列标 `stale`，
    提醒「这一维不是今天的数据」——而不是静默用旧值假装是今天的。
    """
    upto = series.loc[[d for d in trade_days if d <= asof]]
    valid = upto.dropna()
    if valid.empty:
        return None, 0, ""
    day = str(valid.index[-1])
    lag = len([d for d in trade_days if day < d <= asof])
    return float(valid.iloc[-1]), lag, day


def _dimension_panel(spec: Mapping, ctx: TimingContext, asof: str) -> Tuple[List[dict], pd.DataFrame]:
    """四维温度：逐指标取值 → 分位 → 温度，维度内等权合成。

    返回（维度结果列表, 逐指标长表）。逐指标结果含 `raw/pct/value_date/stale_days/temp/status`；
    长表列为 `date, scope, dimension, factor, label, raw, pct, temp, status`。
    """
    norm = spec["norm"]
    windows, main, mp, max_stale = (norm["windows"], norm["main"], norm["min_periods"],
                                    norm["max_stale_days"])
    asof = str(asof)
    tds = [str(d) for d in ctx.trade_days]
    dims: List[dict] = []
    rows: List[dict] = []
    chan_cache: Dict[str, str] = {}
    for dim in spec["dimensions"]:
        items: List[dict] = []
        heat_cols: Dict[str, pd.Series] = {}
        for item in dim["items"]:
            raw = _raw_series(ctx, item)
            raw, chan_last = _clip_to_channel(raw, ctx, item, asof, tds, chan_cache)
            pcts = _pct_of(raw, windows, mp)
            main_pct = pcts[main]
            temp = pd.Series([_heat(v, item["hot_when"]) for v in main_pct.to_numpy()],
                             index=main_pct.index, dtype="float64")
            heat_cols[f"{item['factor']}@{main}"] = temp
            cur_raw, _, value_day = _last_valid(raw, asof, tds)
            cur_pct, stale_days, _ = _last_valid(main_pct, asof, tds)
            cur_temp = _heat(cur_pct, item["hot_when"]) if cur_pct is not None else None
            if cur_temp is None or not np.isfinite(cur_temp):
                status = "unavailable"
                reason = _unavailable_reason(raw, main_pct, item, mp, ctx_tail(ctx))
            elif stale_days > max_stale:
                status = "stale"
                reason = (f"落后 {stale_days} 个交易日（> norm.max_stale_days={max_stale}）："
                          "这是该指标最近可用值，不是今天的读数")
            else:
                status, reason = "ok", ""
            note = item["note"]
            if "macro" in get_factor(str(item["factor"])).needs:
                note = (note + "；" if note else "") + \
                    "月频指标：发布滞后 45 自然日已由 MACRO_LAGS 内含，数据截至=可见日"
            items.append({
                "factor": item["factor"], "label": item["label"], "params": dict(item["params"]),
                "hot_when": item["hot_when"], "note": note,
                "raw": float(cur_raw) if cur_raw is not None else None,
                "value_date": value_day or "", "stale_days": int(stale_days),
                "channel_last": chan_last,
                "pct": {int(w): _last_valid(pcts[w], asof, tds)[0] for w in windows},
                "temp": float(cur_temp) if cur_temp is not None else None,
                "status": status, "reason": reason,
            })
            for day, value in temp.items():
                rows.append({"date": day, "scope": "asset", "dimension": dim["name"],
                             "factor": item["factor"],
                             # 唯一实例键（同一因子可带不同参数出现多次，如 momentum@60/120）；
                             # 拼法复用 `factor_registry.instance_label`，不各拼一套
                             "instance": instance_label(item["factor"], item["params"]),
                             "label": item["label"],
                             "raw": raw.get(day), "pct": main_pct.get(day),
                             "temp": value, "status": "ok" if pd.notna(value) else "unavailable"})
        panel = pd.DataFrame(heat_cols)
        if len(panel.columns):
            score_series = panel.mean(axis=1, skipna=True).where(panel.notna().any(axis=1))
        else:
            score_series = pd.Series(np.nan, index=pd.Index(tds), dtype="float64")
        # 端点读数用「各指标最近可用值」的均值（而不是当日截面均值）：口径类数据常落后几天，
        # 若按当日截面算，一个晚 5 天的信用利差就会让整个维度变成 N/A。逐日序列仍按当日截面，
        # 两者在「有指标过期」的日子里会略有差异，这一点在校准表口径里写明。
        cur_vals = [it["temp"] for it in items if it["temp"] is not None]
        cur_score = float(np.mean(cur_vals)) if cur_vals else float("nan")
        usable = [it for it in items if it["status"] in ("ok", "stale")]
        dims.append({
            "name": dim["name"], "label": dim["label"], "weight": dim["weight"],
            "score": float(cur_score) if pd.notna(cur_score) else None,
            "light": _light(cur_score, spec["lights"]),
            "n_ok": len(usable), "n_total": len(items),
            "n_stale": len([it for it in items if it["status"] == "stale"]),
            "value_date": min([it["value_date"] for it in usable if it["value_date"]], default=""),
            "items": items,
            "_series": score_series,
        })
    frame = pd.DataFrame(rows)
    return dims, frame


def ctx_tail(ctx: TimingContext) -> str:
    """载体名（报错/原因文案用；`bench_key` 可能为空 → 回退到首末交易日）。"""
    key = str(getattr(ctx, "bench_key", "") or "").strip()
    if key:
        return key
    days = list(getattr(ctx, "trade_days", ()) or ())
    return f"{days[0]}~{days[-1]}" if days else "（空载体）"


def _total_of(dims: Sequence[Mapping]) -> Tuple[Optional[float], float]:
    """总分 = 可用维度按配置权重加权（不可用维度剔除后**按剩余权重归一**）。

    返回（总分, 覆盖权重）。覆盖权重 = 参与合成的维度权重之和；看板必须显示它——
    「只覆盖 60% 权重的总分」与「覆盖 100% 的总分」不是同一个数。
    """
    pairs = [(float(d["weight"]), float(d["score"])) for d in dims if d.get("score") is not None]
    covered = float(sum(w for w, _ in pairs))
    if covered <= 0:
        return None, 0.0
    return float(sum(w * s for w, s in pairs) / covered), covered


# --------------------------------------------------------------------------- #
# 三、相对强弱（微盘 vs 大盘）
# --------------------------------------------------------------------------- #
def _relative_panel(spec: Mapping, asset_ctx: TimingContext, peer_ctx: TimingContext,
                    asof: str) -> Tuple[dict, pd.DataFrame]:
    """相对强弱温度：同一因子两载体分位相减 → 再分位 → 0~100（>50 偏小盘）。

    运行期再拦一次「共享列」：相减后若整段恒为 0，直接硬失败（配置层已拦，这里是双保险——
    将来有人在代码里加指标就绕过了配置校验）。
    """
    norm = spec["norm"]
    main, mp = norm["main"], norm["min_periods"]
    asof = str(asof)
    days = [d for d in asset_ctx.trade_days if d in set(peer_ctx.trade_days)]
    if len(days) < MIN_DAYS:
        raise SystemExit(
            f"[gauge] 两个载体的共同交易日只有 {len(days)} 天（< {MIN_DAYS}）："
            "相对温度需要更长的重叠区间，请把 `start` 提前")
    idx = pd.Index(days)
    items: List[dict] = []
    cols: Dict[str, pd.Series] = {}
    rows: List[dict] = []
    cache_a: Dict[str, str] = {}
    cache_p: Dict[str, str] = {}
    for item in spec["relative"]["items"]:
        raw_a = _raw_series(asset_ctx, item).reindex(idx)
        raw_p = _raw_series(peer_ctx, item).reindex(idx)
        raw_a, _ = _clip_to_channel(raw_a, asset_ctx, item, asof, asset_ctx.trade_days, cache_a)
        raw_p, _ = _clip_to_channel(raw_p, peer_ctx, item, asof, peer_ctx.trade_days, cache_p)
        pct_a = rolling_pct(raw_a, main, min_periods=mp)
        pct_p = rolling_pct(raw_p, main, min_periods=mp)
        diff = pct_a - pct_p
        finite = diff.dropna()
        if finite.empty:
            # 载体缺该通道（如 zz2000 无 `index_dailybasic` 估值）→ 这一项不可用，
            # 但**不阻断**其它项：温度计允许部分维度 N/A，看板会显式标出来。
            items.append({
                "factor": item["factor"], "label": item["label"],
                "params": dict(item["params"]), "hot_when": item["hot_when"],
                "note": item["note"], "pct_asset": None, "pct_peer": None, "gap": None,
                "value_date": "", "stale_days": 0, "temp": None, "status": "unavailable",
                "reason": "两载体至少一侧缺该数据通道（如 zz2000 无指数估值 `index_dailybasic`）",
            })
            continue
        if len(finite) < mp or float(finite.abs().max()) < 1e-12:
            raise SystemExit(
                f"[gauge] 相对指标 {item['factor']} 在两载体上的分位差恒为 0（或几乎无有效样本）："
                "该因子依赖的是全市场共享列，相减没有信息。请从 `relative.items` 移除或换因子")
        rel_pct = rolling_pct(diff, main, min_periods=mp)
        temp = pd.Series([_heat(v, item["hot_when"]) for v in rel_pct.to_numpy()],
                         index=rel_pct.index, dtype="float64")
        key = f"{item['factor']}@{main}"
        cols[key] = temp
        cur_gap, stale_days, value_day = _last_valid(diff, asof, days)
        cur_rel_pct, _, _ = _last_valid(rel_pct, asof, days)
        cur_temp = _heat(cur_rel_pct, item["hot_when"]) if cur_rel_pct is not None else None
        if cur_temp is None or not np.isfinite(cur_temp):
            status = "unavailable"
            reason = "预热不足：相对温度需要两载体各 `norm.min_periods` 个有效样本"
        elif stale_days > int(spec["norm"]["max_stale_days"]):
            status = "stale"
            reason = f"落后 {stale_days} 个交易日：这是最近可用值，不是今天的读数"
        else:
            status, reason = "ok", ""
        items.append({
            "factor": item["factor"], "label": item["label"], "params": dict(item["params"]),
            "hot_when": item["hot_when"], "note": item["note"],
            "pct_asset": _last_valid(pct_a, asof, days)[0],
            "pct_peer": _last_valid(pct_p, asof, days)[0],
            "gap": cur_gap, "value_date": value_day or "", "stale_days": int(stale_days),
            "temp": float(cur_temp) if cur_temp is not None else None,
            "status": status, "reason": reason,
        })
        for day, value in temp.items():
            rows.append({"date": day, "scope": "relative", "dimension": "relative",
                         "factor": item["factor"],
                         "instance": instance_label(item["factor"], item["params"]),
                         "label": item["label"],
                         "raw": diff.get(day), "pct": rel_pct.get(day),
                         "temp": value, "status": "ok" if pd.notna(value) else "unavailable"})
    panel = pd.DataFrame(cols)
    score = panel.mean(axis=1, skipna=True) if len(panel.columns) else \
        pd.Series(np.nan, index=idx, dtype="float64")
    if len(panel.columns):
        score = score.where(panel.notna().any(axis=1))
    cur_vals = [it["temp"] for it in items if it["temp"] is not None]
    cur = float(np.mean(cur_vals)) if cur_vals else float("nan")
    result = {
        "score": float(cur) if np.isfinite(cur) else None,
        # 相对温度的中性线是 50（>50 偏小盘），因此灯用 ±10 的带宽而不是 20/80
        "light": _light(cur, {"cold_below": 40.0, "hot_above": 60.0}),
        "n_ok": len([it for it in items if it["status"] in ("ok", "stale")]), "n_total": len(items),
        "n_stale": len([it for it in items if it["status"] == "stale"]),
        "items": items, "_series": score,
        "days": [idx[0], idx[-1]] if len(idx) else [],
    }
    return result, pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 四、历史校准（「这档到底有没有用」）
# --------------------------------------------------------------------------- #
def _wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson 95% 置信区间（不做随机重抽样，保证同一输入逐位可复现）。"""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _future_labels(close: pd.Series, limit_down: pd.Series, calib: Mapping) -> pd.DataFrame:
    """未来标签（**只用于事后统计**，不回流到当日读数）。

    `vol_ratio`   = 未来 h 日已实现波动 ÷ 前 h 日已实现波动 ≥ threshold（年化会约掉，不必乘 √252）
    `limit_down`  = 未来 h 日内 `limit_down_ratio ≥ threshold` 的天数 ≥ days
    `deep_dd`     = 未来 h 日最低收盘 ÷ 当日收盘 − 1 ≤ threshold
    三个口径全部照抄 `research/keep/温度计/变盘点_指标解剖_结案.md` §9，本模块不新造阈值。
    """
    h = int(calib["horizon"])
    rets = close.astype("float64").pct_change(fill_method=None)
    past_vol = rets.rolling(h, min_periods=h).std()
    fut_vol = past_vol.shift(-h)                       # t 之后 h 日的波动（含 t+1..t+h）
    ratio = fut_vol / past_vol.where(past_vol > 0)

    fut_min = close.astype("float64").rolling(h, min_periods=h).min().shift(-h)
    deep_dd = fut_min / close.astype("float64") - 1.0

    labels = calib["labels"]
    ld = pd.Series(limit_down, dtype="float64").reindex(close.index)
    ld_thr = float(labels["limit_down"]["threshold"])
    ld_days = int(labels["limit_down"].get("days") or 1)
    ld_hits = ((ld >= ld_thr).astype("float64").rolling(h, min_periods=h).sum().shift(-h))

    return pd.DataFrame({
        "vol_ratio": ratio >= float(labels["vol_ratio"]["threshold"]),
        "limit_down": ld_hits >= float(ld_days),
        "deep_dd": deep_dd <= float(labels["deep_dd"]["threshold"]),
    }, index=close.index)


def calibrate(spec: Mapping, dims: Sequence[Mapping], close: pd.Series,
              limit_down: Sequence[float]) -> pd.DataFrame:
    """温度分档 × 三个未来标签 → 条件概率 / 基准率 / lift / Wilson 95%CI（长表）。

    **分档用等频（每档样本数相同）而不是等宽 0~20/20~40/…**：维度温度是若干指标分位的
    均值，极端档在等宽切法下只有几十天（实测 liquidity 的 [0,20] 档仅 72 天），
    条件概率的置信区间会宽到无法比较；等频切法让每档样本量一致，且把**实际温度区间**
    写进 `range` 列，读者仍能看出「这一档到底有多热」。

    `conclusive` = `n ≥ calibration.min_n` 且 Wilson 下界 > 1.0（= 「显著高于基准率」，
    不是「显著下跌」）。lift < 1 的档位在看板上必须标「无解释力」。
    """
    calib = spec["calibration"]
    buckets = int(calib["buckets"])
    min_n = int(calib.get("min_n") or 60)
    labels = _future_labels(close, pd.Series(limit_down, index=close.index), calib)
    rows: List[dict] = []
    for dim in dims:
        series = pd.Series(dim.get("_series"), dtype="float64")
        if series.dropna().empty:
            continue
        frame = pd.DataFrame({"temp": series}).join(labels, how="inner").dropna(subset=["temp"])
        if frame.empty:
            continue
        frame = frame.sort_values("temp")
        for name in labels.columns:
            valid = frame.dropna(subset=[name])
            if valid.empty:
                continue
            base = float(valid[name].mean())
            # 等频档位必须**在 dropna 之后**按本标签的有效样本重排（`frame` 末端 `horizon` 行
            # 没有未来收益，各标签丢的行数不同）。首版在 frame 上算 rank 再套到 valid 上，
            # 行号错位，导致相邻两档的条件概率完全一样（实测出现 0.206957 重复）。
            n_valid = len(valid)
            ranks_v = np.minimum((np.arange(n_valid) * buckets // max(n_valid, 1)).astype(int),
                                 buckets - 1)
            for b in range(buckets):
                part = valid.iloc[ranks_v == b]
                n = int(len(part))
                k = int(part[name].sum()) if n else 0
                p = (k / n) if n else float("nan")
                ci_lo, ci_hi = _wilson(k, n)
                lo = float(part["temp"].min()) if n else float("nan")
                hi = float(part["temp"].max()) if n else float("nan")
                has_base = bool(base and base > 0)
                rows.append({
                    "dimension": dim["name"], "label": dim["label"], "bucket": b,
                    "range": f"[{lo:.1f}, {hi:.1f}]" if n else "—", "target": name,
                    "n": n, "k": k, "p": p, "base": base,
                    "lift": (p / base) if (n and has_base) else float("nan"),
                    "ci_lo": ci_lo, "ci_hi": ci_hi,
                    # lift 的区间下界 > 1 才算「显著高于基准率」——比较的是 lift 不是概率，
                    # 直接拿 ci_lo（概率）比 1.0 会把所有档都判成不显著。
                    "lift_lo": (ci_lo / base) if has_base else float("nan"),
                    "lift_hi": (ci_hi / base) if has_base else float("nan"),
                    "conclusive": bool(n >= min_n and has_base
                                       and np.isfinite(ci_lo) and ci_lo / base > 1.0),
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 五、总装
# --------------------------------------------------------------------------- #
def build_temperature(spec: Mapping, asof: str = "", asset: str = "", peer: str = "") -> dict:
    """装配 + 计算一次完整看板读数（**只读**，不写盘、不产生仓位）。

    `asof` 空 = 用载体数据的最后一个交易日；`asset`/`peer` 可覆盖配置里的载体（实验用）。
    返回 dict（可直接 json 化，除 `frames` 里两个 DataFrame）。
    """
    asset_key = str(asset or spec["asset"]["index"])
    peer_key = str(peer or spec["peer"]["index"])
    start = str(spec.get("start") or "")
    asset_target = _target(asset_key, start, asof)
    asset_ctx = _context(asset_target)
    peer_ctx = _context(_target(peer_key, start, asof))
    day = str(asof or asset_target.days[-1])
    if day not in set(asset_target.days):
        raise SystemExit(
            f"[gauge] asof={day} 不是载体 {asset_key} 的交易日（区间 "
            f"{asset_target.days[0]}~{asset_target.days[-1]}）")

    dims, item_rows = _dimension_panel(spec, asset_ctx, day)
    relative, rel_rows = _relative_panel(spec, asset_ctx, peer_ctx, day)
    total, covered = _total_of(dims)

    close = pd.Series(asset_ctx.bench_frames["close"], dtype="float64")
    limit_down = [asset_ctx.breadth_value("limit_down_ratio", d) for d in close.index]
    limit_down = [float(v) if v is not None else float("nan") for v in limit_down]
    calib_frame = calibrate(spec, dims, close, limit_down)

    # 逐指标长表（asset + relative）+ 维度长表（按日温度）
    frames: Dict[str, pd.DataFrame] = {
        "items": pd.concat([item_rows, rel_rows], ignore_index=True)
        if len(item_rows) or len(rel_rows) else pd.DataFrame(),
    }
    dim_cols = {f"dim:{d['name']}": pd.Series(d["_series"]) for d in dims if len(d["_series"])}
    if dim_cols:
        dim_matrix = pd.DataFrame(dim_cols)
        weights = pd.Series({f"dim:{d['name']}": float(d["weight"]) for d in dims})
        weights = weights.reindex(dim_matrix.columns)
        covered_series = dim_matrix.notna().mul(weights, axis=1).sum(axis=1)
        dim_cols["dim:total"] = (dim_matrix.fillna(0.0).mul(weights, axis=1).sum(axis=1)
                                 / covered_series.where(covered_series > 0))
    if len(relative["_series"]):
        dim_cols["dim:relative"] = pd.Series(relative["_series"])
    # 维度长表**必须带 date 列**（`index=False` 落盘，索引本身不保存；`_atomic_parquet`
    # 的「缩轴拒绝」也依赖 `date` 列）
    frames["dims"] = pd.DataFrame(dim_cols).rename_axis("date").reset_index()

    notes: List[str] = []
    if covered < 1.0 - 1e-9:
        notes.append(f"总分只覆盖了 {covered:.0%} 的权重（其余维度当日无值），"
                     "已按剩余权重归一；缺失原因逐行写在明细表的「状态」列")
    if not peer_ctx.bench_frames.empty and "close" not in peer_ctx.bench_frames.columns:
        notes.append(f"对照载体 {peer_key} 缺 close 列，相对温度不可用")
    notes.append(
        f"分位主档 {spec['norm']['main']} 交易日、预热 {spec['norm']['min_periods']} 日 → "
        f"温度序列首个有效日约在 {_first_valid_day(dims)}；校准表只统计有值的日期")

    return {
        "asof": day,
        "asset": {"key": asset_key, "label": str(spec["asset"]["label"]),
                  "start": asset_target.days[0], "end": asset_target.days[-1],
                  "n_days": len(asset_target.days), "kind": asset_target.kind},
        "peer": {"key": peer_key, "label": str(spec["peer"]["label"]),
                 "start": peer_ctx.trade_days[0], "end": peer_ctx.trade_days[-1],
                 "n_days": len(peer_ctx.trade_days)},
        "dims": dims, "total": total, "covered_weight": covered,
        "total_light": _light(total, spec["lights"]),
        "relative": relative,
        "calibration": calib_frame,
        "frames": frames,
        "notes": notes,
        "spec": spec,
    }


def _first_valid_day(dims: Sequence[Mapping]) -> str:
    """温度序列首个有效日（写进口径脚注：主档需要 3 年预热，别把预热期当结论）。"""
    firsts = []
    for dim in dims:
        series = pd.Series(dim.get("_series"), dtype="float64").dropna()
        if len(series):
            firsts.append(str(series.index[0]))
    return min(firsts) if firsts else "（无）"


# --------------------------------------------------------------------------- #
# 六、落盘（parquet + HTML）
# --------------------------------------------------------------------------- #
def gauge_dir(spec: Mapping) -> str:
    """产物目录（`data/<out.dir>`，路径常量真身 `data/store/paths.py::GAUGE_DIR`）。

    `out.dir` 必须是 `GAUGE_DIR` 相对 `data/` 的同一路径（如 `cache/gauge`）；
    两处不一致直接报错——落盘目录只允许一处真身。
    """
    from data.store import paths as data_paths
    rel = os.path.relpath(data_paths.GAUGE_DIR, data_paths.DATA).replace(os.sep, "/")
    given = str(spec["out"]["dir"]).strip("/")
    if given != rel:
        raise SystemExit(
            f"[gauge] `out.dir`={given} 与路径常量 `data/store/paths.py::GAUGE_DIR`"
            f"（相对 data/ 为 {rel}）不一致：落盘目录只有一处真身，"
            "改目录请改 paths.py 并同步 config/timings/gauge.yaml")
    return data_paths.GAUGE_DIR


def write_outputs(result: Mapping, out_dir: str = "") -> Dict[str, str]:
    """把温度序列与校准表落盘（原子写：先写 `.tmp` 再 `os.replace`，缩轴直接拒绝）。"""
    spec = result["spec"]
    root = out_dir or gauge_dir(spec)
    os.makedirs(root, exist_ok=True)
    written: Dict[str, str] = {}

    items_path = os.path.join(root, "temperature_daily.parquet")
    dims_path = os.path.join(root, "temperature_dims.parquet")
    calib_path = os.path.join(root, "calibration.parquet")
    for path, frame, key in ((items_path, result["frames"]["items"], "items"),
                             (dims_path, result["frames"]["dims"], "dims"),
                             (calib_path, result["calibration"], "calibration")):
        if frame is None or (hasattr(frame, "empty") and frame.empty):
            continue
        _atomic_parquet(frame, path, asof=str(result["asof"]))
        written[key] = path
    return written


def _atomic_parquet(frame: pd.DataFrame, path: str, *, asof: str) -> str:
    """原子写 parquet，并拒绝「把已有序列写短」（缩轴 = 数据丢了，宁可失败）。"""
    if os.path.exists(path):
        try:
            old = pd.read_parquet(path)
            old_last = str(old["date"].max()) if "date" in old.columns and len(old) else ""
        except Exception:                          # noqa: BLE001 - 旧文件坏了就直接覆盖
            old_last = ""
        if old_last and asof and asof < old_last:
            raise SystemExit(
                f"[gauge] 拒绝写 {path}：新 asof={asof} 早于已有序列末端 {old_last}。"
                "回填历史请先备份/删除该文件，避免把长序列截断成短序列")
    tmp = f"{path}.tmp"
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


__all__ = ["HOT_WHENS", "LIGHTS", "PRIVATE_NEEDS", "SPEC_FILE", "TargetSpec",
           "build_temperature", "calibrate", "gauge_dir", "load_spec", "write_outputs"]
