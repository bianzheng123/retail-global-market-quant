# -*- coding: utf-8 -*-
"""validation.backtest.weighting：**持仓权重方案**（一个类 + 工厂 + 私有实现方法）+ 截面选股。

三种方案（`strategy.holding_weight`）：

| name | 权重 |
|---|---|
| `equal` | `1/n`（与改造前数值等价） |
| `inverse_market_cap` | `w_i ∝ 1/total_mv_i`；缺市值按样本内中位市值兜底；全缺退化为等权 |
| `vol_inverse` | `w_i ∝ 1/σ_i`，归一后压进 `[w_min_ratio/n, w_max_ratio/n]`；σ 缺失按中位 σ 兜底 |

**设计**：不为每种方案声明子类；`WeightScheme.from_name("vol_inverse", **params)` 是工厂，
`weights()` 内部按 `self.name` 分派到私有方法。

`trailing_vol()` 与 `CrossSectionSelector` 是选股侧共用的纯计算（回测与线上推理同一份实现）。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from common.util import params as _params

__all__ = ["WeightScheme", "HOLDING_WEIGHT_PARAMS", "HOLDING_WEIGHTS",
           "trailing_vol", "CrossSectionSelector",
           "holdings_weights", "select_top_generic"]

#: 持仓权重方案参数（阈值唯一真身；不在 train.yaml 重复暴露，训练时冻结进 predict.yaml）
#:   vol_window      : 波动率回看交易日数（严格用「执行日之前」的收益，无前视）
#:   vol_min_periods : 单票有效收益样本下限，不足则按样本内中位 σ 兜底
#:   w_min_ratio     : 单票下限 = w_min_ratio / n
#:   w_max_ratio     : 单票上限 = w_max_ratio / n
HOLDING_WEIGHT_PARAMS = dict(_params.load("validation/backtest/engine.yaml")["holding_weight"])
HOLDING_WEIGHTS = ("equal", "inverse_market_cap", "vol_inverse")


class WeightScheme:
    """持仓权重方案（唯一类）：`from_name()` 工厂 + `weights()`。"""

    NAMES = HOLDING_WEIGHTS

    def __init__(self, name: str = "equal", **params: Any) -> None:
        self.name = str(name or "equal").strip()
        if self.name not in self.NAMES:
            raise SystemExit(f"[validation.backtest.weighting] 未知 holding_weight {name!r}"
                             f"（可选 {list(self.NAMES)}）")
        self.params = dict(HOLDING_WEIGHT_PARAMS)
        self.params.update({param_name: param_value for param_name, param_value in params.items() if param_value is not None})

    @classmethod
    def from_name(cls, name: str = "equal",
                  **params: Any) -> "WeightScheme":
        """工厂：校验方案名并装配参数（未知方案直接失败）。

        传**裸 callable** = 自定义权重函数 `fn(codes, mv, vol) -> {code: w}`（Σ=1 由用户保证），
        包装成 `_CallableWeightScheme` 薄壳——敏感性实验不必改 `src/` 继承类。
        """
        if callable(name):
            return _CallableWeightScheme(name)
        return cls(name, **params)

    # ------------------------------------------------------------------ #
    def weights(self, codes: Sequence[str],
                mv: Optional[Dict[str, float]] = None,
                vol: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """`{code: w}`（Σ=1）；空输入返回空 dict。"""
        codes = list(codes)
        if not codes:
            return {}
        if self.name == "equal":
            return self._equal(codes)
        if self.name == "inverse_market_cap":
            return self._inverse_market_cap(codes, mv)
        return self._vol_inverse(codes, vol)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _equal(codes: Sequence[str]) -> Dict[str, float]:
        return {stock_code: 1.0 / len(codes) for stock_code in codes}

    def _inverse_market_cap(self, codes: Sequence[str],
                            mv_of_day: Optional[Dict[str, float]]) -> Dict[str, float]:
        if not mv_of_day:
            return self._equal(codes)
        mv = {stock_code: float(mv_of_day[stock_code]) for stock_code in codes
              if stock_code in mv_of_day and mv_of_day[stock_code] and float(mv_of_day[stock_code]) > 0}
        if not mv:
            return self._equal(codes)
        med = float(np.median(list(mv.values())))
        inv = {stock_code: 1.0 / mv.get(stock_code, med) for stock_code in codes}
        total = sum(inv.values())
        return {stock_code: weight_value / total for stock_code, weight_value in inv.items()}

    def _vol_inverse(self, codes: Sequence[str],
                     vol_of_day: Optional[Dict[str, float]]) -> Dict[str, float]:
        sig = {}
        for stock_code in codes:
            weight_value = (vol_of_day or {}).get(stock_code)
            try:
                weight_value = float(weight_value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(weight_value) and weight_value > 0:
                sig[stock_code] = weight_value
        if not sig:
            print("[weighting] ⚠️ vol_inverse：所有标的 σ 缺失，退化为等权", flush=True)
            return self._equal(codes)
        if len(sig) < len(codes):
            print(f"[weighting] vol_inverse：{len(codes) - len(sig)} 只票 σ 缺失，按中位 σ 兜底",
                  flush=True)
        med = float(np.median(list(sig.values())))
        inv = {stock_code: 1.0 / sig.get(stock_code, med) for stock_code in codes}
        total = sum(inv.values())
        raw = {stock_code: weight_value / total for stock_code, weight_value in inv.items()}
        n = len(codes)
        lo = float(self.params["w_min_ratio"]) / n
        hi = float(self.params["w_max_ratio"]) / n
        return self._clip(raw, lo, hi)

    @staticmethod
    def _clip(weight_map: Dict[str, float], lo: float, hi: float, iters: int = 50) -> Dict[str, float]:
        """把权重压进 `[lo, hi]` 且保持 Σ=1（水填法）。"""
        raw = dict(weight_map)
        n = len(raw)
        if n == 0:
            return raw
        if lo * n > 1 + 1e-12 or hi * n < 1 - 1e-12:   # 边界本身不可行 → 退化等权
            print(f"[weighting] ⚠️ vol_inverse 单票上下限不可行（n={n}, lo={lo:.3f}, "
                  f"hi={hi:.3f}），退化为等权", flush=True)
            return {stock_code: 1.0 / n for stock_code in raw}
        out = {stock_code: min(max(weight_value, lo), hi) for stock_code, weight_value in raw.items()}
        for _ in range(iters):
            gap = 1.0 - sum(out.values())
            if abs(gap) < 1e-12:
                break
            free = [stock_code for stock_code in out if lo + 1e-12 < out[stock_code] < hi - 1e-12]
            if free:
                base = sum(raw[stock_code] for stock_code in free) or float(len(free))
                for stock_code in free:
                    out[stock_code] += gap * (raw[stock_code] / base if base > 0 else 1.0 / len(free))
            else:
                adj = [stock_code for stock_code in out if (gap < 0 and out[stock_code] > lo + 1e-12)
                       or (gap > 0 and out[stock_code] < hi - 1e-12)]
                if not adj:
                    return {stock_code: 1.0 / n for stock_code in raw}
                per = gap / len(adj)
                for stock_code in adj:
                    out[stock_code] += per
            out = {stock_code: min(max(weight_value, lo), hi) for stock_code, weight_value in out.items()}
        return out

    def __repr__(self) -> str:
        return f"WeightScheme({self.name!r}, {self.params})"


class _CallableWeightScheme(WeightScheme):
    """鸭子类型薄壳：把自定义权重函数挂到 `weights()`（其余方法继承基类默认）。

    `fn(codes, mv, vol) -> {code: w}`，Σ=1 由用户保证；签名不符由 Python 原生 `TypeError` 暴露。
    """

    def __init__(self, fn: Any) -> None:
        super().__init__("equal")   # 占位；实际权重一律走 fn
        self._fn = fn

    def weights(self, codes: Sequence[str],
                mv: Optional[Dict[str, float]] = None,
                vol: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        return self._fn(list(codes), mv, vol)

    def __repr__(self) -> str:
        return f"WeightScheme(callable={getattr(self._fn, '__name__', '?')})"


def trailing_vol(ret_panel: pd.DataFrame, trade_days: Sequence[str],
                 upto_idx: Any, codes: Sequence[str],
                 params: Dict[str, Any] | None = None) -> Dict[str, float]:
    """执行日之前 `vol_window` 个交易日的收益标准差（无前视）；不足 min_periods 的票不返回。"""
    params_dict = dict(HOLDING_WEIGHT_PARAMS)
    params_dict.update(params or {})
    window = int(params_dict["vol_window"])
    min_periods = int(params_dict["vol_min_periods"])
    if ret_panel is None or upto_idx <= 0:
        return {}
    days = trade_days[max(0, upto_idx - window):upto_idx]
    cols = [stock_code for stock_code in codes if stock_code in ret_panel.columns]
    if not days or not cols:
        return {}
    sub = ret_panel.loc[days, cols]
    obs_series = sub.notna().sum()
    sd = sub.std(ddof=1, skipna=True)
    out = {}
    for stock_code in cols:
        vol_value, obs_count = float(sd.get(stock_code, np.nan)), int(obs_series.get(stock_code, 0))
        if np.isfinite(vol_value) and vol_value > 0 and obs_count >= min_periods:
            out[str(stock_code)] = vol_value
    return out


class CrossSectionSelector:
    """多面板 z-score 等权合成 → 排序取前 top_n（剔除当日无收益记录 = 停牌）。

    `rank()` 给**完整降序名单**，`select()` = `rank()[:top_n]`——拆两半是为了让
    调用方（`validation.backtest.portfolio.Portfolio`）能实现 `hold_buffer` 排名缓冲带（需要知道「前 K 名」，
    而不只是「前 top_n」）。
    """

    #: 有效值查表的**进程内缓存**，键 = `id(ret_panel)`，值 = `(ret_panel, 三元组)`。
    #: 为什么必须是类级（2026-11-21 第二轮）：`Portfolio._weights()` 每期新建一个
    #: `CrossSectionSelector`（194 期 = 194 次），而收益面板在整次回测里是**同一份**。
    #: 原先把查表建在实例上 → 矩阵被重建 194 次，实测 0.51s / `_weights()` 1.62s = 31%。
    #: 用 `id()` + `is` 双校验（与 `BacktestEngine._PANEL_CACHE` 同一做法，防 id 复用误命中）。
    _RET_LOOKUP: Dict[int, Any] = {}

    @classmethod
    def _lookup_of(cls, ret_panel: Any) -> tuple:
        """`(ok 矩阵, 日→行, 票→列)`；非 DataFrame 返回 `(None, {}, {})`（走逐格等价回退）。

        ⚠️ **不能只按 `id()` 缓存、也不能用单槽**（2026-11-21 实测踩过）：WFO 折内同时存在
        多份收益面板（全轴切片 + 逐折重建），单槽 `clear()` 会让缓存互相踢掉；而 `id()`
        在面板被 GC 后可能被新对象复用 —— 两者叠加会取到**别人面板的有效值掩码**，
        表现形式是某一折的选股从某个执行日（实测 2020-09-21）起整段漂移、且每次都不同。
        这里缓存键改成 `(id, 形状, 首末日, 首末票)` 并在命中时**用 `is` 校验对象本身**，
        缓存不设槽位数上限（一个 WFO 折的数量级，内存可忽略）。
        """
        if not isinstance(ret_panel, pd.DataFrame):
            return None, {}, {}
        shape = ret_panel.shape
        key = (id(ret_panel), shape,
               str(ret_panel.index[0]) if shape[0] else "",
               str(ret_panel.index[-1]) if shape[0] else "",
               str(ret_panel.columns[0]) if shape[1] else "",
               str(ret_panel.columns[-1]) if shape[1] else "")
        hit = cls._RET_LOOKUP.get(key)
        if hit is not None and hit[0] is ret_panel:
            return hit[1]
        triple = (np.asarray(pd.isna(ret_panel.to_numpy()), dtype=bool) ^ True,
                  {str(day_text): i for i, day_text in enumerate(ret_panel.index)},
                  {str(code_text): j for j, code_text in enumerate(ret_panel.columns)})
        cls._RET_LOOKUP[key] = (ret_panel, triple)
        return triple

    def __init__(self, panels: Sequence[Any], ret_panel: pd.DataFrame,
                 top_n: int) -> None:
        self.panels = list(panels or ())
        self.ret_panel = ret_panel
        self.top_n = int(top_n)
        # 有效值查表（2026-11-21）：`_notna` 逐格 `panel.loc[day, code]` 是纯标量循环，
        # 实测占整条回测链路的 18%。查表按 `ret_panel` 身份在**类级**复用（见 `_lookup_of`），
        # 口径与 `pd.notna(panel.loc[day, code])` 严格等价（`KeyError` ⇔ 该日/该票不在面板里）。
        self._ret_ok, self._ret_day, self._ret_col = self._lookup_of(ret_panel)

    def rank(self, signal_day: str, codes: Iterable[str]) -> list:
        """`codes` 是信号日的候选（池成员），返回按合成分**降序的完整名单**（含无可交易者）。"""
        from common.util.io import zscore

        tradable = self._tradable(signal_day, codes)
        if not tradable:
            return []
        comp = None
        for panel in self.panels:
            z = zscore(panel.loc[signal_day, tradable])
            comp = z if comp is None else comp.add(z, fill_value=0.0)
        if comp is None:
            return []
        comp = comp.dropna().sort_values(ascending=False)
        return list(comp.index)

    def _tradable(self, signal_day: str, codes: Iterable[str]) -> list:
        """`codes` 里「当日有收益记录」的票（= 未停牌）。

        查表版：`ok_row[code_pos]` 一次掩码；面板不是 DataFrame（或日期不在 index 里）时
        回退到逐格 `pd.notna`，与改造前逐位等价——回退路径只为「非标准输入」保留，
        生产路径（`Portfolio` 传的是行情宽表）恒走查表。
        """
        if self._ret_ok is None:
            return [stock_code for stock_code in codes
                    if _notna(self.ret_panel, signal_day, stock_code)]
        row = self._ret_day.get(str(signal_day))
        if row is None:
            return []                                    # 该日不在面板 → 等价于逐格 KeyError
        # 向量化（2026-11-21 第二轮）：原来是「逐票 dict.get + 逐个 bool 取列」的 Python 循环
        # （池内 1882 只 × 194 期 ≈ 36 万次），实测 0.16s / `_weights()` 1.15s。
        # 改成「一次建当日有效票集合 → 与候选求交」，输出顺序仍按 `codes`（与旧实现一致）。
        col_pos, ok_row = self._ret_col, self._ret_ok[row]
        valid = set(np.flatnonzero(ok_row).tolist())
        out = []
        for stock_code in codes:
            j = col_pos.get(str(stock_code))
            if j is not None and j in valid:
                out.append(stock_code)
        return out

    def select(self, signal_day: str, codes: Iterable[str]) -> list:
        """按合成分降序取前 top_n（等价 `rank()[:top_n]`，保持旧行为）。"""
        return self.rank(signal_day, codes)[:self.top_n]


def _notna(panel: pd.DataFrame, day: str, code: str) -> bool:
    import pandas as pd
    try:
        return bool(pd.notna(panel.loc[day, code]))
    except KeyError:
        return False


# --------------------------------------------------------------------------- #
# 薄壳函数（2026-11-07 由 `engine.py` 迁入，签名与数值口径逐字不变）
# --------------------------------------------------------------------------- #
def select_top_generic(signal_day: str, panels: Sequence[Any],
                       ret_panel: pd.DataFrame, codes: Sequence[str],
                       top_n: int) -> list:
    """多面板 z-score 等权合成，排序取前 top_n（`CrossSectionSelector` 的函数式入口）。"""
    return CrossSectionSelector(panels, ret_panel, top_n).select(signal_day, codes)


def holdings_weights(codes: Sequence[str], holding_weight: str = "equal",
                     mv_of_day: Dict[str, float] | None = None,
                     vol_of_day: Dict[str, float] | None = None,
                     params: Dict[str, Any] | None = None
                     ) -> Dict[str, float]:
    """持仓权重 `{code: w}`（`WeightScheme` 的函数式入口）。"""
    return WeightScheme.from_name(holding_weight, **(params or {})).weights(
        codes, mv_of_day, vol_of_day)
