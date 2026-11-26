# -*- coding: utf-8 -*-
"""common.factor_operator.dual_form.decl：**一个因子的声明契约**（纯标准库）。

## 为什么要有它

因子库文件（`config/factor_library/**/*.py`）只负责**填值**；字段含义、默认值与校验
只在这里一处，避免 33 份文件各写一套校验。

## 三个类，只有三个

| 类 | 是什么 | 谁消费 |
|---|---|---|
| `FactorDecl` | 一条因子（11 字段） | `catalog` 装载、面板构建、报告 |
| `EquitySpec` | 选股口径（去极值 / 市值中性 / 行业中性） | `s2_preprocess::preprocess_core` |
| `TimingSpec` | 择时口径（类别 / 实例参数 / 方向 / 归一 / 去极值） | `timings/config/sets`、`factor_registry` |

**开关即「有没有这一块」**：`equity=None` → 不可选股；`timing=None` → 不可择时；
两侧不能同时为 `None`。不设 `enabled` 字段。

## `to_table()` 的作用

两个口径类字段是扁平的（`winsorize_k`、`norm_window`），但下游消费者一直吃嵌套
结构（`{"winsorize": {"enabled": ..., "k": ...}}`）。`to_table()` 负责还原，
**下游零改动**。

## 边界

不 import pandas / numpy、不读盘、不 import 策略线或数据层；词表来自
`common.vocab`（基础层叶子）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from common import vocab


def _fail(where: str, message: str) -> None:
    raise SystemExit(f"[factor_library] {where}：{message}")


# --------------------------------------------------------------------------- #
# 一、选股口径
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EquitySpec:
    """选股口径。块存在 = 可用于选股；`None` = 不可选股。

    去极值走 MAD（`k` 倍）；中性开关**由每个因子在 `config/factor_library/*.py` 里显式写**
    （2026-11-20 用户规则：不要依赖框架缺省），本类只提供缺省值。
    """

    winsorize_enabled: bool = True
    winsorize_k: float = 3.0
    size_neutralize: bool = False
    size_min_n: int = 20
    industry_neutralize: bool = False
    industry_min_group: int = 5

    def to_table(self) -> Dict[str, Any]:
        """还原消费者原有的嵌套结构（`preprocess_core.resolve_table` / 交付物快照）。"""
        return {
            "winsorize": {"enabled": bool(self.winsorize_enabled), "k": float(self.winsorize_k)},
            "size_neutralize": {"enabled": bool(self.size_neutralize),
                                "min_n": int(self.size_min_n)},
            "industry_neutralize": {"enabled": bool(self.industry_neutralize),
                                    "min_group": int(self.industry_min_group)},
        }

    def validate(self, where: str) -> None:
        for name, flag in (("winsorize_enabled", self.winsorize_enabled),
                           ("size_neutralize", self.size_neutralize),
                           ("industry_neutralize", self.industry_neutralize)):
            if not isinstance(flag, bool):
                _fail(where, f"equity.{name} 必须是布尔，得到 {flag!r}")
        if isinstance(self.winsorize_k, bool) or not isinstance(self.winsorize_k, (int, float)):
            _fail(where, f"equity.winsorize_k 必须是数字，得到 {self.winsorize_k!r}")
        if float(self.winsorize_k) < 0:
            _fail(where, f"equity.winsorize_k 不能为负，得到 {self.winsorize_k!r}")
        for name, value, minimum in (("size_min_n", self.size_min_n, 0),
                                     ("industry_min_group", self.industry_min_group, 2)):
            if isinstance(value, bool) or not isinstance(value, int):
                _fail(where, f"equity.{name} 必须是整数，得到 {value!r}")
            if int(value) < minimum:
                _fail(where, f"equity.{name} 必须 ≥ {minimum}，得到 {value!r}")


# --------------------------------------------------------------------------- #
# 二、择时口径
# --------------------------------------------------------------------------- #
def col_of(ctx, name: str, timing_name: Optional[str] = None):
    """从两种 ctx 取同一列：择时侧 `TimingContext.col(name)`、选股侧 `ctx[name]`。

    双形态因子的包装函数要在两条线上跑：选股传列字典、择时传 `TimingContext`。
    参数一律走**函数签名**（值 = `TimingSpec.params` 的缺省），包装层不再把窗口写死在
    函数体里——否则择时侧 `compute()` 展开参数会因签名不匹配直接 `TypeError`。

    `timing_name`：两侧列名不同时用（选股面板叫 `volume`，择时 `NEEDS` 词表叫 `vol`）。
    """
    getter = getattr(ctx, "col", None)
    if callable(getter):
        return getter(timing_name or name)
    return ctx[name]


@dataclass(frozen=True)
class TimingSpec:
    """择时口径。块存在 = 可用于择时；`None` = 不可择时。

    * `params`：实例展开键（`因子(参数=值)@分位窗口`），键集必须与 `fn` 的关键字
      参数名一致（由 `timings/factors/factor_registry.check_params` 机械校验）；
    * `direction`：信号方向 `+1/-1`，由 `compute()` 末尾统一乘一次；
    * 归一与去极值是逐因子预处理口径。
    """

    category: str
    params: Mapping[str, Any]
    direction: int = 1
    norm_enabled: bool = True
    norm_window: int = 252
    norm_min_periods: Any = "auto"
    winsorize_enabled: bool = False
    winsorize_k: float = 3.0
    # ---- 择时注册表所需（原先写在 `@register(...)`）----
    label: str = ""
    needs: Tuple[str, ...] = ()
    markets: Tuple[str, ...] = ("cn", "us")
    predict_days: int = 5

    def to_table(self) -> Dict[str, Any]:
        """还原消费者原有的嵌套结构（`timings/config/sets`、`catalog.timing_view`）。"""
        min_periods = self.norm_min_periods
        return {
            "category": str(self.category),
            "params": dict(self.params),
            "preprocess": {
                "norm": {
                    "enabled": bool(self.norm_enabled),
                    "window": int(self.norm_window),
                    "min_periods": "auto" if isinstance(min_periods, str) else int(min_periods),
                },
                "winsorize": {
                    "enabled": bool(self.winsorize_enabled),
                    "k": float(self.winsorize_k),
                },
            },
        }

    def validate(self, where: str) -> None:
        if not str(self.category).strip():
            _fail(where, "timing.category 不能为空")
        if not isinstance(self.params, Mapping):
            _fail(where, f"timing.params 必须是映射（无参数写 {{}}），得到 {type(self.params).__name__}")
        if self.direction not in (1, -1):
            _fail(where, f"timing.direction 只能是 +1/-1，得到 {self.direction!r}")
        if not isinstance(self.norm_enabled, bool) or not isinstance(self.winsorize_enabled, bool):
            _fail(where, "timing.norm_enabled / winsorize_enabled 必须是布尔")
        if isinstance(self.norm_window, bool) or not isinstance(self.norm_window, int):
            _fail(where, f"timing.norm_window 必须是整数，得到 {self.norm_window!r}")
        if int(self.norm_window) < 2:
            _fail(where, f"timing.norm_window 必须 ≥ 2，得到 {self.norm_window!r}")
        min_periods = self.norm_min_periods
        if isinstance(min_periods, str):
            if min_periods != "auto":
                _fail(where, f"timing.norm_min_periods 只接受 auto 或整数，得到 {min_periods!r}")
        elif isinstance(min_periods, bool) or not isinstance(min_periods, int) \
                or int(min_periods) < 2:
            _fail(where, f"timing.norm_min_periods 必须是 auto 或 ≥2 的整数，得到 {min_periods!r}")
        if isinstance(self.winsorize_k, bool) or not isinstance(self.winsorize_k, (int, float)) \
                or float(self.winsorize_k) < 0:
            _fail(where, f"timing.winsorize_k 必须是非负数字，得到 {self.winsorize_k!r}")


# --------------------------------------------------------------------------- #
# 三、因子声明（恰好 11 字段）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FactorDecl:
    """一条因子的全部信息（不可变；运行期只读）。

    计算方式只有 `fn` 一个入口（`fn(ctx=None) -> DataFrame`）；共享扫描类因子由
    工厂返回可调用体，缓存由 `FactorBoard` 统一管理，因子自身不管缓存。
    """

    id: str
    category: str
    name: str
    lookback_days: int
    inputs: Tuple[str, ...]
    fn: Callable[..., Any]
    params: Tuple[Tuple[str, Any], ...] = ()
    freq: str = vocab.DEFAULT_FREQ
    notes: str = ""
    equity: Optional[EquitySpec] = None
    timing: Optional[TimingSpec] = None

    @property
    def is_dual(self) -> bool:
        """两侧都可跑（选股 + 择时共用一条登记）。"""
        return self.equity is not None and self.timing is not None

    def param(self, name: str, default: Any = None) -> Any:
        """取构造参数（`params` 是有序元组，保持可 hash / 冻结）。"""
        for param_name, param_value in self.params:
            if param_name == name:
                return param_value
        return default

    def validate(self, *, stem: str, in_timing_dir: bool, where: str = "") -> None:
        """逐字段校验（写错立即失败，不静默放过）。"""
        label = where or f"config/factor_library/{stem}.py::{self.id}"
        if not isinstance(self.id, str) or not self.id.strip():
            _fail(label, "id 不能为空")
        if not self.id.isascii() or " " in self.id:
            _fail(label, f"id={self.id!r} 非法：必须是纯 ASCII 且不含空格（同时是面板文件名）")
        if not isinstance(self.category, str) or not self.category.strip():
            _fail(label, "category 不能为空")
        if self.category != stem:
            _fail(label, f"category={self.category!r} 必须等于文件名主干 {stem!r}")
        # 选股子类词表只约束选股因子；择时独属（equity=None）的 `category`
        # 是择时类别（trend / breadth / macro …），由择时注册表单独校验。
        if self.equity is not None and self.category not in vocab.FACTOR_CATEGORIES:
            _fail(label, f"category={self.category!r} 未登记：可选 {list(vocab.FACTOR_CATEGORIES)}")
        if not isinstance(self.name, str) or not self.name.strip():
            _fail(label, "name（中文名）不能为空：报告与日志要用")
        if isinstance(self.lookback_days, bool) or not isinstance(self.lookback_days, int):
            _fail(label, f"lookback_days 必须是整数（交易日），得到 {self.lookback_days!r}")
        if int(self.lookback_days) < 0:
            _fail(label, f"lookback_days 不能为负，得到 {self.lookback_days!r}")
        if not isinstance(self.inputs, tuple):
            _fail(label, "inputs 必须是元组（见 common.vocab.INPUT_DATASETS）")
        # 选股因子必须声明依赖数据集（`panel_plan` 靠它决定建哪块面板）；
        # 择时独属因子不消费 `inputs`（数据依赖写在 `timing.needs`，列级），允许为空。
        if self.equity is not None and not self.inputs:
            _fail(label, "选股因子 inputs 必须非空（见 common.vocab.INPUT_DATASETS）")
        bad = [item for item in self.inputs if item not in vocab.INPUT_DATASETS]
        if bad:
            _fail(label, f"inputs 含未登记数据集 {bad}：可选 {list(vocab.INPUT_DATASETS)}")
        if not callable(self.fn):
            _fail(label, f"fn 必须是可调用体，得到 {type(self.fn).__name__}")
        if not isinstance(self.params, tuple):
            _fail(label, "params 必须是元组（保持可 hash）")
        for item in self.params:
            if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)):
                _fail(label, f"params 元素必须是 (name, value)，得到 {item!r}")
        if self.freq not in vocab.FREQS:
            _fail(label, f"freq={self.freq!r} 非法：可选 {list(vocab.FREQS)}")
        if not isinstance(self.notes, str):
            _fail(label, f"notes 必须是字符串，得到 {type(self.notes).__name__}")
        if self.equity is not None and not isinstance(self.equity, EquitySpec):
            _fail(label, f"equity 必须是 EquitySpec 或 None，得到 {type(self.equity).__name__}")
        if self.timing is not None and not isinstance(self.timing, TimingSpec):
            _fail(label, f"timing 必须是 TimingSpec 或 None，得到 {type(self.timing).__name__}")
        if self.equity is None and self.timing is None:
            _fail(label, "equity 与 timing 不能同时为 None（该因子两侧都跑不了）")
        if self.equity is None and not in_timing_dir:
            _fail(label, "equity=None 只允许出现在 timing/ 下（市场级独属因子）")
        if self.equity is not None:
            self.equity.validate(label)
        if self.timing is not None:
            self.timing.validate(label)


__all__ = ["EquitySpec", "FactorDecl", "TimingSpec"]
