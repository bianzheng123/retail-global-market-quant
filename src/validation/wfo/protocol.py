# -*- coding: utf-8 -*-
"""validation.wfo.protocol：**具体验证方法的接口 + 折产物落盘契约**。

## 为什么要有协议

滚动验证的执行骨架（折并行、断点续跑、日志隔离、样本外汇总）对所有方法都一样，
差异只在「一折里做什么」。方法只需实现四个动作：

```python
class SomeMethod:
    name = "some"
    def fold_window(self, year, spec) -> FoldWindow: ...
    def prepare(self, axis) -> Any: ...                  # 父进程一次装配（可返回 None）
    def fold_data(self, shared, fold) -> Any: ...        # 折内切片（fork COW，禁止序列化）
    def run_fold(self, fold, data, ctx) -> FoldResult: ...
```

`validation.wfo.runner` 负责：按 `FoldSpec` 派生折月 → 装配全轴数据 → fork 每折 →
单折失败隔离 → 落 `folds/fold<YYYYMM>/fold.json` + `daily_<vid>.csv` → 汇总。

## 落盘契约（断点续跑的唯一边界）

  <out>/folds/fold<YYYYMM>/fold.json          # window + picks + metrics + extra（JSON）
  <out>/folds/fold<YYYYMM>/daily_<vid>.csv    # 该折测试窗日收益（列名 `ret`）

`fold.json.schema` 与当前 `schema` 不一致 = 口径变了 → 该折重跑，绝不复用旧产物。
折并行的子进程返回值无法跨进程传递，**落盘是唯一契约**。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd

Span = Tuple[str, str]


# --------------------------------------------------------------------------- #
# 一、数据结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FoldWindow:
    """一折的窗口（交易日闭区间 YYYYMMDD），**两段 + 角色**（2026-11-23 起）。

    `month` = **评估窗最后一个月**（整数 `YYYYMM`），也是折 id（产物目录 `fold<YYYYMM>`）。
    `role`  = 评估段角色：`valid`（训练期，参与选参）/ `test`（终测，只评估）。
    `months` = `(train_months, eval_months)`，用于溯源与报表。
    """

    month: int
    train: Span = ("", "")
    eval: Span = ("", "")
    role: str = ""
    months: Tuple[int, int] = (36, 12)

    @property
    def label(self) -> str:
        return f"fold{int(self.month)}"

    @property
    def train_days_range(self) -> Span:
        return self.train

    def to_dict(self) -> Dict[str, Any]:
        return {"month": int(self.month),
                "train": list(self.train), "eval": list(self.eval),
                "role": self.role, "months": list(self.months)}

    @classmethod
    def from_dict(cls, payload_dict: Mapping[str, Any]) -> "FoldWindow":
        fold_months = payload_dict.get("months") or (36, 12)
        return cls(month=int(payload_dict["month"]),
                   train=tuple(payload_dict["train"]),                   # type: ignore[arg-type]
                   eval=tuple(payload_dict["eval"]),                     # type: ignore[arg-type]
                   role=str(payload_dict.get("role") or ""),
                   months=tuple(int(month_val) for month_val in fold_months))       # type: ignore[arg-type]

    def describe(self) -> str:
        seg = [f"train {self.train[0]}~{self.train[1]}",
               f"{self.role or 'eval'} {self.eval[0]}~{self.eval[1]}"]
        return " / ".join(seg) + f"（{self.role}，月数 {self.months}）"


@dataclass
class FoldResult:
    """一折的产出：`curves` 是**评估窗**日收益（仅 role=test 有），`metrics` 是 `perf()` 结果。"""

    window: FoldWindow
    curves: Dict[str, pd.Series] = field(default_factory=dict)
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    picks: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def ensure_metrics(self) -> "FoldResult":
        """缺失的指标就地补齐（`perf` 是绩效唯一实现）。"""
        from validation.metrics import perf
        for vid, curve_series in self.curves.items():
            if vid not in self.metrics or not self.metrics[vid]:
                self.metrics[vid] = perf({str(metric_name): float(metric_value) for metric_name, metric_value in curve_series.items()})
        return self


@dataclass
class WfoContext:
    """一次运行的控制参数（实验参数在 `FoldSpec` / 方法自己的 spec 里）。"""

    out_dir: str
    spec: Any = None                       # FoldSpec（或子类/兼容对象）
    workers: int = 1                       # 折内进程数（方法自行解释）
    force: bool = False                    # 已有折产物也重跑
    limit_perfold: bool = False            # True = 每折自建行情（旧口径 A/B）
    schema: str = "wfo"                    # 折产物 schema 版本
    extra: Dict[str, Any] = field(default_factory=dict)
    method_options: Dict[str, Any] = field(default_factory=dict)   # 方法专属控制项

    def option(self, key: str, default: Any = None) -> Any:
        return self.method_options.get(key, default)


class WfoMethod(Protocol):
    """具体验证方法（滚动折/三段式/增量/固定因子/回测网格…）。"""

    name: str

    def fold_window(self, fold_month: int, spec: Any) -> FoldWindow:
        """该折的两段窗口（唯一来源是 `validation.wfo.windows`）。"""

    def prepare(self, axis: Span) -> Any:
        """父进程一次装配全轴数据（返回值经 fork COW 被子进程共享，不序列化）。"""

    def fold_data(self, shared: Any, fold: FoldWindow) -> Any:
        """折内数据（`shared` 为 None = 逐折自建，旧口径）。"""

    def run_fold(self, fold: FoldWindow, fold_data: Any, ctx: WfoContext) -> FoldResult:
        """跑一折：只用训练段/验证段拟合与选参，测试段只评估一次。"""


# --------------------------------------------------------------------------- #
# 二、落盘 / 读回（断点续跑的唯一契约）
# --------------------------------------------------------------------------- #
def _jsonable(payload_obj: Any) -> Any:
    """把 numpy / pandas / NaN 归一成严格 JSON（NaN → None，避免 JSON 非法）。"""
    if isinstance(payload_obj, dict):
        return {str(metric_name): _jsonable(metric_value) for metric_name, metric_value in payload_obj.items()}
    if isinstance(payload_obj, (list, tuple)):
        return [_jsonable(metric_value) for metric_value in payload_obj]
    if isinstance(payload_obj, (np.integer,)):
        return int(payload_obj)
    if isinstance(payload_obj, (np.floating, float)):
        float_value = float(payload_obj)
        return None if not math.isfinite(float_value) else float_value
    if isinstance(payload_obj, (np.bool_, bool)):
        return bool(payload_obj)
    if isinstance(payload_obj, pd.Series):
        return _jsonable({str(metric_name): metric_value for metric_name, metric_value in payload_obj.items()})
    if payload_obj is None or isinstance(payload_obj, (str, int)):
        return payload_obj
    return str(payload_obj)


def fold_dir_of(out_dir: str, fold: FoldWindow) -> str:
    return os.path.join(str(out_dir), "folds", fold.label)


def save_fold(result: FoldResult, fold_dir: str, schema: str = "wfo") -> str:
    """落 `fold.json` + `daily_<vid>.csv`，返回 `fold.json` 路径。"""
    os.makedirs(fold_dir, exist_ok=True)
    result.ensure_metrics()
    vids = []
    for vid, curve_series in result.curves.items():
        curve_series = pd.Series(curve_series, dtype="float64").sort_index()
        curve_series.index = curve_series.index.astype(str)
        curve_series.to_frame("ret").to_csv(os.path.join(fold_dir, f"daily_{vid}.csv"),
                                 encoding="utf-8-sig")
        vids.append(str(vid))
    payload = {"schema": str(schema),
               "window": result.window.to_dict(),
               "vids": vids,
               "metrics": _jsonable(result.metrics),
               "picks": _jsonable(result.picks),
               "extra": _jsonable(result.extra)}
    path = os.path.join(fold_dir, "fold.json")
    with open(path, "w", encoding="utf-8") as float_value:
        json.dump(payload, float_value, ensure_ascii=False, indent=2)
    return path


def load_fold(fold_dir: str, schema: str = "wfo") -> Optional[FoldResult]:
    """读回一折；文件缺失或 schema 不一致返回 None（= 需要重跑）。"""
    path = os.path.join(fold_dir, "fold.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as float_value:
            payload = json.load(float_value)
    except (OSError, ValueError):
        return None
    if str(payload.get("schema")) != str(schema):
        return None
    win = FoldWindow.from_dict(payload.get("window") or {})
    curves: Dict[str, pd.Series] = {}
    for vid in payload.get("vids") or list((payload.get("metrics") or {}).keys()):
        csv_path = os.path.join(fold_dir, f"daily_{vid}.csv")
        if not os.path.exists(csv_path):
            continue
        curve_series = pd.read_csv(csv_path, index_col=0)["ret"]
        curve_series.index = curve_series.index.astype(str)
        curves[str(vid)] = curve_series.astype("float64").sort_index()
    return FoldResult(window=win, curves=curves,
                      metrics=dict(payload.get("metrics") or {}),
                      picks=dict(payload.get("picks") or {}),
                      extra=dict(payload.get("extra") or {}))


def fold_done(fold_dir: str, schema: str = "wfo") -> bool:
    """该折是否已有**同口径**产物（断点续跑判定）。"""
    return load_fold(fold_dir, schema) is not None


def load_folds(out_dir: str, schema: str = "wfo",
               months: Optional[Sequence[int]] = None) -> List[FoldResult]:
    """读回 `<out>/folds/fold<YYYYMM>` 下全部（或指定折月的）折产物，按折月升序。

    目录名必须是 `fold` + 6 位数字：旧口径的 `fold<YYYY>` 目录**既不解析也不复用**
    （口径已改，旧产物必须重跑）。
    """
    root = os.path.join(str(out_dir), "folds")
    if not os.path.isdir(root):
        return []
    want = {int(month_val) for month_val in months} if months else None
    out: List[FoldResult] = []
    for name in sorted(os.listdir(root)):
        if not name.startswith("fold"):
            continue
        if len(name) != 10 or not name[4:].isdigit():
            continue
        fold_month = int(name[4:])
        if want is not None and fold_month not in want:
            continue
        fold_result = load_fold(os.path.join(root, name), schema)
        if fold_result is not None:
            out.append(fold_result)
    out.sort(key=lambda fold_result: int(fold_result.window.month))
    return out


__all__ = ["FoldWindow", "FoldResult", "WfoContext", "WfoMethod",
           "fold_dir_of", "save_fold", "load_fold", "fold_done", "load_folds"]
