# -*- coding: utf-8 -*-
"""validation/split/split_spec：**切分配置块**（`validation` 段）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/split/split_spec.py

`DataSplitter` 读它算折几何，`EvalUnit` 承载算出来的两段区间。

| 类 | 是什么 |
|---|---|
| `SplitSpec` | 折几何：`train_months` / `eval_months`（两段，都 ≥1） |
| `ValidationSpec` | `validation` 块：`fold_stride_months`（折月步长）+ `split` + `eval_role` |

**两段折（2026-11-23 起）**：评估段的角色由 `eval_role` 给出——`valid`（训练期，参与选参）
或 `test`（终测，只评估）。旧的 `val_months` / `test_months` / `test_stride_months` 已删除。

段长单位是**自然月**；阈值与缺省全部来自根 `config/`，块内不写死任何数字。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Mapping

from common.util.spec_base import SpecBlock, convert_nested


@dataclass(frozen=True)
class SplitSpec(SpecBlock):
    """`validation.split`：**折几何**（每折训练窗 + 评估窗各几个月；折月由 `fold_stride_months` 派生）。

    轴边界由调用方从数据轴（候选池/标的区间）注入，YAML 不再需要第二套年份。
    """

    train_months: Annotated[int | None,
                            "训练窗月数（每折）；None = 扩窗（训练窗起点钉在轴起点）"] = None
    eval_months: Annotated[int | None,
                           "评估窗月数（每折，≥1）；评估段参与选参还是只评估由 `eval_role` 决定"] = None


@dataclass(frozen=True)
class ValidationSpec(SpecBlock):
    """`validation`：**数据集划分与验证**（2026-11-07 从 `backtest` 块整体迁出）。

    只有两套参数决定划分，单位一律**自然月**：

      · `fold_stride_months` —— **折月步长**（相邻两折的折月相差几个月）：
        `12` = 每年同一月滚（缺省），`6` = 每半年一折，`24` = 隔年滚；
        折数由步长与数据轴跨度派生，首个可跑折 =
        轴起点月 + `train_months + eval_months − 1`；
      · `split.*_months` —— 每折训练窗 / 评估窗月数（两段）。
      · `eval_role` —— 评估段角色，**必填**：`valid`（训练期选参）/ `test`（终测只评估）。

    旧键 `split_ratio`（2026-11-08 下线）、`test_fold_years`（2026-11-15 下线）、
    `test_stride_months` / `split.val_months` / `split.test_months`（2026-11-23 两段范式下线）
    一律不再接受，写了即未知字段。
    """

    fold_stride_months: Annotated[int,
                                  "折月步长（月）：12 = 每年同一月滚、6 = 每半年一折、24 = 隔年"] = 12
    eval_role: Annotated[str, "评估段角色，必填：valid（训练期选参）/ test（终测只评估）"] = ""
    split: Annotated[SplitSpec | None, "折几何（train_months / eval_months）"] = None

    _CONVERTERS: ClassVar[Mapping[str, Any]] = {"split": convert_nested(SplitSpec)}
