# -*- coding: utf-8 -*-
"""common.factor_operator.criteria：**稳定性判据的纯折算函数**（中立层）。

从 `equity_selection.multifactor.config.strategy_config` 上提（2026-11-04 用户决议）：这两个函数
只做「交易日 → 观测期数」的整数折算，不读任何阈值文件、不依赖策略包，选股与择时共用同一份。

* `seg_min_rows(criteria)`：行情段进入统计的期数门槛
  `max(ceil(min_seg_days / predict_days), min_seg_periods)`；
* `year_min_rows(criteria)`：自然年段进入统计的期数门槛 `max(min_n, min_seg_periods)`。

选股侧 `strategy_config.seg_min_rows` / `year_min_rows` 改为从本模块 re-export，对外符号不变。
"""

#: 缺省预测期（日频档）——与 `strategy_config.DEFAULT_PREDICT_DAYS` 同值
#: （`FREQ_TO_PREDICT_DAYS["daily"]`）。这里独立定义是为了让中立层不 import 策略包；
#: 两处必须同步（`test/config/test_params.py` 有断言）。
DEFAULT_PREDICT_DAYS = 1

from typing import Any  # noqa: E402  （仅服务下方签名注解；放在常量后以保持文件头不变）


def seg_min_rows(criteria: Any) -> int:
    """行情段进入统计的**观测期数**门槛。

    `max(ceil(min_seg_days / predict_days), min_seg_periods)`：
    `min_seg_days` 是「交易日」口径，非重叠采样下要按该频率折算成期数
    （周频 60 个交易日 ≈ 12 周），否则周频/月频会把所有段都跳过。
    """
    h = max(int(criteria.get("predict_days", DEFAULT_PREDICT_DAYS)), 1)
    seg_days = int(criteria.get("min_seg_days", 60))
    periods = -(-seg_days // h)                     # ceil，避免浮点
    return max(periods, int(criteria.get("min_seg_periods", 1)))


def year_min_rows(criteria: Any) -> int:
    """自然年段进入统计的期数门槛。

    2026-11-07 起两种口径：
    * **新**（`yearly.min_rows` 按频率档显式给出）：直接用该值，不再与其他量取 max；
    * **旧**（兼容分支）：`max(min_n, min_seg_periods)`——`min_n` 本是「单期截面样本下限」，
      被借用作「年段最少行数」，导致月频(12 期)/季频(4 期)全年不判。
    """
    min_rows = criteria.get("min_rows")
    if min_rows is not None:
        return max(int(min_rows), 1)
    return max(int(criteria.get("min_n", 30)), int(criteria.get("min_seg_periods", 1)))


__all__ = ["DEFAULT_PREDICT_DAYS", "seg_min_rows", "year_min_rows"]
