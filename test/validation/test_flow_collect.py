# -*- coding: utf-8 -*-
"""训练流程第一段自检：`equity_selection.collect.RawDataCollector`（原始数据采集）。

覆盖三件事：

  1. **解析**：真实 `train.yaml` → 市场/板块/区间/基准（不联网、不写盘）；
  2. **不裁剪 = 保守全跑**：`needs is None`（宁多抓、不漏数），不是静默漏表；
  3. **边界**：配置不存在 / 空路径 → `ConfigError`；日历升序且进程内缓存。

运行：`python test/validation/test_flow_collect.py`
"""
from __future__ import annotations

import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_SRC, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.error.errors import ConfigError  # noqa: E402
from equity_selection.collect import RawDataCollector  # noqa: E402

_WS = os.path.dirname(_SRC)
MULTIFACTOR_CFG = os.path.join(
    _WS, "experiment", "keep", "选股-A股-多因子策略-基准smallFreeCapLiqEtf",
    "A股_低流动池_小市值_研发强度_周频10只_7折", "train.yaml")


def t_parse_real_config():
    dc = RawDataCollector(MULTIFACTOR_CFG)
    spec = dc.parse()
    assert spec.market == "cn", spec.market
    assert spec.boards, "候选板块不能为空"
    assert len(str(spec.start)) == 8 and len(str(spec.end)) == 8, (spec.start, spec.end)
    assert spec.start <= spec.end
    # 抓什么只由 stock_candidates 决定 → 不按因子/择时需求裁剪，needs=None 全跑
    assert spec.needs is None, "未按字段裁剪时应 needs=None（全跑），不能静默漏数"
    assert spec.benches == ("smallFreeCapLiq",), spec.benches
    assert dc.parse() is spec, "parse() 必须进程内缓存同一个 scope"
    txt = str(dc)
    assert txt.startswith("RawDataCollector") and "未采集" in txt, txt
    print(f"✅ 解析：{txt}")


def t_calendar():
    dc = RawDataCollector(MULTIFACTOR_CFG)
    cal = dc.calendar()
    assert len(cal) > 1000 and list(cal) == sorted(cal), "交易日历必须升序"
    assert dc.calendar() is cal, "交易日历必须进程内缓存"
    spec = dc.parse()
    assert cal[0] <= spec.start and spec.end <= cal[-1]
    print(f"✅ 日历：{len(cal)} 个交易日（{cal[0]}~{cal[-1]}）")


def t_guards():
    for bad in ("/definitely/not/here/train.yaml", ""):
        try:
            RawDataCollector(bad)
        except ConfigError:
            pass
        else:
            raise AssertionError(f"非法配置路径应报错：{bad!r}")
    print("✅ 边界：缺配置 / 空路径明确报错")


if __name__ == "__main__":
    t_parse_real_config()
    t_calendar()
    t_guards()
    print("\n[equity_selection.collect] ✓ 原始数据采集自检通过")
