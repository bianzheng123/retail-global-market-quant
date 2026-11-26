# -*- coding: utf-8 -*-
"""timings.s2_preprocess：**数据装配 + 滚动分位**（对应选股 s2 的预处理）。

`context.py` 量价 / 宏观 / 净值入口；`data.py` 择时对象装配与 needs 预检；
`normalize.py` 0~1 滚动分位；`matrix.py` 候选实例 × 交易日的分位矩阵。
**本文件不 re-export 任何符号**：调用方直接 import 上面的具体模块。
"""
