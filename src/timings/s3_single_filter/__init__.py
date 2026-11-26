# -*- coding: utf-8 -*-
"""timings.s3_single_filter：**单因子筛查（①IC / ②稳定性 / ③分层 / ④换手）**。

`stats.py` 只产统计，`ic/stability/stratify/turnover` 各自判定，`stage.py` 串起四步；
IC / 稳定性 / 换手直接调中立层 `common.factor_operator`，③ 分层用 `timings.s3_single_filter.evaluate`。
**本文件不 re-export 任何符号**：调用方直接 import 上面的具体模块。
"""
