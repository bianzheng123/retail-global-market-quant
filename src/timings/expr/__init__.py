# -*- coding: utf-8 -*-
"""timings/expr：`signal: expr` 的**受限表达式引擎**（解析 / 原语 / 求值）。

三个子模块分工：

| 模块 | 职责 |
|---|---|
| `parser.py` | `ast` 白名单解析 → 闭包；非法节点在装载期报错（带位置 + 可用变量表） |
| `primitives.py` | 五个可审计原语：`pe_pct` / `realized_vol` / `ma` / `new_week` / `lag`（lag 由求值器处理） |
| `evaluate.py` | `vars → derived → expr` 求值，产出 0~1 仓位值（**不位移**，位移只在 `positions_from_series`） |

用法（配置层）：

```yaml
signal: expr
params:
  vars:   {pe: {primitive: pe_pct, window_obs: 250, min_obs: 250}}
  derived: {…}
  expr:   "1.0 if pe < 0.10 else 0.0"
  default_pos: 0.0
```
"""

from __future__ import annotations

from timings.expr.evaluate import build_position, describe_params
from timings.expr.parser import ALLOWED_FUNCS, compile_expr, expr_names
from timings.expr.primitives import PRIMITIVES, ma, new_week, pe_pct, realized_vol

__all__ = ["ALLOWED_FUNCS", "PRIMITIVES", "build_position", "compile_expr", "describe_params",
           "expr_names", "ma", "new_week", "pe_pct", "realized_vol"]
