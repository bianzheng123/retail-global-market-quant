# -*- coding: utf-8 -*-
"""config/factor_library/_decl.py：因子声明契约的**唯一 import 入口**。

各子类模块只写：

```python
from _decl import FactorDecl, EquitySpec, TimingSpec   # 同目录相对导入不行（不在包里）
```

因为 `config/` 不在 Python 包里，子类模块统一这样引：

```python
from common.factor_operator.dual_form.decl import (
    EquitySpec, FactorDecl, TimingSpec,
)
```

本文件把这些名字再导出一次，目的是让「换实现」只改一处；同时集中说明
`FactorDecl` 的 11 个字段与两个口径类的用法（见 `docs/03_策略研究/训练_配置与执行链路.md`）。
"""
from __future__ import annotations

from common.factor_operator.dual_form.decl import EquitySpec, FactorDecl, TimingSpec, col_of

__all__ = ["EquitySpec", "FactorDecl", "TimingSpec", "col_of"]
