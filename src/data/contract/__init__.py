
# -*- coding: utf-8 -*-
"""contract 跨源契约层：与数据源无关的常量与唯一转换点（零 IO）。

  - `adapter.py`  源格式 → tushare 契约的**唯一转换点**。新增数据源只需加一个
                  `from_xxx_*()`，取数脚本零改动，也禁止在取数脚本里做单位换算。
  - `board.py`    多市场板块口径唯一真身（`cn_main`/`cn_gem`/… 的判定与归一）。

本层**不得** import `data.store` / `data.freshness` / `data.sources` / `equity_candidates`：
它是全包的最底层，被所有其它层依赖；一旦反向依赖就会形成环。

2026-11-11：交易时段守卫 `session.py` 已迁到 `data/freshness/session.py`（它要读
`config/data/session.yaml`，属新鲜度而非零 IO 契约），本层恢复「零 IO」定位。
"""
