
# -*- coding: utf-8 -*-
"""store 落盘与读取层：路径常量、估值读写、宽表缓存、并发锁。

  - `config.py`       全仓数据路径常量与采集参数的**唯一真身**（`DATA`/`KLINE`/`CACHE`…），
                      另含 `.env` token 读取（`read_env_token`，纯文本解析）。
  - `valuation.py`    估值 6 列属性的读写层（写进每只股票的日线文件，不是独立数据集）。
  - `wide_store.py`  「日期 × 股票」宽表派生缓存（删掉自动回退逐股读取并重建）。
  - `panel_cache.py` 预处理后面板的磁盘缓存 `data/cache/prep/`（2026-11-15 从策略线迁入）。
  - `screen_cache.py` 筛选统计结果的磁盘缓存 `data/cache/screen/`（2026-11-15 从策略线迁入）。
  - `_data_lock.py`   `data/` 写并发锁（fcntl.flock，非阻塞；拿不到锁退出码 2）。

依赖方向：本层只依赖 `data.contract`；**不得** import `data.sources`（否则会出现
「配置依赖某个数据源」的反向依赖）。路径一律从这里取，其它模块不要再自己
`dirname(__file__)` 推层级——目录一动就会静默算错。
"""
