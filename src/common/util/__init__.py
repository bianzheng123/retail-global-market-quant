# -*- coding: utf-8 -*-
"""通用工具包（与业务无关的底层能力）：`src/` 下**唯一**的跨业务基础设施入口。

这里只放**跨业务复用**的基础设施，不放任何因子/筛选/回测口径。2026-11-02 起原先平级
散落的 `src/io_utils/`（→ `util/io/`）与 `src/notify/`（→ `util/mail.py`）都收敛进本包：

| 模块 | 职责 |
|---|---|
| `common.util.gpu` | CUDA 运行时层：设备探活、张量搬运、显存预算、无 GPU 快速失败 |
| `common.util.io` | 跨域 IO：原子落盘、`.json→.parquet` 重定向、parquet 结构编解码（`common.util.io.parquet_codec`）、日期转换、产物比对（`common.util.io.panel_diff`） |
| `common.util.mail` | 邮件通知（SMTP，配置读工作区根 `.env`） |

依赖方向是**单向的**：`common.util` 不得在 import 期 import `equity_selection.multifactor` / `data` /
`backtest` 下的任何模块（否则底层工具会反向绑死业务）。**唯一例外**：
`common.util.io.files.zscore` 在函数内延迟 import `equity_selection.multifactor.s2_preprocess.zscore`，
以保证 z-score 只有一份实现（不在 import 期反向依赖，故不破坏单向性）。
自检脚本在仓库根目录 `test/`。
"""
