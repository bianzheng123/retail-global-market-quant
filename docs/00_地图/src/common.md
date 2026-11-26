# 地图 · `src/common/`（基础层） —— 逐包逐文件清单

> **上级索引**：[`src包与文件.md`](../src包与文件.md)（分层树与依赖方向 + 包 → 子篇索引表）。
> **本篇范围**：`src/common/` 根与 `util/`（含 `util/io/`）、`factor_operator/`、`error/`。
> **不要在这里找**：分层规则 / 允许与禁止 / 类契约 → `docs/02_开发infra/源码架构与契约.md`；阈值 → 根 `config/*.yaml`；锚点写法 → `docs/公共_锚点协议.md`。

## 一、`common/`（基础层）

- **职责**：全仓共享的中立基础层（`util` + `factor_operator` + `vocab` 词表），不依赖任何策略线、数据层。
- **可以做什么**：被任意上层单向 import；只用标准库 / numpy / pandas / scipy / torch。
- **不许做什么**：import 策略、中立（`benchmark` / `timings`）、数据、回测、推理、渲染包；在 `util` 里写业务口径。
- **文件树**：
```
common/
├── __init__.py        # 命名空间，不做 re-export
├── vocab.py           # 因子库词表唯一真身（纯标准库叶子）
├── error/             # 全仓异常族              ↳ 1.4
├── util/              # 跨业务基础设施          ↳ 1.1
└── factor_operator/   # 因子筛选算子中立层      ↳ 1.3
```

### 1.1 `common/util/`

- **职责**：`src/` 下唯一的跨业务基础设施入口（IO / GPU / 并行 / 参数装载 / 邮件 / 交付物校验）。
- **可以做什么**：被所有上层 import；只在函数内延迟 import 业务包（唯一例外 `io/files.py::zscore`）。
- **不许做什么**：定义因子 / 池 / 回测口径；在 import 期读盘或拉起 GPU。
- **文件树**：
```
util/
├── cache_key.py         # 缓存签名原语
├── config_snapshot.py   # 配置快照与 manifest
├── gpu.py               # CUDA 探活 / 搬运 / 显存预算
├── mail.py              # SMTP 发信
├── monitor.py           # 旁路监控事件发射器（两条多因子线共用）
├── parallel.py          # 进程 / 线程并行原语
├── params.py            # config/ 参数的唯一装载器
├── predict_api.py       # 推理 API 共用小件
├── predict_file.py      # predict.yaml 唯一读写校验
├── spec_base.py         # 只读配置块基类
├── strategy_method.py   # 方法名与字段边界真身
└── io/                  # 原子落盘与编解码          ↳ 1.2
```

### 1.2 `common/util/io/`

- **职责**：跨域 IO 基础工具（原子落盘、parquet 结构编解码、YAML、产物比对）。
- **可以做什么**：被所有上层 import；纯 IO / 编码，不含业务判断。
- **不许做什么**：读写具体数据集路径（路径常量在 `data/store/paths.py`）；做池 / 因子口径。
- **文件树**：
```
io/
├── files.py             # 原子落盘 / 日期转换 / 统一读写
├── panel_diff.py        # 产物等价比对原语
├── parquet_codec.py     # parquet 结构编解码
└── yaml.py              # YAML 读写唯一实现
```

### 1.3 `common/factor_operator/`（根级算子）

- **职责**：IC 数学 / HAC 推断 / 小样本检验 / 稳定性判据的唯一实现，选股与择时单向共用。
- **可以做什么**：依赖 `numpy` / `pandas` / `scipy` / `common.util`；被 `equity_selection.multifactor` 与 `timings` 调用。
- **不许做什么**：import 任何策略包（含 `timings`）；读阈值（阈值由调用方传入）。
- **文件树**：
```
factor_operator/
├── criteria.py          # 稳定性判据折算
├── hac.py               # HAC 推断唯一实现
├── ic_engine.py         # IC 检验引擎
├── mbb.py               # 小样本块状自助检验
├── s2_preprocess/       # 归一化 / 去极值 / 中性化
│   └── normalize.py
├── s3_single_filter/    # 单因子筛选算子
│   ├── coverage.py      # 覆盖率拆账
│   ├── ic.py            # IC 统计与门槛判定
│   ├── stability.py     # 稳定性三切法
│   └── turnover.py      # 信号 AR1 / 组合换手
├── s4_group_filter/     # 多因子取舍算子
│   ├── collinearity.py  # 相关去重 + VIF
│   ├── fama_macbeth_filter.py  # FMB 筛选
│   └── folds.py         # 年折与折外确认
├── s5_composite/        # 定权 / 合成算子
│   ├── compose.py       # 加权合成 + IC 族定权
│   └── ic_cov.py        # 收缩协方差 + 最大化 ICIR
├── dual_form/           # 统一因子库装载与双形态
│   ├── capability.py    # 能否当时序因子用
│   ├── catalog.py       # 装载 / 校验 / 面板计划
│   ├── decl.py          # 因子声明契约
│   ├── panel_domain.py  # 因子 → 面板数据域
│   └── single_asset.py  # 单标的 → T×1 面板
├── factors/             # 双形态公式唯一实现
│   ├── momentum.py      # 动量振荡类
│   ├── position.py      # 位置 / 回撤类
│   ├── trend.py         # 趋势类
│   ├── volatility.py    # 波动率类
│   └── volume.py        # 量能资金类
└── kernels/             # Triton 热核
    ├── rank.py          # 逐行平均并列名次
    └── stability.py     # 稳定性批量 GPU 核
```

### 1.4 `common/error/`

- **职责**：全仓报错的唯一家（业务失败异常族 + 行情不可用异常族）。
- **可以做什么**：被所有层 import；异常类型即契约（调用方按类型分支）。
- **不许做什么**：捕获后吞掉；在异常里做业务兜底。
- **文件树**：
```
error/
├── errors.py            # 业务失败异常族
└── market.py            # 行情不可用异常族
```
