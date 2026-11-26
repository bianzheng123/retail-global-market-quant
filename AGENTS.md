# AGENTS.md — retail-global-market-quant（港美股仓）

> 本仓与 `retail-ashare-quant` 是**并列的两个仓库**，本轮从它拆出。共享层（`src/common`、
> `src/data/contract`、`src/data/store`、`src/validation`、`src/timings`、`src/benchmark`、
> `src/rendering`）是**同名复制产物**，不是跨仓引用、不是 submodule；两仓独立演化，
> 同名文件可能分叉，跨仓修改须两边同时提交。**文档里不写对方的仓路径。**

## 一、范围

- **市场**：`us`（美股）/ `hk`（港股）。A 股属 `retail-ashare-quant`，本仓不持有其代码与数据。
- **板块**：`us_all`（美股不按交易所切分）、`hk_main`、`hk_gem`（`.HK` 且代码段以 `08` 开头）。
- **策略线**：`earnings_trend`（美股财报事件驱动）、`index`（指数择时，港股指数为主）。

## 二、数据源（`src/data/sources/`）

| 源 | 目录 | 用途 |
|---|---|---|
| 富途 OpenD | `futu/` | 港美股日线、清单、美股财报事件、实时快照（需本机 FutuOpenD） |
| 新浪 | `sina/` | 美股日线主源、美股指数日线 |
| SEC EDGAR | `sec/` | 美股历史股本（按 `filed_date` 生效）、退市清单 |
| 东财（akshare） | `akshare/` | 港股指数日线与估值、美股日线备源 |

数据注册表唯一真身 `src/data/sources/dataset_registry.py`（`SourceEntry`：key / dataset / source /
module / entry / market / params / extra / anchor / primary / mode）。

## 三、硬约束（破了即返工）

1. **数据契约唯一**：任何源落盘前经 `src/data/contract/format_adapter.py` 归一为
   `ts_code` / `trade_date` / OHLCV 契约；`vol` 单位手、`amount` 单位千元，
   **美股例外：vol = 股、amount = 美元，不换算**。
2. **单位与口径**：港股代码 `00700.HK`，美股 `AAPL`（无后缀）；复权口径靠落盘路径表达
   （`raw/` `hfq/` `adj_factor/` 三目录，禁合并成单文件加字段）。
3. **数据最小可用**：只抓策略范围内的一小部分；没被任何 `train.yaml` / `predict.yaml`
   消费的字段与标的不下、不存、不维护。
4. **零脚本**：`experiment/` + `predict/` 禁任何 `.py`；`research/` 允许脚本但只准 `import src/`。
5. **`src/` 禁 CLI**：无 `argparse` / `sys.argv` / `__main__`，入口只在 `train.py` / `predict.py` / `scripts/`。
6. **策略代码与市场解耦**：包/模块/函数名不带 `us` / `hk` 后缀，市场差异只在装配层
   （`dataset_registry` / `refresh.build_steps` / `paths` 常量）。
7. **禁止向后兼容**：不留迁移层、不写旧键回退；缺产物直接硬失败并给重跑命令。
8. **禁止 `git push`**：只 `git commit --only <自己的路径>`。

## 四、目录

```
src/
├── common/            # 基础层：util（IO/参数/GPU/邮件）+ factor_operator（因子筛选算子）
├── data/              # contract（契约/板块）/ store（路径与宽表）/ sources（按源一个目录）/ freshness
├── benchmark/         # 基准：官方指数（spx / hsi）+ runtime
├── timings/           # 单资产择时：s1~s7 + 因子库 + 三种策略实现
├── equity_candidates/ # 股票集合：板块池 / 快照池 / 抓数名单
├── equity_selection/  # 策略线：earnings_event（美股财报）/ index（指数择时）+ config 契约
├── validation/        # 回测引擎 / 划分 / WFO / 成本
├── inference/         # 线上推理四步
└── rendering/         # html + email（只吃纯数据）
```

## 五、常用命令

```bash
python scripts/fetch.py us-stock-list          # 美股清单（市值前 N → meta/us_pool_codes）
python scripts/fetch.py us-kline               # 美股日线（sina 主源 / 东财备源统一入口）
python scripts/fetch.py us-earnings            # 美股财报事件（日历 + 精确时刻）
python scripts/fetch.py us-shares              # 美股历史股本（SEC XBRL）
python scripts/fetch.py us-mv                  # 美股逐日总市值面板
python scripts/fetch.py hk-stock-list          # 港股清单
python scripts/fetch.py hk-kline               # 港股日线（富途，需 FutuOpenD）
python scripts/fetch.py hk-index --index-daily # 港股指数日线
python train.py  --config experiment/keep/<主题>/<实验>/train.yaml
python predict.py --strategy <策略名>
```

## 六、环境

- Python ≥ 3.12；`pip install -e .` 或 `uv sync`。
- 富途采集需本机 **FutuOpenD**（默认 `127.0.0.1:11111`，`.env` 配 `FUTU_OPEN_HOST` / `FUTU_OPEN_PORT`）。
- `.env` 不入库（`.gitignore` 已忽略）；数据落 `data/`，同样不入库。

## 七、已知局限（必须随结论一起说）

1. **回测交易日轴沿用 `data/meta/trade_cal.parquet`（A 股日历）**：`experiment/keep/` 里的历史读数都是在这个轴下产出的。换成美股/港股原生日历会改变交易日集合、使读数整体漂移，**属需单独立项的等价性论证**，不得顺手改。
2. **`spx` / `hsi` 指数在 A 股仓（`retail-ashare-quant`）另有一份只读副本**：A 股账户通过恒生 ETF / 纳指 ETF 参与海外市场，需要这些指数做基准与择时参照。两仓各存一份、互不引用路径。
3. **本仓不接 AxData**：它没有港美股个股行情与财务，本仓继续用 `futu` / `sina` / `sec` / `akshare`。
