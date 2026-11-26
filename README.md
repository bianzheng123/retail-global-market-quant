# retail-global-market-quant

港美股量化仓库：数据采集、选股与择时策略、回测与线上推理。本轮从 `retail-ashare-quant` 拆出，只服务 **美股（us）与港股（hk）**。

## 与 retail-ashare-quant 的关系

共享层（`src/common`、`src/data/contract`、`src/data/store`、`src/validation`、`src/timings`、`src/benchmark`、`src/rendering`）是**同名复制产物**，不是跨仓引用，也不是 submodule。两仓独立演化，同名文件可能分叉；跨仓修改需两边同时提交。

## 市场与板块

| 市场 | 板块 | 说明 |
|---|---|---|
| us | `us_all` | 美股全市场（不按交易所切分） |
| hk | `hk_main` / `hk_gem` | 港股主板 / GEM（`.HK` + 代码前缀 `08`） |

## 数据源

| 源 | 用途 |
|---|---|
| 富途 OpenD（`futu-api`） | 港美股日线、清单、美股财报事件 |
| 新浪 | 美股日线主源、美股指数 |
| SEC EDGAR | 美股历史股本、退市清单 |
| 东财（akshare） | 港股指数日线 / 估值、美股日线备源 |

数据落 `data/`（不入库），口径与 A 股仓一致：`ts_code` / `vol` / `amount`，**美股例外：vol=股、amount=美元**。

## 常用命令

```bash
python scripts/fetch.py us-stock-list      # 美股清单
python scripts/fetch.py us-kline           # 美股日线（sina 主 / 东财备）
python scripts/fetch.py us-earnings        # 美股财报事件
python scripts/fetch.py hk-stock-list      # 港股清单
python scripts/fetch.py hk-kline           # 港股日线（富途）
python train.py  --config experiment/keep/<主题>/<实验>/train.yaml
python predict.py --strategy <策略名>
```

## 注意

- 富途采集需本机运行 FutuOpenD（默认 `127.0.0.1:11111`）。
- 禁止 `git push`；提交只用 `git commit --only <自己的路径>`。

## 已知局限

- **回测交易日轴沿用 `data/meta/trade_cal.parquet`（A 股日历）**：港美股历史读数（`experiment/keep/` 里的报告）都是在这个轴下产出的，换成原生日历会改变交易日集合、使读数漂移。`trade_cal.parquet` 属日历口径、不是 A 股行情数据，本仓保留一份。
- `spx` / `hsi` 指数在 **A 股仓另有一份只读副本**（用于 A 股账户通过恒生 ETF / 纳指 ETF 做参照与择时）；两仓各存一份，互不引用。
