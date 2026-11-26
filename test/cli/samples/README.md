# `test/cli/samples/` — CLI 用例的最小可用输入

这些文件**不是实验、不是线上交付物**，只给 `test/cli/case_*.py` 当输入用。
每个文件都有一条用例断言「它能被真实 schema 解析」（见 `case_samples.py`），
schema 改了字段名而样例没跟上 → 那条用例会红，避免样例腐化成假文件。

| 文件 | 用途 | 被谁引用 | 可以改什么 |
|---|---|---|---|
| `train.yaml` | 最小 `train.yaml`（`load_train_spec()` 可解析，`out` 指到 `_out/result`） | `case_train.py`（`--config` 路径解析）、`case_report.py`、`case_macro_diagnostics.py`、`case_samples.py` | 块内字段按 `experiment/keep/train_template/equity_selection/` 收敛；**别把 `out` 指向真实实验目录** |
| `predict.yaml` | 最小策略契约（`registry.load()` 可读，含 `data_dependencies.pool.spec.boards`） | `case_predict.py`、`case_predict_ic.py`、`case_samples.py` | 因子清单 / 持仓数；**不要**把它拷进 `predict/`（线上策略只放真实交付物） |
| `earnings_train.yaml` | 财报事件时机的最小 `train.yaml`（`equity_selection/earnings_event/spec.load_spec()` 可解析，2026-11-11 起与多因子同构：`stock_candidates` + `strategy.stock_selection` + …） | `case_train.py`（财报分支）、`case_samples.py`、`test/data/test_requirements.py` | 五块（stock_candidates / strategy / backtest / validation / report）内的合法键；**选股逻辑在 `strategy.stock_selection`**（events / rank / confirm / cash），其中有 `events` 是「这是财报线」的判据；块内未知键会硬报错（顶层 `market` / `pool` / `screen` 与 `strategy.cash` 均已删除） |
| `result/.gitkeep` | 结果目录骨架 | `case_train.py`（`--result-dir` 样例） | — |
| `doc/.gitkeep` | 报告目录骨架 | `case_report.py`（`--doc-dir`） | — |
| `_out/.gitkeep` | `train.yaml` 的 `out` 落地位置 | `case_train.py` | — |

## 跑法

```bash
python -m pytest test/cli -q      # 只跑 CLI 用例（秒级、离线、不写 data/）
python test/run_all.py            # 全量：直跑自检脚本 + 本目录的 pytest 用例
```

## 约定

- 用例**不追求覆盖业务算法**（那些在 `test/<包>/test_*.py` 里），只钉「入口怎么解析、怎么派发、
  退出码是什么」；
- 任何用例都不许联网、不写 `data/`、不初始化 CUDA；
- **本目录只留输入，不留运行产物**：真跑样例（`python train.py --config test/cli/samples/train.yaml`）
  会写出 `config_snapshot/`（config 快照）、`result/`（结果表）、`doc/*.html`（报告）与 `_out/result/`，
  这些都已在 `.gitignore` 排除、`scripts/smoke.py` 第 23 项也会拦；**不要 `git add -f` 强行入库**
  （2026-11-13 清掉过一批：`config_snapshot/` 停放在 2026-11-11 前的旧 config 布局，
  `result/`+`doc/` 是某次真跑残留，全都没有用例读取，只会误导成「有用途的样例」）；
- 新增入口时：在 `conftest.py::ENTRIES` 注册、加一个 `case_<入口>.py`、
  并在 `case_readonly_smoke.py::HELP_MARKERS` 补 `--help` 标志串。
