#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/02_开发infra/模块_执行总览与选股链路.md（第 1 节「入口总账」）

工作区根目录**策略回测唯一入口**：读一份策略配置，把该策略的回测一次跑完。

    python train.py --config experiment/keep/weekly5_小市值低流动性_双层保险/train.yaml
    python train.py --config experiment/keep/美股财报驱动趋势策略/train.yaml

## 分派：按**配置的顶层结构**判定，不看文件名（文件名可以改）

| 判据（`strategy_equity_selection.method`） | 策略线 | 实际调用 |
|---|---|---|
| `earnings_trend` | 财报事件时机 | `equity_selection.earnings_event.event_run.run_strategy_config` |
| `multifactor` | 多因子选股（选股 + 内部股票权重） | `equity_selection.multifactor.stages.load_inputs` / `run_stages` |
| `index` | 大盘 / 单指数买入持有 + 择时 | `equity_selection.index.study.run_index_config` |
| 其它（含缺 `method`） | — | 报错并指出「认不出的顶层块」 |

**判据只看 `method`（2026-11-11 起）**：不再嗅探「有哪些键」——三条线的配置块结构已经同构，
靠结构猜会误判。

**为什么分派放在这里**：`src/` 不许有命令行入口，也不许有「入口壳函数」（smoke 第 16/17 项）；
而两条策略线互不引用（红线 3），所以只有**根入口层**能同时看见它们。策略线内部仍然互不 import。

## 财报事件线：档位数自动选路径

`strategy_timings.items` 里**启用一档** → 单跑（`equity_selection.earnings_event.event_run.backtest`）；
**启用多档（网格）** → 自动走滚动样本外选参（`equity_selection.earnings_event.wfo.run_timing_wfo`），
不再要求用户换脚本。归因（逐笔止损归因）由回测内部自动产出，见 `equity_selection.earnings_event.attribution`。

## 只有 `--config` 一个参数

- 结果目录 / 报告目录由配置决定（`out` 字段；财报线缺省 `<配置目录>/result` 与 `doc/`）；
- 参数扫描写进配置（`strategy_timings.items` 多档 = 网格；多因子见手册 §1.5.4 网格配方）；
- 单步执行 → `test/stages.py`；数据维护 → `python scripts/fetch.py build`。

## 其它入口（都不在本文件；一个入口只做一件事）

    python predict.py [--strategy <名>]                     # 线上每日推理
    python scripts/fetch.py build --config <配置>            # 数据/池/面板构建（按策略区间）
    python test/stages.py <yaml> [s3]                      # 流水线单步（s1~s8）
    python test/report.py <yaml>                           # 只重出 HTML 报告（不碰 predict.yaml）

## 结果摘要（2026-11-12 统一）

三条线都返回 `equity_selection.io.summary.RunSummary`（= `<实验>/result/metrics.json`，
`schema=equity_selection.run/1`），本脚本用**同一个** `_print_run_summary()` 打印
（年化 / MDD / 夏普 / 卡玛 / 超额 / 训练段 vs 测试段 / 样本外 / 报告路径）。以前三套打印已删除。

业务逻辑全在 `src/`：多因子在 `src/equity_selection/multifactor/stages.py`，财报事件在
`src/equity_selection/earnings_event/event_run.py`，大盘在 `src/equity_selection/index/study.py`。
本脚本只做「读配置 → 认类型 → 转调 → 打印摘要」。
"""
import argparse
import os
import sys

_WS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_WS, "src")
# 让 `src/` 优先：入口脚本所在的根目录不该被当成 import 根。
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _WS]
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.stages import load_inputs, run_stages  # noqa: E402
from common.error.errors import QuantError  # noqa: E402
from common.util.io import load_yaml  # noqa: E402

#: 配置的 `strategy_equity_selection.method` → 策略线（判据真身；改字段必须同步这里与文档）
KIND_MULTIFACTOR = "multifactor"
KIND_EARNINGS = "earnings"
KIND_INDEX = "index"

#: 配置里的 `method` → 内部策略线标识（两个名字不同：earnings_trend → earnings）
_METHOD_KIND = {"multifactor": KIND_MULTIFACTOR, "earnings_trend": KIND_EARNINGS,
                "index": KIND_INDEX}


def resolve_config(path: str) -> str:
    """相对路径一律相对**工作区根**解析（保证从任意 cwd 运行都一致）。"""
    return path if os.path.isabs(path) else os.path.join(_WS, path)


def detect_kind(doc: dict) -> str:
    """按 `strategy_equity_selection.method` 判定策略线（空串 = 认不出）。

    **只看 method**，不嗅探「有哪些键」：`earnings_trend` / `multifactor` / `index`
    三选一（字段边界真身 `common/util/strategy_method.py`）。
    """
    if not isinstance(doc, dict):
        return ""
    block = doc.get("strategy_equity_selection")
    if not isinstance(block, dict):
        return ""
    method = str(block.get("method") or "").strip()
    return _METHOD_KIND.get(method, "")


def _preflight(cfg: str, kind: str) -> None:
    """**开跑前的分派校验**：用 `TrainSpec` 真的造一次对象（`resolve_manager` / `resolve_strategy`）。

    为什么放在这里：一份 `train.yaml` 跑一次是几十分钟到几小时，配置里 `method` 写错、
    `para` 块对该线不合法，现在能在**第 0 步**就炸出来，而不是跑到一半。
    只造对象、不拟合、不读行情（成本可忽略）。
    """
    from equity_selection.config.train_loader import load_train_spec

    spec = load_train_spec(cfg)
    if kind == KIND_INDEX:
        key = getattr(getattr(spec.strategy_equity_selection, "para", None), "index", None)
        spec.resolve_strategy("stock_selection", {"key": getattr(key, "key", None) or "hs300"})
        return
    spec.resolve_manager("stock_selection")


def _fmt_pct(x, digits=2):
    """小数 → 百分比串（`None` → 「—」，不把缺失当 0）。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return "—"
    return f"{x * 100:.{digits}f}%"


def _fmt_num(x, digits=2):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return "—"
    return f"{x:.{digits}f}"


def _print_run_summary(run) -> None:
    """**统一的运行摘要**（三条策略线同一种格式；只读摘要，不做任何计算）。

    `run` 是 `equity_selection.io.summary.RunSummary`（`result/metrics.json` 的那份内容）。
    为兼容 CLI 用例里被 monkeypatch 的桩（返回 dict），非 RunSummary 时降级为「能打什么打什么」，
    绝不因此让入口失败。
    """
    from validation.summary import RunSummary

    print("\n=========== 运行摘要 ===========", flush=True)
    if not isinstance(run, RunSummary):
        print(f"（调用方返回 {type(run).__name__}，不是 RunSummary；跳过统一摘要）", flush=True)
        if isinstance(run, dict) and run.get("report_html"):
            print(f"报告 {run['report_html']}", flush=True)
        return

    rng = run.data_range or ["", ""]
    print(f"{run.method} · {run.name}", flush=True)
    print(f"区间 {rng[0]}~{rng[-1]}  成本 {run.cost or '—'}", flush=True)

    m = run.metrics or {}
    # 三种绩效形状统一到「一行年化/MDD/夏普」：
    #   ① 单跑（财报 / 多因子定稿行）：`metrics.annual_return`
    #   ② 大盘 WFO：`metrics.wfo.timings`
    #   ③ 财报 WFO：`metrics.best`（扁平键 `oos_annual` / `oos_mdd` / `oos_sharpe`）
    head, tag = m, ""
    wfo = m.get("wfo") or {}
    if not isinstance(m.get("annual_return"), (int, float)) and wfo.get("timings"):
        head, tag = wfo["timings"], "样本外 "
    elif not isinstance(m.get("annual_return"), (int, float)) and isinstance(m.get("best"), dict):
        b = m["best"]
        head = {"annual_return": b.get("oos_annual") or b.get("annual_return"),
                "max_drawdown": b.get("oos_mdd") or b.get("max_drawdown"),
                "sharpe": b.get("oos_sharpe") or b.get("sharpe"),
                "total_return": b.get("oos_total_return")}
        tag = "样本外 "
    excess = head.get("excess") if isinstance(head.get("excess"), dict) else {}
    exc = (excess.get("annual_return") if excess
           else head.get("test_excess") or head.get("excess"))
    print(f"{tag}年化 {_fmt_pct(head.get('annual_return'))}  "
          f"总收益 {_fmt_pct(head.get('total_return'))}  "
          f"MDD {_fmt_pct(head.get('max_drawdown'))}  "
          f"夏普 {_fmt_num(head.get('sharpe'))}  卡玛 {_fmt_num(head.get('calmar'))}"
          f"  超额 {_fmt_pct(exc)}", flush=True)

    trade = m.get("trade") or {}
    if trade:
        print(f"已平仓 {trade.get('n_round_trips')} 笔  未平仓 {trade.get('n_open')}  "
              f"胜率 {_fmt_pct(trade.get('win_rate'), 1)}  赔率 {_fmt_num(trade.get('payoff_ratio'))}  "
              f"盈亏比 {_fmt_num(trade.get('profit_factor'))}", flush=True)
    # 多因子：训练段是判定依据，测试段是样本外展示（分开打，避免混读）
    if "train_annual_return" in m or "test_annual_return" in m:
        print(f"训练段 年化 {_fmt_pct(m.get('train_annual_return'))}"
              f" / MDD {_fmt_pct(m.get('train_max_drawdown'))}"
              f" / 超额 {_fmt_pct(m.get('train_excess'))}"
              f"    测试段 年化 {_fmt_pct(m.get('test_annual_return'))}"
              f" / MDD {_fmt_pct(m.get('test_max_drawdown'))}"
              f" / 超额 {_fmt_pct(m.get('test_excess'))}", flush=True)
    # 指数线 / 财报 WFO：结论只认样本外
    if wfo:
        t_ = wfo.get("timings") or {}
        b_ = wfo.get("buy_hold") or {}
        print(f"样本外 {wfo.get('n_folds')} 折：择时年化 {_fmt_pct(t_.get('annual_return'))}"
              f"（MDD {_fmt_pct(t_.get('max_drawdown'))}）"
              f" vs 买入持有 {_fmt_pct(b_.get('annual_return'))}"
              f"（MDD {_fmt_pct(b_.get('max_drawdown'))}）", flush=True)

    attr = m.get("attribution") or {}
    if attr.get("trades"):
        print(f"止损归因 {attr['trades']} 笔 ｜ 止损距离中位 {attr.get('stop_distance_median')}"
              f" ｜ 反复止损 {attr.get('repeat_codes')} 只  → result/trade_attribution.csv",
              flush=True)
    if m.get("attribution_error"):
        print(f"⚠️ 归因失败（不影响回测结论）：{m['attribution_error']}", flush=True)
    if run.report_html:
        print(f"报告 {run.report_html}", flush=True)
    print(f"摘要 {run.result_dir}/metrics.json", flush=True)


def _run_earnings(cfg: str) -> int:
    """财报事件线：单跑 / 多档 WFO 由库内按档位数自动选（见 `run_strategy_config`）。"""
    from equity_selection.earnings_event.event_run import run_strategy_config

    _print_run_summary(run_strategy_config(config=cfg))
    return 0


def _run_multifactor(cfg: str) -> int:
    """多因子线：全链路 ①~⑦（建池 → 面板 → 筛选 → 合成 → 回测 → 定稿 + 报告）。

    编排在 `equity_selection.multifactor.stages.run_stages`（入口只转调）：
    单组配置走五个 Stage + ⑥⑦，网格配置走原编排；两条路径调的是同一批步骤函数，
    落盘产物与数字逐位一致。
    """
    _print_run_summary(run_stages(load_inputs(cfg)))
    return 0


def _run_index(cfg: str) -> int:
    """大盘方法：指数买入持有 + 择时研究（1 档单跑 / 多档滚动样本外选档）。"""
    from equity_selection.index.study import run_index_config

    _print_run_summary(run_index_config(cfg))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="train.py",
        description="策略回测唯一入口：按配置结构分派（多因子 train.yaml / 财报事件 train.yaml）",
        epilog="线上推理用 predict.py；数据构建用 scripts/fetch.py build；"
               "单步执行用 test/stages.py。")
    ap.add_argument("--config", required=True, metavar="CONFIG_YAML",
                    help="策略配置路径（多因子 train.yaml / 财报事件 train.yaml；"
                         "相对路径按工作区根解析）")

    args = ap.parse_args(argv)
    cfg = resolve_config(args.config)

    try:
        doc = load_yaml(cfg)
        kind = detect_kind(doc)
        if kind:
            _preflight(cfg, kind)
        if kind == KIND_EARNINGS:
            return _run_earnings(cfg)
        if kind == KIND_MULTIFACTOR:
            return _run_multifactor(cfg)
        if kind == KIND_INDEX:
            return _run_index(cfg)
        raise SystemExit(
            f"[train] 认不出配置种类：{args.config}"
            f"（顶层块 = {sorted(doc) if isinstance(doc, dict) else type(doc).__name__}）")
    except QuantError as e:
        # 声明 / 配置 / 数据契约等业务失败：转成干净退出码 2，不打 traceback
        print(f"[train] 失败：{e}", file=sys.stderr)
        return 2
    except SystemExit as e:
        # 库内的快速失败（口径不符 / 配置不合法）：保留原退出码，文案原样输出
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
