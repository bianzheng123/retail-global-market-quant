# -*- coding: utf-8 -*-
"""common/error/errors：**全仓业务失败异常族**。

## 三条使用约定

① **可捕获**：继承 `Exception`（不是 `BaseException` / `SystemExit`），并行 worker、
   单步跑、报告渲染都能分型处理「配置写错 / 因子写错 / 数据契约写错」与「进程要退」。
② **边界收口**：CLI 顶层显式 `except QuantError` 转 `sys.exit(2)`，保住原退出码语义；
   中间层不吞——只 `raise` 对应的子类，不在中途 `except QuantError` 后继续跑。
③ **按族分型**：判断「哪一步失败」只看异常类型，不解析错误文本。
"""
from __future__ import annotations


class QuantError(Exception):
    """全仓业务失败基类：可被 `except Exception` 捕获，由 CLI 顶层统一转退出码。

    谁抛它
        三个子族的抛出方；本类只被 `except`，不直接被抛。

    明确不做什么
        不带重试/降级逻辑（策略不同：行情不可用见 `market.MarketDataUnavailable`），
        不承载人读修复指引（指引写在 message 里，由抛出方给）。
    """


class ConfigError(QuantError):
    """配置解析 / 阈值装载失败（`util/params.py`、`strategy_config` 等）。

    触发点
        YAML 缺字段、字段类型不对、阈值取了非法值、`train.yaml` 写了本该在根 `config/` 的阈值。
    谁接住
        `DataSplitter.split()` / 训练入口：直接失败并给重跑命令，不降级、不猜默认值。
    """


class FactorSpecError(QuantError):
    """因子声明 / 因子库 / 因子评价（含覆盖率闸门）校验失败。

    触发点
        声明与公式不双向齐全、`lookback` 与公式推导不一致、因子 id 不在词表、覆盖率低于闸门。
    谁接住
        `FactorLibrary` 的写入侧校验、`PanelStage`（建面板前置检查）。
    """


class DataContractError(QuantError):
    """数据源归一为 tushare 契约失败（`data/contract/contract.py::Contract.normalize`）。

    触发点
        列名/单位不合契约（`ts_code` / `vol` 手 / `amount` 千元）、板块口径无法归一、日期不可解析。
    谁接住
        `Store.write` 的写入前校验；不允许把不合契约的数据落盘后再补救。
    """


__all__ = ["QuantError", "ConfigError", "FactorSpecError", "DataContractError"]
