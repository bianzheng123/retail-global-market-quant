# -*- coding: utf-8 -*-
"""common/error/market：**行情不可用异常族**。

两个语义同源的旧类合并成一个族：
`earnings_event/daily_data.py::NoMarketData`（整池无行情）与
`earnings_event/strategy.py::DataUnavailable`（该市场行情不可用）——
二者都是「今天没有可靠的本地行情」。

## 为什么归到数据获取阶段

抛出点都在**数据获取阶段**（批量装载 / 线上数据前置检查），都不在策略逻辑里；
而行情装配是三条选股线 + 择时共用的能力，所以族落在 `common/`（谁都能抛、谁都能接），
不进任何一条策略包的私有命名空间。

## 与通用族的关系

`MarketDataUnavailable` 继承 `QuantError`（`errors.py`），因此：

- CLI 顶层那条 `except QuantError` 仍然兜得住；
- 编排层只需要一次 `isinstance(exc, MarketDataUnavailable)` 就能判定「今天没有可靠数据」，
  不必再按**模块级属性名**去嗅探策略模块里有没有定义 `DataUnavailable`。

## 语义边界

「行情不可用」≠「策略坏了」：本次**不出信号 / 跳过本次 / 降级**，
**不重试、不补旧数据、不发基于旧数据的建议**。是否告警由接住方决定，异常本身不带重试策略。
"""
from __future__ import annotations

from common.error.errors import QuantError


class MarketDataUnavailable(QuantError):
    """本地行情不可用：本次不出信号、不重试、不发旧数据。

    职责
    ----
    ① 作族基类：只表达「今天没有可靠行情」这一层语义，具体粒度由子类给
    ② 给编排层一个稳定判定点：`isinstance(exc, MarketDataUnavailable)`

    谁抛它
        子类（本类不直接被抛）；接住方：`Inference` 编排层（降级该条）、
        日更链路（跳过本次发送并返回非零码，由人看日志）。

    明确不做什么
        不区分「数据源挂了」与「今天本来就没数据」——两者对下游一样：没有可信行情；
        不携带修复命令（修复指引写在 message 里，由抛出方给）。
    """


class PoolEmptyNoQuotes(MarketDataUnavailable):
    """整池都拿不到行情（前复权与不复权两边都缺）→ 上游跳过本次。

    触发点
        数据获取阶段批量装载后的判定：逐票「前复权优先、不复权兜底」都失败时，
        若**可用票数为 0** 就抛本异常（部分缺票只记告警、不抛）。

    谁接住
        日更链路：捕获后打印「本次跳过（不发出基于旧数据的建议）」并返回非零码，
        再翻译成 `MarketFeedNotReady` 交给线上编排层。
    """


class MarketFeedNotReady(MarketDataUnavailable):
    """该市场本地行情不可用（未抓数 / 抓了但没就绪）→ 上游降级该条。

    触发点
        线上推理的数据前置检查：本地没有该市场可用行情（等价于日更链路返回「整池无行情」）。

    谁接住
        `Inference` 编排层：该条记 `stale` / `failed` 并保留原因，不影响同批其它策略。

    明确不做什么
        不触发抓数（抓数是独立的一步）、不重试（重试由运维按修复指引手工做）。
    """


class PoolInputsNotReady(MarketDataUnavailable):
    """池解析所需的**门槛指标没覆盖到目标日**（数据未到，≠「当日无合格成员」）。

    触发点
        线上推理解池（`multifactor/predict/predict.py::run_live`）：当日池成员为空时，
        先读门槛宽表的磁盘版本戳（`wide_meta.field_stamp`），若 `last_day < 信号日`
        就抛本异常——**不许**把「数据还没落盘」说成「按冻结口径当日无合格成员」。

    谁接住
        根 `predict.py`：识别 `kind == "data_not_ready"` 后等 `retry.wait_seconds` 秒
        重新抓数 + 重算一次（用户 2026-11-24 口径：「没有就当场抓」），仍失败才按 failed 处理。

    为什么单独一个子类
        与 `MarketFeedNotReady`（整市场行情不可用）不同：这里是「某张门槛表的某一天缺」，
        可当场重抓修复；带 `kind` 是让编排层一次 `isinstance` + 一个属性就能分流。
    """

    kind = "data_not_ready"


__all__ = ["MarketDataUnavailable", "PoolEmptyNoQuotes", "MarketFeedNotReady",
           "PoolInputsNotReady"]
