# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/freshness/probe.py

data.freshness.probe：低频数据的**「源上到底有没有新数据」只读探测**（每个数据集 ≤2 次接口调用）。

## 为什么需要它（2026-11-10）

`data/freshness/lazy.py` 的到期判据是**时间**（`fundamental` 最小间隔 7 天兜底）——它解决的是
「没有新数据时天天重抓」的抖动，但没解决「**到底有没有新数据**」：

- 财务四表是**季报**，一年只有 4 个披露窗口；7 天兜底意味着一年里约 48 次跑，
  其中 44 次源上没有新报告期（实测：`[fundamental] 完成：更新 0 只 / 跳过 5093 只 … 耗时 0s`
  还算快，但只要有一批票字段不齐，就退化成 `进度 500/5916 … 耗时 794s`）；
- 两融 / 期货基差是**日频**，但节假日、数据源延迟发布时同样「今天没有」。

所以本模块给出**数据驱动**的判据：问源一句「你这里有比本地更新的东西吗」，没有就跳过。

## 三个探测（每个 ≤2 次调用）

| 步骤 | 探测方式 | 「有新数据」的判据 |
|---|---|---|
| `fundamental` | 取探针票近 N 年报表，比对**源上最新报告期** vs **本地最新报告期** | 源 > 本地 |
| `capital_flow` | `margin_detail(trade_date=期望日)` | 返回非空 |
| `futures` | `fut_daily(trade_date=期望日)` | 返回非空 |

**异常一律返回「可能有新数据」（放行）**：探测失败只会多抓一次，判错方向就会漏数。
探测成本必须远小于抓取成本——探针票固定一只、单次响应实测 0.1~0.5s（见
`research/keep/其他/参数依据档案.md` 的 `data/fetch.yaml::probe` 条目）。

## 与其它模块的边界

- 本模块**只读**：不写盘、不更新水位（水位仍由 `data/freshness/lazy.py` 在抓取成功后写）；
- 「该不该抓」的最终裁决在 `data/freshness/lazy.py::due()`：时间闸门通过后**再**过本模块的探测闸门；
- 不判断「抓哪些票」——那是 `data/requirements.py` 与 `data/freshness/gaps.py` 的事。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Tuple

#: 探测参数的缺省值（真身 `config/data/fetch.yaml::probe`；正常路径不会用到兜底值）
_DEFAULT: Dict[str, Any] = {
    "enabled": 1,
    "probe_code": "600000.SH",       # 浦发银行：2000 年前上市、四表齐全、接口稳定
    "lookback_years": 2,             # 只取近 N 年报表比对「最新报告期」，不拉全历史
}


def load_config() -> Dict[str, Any]:
    """读 `config/data/fetch.yaml::probe`（缺失/损坏返回空字典）。"""
    try:
        from common.util import params as params_mod

        fetch_cfg = params_mod.load("data/fetch.yaml") or {}
    except Exception:                                   # noqa: BLE001
        return {}
    block = fetch_cfg.get("probe")
    return dict(block) if isinstance(block, dict) else {}


def cfg_of(cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """生效参数（配置 ⊕ 缺省）。"""
    out = dict(_DEFAULT)
    out.update({key_name: value for key_name, value in (cfg if cfg is not None else load_config()).items()
                if value is not None})
    return out


def enabled(cfg: Optional[Mapping[str, Any]] = None) -> bool:
    return bool(int(cfg_of(cfg).get("enabled", 1)))


# --------------------------------------------------------------------------- #
# 一、tushare 只读调用（探测**不重试**：失败就放行，重试只会拖慢链路）
# --------------------------------------------------------------------------- #
def _pro() -> Any:
    from data.sources.tushare.client import get_pro

    return get_pro()


def _call(api_name: str, **kwargs: Any) -> Any:
    """一次只读调用（限流器只走 1 次窗口，不 sleep；失败直接抛给调用方）。"""
    from data.sources.tushare.client import call_api
    from data.sources.tushare.source import RateLimiter
    from data.store import paths as data_config

    limiter = RateLimiter(data_config.CFG["rate_limit"], data_config.CFG["rate_window"])
    return call_api(_pro(), api_name, limiter, 1, 0.5, **kwargs)


# --------------------------------------------------------------------------- #
# 二、三个探测
# --------------------------------------------------------------------------- #
def _local_period(fin_dir: str, code: str) -> str:
    """本地该票财务文件的**最大报告期**（`end_date`）；没有文件/读不出返回空串。"""
    from common.util.io import load_json

    fp = os.path.join(fin_dir, "%s.parquet" % code)
    if not os.path.exists(fp):
        return ""
    try:
        rec = load_json(fp, None) or {}
    except Exception:                                   # noqa: BLE001
        return ""
    best = ""
    for table in ("income", "fina", "balance", "cashflow"):
        for row in (rec.get(table) or ()):
            day_text = str((row or {}).get("end_date") or "")
            if day_text > best:
                best = day_text
    return best


def probe_fundamental(expected: str = "", *, cfg: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """财务四表：**源上最新报告期 > 本地最新报告期** → 有新数据。

    `expected` 不参与判据（财务是季报，与交易日无关），保留参数是为了统一签名。
    """
    count = cfg_of(cfg)
    code = str(count.get("probe_code") or "600000.SH")
    years = max(1, int(count.get("lookback_years") or 2))
    from datetime import date

    today = date.today()
    start = "%04d0101" % (today.year - years)
    try:
        panel_df = _call("income", ts_code=code, start_date=start,
                   end_date=today.strftime("%Y%m%d"))
    except Exception as e:                              # noqa: BLE001  探测失败 → 放行
        return True, "探测失败（%s），按有新数据放行" % type(e).__name__

    src = ""
    if panel_df is not None and len(panel_df):
        col = "end_date" if "end_date" in panel_df.columns else None
        if col:
            try:
                src = max((str(value) for value in panel_df[col].tolist()), default="")
            except Exception:                           # noqa: BLE001
                src = ""

    from data.store import paths as data_config

    local = _local_period(data_config.FIN_DATA_DIR, code)
    if not src:
        return True, "源未返回报告期（探针票 %s），按有新数据放行" % code
    if src > local:
        return True, "源上最新报告期 %s > 本地 %s" % (src, local or "无")
    return False, "源上最新报告期 %s ≤ 本地 %s" % (src, local or "无")


def probe_capital_flow(expected: str = "", *, cfg: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """资金流：`margin_detail(期望日)` 返回非空 → 该日有新数据。"""
    if not expected:
        return True, "无期望日，按有新数据放行"
    try:
        panel_df = _call("margin_detail", trade_date=str(expected))
    except Exception as e:                              # noqa: BLE001
        return True, "探测失败（%s），按有新数据放行" % type(e).__name__
    n = 0 if panel_df is None else len(panel_df)
    if n:
        return True, "%s 两融 %d 行" % (expected, n)
    return False, "%s 源上无两融数据（未发布/非交易日）" % expected


def probe_futures(expected: str = "", *, cfg: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """期货基差：`fut_daily(期望日)` 返回非空 → 该日有新数据。"""
    if not expected:
        return True, "无期望日，按有新数据放行"
    try:
        panel_df = _call("fut_daily", trade_date=str(expected))
    except Exception as e:                              # noqa: BLE001
        return True, "探测失败（%s），按有新数据放行" % type(e).__name__
    n = 0 if panel_df is None else len(panel_df)
    if n:
        return True, "%s 期货 %d 行" % (expected, n)
    return False, "%s 源上无期货日线（未发布/非交易日）" % expected


#: 步骤名 → 探测函数（与 `data.freshness.lazy.STEP_CONFIG` 的键一致）
PROBES = {
    "fundamental": probe_fundamental,
    "capital_flow": probe_capital_flow,
    "futures": probe_futures,
}


def has_new(step: str, expected: str = "", *, cfg: Optional[Mapping[str, Any]] = None
            ) -> Tuple[bool, str]:
    """该懒步在**源上**是否可能有新数据：`(是否可能有, 原因短语)`。

    未登记的步骤 / 探测关闭 / 探测异常 → 一律 `(True, ...)`（**宁多抓，不漏数**）。
    """
    fn = PROBES.get(str(step))
    if fn is None:
        return True, "该步骤无探测实现，按有新数据放行"
    if not enabled(cfg):
        return True, "探测已关闭（data/fetch.yaml::probe.enabled=0）"
    try:
        return fn(expected, cfg=cfg)
    except Exception as e:                              # noqa: BLE001
        return True, "探测异常（%s: %s），按有新数据放行" % (type(e).__name__, e)


__all__ = [
    "PROBES",
    "cfg_of",
    "enabled",
    "has_new",
    "load_config",
    "probe_capital_flow",
    "probe_fundamental",
    "probe_futures",
]
