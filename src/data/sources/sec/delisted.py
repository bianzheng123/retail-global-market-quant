# -*- coding: utf-8 -*-
"""美股**退市股缺口**调查 → `log/reports/us_delisted_gap.json`（不是数据集，是披露件）。

📌 文档同步点: docs/01_运维/数据_采集手册_数据源.md @ DOC-ANCHOR:data/sources/sec/delisted.py
📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md（不落数据集：只产披露件 `log/reports/us_delisted_gap.json`）

## 为什么没有 `us_delisted` 数据集

美股逐日市值池的**最后一个未消除偏差**是存活偏差：候选宇宙只有「今天还在交易」的票，
历史 top600 因此只在幸存者里选。理想解是「退市股清单 + 退市前行情」，但免费源实测全部不可得：

| 源 | 实测结论（2026-11-12） |
|---|---|
| 富途 `get_stock_basicinfo` | **只返回在市标的**；由它派生的 `meta/security_status/us`（1500 条）`delist_date` 唯一值 1 个（全空） |
| tushare `us_basic` | 无美股清单权限（或退市日几乎全空） |
| SEC EDGAR | 只给「当前 ticker ↔ CIK」，**不给退役 ticker**；`companyfacts.zip` 能枚举已停止提交的 CIK，但**其中大量是从未上市的私营注册人/基金**，无法区分「退市」与「从未上市」，更不能取价 |

既然拿不到，**就不编造数据集、也不编造退市只数**：本模块只产出一份可审计的证据件，
写清「试过什么、哪些数是真的、剩下多大的洞、怎么才能补上」，供实验报告与台账引用。

## 本模块只报两类**可核实**的数

1. `sec_ticker_cik`：SEC `company_tickers.json` 里有多少个 ticker（= 今天还在向 SEC 报送的）；
2. `stock_list_with_cik` / `stock_list_no_cik`：`meta/us_stock_list` 的 6494 只里有多少只能映射到 CIK
   —— 映射不到的这批票**抓不到任何 SEC 股本**，只能走 `us_mv` 的 `derived` 兜底（那是另一项已披露偏差）。

⚠️ **不要**用「`companyfacts.zip` 的 CIK 数 − 有 ticker 的 CIK 数」当退市只数：实测 20571 vs 7000，
差额 66% 里绝大部分是从未上市的私营注册人，这个数**没有任何解释力**。

## 用法

    python scripts/fetch.py us-delisted          # 只读两个 JSON 清单，秒级
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util.io import load_json, save_json  # noqa: E402
from data.sources.fetch_contract import FetchResult  # noqa: E402
from data.sources.sec.shares import ticker_cik_map  # noqa: E402
from data.store import paths as config  # noqa: E402

#: 缺口报告落盘（运行产物 → `log/reports/`，不是数据集）
GAP_REPORT = os.path.join(config.LOG_REPORTS, "us_delisted_gap.json")


def survey(*, dry_run: bool = False) -> FetchResult:
    """记录「退市股不可得」的证据与可核实的映射率，落缺口报告。"""
    tk = ticker_cik_map()
    listing_item = load_json(config.US_STOCK_LIST, None) or {}
    codes: List[str] = [str(code_text) for code_text in (listing_item.get("ts_code") or [])]
    mapped = [code_text for code_text in codes if code_text.upper() in tk or code_text.replace(".", "-").upper() in tk]
    no_cik = [code_text for code_text in codes if code_text not in set(mapped)]

    report: Dict[str, object] = {
        "generated_from": {"tickers": "SEC company_tickers.json",
                           "stock_list": config.US_STOCK_LIST,
                           "facts_zip": config.SEC_FACTS_ZIP},
        "sec_ticker_cik": len(tk),
        "stock_list_codes": len(codes),
        "stock_list_with_cik": len(mapped),
        "stock_list_no_cik": len(no_cik),
        "stock_list_no_cik_sample": no_cik[:20],
        "delisted_dataset": None,
        "delisted_available": False,
        "price_available": False,
        "why_unavailable": "退市票没有当前 ticker → 无法向 futu/新浪发起历史 K 线请求；"
                           "免费源不提供「退役 ticker → 代码/退市日」映射",
        "impact": "历史 top600 的成员只在「今天还在交易」的票里选（存活偏差保留）；"
                  "方向已知＝历史成员偏向幸存者、回测收益偏高，**幅度无法从现有数据量化**",
        "tried_sources": {
            "futu.get_stock_basicinfo": "只返回在市标的；meta/security_status/us 的 delist_date 全空（1500 条实测）",
            "tushare.us_basic": "无权限 / 退市日几乎全空",
            "sec.companyfacts": "可枚举已停止提交的 CIK，但混入大量非上市私营注册人 → 不能当退市只数",
            "sec.company_tickers": "只含当前在市 ticker",
        },
        "how_to_close": "接一个带「退市日期 + 退市前日线」的数据源（如 CRSP / Sharadar / 交易所官方退市名单），"
                        "届时把退市票并入 universe 并重跑 us-mv，存活偏差即可消除",
        "downstream": "meta/us_mv_panel 的 known_bias.survivorship；docs/01_运维/数据_数据集清单_目录级.md 的 us_mv_panel 条目",
    }
    print(f"[us-delisted] SEC 当前 ticker {len(tk)}；清单 {len(codes)} 只中可映射 CIK {len(mapped)} 只"
          f"（无映射 {len(no_cik)} 只 → 只能 derived 兜底）；退市清单不可得，存活偏差保留", flush=True)
    if dry_run:
        return FetchResult.done("log/us_delisted_gap", detail={"dry_run": True, **report})
    save_json(report, GAP_REPORT)
    print(f"[us-delisted] 已落盘 {GAP_REPORT}", flush=True)
    return FetchResult.done("log/us_delisted_gap",
                            detail={"path": GAP_REPORT, "no_cik": len(no_cik)})


__all__ = ["GAP_REPORT", "survey"]
