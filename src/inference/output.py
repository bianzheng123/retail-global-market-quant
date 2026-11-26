# -*- coding: utf-8 -*-
"""inference.output：**统一推理产物的落盘**（机读 JSON + 人读 HTML 路径约定）。

## 落盘位置（**每类产物各写各的文件**）

| 产物 | 路径 | 谁读 |
|---|---|---|
| 逐策略信号 | `predict/<策略>/result/signal_<asof>.json` | 程序 / 事后复核（按日期归档，不覆盖） |
| 汇总（机读） | `log/inference/<market>/<run_date>/signals.json` | 程序（一次拿全市场全策略） |
| 人读页面（每策略一份） | `predict/<策略>/result/daily_signal_<run_date>.html` | 人（浏览器打开，按日归档） |
| 运行日志 | `log/inference/<market>/<run_date>/run.log` | 人 / 排障 |
| 策略额外产物 | `predict/<策略>/result/<key>.json` | 该策略声明的 `artifacts`（如多因子 `live_holdings.json`） |
| **邮件正文** | `predict/<策略>/result/mail_<run_date>.txt` | 人（邮件之外想回看「今天到底发了什么」时直接开文件；无策略归属时落 `log/inference/<market>/<run_date>/mail_<run_date>.txt`） |

**2026-11-13 起 HTML 不再写 `log/inference/`**（用户口径「每天推理生成的 html 放到策略 result
目录」）：与邮件「一封一策略」对齐，**每策略各一份单策略页**，文件名带 `run_date` 便于回看；
`log/` 目录只留 `signals.json`（机读）与 `run.log`（排障），避免两处口径不一致。

**为什么汇总目录要带 `<market>` 段（2026-11-10）**：CN 与 US 是两次独立 invocation
（`quant-inference-cn.timer` 18:30 / `quant-inference-us.timer` 07:00），但两者 `run_date`
相同（美股那轮按北京时间的运行日算）。不区分市场时，后跑的那轮会把先跑那轮的
`signals.json` / `run.log` **整目录覆盖**——2026-11-10 实测 05:00 的美股那轮把 01:20 A 股
那轮的汇总冲掉。`<market>` 取 `report.markets` 排序后 `+` 连接（单市场 = `cn` / `us`，
多市场 = `cn+us`，无市场 = `all`），因此同一市场重复运行仍是幂等覆盖，跨市场互不干扰。

**策略额外产物（`artifacts`）**：每条策略可在 `WeightResult.artifacts` 里声明
`{文件名: JSON 内容}`，本模块通用写到 `<result_dir>/result/<文件名>.json`。
典型例子是多因子线的 `live_holdings`（`run_live()` 的原始返回，`holdings[*].weight` =
持仓内相对权重、和 = 1），它与契约的 `position`（占总资产）**不同源**，所以必须分开两个文件。
只对 `ok`/`stale` 写；`failed` 不写——否则旧消费方会把空文件误读成「今天空仓」。

`log/` 已被 `.gitignore` 忽略，不产生 `data/` 资产；`predict/*/result/` 同样忽略。
同一市场同一 `run_date` 重复运行 = 原子覆盖（幂等），不会累积多份。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from data.store import paths as data_config
from common.util.io import save_json

from .contract import STATUS_FAILED, STATUS_OK
from .orchestrator import RunReport

#: 汇总产物根（`<工作区>/log/inference`）
LOG_SUBDIR = "inference"
SUMMARY_JSON = "signals.json"
#: 单策略人读页面文件名（按运行日归档，落在该策略 `result/` 下）
HTML_NAME_FMT = "daily_signal_{run_date}.html"
#: 单策略邮件正文（纯文本，与真正发出去的那封逐字一致；按运行日归档）
MAIL_TXT_FMT = "mail_{run_date}.txt"
RUN_LOG = "run.log"
#: 策略额外产物目录（相对 `result_dir`）
ARTIFACT_SUBDIR = "result"


def signal_path(output_dir: str, asof: str, run_date: str) -> str:
    """逐策略信号文件路径（`asof` 缺失时退回运行日，避免写出 `signal_.json`）。"""
    return os.path.join(output_dir, ARTIFACT_SUBDIR, f"signal_{asof or run_date}.json")


def html_path(output_dir: str, run_date: str) -> str:
    """单策略人读页面路径：`<策略目录>/result/daily_signal_<run_date>.html`。"""
    return os.path.join(output_dir, ARTIFACT_SUBDIR,
                        HTML_NAME_FMT.format(run_date=str(run_date or "unknown")))


def mail_path(output_dir: str, run_date: str) -> str:
    """单策略邮件正文路径：`<策略目录>/result/mail_<run_date>.txt`。"""
    return os.path.join(output_dir, ARTIFACT_SUBDIR,
                        MAIL_TXT_FMT.format(run_date=str(run_date or "unknown")))


def write_strategy_signals(report: RunReport) -> List[str]:
    """逐策略落盘；返回写入路径（**失败/过期策略也写**——它们的状态本身就是结论）。"""
    written: List[str] = []
    for sig in report.signals:
        out_dir = report.output_dirs.get(sig.strategy)
        if not out_dir:
            continue
        path = signal_path(out_dir, sig.asof, report.run_date)
        save_json(sig.to_dict(), path)
        written.append(path)
    return written


def market_key(report: RunReport) -> str:
    """汇总目录的市场段：单市场 = `cn` / `us`，多市场 = `cn+us`（排序后连接），无市场 = `all`。

    用途见模块 docstring：CN / US 两轮定时任务 `run_date` 相同，不带市场段会互相覆盖。
    """
    markets = sorted({str(market_name).strip().lower() for market_name in (report.markets or []) if str(market_name).strip()})
    return "+".join(markets) if markets else "all"


def summary_dir(report: RunReport, log_root: Optional[str] = None) -> str:
    """汇总目录（`log/inference/<market>/<run_date>`，市场段见 `market_key`）。"""
    base = log_root or os.path.join(data_config.LOG, LOG_SUBDIR)
    return os.path.join(base, market_key(report), report.run_date)


def write_summary_json(report: RunReport, log_root: Optional[str] = None) -> str:
    path = os.path.join(summary_dir(report, log_root), SUMMARY_JSON)
    save_json(report.to_dict(), path)
    return path


def write_run_log(report: RunReport, lines: List[str], *, log_root: Optional[str] = None) -> str:
    """写运行日志（纯文本，整文件覆盖；内容是 CLI 打印过的同一批行）。"""
    path = os.path.join(summary_dir(report, log_root), RUN_LOG)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file_handle:
        file_handle.write("\n".join(lines) + "\n")
    return path


def write_artifacts(report: RunReport) -> List[str]:
    """把每条策略声明的 `sig.artifacts` 通用写到 `<result_dir>/result/<key>.json`。

    只写 `ok` 且 `artifacts` 非空的信号：
      · `failed` 不写——否则会把上一期产物覆盖成空文件，旧消费方误读为「今天空仓」；
      · 没有额外产物的策略线（`artifacts` 为空）自然跳过，本模块不需要认识策略类型。
    格式与历史 `predict.py` 逐字段一致（`ensure_ascii=False, indent=2`），并保留原子写。
    """
    written: List[str] = []
    for sig in report.signals:
        if sig.status != STATUS_OK or not sig.artifacts:
            continue
        out_dir = report.output_dirs.get(sig.strategy)
        if not out_dir:
            continue
        for key, payload in (sig.artifacts or {}).items():
            name = str(key or "").strip()
            if not name:
                continue
            # `.html` = 策略自渲染的人读页（原样按文本落盘）；其余一律当 JSON。
            # 本模块只认扩展名、不认识内容——「打板清单长什么样」留在策略包里。
            as_html = name.endswith(".html")
            if not as_html and not name.endswith(".json"):
                name += ".json"
            path = os.path.join(out_dir, ARTIFACT_SUBDIR, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            temp_path = path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as file_handle:
                if as_html:
                    file_handle.write(str(payload))
                else:
                    json.dump(payload, file_handle, ensure_ascii=False, indent=2)
            os.replace(temp_path, path)
            written.append(path)
    return written


def write_mails(report: RunReport, mails: List[Dict[str, Any]], *,
                log_root: Optional[str] = None) -> List[str]:
    """把**即将发出**的邮件正文逐封落盘，返回写入路径（2026-11-13 用户要求）。

    为什么在发信之前写：发信是最容易失败的一步（SMTP 鉴权 / 网络），
    落盘失败才是真异常；先落盘保证「发没发出去，本地都有一份当天原文可以回看」。

    `mails` 来自 `report.render_mail_items(report)`（每项 `{strategy, subject, body}`，
    与本模块不 import 渲染层同一原则：只吃纯数据）。
    落点：有 `output_dirs[strategy]` → `predict/<策略>/result/mail_<run_date>.txt`；
    没有（本次没有任何策略）→ `log/inference/<market>/<run_date>/mail_<run_date>.txt`。
    同一运行日重复跑 = 原子覆盖（与 `signal_*.json` 同幂等口径），不累积多份。
    """
    written: List[str] = []
    name = MAIL_TXT_FMT.format(run_date=str(report.run_date or "unknown"))
    for market_name in mails or []:
        out_dir = report.output_dirs.get(str(market_name.get("strategy") or ""))
        path = (os.path.join(out_dir, ARTIFACT_SUBDIR, name) if out_dir
                else os.path.join(summary_dir(report, log_root), name))
        text = ("主题：%s\n生成：%s ｜ 运行日：%s\n\n%s\n"
                % (str(market_name.get("subject") or ""), report.generated_at, report.run_date,
                   str(market_name.get("body") or "").rstrip("\n")))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temp_path = path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as file_handle:
            file_handle.write(text)
        os.replace(temp_path, path)
        written.append(path)
    return written


def write_all(report: RunReport, *, log_root: Optional[str] = None,
              html_writer: Any=None) -> Dict[str, Any]:
    """一次性落盘：逐策略 JSON + 汇总 JSON + **每策略一份人读 HTML** + 策略产物。

    `html_writer(report, sig, path) -> str` 由 `report.py::write_signal_html` 注入
    （本模块不 import 渲染层，保持「落盘」与「渲染」两块互不依赖）。
    返回 `{"signals": [...], "summary": ..., "html": [...], "artifacts": [...],
    "dir": ..., "n_failed": ...}`；`html` 是**路径列表**（每策略一条）。
    """
    written = write_strategy_signals(report)
    summary = write_summary_json(report, log_root)
    html_paths: List[str] = []
    if html_writer is not None:
        for sig in report.signals:
            out_dir = report.output_dirs.get(sig.strategy)
            if not out_dir:
                continue
            path = html_path(out_dir, report.run_date)
            html_writer(report, sig, path)
            html_paths.append(path)
    return {
        "signals": written,
        "summary": summary,
        "html": html_paths,
        "artifacts": write_artifacts(report),
        "dir": summary_dir(report, log_root),
        "n_failed": sum(1 for section_text in report.signals if section_text.status == STATUS_FAILED),
    }


__all__ = [
    "LOG_SUBDIR", "SUMMARY_JSON", "HTML_NAME_FMT", "MAIL_TXT_FMT", "RUN_LOG", "ARTIFACT_SUBDIR",
    "signal_path", "html_path", "mail_path", "write_strategy_signals", "market_key",
    "summary_dir", "write_summary_json", "write_run_log", "write_artifacts", "write_mails",
    "write_all",
]
