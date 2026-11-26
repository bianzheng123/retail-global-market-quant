# -*- coding: utf-8 -*-
"""timings.s7_report.artifacts：择时研究链路的**产物命名与落盘助手**（唯一真身）。

**为什么不复用 `equity_selection/multifactor/config/artifacts.py`**：那张表绑定「阶段号 + 阶段内
步号」（`6_1_scan_grid.csv` 这种），是为「一份 train.yaml 跑七步、产物按阶段分目录」设计的。
择时研究是**平行的另一条链路**，没有 s1~s7 目录编号的产物契约；硬塞进去就得造一个假阶段，
反而把「一条链路一套阶段」的契约搞乱。所以本链路自持文件名表，直接落 `<out>/`（不分阶段目录）。

产物（全部落在配置的 `out` 目录）：

| 文件 | 内容 |
|---|---|
| `screen.csv` | **全样本因子筛选**（样本内参考）：逐实例 IC / RankIC / ICIR / 样本数 + **七步判定列**（`ic_pass / stability_pass / mono_pass / tradability_pass / corr_pass / incr_pass / confirm_pass` 与各自的统计量 `same_sign_ratio / mono_ratio / ar1 / turnover / vif / resid_ratio / confirm_ratio`）+ `passed_steps`（没过哪几步）+ `passed`（= 七步全过，最终入选） |
| `scan.csv` | 每个方案一行：净值指标 / 平均仓位 / 调仓天数占比 / 权重档 / sigmoid / 入选因子数 |
| `ic.csv` | 每个方案（合成信号）的 IC / RankIC / t_overlap / 滚动 IC 正比例 |
| `quantile.csv` | 每个方案的分位分组未来收益（单调性） |
| `screen_folds.csv` | 滚动样本外逐折的**训练窗筛选结果**（每折入选了谁、指标多少，七步判定列同 `screen.csv`） |
| `weights_folds.csv` | 滚动样本外逐折学到的**权重**（折 / 权重档 / 实例 / 权重） |
| `rules_folds.csv` | 滚动样本外逐折**学出的多档布尔规则**（折 / 档位 / 仓位 / 条件 / 触发事件 / 超额胜率 / 搜索规模 / status）；`signal: levels` 的准入依据 |
| `learned_levels.json` | 每折最终选中方案的档位快照（可直接粘回 `params.levels`，冻结闭环） |
| `wfo_folds.csv` | 滚动样本外逐折：训练窗选中的方案、训练段/测试段指标、同折买入持有 |
| `wfo_oos_nav.csv` | 样本外拼接净值（逐日，index=交易日） |
| `nav_<方案>.csv` | 各方案的全区间净值（画图/复核用） |
| `positions_<方案>.csv` | 各方案的全区间**逐日仓位**（`pos`）；`signal: three_stage` 另带 `state` 列（`anchor_above` / `anchor_mid` / `anchor_below` / `bottom_lock` / `top_lock`），供「这个空仓日被哪一层打的」逐日归因（2026-11-17） |
| `report.json` | 汇总（口径快照 + 筛选/权重摘要 + 文件清单），报告与排障都读它 |
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

#: 逻辑名 → 文件名（**改文件名只改这里**）
ARTIFACTS = {
    "screen": "screen.csv",
    "scan": "scan.csv",
    "ic": "ic.csv",
    "quantile": "quantile.csv",
    "screen_folds": "screen_folds.csv",
    "weights_folds": "weights_folds.csv",
    "rules_folds": "rules_folds.csv",
    "learned_levels": "learned_levels.json",
    "wfo_folds": "wfo_folds.csv",
    "wfo_oos_nav": "wfo_oos_nav.csv",
    "report": "report.json",
}

#: 方案 label 里不允许出现在文件名中的字符（`composite:3f` → `composite-3f`）
_BAD = re.compile(r"[^0-9A-Za-z_.\-\u4e00-\u9fff]+")


def safe_key(label: str) -> str:
    """变体 label → 文件名安全片段（中文保留，`:` / `/` / 空格 等换成 `-`）。"""
    slug_text = _BAD.sub("-", str(label)).strip("-")
    return slug_text or "timings"


def nav_name(label: str) -> str:
    """方案净值文件名 `nav_<方案>.csv`。"""
    return f"nav_{safe_key(label)}.csv"


def positions_name(label: str) -> str:
    """方案逐日仓位文件名 `positions_<方案>.csv`（与 `nav_name` 同构，2026-11-17 新增）。"""
    return f"positions_{safe_key(label)}.csv"


def path(root: str, name: str, mkdir: bool = False) -> str:
    """逻辑名 → 绝对路径（`name` 也可直接给 `nav_<方案>.csv` 这类模式化文件名）。"""
    if mkdir:
        os.makedirs(root, exist_ok=True)
    if name in ARTIFACTS:
        return os.path.join(root, ARTIFACTS[name])
    if name.startswith("nav_") and name.endswith(".csv"):
        return os.path.join(root, name)
    if name.startswith("positions_") and name.endswith(".csv"):
        return os.path.join(root, name)
    raise SystemExit(
        f"[timings] 未登记的产物 {name!r}：产物名必须先进 "
        f"`timings/s7_report/artifacts.py::ARTIFACTS`（当前 {sorted(ARTIFACTS)}，"
        "另有 nav_<方案>.csv / positions_<方案>.csv）")


def write_csv(root: str, name: str, frame: pd.DataFrame, index: bool = False) -> str:
    """写 CSV（`utf-8-sig` 便于 Excel 直接打开；空表也照写，不留半份产物）。"""
    dir_path = path(root, name, mkdir=True)
    frame.to_csv(dir_path, index=index, encoding="utf-8-sig")
    return dir_path


def write_json(root: str, name: str, payload: dict) -> str:
    """写 JSON（`ensure_ascii=False`；NaN 由调用方先清洗成 None）。"""
    dir_path = path(root, name, mkdir=True)
    with open(dir_path, "w", encoding="utf-8") as file_name:
        json.dump(payload, file_name, ensure_ascii=False, indent=2)
    return dir_path


__all__ = ["ARTIFACTS", "nav_name", "path", "positions_name", "safe_key",
           "write_csv", "write_json"]
