# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/freshness/gaps.py

data.freshness.gaps：**本地数据缺口扫描**（票级 / 报告期级 / 字段级），只读、不写盘、不发请求。

## 为什么有它（2026-11-10）

`fetch_fundamental(only_missing=True)` 只能回答「**有没有这个文件**」；而实际缺口的形态有三种：

| 形态 | 例子 | 旧口径能否发现 |
|---|---|---|
| 票级 | 活跃股里那 2.4% 根本没有 `{ts_code}.parquet` | ✅ 能（`exists`） |
| 报告期级 | 有文件，但缺 `2023Q2`（接口限流时返回空、本地被写成 0 行） | ❌ 不能 |
| 字段级 | 有文件，但是老版本抓的，`INCOME_FIELDS` 新增的列一个都没有 | ⚠️ 只在 `_has_fields` 里判，**没有对外报告** |

三种缺口都不会报错，只会在因子面板里表现为「某片 NaN」。所以本模块把「缺口」变成
**可查询的结构**（`GapReport`），供三处消费：

- `scripts/repair_data.py --scan`：人读的缺口报告 + 可复制的补齐命令；
- `factors/panels/panel_builder.py`：构建财务因子面板**之前**的预检（缺则硬失败，不再静默 NaN）；
- `equity_selection/multifactor/data_scope.py`：换策略时按「够用窗口」只补该窗口内的缺口（不全量重抓）。

## 判据与真身

- 字段清单：`data/sources/tushare/fundamental.py::TASK_SPECS`（唯一真身，本模块不复制）；
- 字段级判据：同一个模块的 `has_fields()`（非空行 + 每行键集合覆盖全部字段）；
- 报告期：`end_date` 字段（`YYYYMMDD` 季末），用 `quarter_ends()` 生成应到未到的期表；
- 行情类缺口：宽表字段索引的 `last_day` 与「最近已收盘交易日」比较
  （`data/store/wide_meta.py` + `data/freshness/session.py`），不自己算交易日；
- 低频类缺口：懒抓水位（`data/meta/watermark_lazy.json`）的 `last_data_day`。

**本模块不判断「该不该抓」**（那是 `data/requirements.py` 的事），只回答「本地缺什么」。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: 可扫描的数据集名（与 `scripts/repair_data.py --dataset` 的取值一致）
DATASETS: Tuple[str, ...] = ("fundamental", "kline", "mv", "capital_flow", "futures")

#: 行情类数据集 → 宽表字段（`wide_meta.read_field_index` 的字段名）
WIDE_FIELD_OF: Dict[str, str] = {
    "kline": "raw_close",
    "mv": "mv_total_mv",
}

#: 低频数据集（走懒抓水位判定）
LAZY_DATASETS: Tuple[str, ...] = ("capital_flow", "futures")


# --------------------------------------------------------------------------- #
# 〇、配置（真身 `config/data/fetch.yaml::gap`）
# --------------------------------------------------------------------------- #
#: 预检缺省值（配置文件读不到时兜底；正常路径不会用到）
_DEFAULT_PREFLIGHT: Dict[str, Any] = {
    "fin_preflight_enabled": 1,
    "max_repairable_gap_ratio": 0.02,
    "warn_missing_file_ratio": 0.10,
    "auto_repair": 0,
    "sample": 0,
}


def load_config() -> Dict[str, Any]:
    """读 `config/data/fetch.yaml::gap`（缺失/损坏返回空字典 = 走保守缺省）。"""
    try:
        from common.util import params as params_mod

        config_dict = params_mod.load("data/fetch.yaml") or {}
    except Exception:                                   # noqa: BLE001
        return {}
    block = config_dict.get("gap")
    return dict(block) if isinstance(block, dict) else {}


def preflight_cfg(config_dict: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """缺口预检的生效参数（配置 ⊕ 缺省）。"""
    out = dict(_DEFAULT_PREFLIGHT)
    out.update({key: value for key, value in (config_dict if config_dict is not None else load_config()).items()
                if value is not None})
    return out


# --------------------------------------------------------------------------- #
# 一、报告期工具
# --------------------------------------------------------------------------- #
def quarter_ends(start: str, end: str) -> Tuple[str, ...]:
    """`start`~`end`（`YYYYMMDD`）之间的**季末报告期**列表（升序，含两端所在季度）。

    财务数据的 `end_date` 只有 0331/0630/0930/1231 四种，因此「应有哪些期」= 区间内的季末集合。
    起点早于季度首日时归到该季度（多抓一期比漏抓安全）。
    """
    try:
        y0, y1 = int(str(start)[:4]), int(str(end)[:4])
    except (TypeError, ValueError):
        return ()
    if y0 <= 0 or y1 <= 0 or y0 > y1:
        return ()
    start_text = str(start)
    end_text = str(end)
    out: List[str] = []
    for year in range(y0, y1 + 1):
        for md in ("0331", "0630", "0930", "1231"):
            day_text = "%04d%s" % (year, md)
            if start_text <= day_text <= end_text:
                out.append(day_text)
    return tuple(out)


# --------------------------------------------------------------------------- #
# 二、报告结构
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GapReport:
    """一次缺口扫描的结果（机读 + 人读共用）。"""

    dataset: str
    scanned: int = 0                                   # 检查了多少只票/多少个单元
    missing_codes: Tuple[str, ...] = ()                # 账面上完全没有（无文件）
    incomplete_codes: Tuple[str, ...] = ()             # 有文件但字段不齐
    stale_codes: Tuple[str, ...] = ()                  # 有文件但缺报告期
    missing_periods: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    detail: str = ""                                   # 一句话说明（缺口原因/口径）
    expected_periods: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()

    # ---- 便捷查询 ----
    def gap_codes(self) -> Tuple[str, ...]:
        """需要补的票（票级 ∪ 字段级 ∪ 期级），去重升序。"""
        return tuple(sorted(set(self.missing_codes) | set(self.incomplete_codes)
                            | set(self.stale_codes)))

    def ok(self) -> bool:
        return not self.gap_codes()

    def ratio(self) -> Optional[float]:
        """缺口票占比（`scanned=0` 返回 `None`）。"""
        if not self.scanned:
            return None
        return len(self.gap_codes()) / float(self.scanned)

    def repairable_ratio(self) -> Optional[float]:
        """**可补**缺口占比 = (字段不齐 + 缺期) / 扫描数。

        与 `ratio()` 的区别：「无文件」里有一部分是**数据源本身就没有**（北交所新票、
        从未披露财报的老票），补也补不到；把它算进硬失败阈值会让训练永久堵死。
        所以预检判据用这个，票级缺口只告警。
        """
        if not self.scanned:
            return None
        return (len(self.incomplete_codes) + len(self.stale_codes)) / float(self.scanned)

    def missing_ratio(self) -> Optional[float]:
        """无文件占比（只告警、不阻塞）。"""
        if not self.scanned:
            return None
        return len(self.missing_codes) / float(self.scanned)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "scanned": self.scanned,
            "n_missing": len(self.missing_codes),
            "n_incomplete": len(self.incomplete_codes),
            "n_stale": len(self.stale_codes),
            "n_gap": len(self.gap_codes()),
            "ratio": self.ratio(),
            "missing_samples": list(self.missing_codes[:10]),
            "incomplete_samples": list(self.incomplete_codes[:10]),
            "stale_samples": list(self.stale_codes[:10]),
            "missing_periods": {key: list(value) for key, value in list(self.missing_periods.items())[:10]},
            "expected_periods": list(self.expected_periods),
            "detail": self.detail,
            "notes": list(self.notes),
            "ok": self.ok(),
        }

    def summary(self) -> str:
        """一行摘要（日志/报告用）。"""
        gap_ratio = self.ratio()
        return ("%s：扫描 %d，缺口 %d（无文件 %d / 字段不齐 %d / 缺期 %d）%s"
                % (self.dataset, self.scanned, len(self.gap_codes()),
                   len(self.missing_codes), len(self.incomplete_codes),
                   len(self.stale_codes),
                   "" if gap_ratio is None else "，缺口率 %.1f%%" % (100 * gap_ratio)))

    # ---- 统一自检结构（2026-11-12，`data.contract.integrity_check`）----
    def to_check_report(self, *, max_repairable_gap_ratio: Optional[float] = None,
                        warn_missing_file_ratio: Optional[float] = None) -> "CheckReport":
        """转成 `CheckReport`；**`GapReport` 本身与 `to_dict()` 不变**（既有消费方继续用）。

        判据与因子面板预检（`factors/panels/panel_builder.py::_preflight_financial`）同源：

          · **可补缺口** =（字段不齐 + 缺期）/ 扫描数 > `max_repairable_gap_ratio` → `FAIL`；
          · **无文件** = 票级缺口 / 扫描数 > `warn_missing_file_ratio` → `WARN`
            （北交所新票 / 从未披露财报的票补也补不到，算进硬失败阈值会让训练永久堵死）；
          · 期级缺口样本写进 `detail`（不在检查项里重复计数）。

        阈值缺省读 `config/data/fetch.yaml::gap`（`preflight_cfg()`），与预检口径唯一。
        """
        from data.contract.integrity_check import CheckReport

        conf = preflight_cfg()
        max_rep = (conf["max_repairable_gap_ratio"] if max_repairable_gap_ratio is None
                   else max_repairable_gap_ratio)
        warn_missing = (conf["warn_missing_file_ratio"] if warn_missing_file_ratio is None
                        else warn_missing_file_ratio)
        max_rep, warn_missing = float(max_rep), float(warn_missing)

        rr, mr = self.repairable_ratio(), self.missing_ratio()
        rep = CheckReport(dataset=self.dataset, scope=f"扫描 {self.scanned} 个单元",
                          detail=self.detail)

        rep.add("可补缺口", rr is None or rr <= max_rep,
                "字段不齐 %d + 缺期 %d = %.2f%%（上限 %.0f%%）"
                % (len(self.incomplete_codes), len(self.stale_codes),
                   100 * (rr or 0.0), 100 * max_rep))
        if self.scanned:
            rep.add("无文件", mr is None or mr <= warn_missing,
                    "%d 只（%.2f%%，告警线 %.0f%%）"
                    % (len(self.missing_codes), 100 * (mr or 0.0), 100 * warn_missing),
                    warn=True)

        notes = list(self.notes)
        if self.missing_periods:
            notes.insert(0, "缺期样本 "
                         + "、".join("%s 缺 %s" % (key, ",".join(value))
                                    for key, value in list(self.missing_periods.items())[:3]))
        if notes:
            rep.detail = "；".join([item for item in [rep.detail] if item] + notes)
        if not rep.ok:
            rep.fix = ("python scripts/repair_data.py --scan --dataset %s"
                       "（按报告列出的样本补齐后重跑自检）" % self.dataset)
        return rep


# --------------------------------------------------------------------------- #
# 三、财务四表扫描
# --------------------------------------------------------------------------- #
def _fin_dir(fin_dir: Optional[str] = None) -> str:
    if fin_dir:
        return fin_dir
    from data.store import paths as data_config

    return data_config.FIN_DATA_DIR


def _active_codes() -> Tuple[str, ...]:
    """全市场活跃票（与 `fetch_fundamental` 的缺省清单同源 = 数据层自身范围上界）。

    口径真身 `data/scope.py::self_upper_bound`（`union_codes ∪ universe_cn`）：
    精确名单由调用方传入，本模块只在没给时兜底，**不 import 股票集合包**。
    """
    from data import scope as scope_mod

    return scope_mod.self_upper_bound("cn", verbose=False)


def code_lifetimes(codes: Iterable[str]) -> Dict[str, Tuple[str, str]]:
    """票级存续期 `{code: (list_date, delist_date)}`（读只读清单 `data/meta/stock_list.parquet`）。

    口径：两端只收 **8 位数字串**；缺失 / 非法 / NaN 一端记 `""`，调用方按「该端不裁」处理
    （= 回退到面板轴界，比裁剪更严）。清单是数据源自带字段，**不新增抓数**。
    """
    import pandas as pd

    from data.store import paths as data_config

    path = data_config.STOCK_LIST
    wanted = {str(stock_code).strip().upper() for stock_code in codes}
    out: Dict[str, Tuple[str, str]] = {}
    if not os.path.isfile(path):
        return out
    securities_df = pd.read_parquet(path, columns=["ts_code", "list_date", "delist_date"])

    def _norm(value: Any) -> str:
        text = "" if value is None else str(value).strip()
        if text.lower() in ("", "nan", "none", "nat"):
            return ""
        text = text.replace("-", "")[:8]
        return text if (len(text) == 8 and text.isdigit()) else ""

    for code, list_date, delist_date in zip(securities_df["ts_code"], securities_df["list_date"], securities_df["delist_date"]):
        key = str(code).strip().upper()
        if key in wanted:
            out[key] = (_norm(list_date), _norm(delist_date))
    return out


def scan_fundamental(codes: Optional[Iterable[str]] = None, *,
                     periods: Optional[Sequence[str]] = None,
                     tables: Optional[Sequence[str]] = None,
                     fin_dir: Optional[str] = None,
                     sample: int = 0,
                     lifetimes: Optional[Mapping[str, Tuple[str, str]]] = None) -> GapReport:
    """扫描财务四表的缺口（票级 / 期级 / 字段级）。

    `codes`     要检查的票（缺省 = 全市场活跃票）；
    `periods`   应存在的报告期（缺省 = 只查票级与字段级，不判期级）；
    `tables`    要检查的表键（`income` / `fina` / `balance` / `cashflow`，缺省 = 全部四表）；
    `sample`    >0 时只抽前 N 只做**内容级**检查（票级仍全量；文件内容读取较慢，抽样用于人读快查）；
    `lifetimes` 票级存续期 `{code: (list_date, delist_date)}`（**缺省不裁剪** = 全轴口径；
                需要裁剪的调用方显式传 `code_lifetimes(codes)` —— 例如面板预检）。

    **期表口径（2026-11-16）**：传入 `lifetimes` 时，每票的「应有期」=
    `[max(轴首, list_date), min(轴末, delist_date)]` 之间的季末，而不是把全轴期表套给所有票——
    **上市前 / 退市后不属于「应披露未披露」**。面板宇宙刻意保留退市票（防幸存者偏差），
    但它们的空窗不该计入 `repairable_ratio`。某一端缺日期时该端回退到面板轴界
    （更严，不会把真缺口放过去）。缺省不裁剪是为了让本函数在合成数据上保持封闭可测。

    **票级判定不读文件内容**（只 `listdir` 一次），所以即使全量 5900 只也很快；
    慢的是期级/字段级（要逐个解码 parquet），因此 `sample` 只影响后两者。
    """
    from data.sources.tushare import fundamental as ff
    from common.util.io import load_json

    root = _fin_dir(fin_dir)
    if not os.path.isdir(root):
        return GapReport(dataset="fundamental", scanned=0,
                         detail=f"财务目录不存在：{root}")

    code_list = tuple(sorted({str(stock_code).strip().upper() for stock_code in codes})) if codes \
        else _active_codes()
    want_tables = tuple(tables) if tables else tuple(ff.TASK_SPECS)
    unknown_tables = [table_name for table_name in want_tables if table_name not in ff.TASK_SPECS]
    notes = [f"未识别的表键：{unknown_tables}"] if unknown_tables else []
    want_tables = tuple(table_name for table_name in want_tables if table_name in ff.TASK_SPECS)

    have_files = {n[:-8] for n in os.listdir(root) if n.endswith(".parquet")}
    missing = tuple(stock_code for stock_code in code_list if stock_code not in have_files)
    present = [stock_code for stock_code in code_list if stock_code in have_files]

    # 内容级检查（字段 / 报告期）：默认全量，`sample>0` 时只抽查
    check = present if sample <= 0 else present[:sample]
    want_periods = tuple(sorted({str(period_text) for period_text in (periods or ())}))
    span = (want_periods[0], want_periods[-1]) if want_periods else ("", "")
    if lifetimes is None:
        life: Dict[str, Tuple[str, str]] = {}
    else:
        life = {str(stock_code).strip().upper(): (str((value or ("", ""))[0] or ""), str((value or ("", ""))[1] or ""))
                for stock_code, value in dict(lifetimes).items()}
    incomplete: List[str] = []
    stale: List[str] = []
    per_code: Dict[str, Tuple[str, ...]] = {}
    unreadable = 0
    for stock_code in check:
        try:
            rec = ff._normalize(load_json(os.path.join(root, "%s.parquet" % stock_code), None))
        except Exception:                               # noqa: BLE001  坏文件=需要重抓
            unreadable += 1
            incomplete.append(stock_code)
            continue
        bad = [table_name for table_name in want_tables if not ff.has_fields(rec.get(table_name), ff.TASK_SPECS[table_name][1])]
        if bad:
            incomplete.append(stock_code)
            continue
        if want_periods:
            got = {str(record.get("end_date") or "") for table_name in want_tables for record in (rec.get(table_name) or [])}
            lo, hi = span
            list_date, delist_date = life.get(stock_code, ("", ""))
            want_c = quarter_ends(max(lo, list_date) if list_date else lo,
                                  min(hi, delist_date) if delist_date else hi)
            lack = tuple(period_text for period_text in want_c if period_text not in got)
            if lack:
                stale.append(stock_code)
                per_code[stock_code] = lack

    if unreadable:
        notes.append(f"{unreadable} 个文件解码失败（按需重抓）")
    if want_periods:
        trimmed = sum(1 for stock_code in code_list if (life.get(stock_code) or ("", "")) != ("", ""))
        if lifetimes is None:
            notes.append("期表未裁剪（调用方未传 lifetimes）→ 全轴口径")
        else:
            notes.append(f"期表裁剪：{trimmed} 只按 [list_date, delist_date]；"
                         f"{len(code_list) - trimmed} 只清单缺日期 → 回退全轴")
    if sample > 0:
        notes.append(f"内容级只抽查了前 {len(check)}/{len(present)} 只（票级仍全量）")

    detail = ("财务四表 %d 只：无文件 %d / 字段不齐 %d / 缺期 %d"
              % (len(code_list), len(missing), len(incomplete), len(stale)))
    return GapReport(dataset="fundamental", scanned=len(code_list),
                     missing_codes=missing, incomplete_codes=tuple(incomplete),
                     stale_codes=tuple(stale), missing_periods=per_code,
                     detail=detail, expected_periods=want_periods, notes=tuple(notes))


# --------------------------------------------------------------------------- #
# 四、行情类 / 低频类扫描
# --------------------------------------------------------------------------- #
def scan_wide(dataset: str, *, market: str = "cn",
              expected: Optional[str] = None) -> GapReport:
    """行情类数据集（`kline` / `mv`）的**时间维**缺口：宽表该字段的末日是否追平最近已收盘日。"""
    field = WIDE_FIELD_OF.get(dataset)
    if not field:
        return GapReport(dataset=dataset, detail=f"不支持的数据集：{dataset}")
    from data.store import wide_meta

    field_index = wide_meta.read_field_index(market, field)
    last = str((field_index or {}).get("last_day") or "")
    if not last:
        return GapReport(dataset=dataset, scanned=1,
                         detail=f"{market}.{field} 无字段索引（可能未迁移到分片）")
    exp = expected
    if not exp:
        try:
            from data.freshness import session as session_guard

            exp = session_guard.latest_closed_day(market) or ""
        except Exception:                               # noqa: BLE001
            exp = ""
    if exp and last < exp:
        return GapReport(dataset=dataset, scanned=1,
                         detail=f"{market}.{field} 末交易日 {last} < 最近已收盘 {exp}（缺 {exp} 起的增量）")
    return GapReport(dataset=dataset, scanned=1,
                     detail=f"{market}.{field} 末交易日 {last}（已追平 {exp or '—'}）")


def scan_lazy(dataset: str, *, expected: Optional[str] = None) -> GapReport:
    """低频数据集（`capital_flow` / `futures`）的缺口：以懒抓水位 `last_data_day` 为判据。"""
    from data.freshness import lazy as lazy_mod

    if dataset not in lazy_mod.STEP_CONFIG:
        return GapReport(dataset=dataset, detail=f"非懒数据集：{dataset}")
    wm = (lazy_mod.read_watermark() or {}).get(dataset) or {}
    last_data = str(wm.get("last_data_day") or "")
    last_fetch = str(wm.get("last_fetch_day") or "")
    if not last_data:
        return GapReport(dataset=dataset, scanned=1,
                         detail=(f"无水位记录（从未抓过或水位被删）；最近抓取日 "
                                 f"{last_fetch or '—'}"))
    exp = expected or ""
    if exp and last_data < exp:
        return GapReport(dataset=dataset, scanned=1,
                         detail=(f"水位 last_data_day={last_data} < 应有 {exp}"
                                 f"（最近抓取 {last_fetch or '—'}）"))
    return GapReport(dataset=dataset, scanned=1,
                     detail=f"水位 last_data_day={last_data}（最近抓取 {last_fetch or '—'}）")


# --------------------------------------------------------------------------- #
# 五、统一入口
# --------------------------------------------------------------------------- #
def scan_dataset(dataset: str, *, codes: Optional[Iterable[str]] = None,
                 start: Optional[str] = None, end: Optional[str] = None,
                 tables: Optional[Sequence[str]] = None,
                 sample: int = 0, market: str = "cn") -> GapReport:
    """按数据集分派扫描（`--scan --dataset xxx` 的实现）。

    `fundamental` 用 `codes/start/end/tables/sample`；`kline` / `mv` 用 `end`（缺省按最近
    已收盘日）；`capital_flow` / `futures` 用 `end`（缺省不判）。
    """
    name = str(dataset).strip().lower()
    if name == "fundamental":
        periods = quarter_ends(start, end) if (start and end) else None
        return scan_fundamental(codes, periods=periods, tables=tables, sample=sample)
    if name in WIDE_FIELD_OF:
        return scan_wide(name, market=market, expected=end)
    if name in LAZY_DATASETS:
        return scan_lazy(name, expected=end)
    return GapReport(dataset=name, detail=f"未知数据集（可选 {list(DATASETS)}）")


def scan_all(*, datasets: Optional[Sequence[str]] = None,
             codes: Optional[Iterable[str]] = None,
             start: Optional[str] = None, end: Optional[str] = None,
             sample: int = 0, market: str = "cn") -> Dict[str, GapReport]:
    """批量扫描（缺省扫全部数据集），返回 `{dataset: GapReport}`。"""
    names = tuple(datasets) if datasets else DATASETS
    return {n: scan_dataset(n, codes=codes, start=start, end=end,
                            sample=sample, market=market) for n in names}


__all__ = [
    "DATASETS",
    "GapReport",
    "LAZY_DATASETS",
    "WIDE_FIELD_OF",
    "load_config",
    "preflight_cfg",
    "quarter_ends",
    "scan_all",
    "scan_dataset",
    "scan_fundamental",
    "scan_lazy",
    "scan_wide",
]
