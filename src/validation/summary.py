# -*- coding: utf-8 -*-
"""validation/summary：**一次运行的统一摘要**（`result/metrics.json`，三条策略线同一份 schema）。

原在 `validation/summary.py`（2026-11-15 迁入评估域：摘要是评估产物，不属于选股）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/summary.py

## 契约（`schema = equity_selection.run/1`）

```json
{
  "schema": "equity_selection.run/1",
  "name": "实验名",                  // YAML 的 name
  "method": "multifactor",          // 三条线之一
  "yaml_path": "experiment/.../train.yaml",
  "result_dir": ".../result",
  "doc_dir": ".../doc",
  "report_html": ".../doc/报告_xxx.html",
  "data_range": ["20100104", "20261031"],   // 本次评估的数据轴（首/末交易日）
  "cost": {...},                    // 成本口径（扁平费率 / 美股按笔 / 单边 bp）
  "benchmarks": {...},              // 对照基准的绩效（键 = 基准名）
  "params": {...},                  // 本次生效参数快照（方法专属摘要）
  "mechanism": "池 = …；…",          // 参数派生的中文机制说明（不是散文）
  "metrics": {...},                 // 绩效指标（年化 / MDD / 夏普 / 交易统计…）
  "files": [...],                   // 本次落盘的产物清单（相对 result_dir）
  "notes": [...]                    // 口径提醒（前视 / 快照偏差 / 未平仓…）
}
```

## 为什么统一（2026-11-12 用户决议）

以前一次运行有三种「摘要」：多因子只有分阶段 json（没有单一入口摘要）、财报把绩效平铺在
`metrics.json` 顶层、大盘写 `report.json`。命令行因此有三套打印，对照表也只能按财报的
顶层键硬读。统一之后：

· 任何一条线的产物都能用**同一个读取函数**取「年化 / 回撤 / 数据区间 / 成本」；
· 报告互相对照（`report.compare_with`）不再依赖某条线的私有字段布局；
· 旧文件仍可读：`read()` 见到没有 `schema` 的历史 `metrics.json` 会把它整体当成 `metrics`
  并打印一行提示（只读兼容，**不会**按旧格式写盘）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional

#: 摘要 schema 标识（改字段必须同时改这个版本号与文档）
SCHEMA = "equity_selection.run/1"


@dataclass
class RunSummary:
    """一次运行的结果摘要（三条线共用；落 `result/metrics.json`）。"""

    name: str
    method: str
    yaml_path: str = ""
    result_dir: str = ""
    doc_dir: str = ""
    report_html: str = ""
    data_range: List[str] = field(default_factory=list)
    cost: Dict[str, Any] = field(default_factory=dict)
    benchmarks: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    mechanism: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    files: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    #: schema 版本（写在文件里，读取方据此判新旧）
    SCHEMA: ClassVar[str] = SCHEMA

    # ---- 序列化 ----
    def to_dict(self) -> dict:
        """落盘形状（键顺序固定，便于人读 / diff）。"""
        return {
            "schema": self.SCHEMA,
            "name": self.name,
            "method": self.method,
            "yaml_path": self.yaml_path,
            "result_dir": self.result_dir,
            "doc_dir": self.doc_dir,
            "report_html": self.report_html,
            "data_range": list(self.data_range),
            "cost": _plain(self.cost),
            "benchmarks": _plain(self.benchmarks),
            "params": _plain(self.params),
            "mechanism": self.mechanism,
            "metrics": _plain(self.metrics),
            "files": list(self.files),
            "notes": list(self.notes),
        }

    def _write(self, result_dir: Optional[str] = None) -> str:
        """写 `result/metrics.json`（返回绝对路径）。"""
        rd = str(result_dir or self.result_dir or "")
        if not rd:
            raise SystemExit("[io] RunSummary 缺 result_dir：无法决定 metrics.json 落点")
        os.makedirs(rd, exist_ok=True)
        path = os.path.join(rd, "metrics.json")
        with open(path, "w", encoding="utf-8") as file_handle:
            json.dump(self.to_dict(), file_handle, ensure_ascii=False, indent=2, default=str)
        return path

    # ---- 便捷读法（命令行摘要 / 报告对照）----
    def _metric(self, key: str, default: Any = None) -> Any:
        """取 `metrics` 里的一个指标（统一入口，避免各处自己写 `["metrics"]["x"]`）。"""
        return (self.metrics or {}).get(key, default)

    def __str__(self) -> str:
        """一行可读摘要：方法 · 实验名 · 数据区间 · 报告路径。"""
        metrics_map = self.metrics or {}
        ann = metrics_map.get("annual_return")
        rng = self.data_range or ["", ""]
        bits = [f"{self.method}·{self.name}", f"{rng[0]}~{rng[-1]}"]
        if isinstance(ann, (int, float)) and not isinstance(ann, bool):
            bits.append(f"年化 {ann * 100:.2f}%")
        if self.report_html:
            bits.append(self.report_html)
        return " · ".join(bits)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "RunSummary":
        """从 `metrics.json` 的字典还原（`read()` 的反向；字段缺省按 schema 缺省）。"""
        return cls(**{k: plain_value for k, plain_value in dict(doc or {}).items()
                      if k in cls.__dataclass_fields__})

    @classmethod
    def _read(cls, path: str) -> "RunSummary":
        """读一份 `metrics.json` → `RunSummary`（缺 `schema` 即硬失败）。"""
        with open(path, encoding="utf-8") as file_handle:
            doc = json.load(file_handle)
        if not isinstance(doc, dict):
            raise SystemExit(f"[io] {path} 不是运行摘要（顶层不是映射）")
        if doc.get("schema") != SCHEMA:
            raise SystemExit(
                f"[io] {path} 不是运行摘要（schema={doc.get('schema')!r}，应为 {SCHEMA!r}）：\n"
                f"  重跑对应阶段即可重写成该结构（python test/stages.py <yaml> <阶段>）")
        return cls(
            name=str(doc.get("name") or ""),
            method=str(doc.get("method") or ""),
            yaml_path=str(doc.get("yaml_path") or ""),
            result_dir=str(doc.get("result_dir") or os.path.dirname(os.path.abspath(path))),
            doc_dir=str(doc.get("doc_dir") or ""),
            report_html=str(doc.get("report_html") or ""),
            data_range=list(doc.get("data_range") or []),
            cost=dict(doc.get("cost") or {}),
            benchmarks=dict(doc.get("benchmarks") or {}),
            params=dict(doc.get("params") or {}),
            mechanism=str(doc.get("mechanism") or ""),
            metrics=dict(doc.get("metrics") or {}),
            files=list(doc.get("files") or []),
            notes=list(doc.get("notes") or []),
        )


def write_summary(summary: "RunSummary", result_dir: Optional[str] = None) -> str:
    """把摘要写到 `<result_dir>/metrics.json`（`result_dir` 缺省用摘要里记的那份）。"""
    return summary._write(result_dir)


def read_summary(path: str) -> "RunSummary":
    """从 `metrics.json`（或旧格式）读回摘要；旧格式自动降级。"""
    return RunSummary._read(path)


def _plain(value: Any) -> Any:
    """json 友好的普通结构（numpy 标量 / pandas 对象交给 `default=str` 兜底）。"""
    if isinstance(value, dict):
        return {str(k): _plain(plain_value) for k, plain_value in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(plain_value) for plain_value in value]
    return value


__all__ = ["SCHEMA", "RunSummary", "read_summary", "write_summary"]
