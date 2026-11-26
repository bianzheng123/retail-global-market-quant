# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/数据_采集手册_编排与存储.md @ DOC-ANCHOR:data/contract/integrity_check.py

data.contract.integrity_check：**自检报告的统一结构**（`Check` / `CheckReport`），零依赖、零 IO。

## 为什么有它（2026-11-12）

改造前数据层的「抓完自检」有三套返回结构，调用方必须各写一套判读逻辑：

| 模块 | 旧返回 | 形态 |
|---|---|---|
| `data/freshness/gaps.py` | `GapReport` | 票码三元组 + 比率，`ok()` 是方法 |
| `data/freshness/verify.py` | 裸 `dict` | `{universe, base_pools, kline, quality}`，**没有**统一的 ok/checks |
| `data/store/wide_verify.py` | 裸 `dict` | `{ok, checks[], days, market, elapsed}`，checks 是 dict 列表 |

后果是「哪个数据集该不该拦住链路」这件事只能靠每个调用方自己记：`wide_store` 步看返回码、
`verify` 步永远算成功、缺口预检另有一套阈值。统一结构后，一条判据贯穿全部：
**无 `FAIL` 即通过，`WARN` 只打印不阻断**。

## 为什么放在 contract（而不是 freshness）

`data.store.wide_verify` 也要产出检查报告，而 `freshness → store` 已是既成方向；
若把结构放 `freshness`，`store` 反向 import 就形成 `store → freshness → store` 环。
`contract` 是全包最底层（零 IO、不依赖任何其它层），`freshness` 与 `store` 都向下依赖它，
层级方向不变。

## 旧结构兼容（硬约束）

三家的落盘 json 已被 `scripts/repair_data.py`、因子面板预检、告警邮件消费，**不许删键改名**。
因此 `CheckReport` 预留 `extra`：`to_dict()` 时先平铺 `extra`、再用统一键覆盖，
旧键（`universe` / `kline` / `quality` / `market` / `days` / `n_missing` …）原样保留，
只**新增** `dataset` / `ok` / `scope` / `checks` 等键。

## 状态语义

| 状态 | 含义 | 是否影响 `ok` | 退出码 |
|---|---|---|---|
| `PASS` | 通过 | 否 | 0 |
| `WARN` | 可疑但合法（长假后首日停牌潮、某表尚未建立…） | 否 | 0 |
| `FAIL` | 不通过，链路应停 | 是 | 1 |

`WARN` 不是「软化的 FAIL」：它只用于「这个读数偏离常态但业务上成立」的情形，
沿用 `wide_verify` 既有的 `warn=True` 口径（如当日收盘非空率低于 30%）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "STATUSES",
    "STATUS_FAIL",
    "STATUS_PASS",
    "STATUS_WARN",
    "Check",
    "CheckReport",
]

STATUS_PASS = "PASS"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"
STATUSES: Tuple[str, str, str] = (STATUS_PASS, STATUS_WARN, STATUS_FAIL)

#: 日志/人读打印用的状态符号（三者与 `scripts/` 既有输出保持一致）
_ICON: Dict[str, str] = {STATUS_PASS: "✓", STATUS_WARN: "⚠", STATUS_FAIL: "✗"}


@dataclass(frozen=True)
class Check:
    """一个检查项：名字 + 状态 + 一句话读数。

    `detail` 必须写**具体读数**（比例、条数、日期），不许写「通过检验」这类结论句——
    报告的唯一读者是排障的人和告警邮件，读数才能定位问题。
    """

    name: str
    status: str = STATUS_PASS
    detail: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(
                f"[check] 非法状态 {self.status!r}（可选 {list(STATUSES)}）；"
                f"检查项 {self.name!r}")

    @property
    def ok(self) -> bool:
        """非 `FAIL` 即通过（`WARN` 不算失败）。"""
        return self.status != STATUS_FAIL

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail}

    def line(self) -> str:
        """一行人读文本（`✓ 轴一致 晚于等于 20261111`）。"""
        return f"{_ICON[self.status]} {self.name} {self.detail}".rstrip()


@dataclass
class CheckReport:
    """一次自检的结果：数据集 + 范围 + 逐项检查 + 修复命令。

    `extra` 是**旧结构兼容层**：`to_dict()` 把它平铺到顶层（统一键优先），
    让既有消费方继续按旧键取值，不需要同步改。
    """

    dataset: str
    scope: str = ""                       # 市场 / 日期区间 / 样本范围（人读）
    checks: Tuple[Check, ...] = ()
    detail: str = ""                      # 一句话总结（缺口原因、口径说明）
    fix: str = ""                         # 可复制的修复命令（失败时必填）
    elapsed: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    # ---- 判定 ----
    @property
    def ok(self) -> bool:
        """无 `FAIL` 即通过（空报告也算通过：没有检查项 = 没有证据否定）。"""
        return not any(check_item.status == STATUS_FAIL for check_item in self.checks)

    @property
    def failures(self) -> Tuple[Check, ...]:
        return tuple(check_item for check_item in self.checks if check_item.status == STATUS_FAIL)

    def counts(self) -> Dict[str, int]:
        """`{PASS: n, WARN: n, FAIL: n}`（邮件摘要/日志用）。"""
        out = {status_name: 0 for status_name in STATUSES}
        for check_item in self.checks:
            out[check_item.status] += 1
        return out

    # ---- 构造 ----
    def add(self, name: str, ok: bool, detail: str = "", *,
            warn: bool = False) -> Check:
        """追加一项检查并返回它（签名与 `wide_verify._check` 一致，便于就地替换）。

        `ok=True → PASS`；`ok=False, warn=True → WARN`；`ok=False → FAIL`。
        """
        status = STATUS_PASS if ok else (STATUS_WARN if warn else STATUS_FAIL)
        check_item = Check(name=name, status=status, detail=detail)
        self.checks = tuple(self.checks) + (check_item,)
        return check_item

    def extend(self, checks: Iterable[Check]) -> "CheckReport":
        self.checks = tuple(self.checks) + tuple(checks)
        return self

    @classmethod
    def from_checks(cls, dataset: str, checks: Iterable[Check], *,
                    scope: str = "", detail: str = "", fix: str = "",
                    elapsed: float = 0.0,
                    extra: Optional[Dict[str, Any]] = None) -> "CheckReport":
        return cls(dataset=dataset, scope=scope, checks=tuple(checks), detail=detail,
                   fix=fix, elapsed=elapsed, extra=dict(extra or {}))

    # ---- 输出 ----
    def to_dict(self) -> Dict[str, Any]:
        """统一结构 + `extra` 平铺（统一键优先，旧键不被删改）。

        输出的键固定为 `dataset / ok / scope / detail / fix / elapsed / checks`，
        外加 `extra` 里的旧键。`checks` 是 dict 列表（与 `wide_verify` 旧结构同形）。
        """
        out: Dict[str, Any] = dict(self.extra)
        out.update({
            "dataset": self.dataset,
            "ok": self.ok,
            "scope": self.scope,
            "detail": self.detail,
            "fix": self.fix,
            "elapsed": self.elapsed,
            "checks": [check_item.to_dict() for check_item in self.checks],
        })
        return out

    def summary_lines(self, *, limit: Optional[int] = None) -> List[str]:
        """人读摘要：首行结论，其后逐项（`limit` 限制失败项的打印条数）。"""
        status_counts = self.counts()
        head = f"[{self.dataset}] {'通过' if self.ok else '失败'}"
        if self.scope:
            head += f" · {self.scope}"
        head += f" · {len(self.checks)} 项（✓{status_counts[STATUS_PASS]} ⚠{status_counts[STATUS_WARN]} ✗{status_counts[STATUS_FAIL]}）"
        if self.elapsed:
            head += f" · {self.elapsed:.1f}s"
        lines = [head]
        bad: List[Check] = [check_item for check_item in self.checks if check_item.status != STATUS_PASS]
        shown = bad if limit is None else bad[:max(0, int(limit))]
        lines += ["  " + check_item.line() for check_item in shown]
        if limit is not None and len(bad) > len(shown):
            lines.append(f"  … 另有 {len(bad) - len(shown)} 项非 PASS 未打印")
        if self.detail:
            lines.append(f"  {self.detail}")
        if not self.ok and self.fix:
            lines.append(f"  修：{self.fix}")
        return lines
