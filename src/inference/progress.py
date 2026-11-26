# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md @ DOC-ANCHOR: inference/progress.py

progress：**推理进度的两条链打印**（表现层，由入口注入；内核不打印）。

## 为什么单独成模块

`orchestrator.run_daily_signals` 的契约是「无落盘 / 无打印 / 无发信」——
它被 `predict_replay.py`（复现历史）、`scripts/predict_holdings.py`（看持仓）、
`predict.py`（生产）共用，打印与否只能是**入口的决定**。所以打印被收成一个可注入对象：

    run_daily_signals(..., progress=StageLogger())    # 生产 / 手动查看
    run_daily_signals(..., progress=None)             # 复现链路，输出与改造前逐位一致

## 两条链（用户 2026-11-15 口径：不能混着念）

| 链 | 前缀 | 回答什么 |
|---|---|---|
| **推理链**（4 段） | `[推理 k/4]` | 模型今天跑到哪一步了：构建基础板块池 → 抓取数据 → 计算因子 → 计算候选股 |
| **抓数链**（n 步） | `[抓数 i/n]` | 「抓取数据」这一段内部，逐步骤进行到第几步（拉取元数据 / 抓取估值 / 抓取日线行情 …） |

输出样例：

    [推理 1/4] 构建基础板块池（cn_main∪cn_gem）… 完成 0.1s
    [推理 2/4] 抓取数据 …
      [抓数 1/9] 拉取元数据（meta）
      [抓数 3/9] 抓取估值（mv）
      [抓数 4/9] 抓取日线行情（kline）
    [推理 3/4] 计算因子（补齐因子面板 + 在线 IC）… 完成 12.3s
    [推理 4/4] 计算候选股（池内筛选 → 打分 → 取前 N）… 完成 0.4s

## 几条硬约定

- **逐行追加**，不依赖 `\\r` 覆写：重定向到日志文件 / systemd journal 时与终端一致，且可 grep；
- 子步骤行**不猜耗时**：`[抓数 i/n]` 只报「进行到第几步 + 这一步在做什么」，
  每步真实耗时由 `data/refresh.py` 自己的完成行给出（两处不重复计时）；
- 失败行 `✗` 与完成行 `完成 Xs` 同级缩进，出事时一眼能定位是哪一段；
- `emit` 可注入（默认 `print`），测试用列表收集即可断言格式。
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional

#: 推理四阶段的显示名（**动词 + 名词**：说明这一步在做什么，而不是只报数据对象名）
STAGES: Dict[int, str] = {
    1: "构建基础板块池",
    2: "抓取数据",
    3: "计算因子",
    4: "计算候选股",
}


class StageLogger:
    """四阶段进度打印（入口注入）。

    `emit`：单行输出函数（默认 `print`；测试传 `lines.append`）。
    `total`：阶段总数（固定 4；保留参数是为了让「k/4」这个分母只有一处定义）。
    """

    def __init__(self, emit: Callable[[str], None] = print, total: int = 4) -> None:
        self.emit = emit
        self.total = int(total)
        self._t0: Dict[int, float] = {}
        self._note: Dict[int, str] = {}

    # ---- 内部 ---------------------------------------------------------- #
    def _head(self, stage: int) -> str:
        name = STAGES.get(int(stage)) or f"阶段{stage}"
        return f"[推理 {int(stage)}/{self.total}] {name}"

    # ---- 对外 ---------------------------------------------------------- #
    def start(self, stage: int, note: str = "") -> None:
        """某个阶段开始（记起点时间；`note` 用于补充范围，如板块名）。"""
        self._t0[int(stage)] = time.perf_counter()
        self._note[int(stage)] = str(note or "")
        tail = f"（{note}）" if note else ""
        self.emit(f"{self._head(stage)}{tail} …")

    def step(self, i: int, n: int, label: str) -> None:
        """抓数链的子步骤（「进行到第几步」）。`label` 由调用方给（动词+名词+key）。"""
        self.emit(f"  [抓数 {int(i)}/{int(n)}] {label}")

    def done(self, stage: int, note: str = "") -> None:
        """某个阶段完成（打印本段耗时）。`note` 缺省沿用 `start` 时的那一句。"""
        t0 = self._t0.pop(int(stage), None)
        note = str(note or self._note.pop(int(stage), "") or "")
        tail = f"（{note}）" if note else ""
        sec = "" if t0 is None else f" … 完成 {time.perf_counter() - t0:.1f}s"
        self.emit(f"{self._head(stage)}{tail}{sec}")

    def fail(self, stage: int, reason: str) -> None:
        """某个阶段失败（保留原因首行，其余交给调用方的错误输出）。"""
        self._t0.pop(int(stage), None)
        note = str(self._note.pop(int(stage), "") or "")
        first = str(reason or "（无原因）").strip().splitlines()[0]
        tail = f"（{note}）" if note else ""
        self.emit(f"{self._head(stage)}{tail} … ✗ {first}")

    def skip(self, stage: int, why: str = "--no-fetch") -> None:
        """某个阶段跳过（`--no-fetch` / 无需求）。"""
        self._t0.pop(int(stage), None)
        self._note.pop(int(stage), None)
        self.emit(f"{self._head(stage)} … 跳过（{why}）")


def as_emitter(emit: Optional[Callable[[str], None]] = None) -> StageLogger:
    """便捷构造：`progress=True/print/callable` 都由入口决定传什么，这里只做归一。"""
    return StageLogger(emit=emit or print)


__all__ = ["STAGES", "StageLogger", "as_emitter"]
