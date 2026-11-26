# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/运维与运行手册.md（§1.8「监控发射器与本地看板」；`common/util` 不参与
smoke 锚点扫描，故此处不写 `DOC-ANCHOR` 路径）

`common.util.monitor`：训练侧**旁路监控发射器**——把「因子算完的 IC/ICIR」「跑到第几步」
「组合配置的性能」追加到**集中监控目录**，供本地看板（`equity_selection/multifactor/monitor/`，
入口 `scripts/dashboard/app.py`）轮询读取。

**为什么在 `common/util`（2026-11-23 下沉）**：两条多因子线都要发事件——
选股（`equity_selection/multifactor/`）与择时（`timings/` 是中立层，红线禁止 import 策略层）。
`common/util` 是唯一「任意层可 import、且只准依赖标准库」的基础设施入口，
因此发射器放这里，两条线共用同一份实现。

## 事件流

```text
$QUANT_MONITOR_ROOT（缺省 ~/quant_monitor）/runs/<时间戳>_<pid>_<实验名>.jsonl
```

一次运行一个文件、append-only、每行一个 JSON 事件（`kind` 区分）；每条事件的 `line` 字段
标识来源策略线（`multifactor` 选股 / `timing` 择时，缺省 `multifactor`）：

| kind | 什么时候发 | 谁发 | 看板怎么用 |
|---|---|---|---|
| `run_start` | 训练开跑 | `multifactor/stages.run_stages`、`index/study.run_index_strategy` | 运行中项目卡片（配置 / 区间 / 池 / 标的） |
| `stage` | 每个阶段开跑 | `multifactor/stages.step1..step7` | 当前阶段进度条（s1→s7） |
| `factor_ic` | s3 每个因子算完（逐因子流式）/ 最终判定各发一次 | 选股 `multifactor/s3_single_filter/screening`；择时 `timings/s3_single_filter/screening` | 因子 IC/ICIR 表（按 category 分组） |
| `factor_yearly` | 选股 s3 稳定性算完（逐自然年） | `multifactor/s3_single_filter/screening` | 因子逐年 IC 维度 |
| `factor_metrics` | s3 全部收口 | 选股 / 择时各自的 s3 | 单因子**全指标快照**（选股：IC/ICIR/双口径/覆盖率/AR1/换手率/持仓数 + `stab_*` + `strat_*` + `by_freq`；择时：IC/ICIR/NW-t/胜率/有效观测/`stab_*`/`strat_*`/`trad_*`） |
| `combo_perf` | 选股 s6 回测收尾 | `stages.step6_backtest` | 因子组合配置性能（年化/MDD/超额） |
| `combo_fold` | 同上（逐折训练/验证/测试窗） | `stages.step6_backtest` | 样本内/样本外分段 |
| `combo_ic` | 同上（组合合成 IC 训练段/测试段） | `stages.step6_backtest` | 组合层面 IC/ICIR 分段 |
| `run_end` | 运行结束（成功/失败） | 两个编排入口 | 收尾状态 |

## 三条硬约束

1. **fail-soft**：任何异常只 WARN 一次、绝不向上抛 —— 监控是旁路，不能成为训练故障源；
2. **append-only / O(1)**：一次运行一个文件、每事件一次追加写，无锁竞争、无逐日逐股循环
   （红线 9）；事件体积与因子数线性相关（600 因子的 `factor_ic` 约 300KB）；
3. **不改口径**：字段一律**照抄**产物已有列（`ic_mean` / `icir` / `nw_t` / `pass` …），
   本模块不做任何计算 —— 看板上的数字必须与 `result/` 里的表逐位一致。

## 目录口径

绝对路径（主仓 / `.worktrees/*` 副本 / `~/retail-ashare-quant` 生产副本都写同一处）：
环境变量 `QUANT_MONITOR_ROOT` 优先，缺省 `~/quant_monitor`。

**删目录等价于清空看板历史**（不影响任何训练产物）；`runs/` 下按 mtime 自然排序。
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
from typing import Any, Mapping

#: 集中监控目录的环境变量名（训练侧与看板共用同一个开关）
ENV_ROOT = "QUANT_MONITOR_ROOT"

#: 策略线标识（事件的 `line` 字段；看板按它分 Tab）
LINE_MULTIFACTOR = "multifactor"
LINE_TIMING = "timing"

#: 缺省集中目录：**绝对路径**，保证主仓 / worktree 副本 / 生产副本写到同一处
DEFAULT_ROOT = os.path.expanduser("~/quant_monitor")

#: 当前运行上下文（`begin_run` / `ensure_run` 写入；随每条事件一起落盘）
_CTX: dict[str, Any] = {}

#: 运行文件状态（惰性创建：第一次 emit 才建文件，避免空运行留下空文件）
_STATE: dict[str, Any] = {"path": "", "run_id": "", "warned": False}

_LOCK = threading.Lock()

# --------------------------------------------------------------------------- #
# 目录与上下文
# --------------------------------------------------------------------------- #
def monitor_root() -> str:
    """集中监控目录：`QUANT_MONITOR_ROOT` 优先，缺省 `~/quant_monitor`（绝对路径）。"""
    raw = os.environ.get(ENV_ROOT) or DEFAULT_ROOT
    return os.path.abspath(os.path.expanduser(raw))

def runs_dir() -> str:
    """运行事件流目录 `<root>/runs/`。"""
    return os.path.join(monitor_root(), "runs")

def begin_run(**ctx: Any) -> None:
    """开始一次运行：清空上下文，让下一次 `emit` 新建 jsonl 文件。

    参数（全部可选，多余的键原样带进每条事件）：
        line / experiment / config / result_dir / workspace / fold / ...
    `line` 标识策略线：`"multifactor"`（选股，缺省）/ `"timing"`（择时）；
    看板按它分 Tab，旧事件缺该字段按 `multifactor` 处理。
    """
    with _LOCK:
        _CTX.clear()
        _CTX.update({key: value for key, value in ctx.items() if value is not None})
        _CTX.setdefault("started", _now())
        _CTX.setdefault("line", LINE_MULTIFACTOR)
        _STATE["path"] = ""
        _STATE["run_id"] = ""

def ensure_run(**ctx: Any) -> None:
    """补全缺失的上下文（**不新建文件**）：已由 `begin_run` 开的运行只填空键。

    用途：单步执行（`test/stages.py <yaml> s3`）没有 `run_stages` 开跑，
    由 s3 自己把「属于哪个实验 / 哪个产物目录」补给当前运行。
    """
    with _LOCK:
        for key, value in ctx.items():
            if value is not None and not _CTX.get(key):
                _CTX[key] = value
        _CTX.setdefault("line", LINE_MULTIFACTOR)

def clear() -> None:
    """清空上下文与当前文件（测试用；不改磁盘上的历史事件文件）。"""
    with _LOCK:
        _CTX.clear()
        _STATE.update(path="", run_id="", warned=False)

# --------------------------------------------------------------------------- #
# 发射
# --------------------------------------------------------------------------- #
def emit(event: str, **fields: Any) -> None:
    """追加一行事件（fail-soft：异常只 WARN 一次，绝不中断训练）。

    参数
    ----
    event
        事件类型（见模块 docstring 的表）；不认识的类型看板会忽略。
        **形参名不叫 `kind`**：事件负载里本身就有 `kind` 字段（因子大类），
        同名会把业务字段挤成「重复参数」。
    **fields
        事件字段；值可以是 numpy/pandas 标量（由 `_clean` 归一成 JSON 原生类型）。
    """
    try:
        with _LOCK:
            _CTX.setdefault("started", _now())
            path = _run_file()
            record: dict[str, Any] = {
                "ts": _now(),
                "run_id": _STATE["run_id"],
                "pid": os.getpid(),
                "started": _CTX.get("started", ""),
                **{key: value for key, value in _CTX.items() if key != "started"},
                **fields,
                # 事件类型**最后写**：负载里即使出现同名列也不会把类型挤掉
                "kind": str(event),
            }
            line = json.dumps(_clean(record), ensure_ascii=False) + "\n"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
    except Exception as exc:                     # noqa: BLE001 —— 监控不得影响训练
        _warn_once(exc)

# --------------------------------------------------------------------------- #
# 内部
# --------------------------------------------------------------------------- #
def _now() -> str:
    """本地时间（秒级 ISO）：`2026-11-23T14:05:01`。"""
    return time.strftime("%Y-%m-%dT%H:%M:%S")

def _slug(text: Any) -> str:
    """实验名 → 文件名片段（保留中英文与数字，其余压成下划线）。"""
    raw = str(text or "").strip() or "run"
    raw = re.sub(r"[\\/:*?\"<>|\s]+", "_", raw)
    raw = re.sub(r"_+", "_", raw).strip("_")
    return (raw or "run")[:60]

def _run_file() -> str:
    """当前运行的事件文件（首次调用时创建文件路径，不预建空文件）。"""
    if _STATE["path"]:
        return str(_STATE["path"])
    root = runs_dir()
    os.makedirs(root, exist_ok=True)
    stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}_{_slug(_CTX.get('experiment'))}"
    path = os.path.join(root, stem + ".jsonl")
    _STATE["path"], _STATE["run_id"] = path, stem
    return path

def _clean(value: Any) -> Any:
    """任意值 → JSON 原生类型（numpy/pandas 标量取 `.item()`；NaN/Inf → None）。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_clean(item) for item in value]
    item = getattr(value, "item", None)        # numpy / pandas 标量
    if callable(item):
        try:
            return _clean(item())
        except Exception:                       # noqa: BLE001
            return str(value)
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        try:
            return isoformat()
        except Exception:                       # noqa: BLE001
            return str(value)
    return str(value)

def _warn_once(exc: Exception) -> None:
    """写盘失败只提示一次（训练继续；集中目录可能是别的机器/不可写）。"""
    if _STATE["warned"]:
        return
    _STATE["warned"] = True
    print(f"[monitor] ⚠️ 监控事件写入失败（不影响训练）：{exc}", file=sys.stderr, flush=True)

__all__ = ["ENV_ROOT", "DEFAULT_ROOT", "LINE_MULTIFACTOR", "LINE_TIMING",
           "monitor_root", "runs_dir", "begin_run", "ensure_run", "emit", "clear"]
