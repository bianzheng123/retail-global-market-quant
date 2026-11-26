# -*- coding: utf-8 -*-
"""benchmark.auto_fetch：对照基准的**自动补数执行器**（本包唯一的 subprocess 出口）。

`Index` 发现**文件级缺失**时调 `IndexDataSource.fetcher` → 这里起子进程跑既有入口 →
重新加载 → 仍缺才报错。防呆：

  · 已存在的文件**绝不重拉**（沿用 `fetch_index.py` 的「存在即跳过」语义）；
  · `allow_fetch` 参数 + 环境变量 `INDEX_AUTO_FETCH=0` 双重闸门；线上推理（`strict=False`）默认关；
  · 只尝试一次，不重试；补数前后打日志。

为什么走 subprocess 而不是 import：
  · `src/benchmark/` 是中立层，**不得 import** 策略包与 `data.sources`（红线 3）；
  · 入口（`scripts/fetch.py`）内部自带取数锁、限流、断点续传与契约校验，跑在子进程里还能保住
    `FETCH_TIMEOUT` 的超时保护；
  · 报错文案里的补数命令与台账/手册逐字一致，用户可直接复制执行。

各族的「补数命令」声明在 `official/fetch.py`（官方指数日线）与 `custom/fetch.py`（自建池成分），
本模块只提供通用执行器。
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Sequence

#: 仓库根（补数子进程的工作目录）
WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: 全局自动补数开关：`0 / false / no / off` = 关闭（缺省开启）
FETCH_ENV = "INDEX_AUTO_FETCH"

#: 单次补数子进程超时（秒）。`scripts/fetch.py build --benchmark smallFreeCapLiq` 要重算 16 年日频基准池
#: （实测约 3~5s，含宽表 ensure），留足时间给首次建宽表的情形
FETCH_TIMEOUT = 3600


def fetch_enabled() -> bool:
    """全局开关：`INDEX_AUTO_FETCH=0` 时一律不联网。"""
    return str(os.environ.get(FETCH_ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def run_fetch_cmd(args: Sequence[str], what: str) -> bool:
    """跑一个既有入口（subprocess）；返回是否成功。"""
    cmd = [sys.executable, *args]
    print(f"[index] 缺 {what} -> 调 {' '.join(args)}", flush=True)
    try:
        proc_result = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True,
                           timeout=FETCH_TIMEOUT)
    except subprocess.TimeoutExpired:
        print(f"[index] ⚠️ 补数超时（>{FETCH_TIMEOUT}s）：{' '.join(args)}", flush=True)
        return False
    except OSError as e:                      # 解释器/入口不存在等
        print(f"[index] ⚠️ 补数无法启动：{e}", flush=True)
        return False
    if proc_result.returncode != 0:
        tail = ((proc_result.stdout or "") + (proc_result.stderr or "")).strip().splitlines()[-5:]
        print(f"[index] ⚠️ 补数失败（exit={proc_result.returncode}）：" + " / ".join(tail), flush=True)
        return False
    return True


__all__ = ["FETCH_ENV", "FETCH_TIMEOUT", "WORKSPACE", "fetch_enabled", "run_fetch_cmd"]
