#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多因子策略监控看板——**薄入口**（业务主干在 `src/`，这里只有 CLI 与 serve）。

主干位置：`src/equity_selection/multifactor/monitor/`
（`store.py` 事件聚合 / `proc_scan.py` 进程扫描 / `server.py` 的 `create_app()` / `static/` 前端）；
事件发射器在 `src/common/util/monitor.py`（两条多因子线共用）。本文件**只做三件事**：
把 `src/` 放进 `sys.path`、解析 `--host/--port`、`uvicorn.run(create_app())`。

    .venv/bin/python scripts/dashboard/app.py                 # http://127.0.0.1:8600
    .venv/bin/python scripts/dashboard/app.py --port 8610

常驻：`systemctl --user enable --now quant-dashboard`（unit 模板同目录 `quant-dashboard.service`）。
只读边界见 `monitor/server.py` 的模块说明。
"""
from __future__ import annotations

import argparse
import os
import sys

_WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util.monitor import monitor_root                        # noqa: E402
from data.store import factor_inspect as factor_source              # noqa: E402
from equity_selection.multifactor.monitor.server import create_app  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """启动本地看板（默认只监听 127.0.0.1，不对外暴露）。"""
    ap = argparse.ArgumentParser(prog="dashboard", description="多因子策略监控看板（只读本地服务）")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（缺省 127.0.0.1）")
    ap.add_argument("--port", type=int, default=8600, help="监听端口（缺省 8600）")
    args = ap.parse_args(argv)
    import uvicorn

    print(f"[dashboard] 集中监控目录 {monitor_root()}", flush=True)
    print(f"[dashboard] 因子数据源 {factor_source.__name__}（config 声明 + data/cache）", flush=True)
    print(f"[dashboard] http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(factor_source=factor_source), host=args.host, port=args.port,
                log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
