#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
**只补跑因子 IC 在线衰减监控**（每日推理链路第 4 步的人工重跑分支）。

为什么不放在根 `predict.py`：推理入口收敛为「固定链路 + `--strategy` / `--no-mail`」
（2026-11-02），`--through` / `--out-dir` 这类**只服务人工回补**的开关不该长在每日链路上
（18:30 定时任务永远用不上它们，却要跟着一起解析）。本文件是单一职责的调试入口：
**不抓数、不选股、不发持仓邮件**，只重算 IC 并落盘（必要时发 IC 衰减告警信）。

    python test/predict_ic.py                                     # 补跑 predict/ 下全部策略
    python test/predict_ic.py --strategy experiment/<实验>/predict.yaml
    python test/predict_ic.py --strategy <...> --through 20261027  # 只算到该交易日
    python test/predict_ic.py --strategy <...> --out-dir <目录>     # IC 产物落别处
    python test/predict_ic.py --strategy <...> --no-mail           # 只落盘，不发告警信

策略解析与 `predict.py` **共用一份实现**（`predict/registry.py::resolve_targets`）：
不传 `--strategy` = `predict/` 下全部登记策略，传了 = 只这一份（相对路径按工作区根解析）。

产物（缺省 `<predict.yaml 所在目录>/result/live_ic/`）：`ic_history.csv`（增量续算）/
`summary_<date>.csv` / `summary_latest.json`，口径见 `src/equity_selection/multifactor/predict/ic.py`。

失败语义（与每日链路一致）：单份策略失败只打印并继续跑其余策略；**全部失败才非零退出**，
方便脚本化调用时判断「这次补跑到底有没有成功」。

本文件名不以 `test_` 开头，因此**不被 `test/run_all.py` 递归收集**（与 `test/stages.py` /
`test/report.py` 同类：调试入口，不是自检用例）。
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))          # test/
_WS = os.path.dirname(_HERE)                                # 工作区根
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from equity_selection.multifactor.predict import ic as live_ic  # noqa: E402
from equity_selection.multifactor.predict import registry as live_registry  # noqa: E402


def run_one(strategy_path, through=None, out_dir=None, no_mail=False):
    """对一份策略跑一次 IC 监控；返回失败说明（成功返回 None）。"""
    payload = live_ic.run_ic(strategy_path, through=through, out_dir=out_dir,
                          notify=not no_mail)
    print("[predict_ic] %d 个因子 / %d 个告警（forward %s 日，截止 %s）"
          % (payload.get("n_factors", 0), payload.get("n_alert", 0),
             payload.get("forward_days", ""), payload.get("through", "")), flush=True)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="test/predict_ic.py",
        description="只补跑因子 IC 监控（不抓数、不选股、不发持仓邮件）；每日链路见 predict.py",
        epilog="产物缺省落 <predict.yaml 所在目录>/result/live_ic/；"
               "全部策略失败时退出码非 0。")
    ap.add_argument("--strategy", default=None,
                    help="只补跑这一份策略契约（缺省 = predict/ 下全部登记策略；"
                         "相对路径按工作区根解析）")
    ap.add_argument("--through", default=None,
                    help="只算到该交易日（YYYYMMDD；缺省算到面板最后一个有未来收益的交易日）")
    ap.add_argument("--out-dir", default=None,
                    help="IC 产物目录（缺省 <predict.yaml 所在目录>/result/live_ic）")
    ap.add_argument("--no-mail", action="store_true",
                    help="只落盘，不发 IC 衰减告警邮件")
    args = ap.parse_args(argv)

    targets = live_registry.resolve_targets(args.strategy)
    print("[predict_ic] 策略 %d 条%s%s"
          % (len(targets),
             "，截止 " + args.through if args.through else "",
             "，只落盘不发信" if args.no_mail else ""), flush=True)

    failures = []
    for path in targets:
        name = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
        print(f"\n[predict_ic] ===== IC 监控 {name} =====", flush=True)
        try:
            run_one(path, through=args.through, out_dir=args.out_dir, no_mail=args.no_mail)
        except SystemExit as e:
            failures.append((name, str(e)))
            print(f"[predict_ic] ✗ {name}：{e}", flush=True)
        except Exception as e:  # noqa: BLE001 —— 调试入口：单份异常不打断其余策略
            failures.append((name, f"{type(e).__name__}：{e}"))
            print(f"[predict_ic] ✗ {name}：{type(e).__name__}：{e}", flush=True)

    print("\n[predict_ic] ===== 汇总 =====", flush=True)
    print("[predict_ic] 策略 %d 条，成功 %d，失败 %d"
          % (len(targets), len(targets) - len(failures), len(failures)), flush=True)
    for name, err in failures:
        print("   ✗ %s：%s" % (name, err), flush=True)
    return 1 if failures and len(failures) == len(targets) else 0


if __name__ == "__main__":
    raise SystemExit(main())
