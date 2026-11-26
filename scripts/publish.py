#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
📌 文档同步点: docs/01_运维/训练运行_配置与执行命令.md @ DOC-ANCHOR:scripts/publish.py

publish：**把训练交付物 `predict.yaml` 从实验目录发布到线上 `predict/<策略名>/`**（唯一拷贝入口）。

## 为什么要有它

2026-11-12 起训练**只写实验目录**（`<实验>/predict.yaml`），不自动往 `predict/` 拷贝：
线上一旦被自动覆盖，出问题时无法回答「今天跑的是哪一版」。发布是**人的动作**：
先看 `--dry-run` 的校验结论，再决定是否真的放上去。

## 用法

```bash
# 1) 预演（只校验 + 打印，不动线上）
python scripts/publish.py experiment/keep/选股-美股-财报策略/美股_财报后趋势确认_赢家加仓 --dry-run

# 2) 发布（目标已存在时默认拒绝，防误覆盖）
python scripts/publish.py experiment/keep/选股-美股-财报策略/美股_财报后趋势确认_赢家加仓

# 3) 明确要覆盖线上那一版
python scripts/publish.py experiment/keep/选股-美股-财报策略/美股_财报后趋势确认_赢家加仓 --force

# 4) 换一个线上目录名（默认取 predict.yaml 的 name 字段）
python scripts/publish.py <实验目录> --name 美股_财报后趋势确认_赢家加仓

# 5) 看哪些实验目录已经有可发布的交付物
python scripts/publish.py --list
```

## 校验口径（发布前必须全过）

`common.util.predict_file.load_predict(deep=True)`：旧名报错 + 顶层白名单 + `name` 必填 +
`strategy_equity_selection.method` 已登记 + 该线自己的深度校验（池冻结 / 因子清单 / 择时档）。
另外检查实验目录有 `config_snapshot/`（缺了只**告警**：它记录「这版是用哪套门槛跑的」，
历史实验可能本来就没有，不该因此卡住发布）。

## 不做什么

* 不训练、不重出交付物（那是 `python train.py --config <实验>/train.yaml`）；
* 不改任何登记表（2026-11-13 起策略清单 = `predict/*/predict.yaml`，**目录即登记**：
  发布完这一条就自动参与推理，不需要再改配置）；
* 不删旧目录（覆盖用 `--force`，下线策略由人手工处理）。
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util import predict_file as pf          # noqa: E402
from data.store import paths as data_config        # noqa: E402

WS = data_config.WORKSPACE


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, WS)
    except ValueError:
        return str(path)


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(WS, path)


def _snapshot_state(exp_dir: str) -> str:
    """实验目录的配置快照状态（只用于告警，不阻断发布）。"""
    snap = os.path.join(exp_dir, "config_snapshot", "config")
    return "有" if os.path.isdir(snap) else "无（历史实验可能本来就没有）"


def list_ready(root: str = "") -> int:
    """列出 `experiment/**/predict.yaml`（按修改时间倒序）；返回条数。"""
    pattern = os.path.join(_abs(root or "experiment"), "**", pf.PREDICT_FILE)
    found = []
    for path in glob.glob(pattern, recursive=True):
        if os.path.basename(os.path.dirname(path)) == "config_snapshot":
            continue
        found.append((os.path.getmtime(path), path))
    if not found:
        print(f"[publish] 没找到任何 {pf.PREDICT_FILE}（训练收尾才会产出）："
              f"先跑 python train.py --config <实验>/{pf.TRAIN_FILE}")
        return 0
    print(f"[publish] 可发布交付物 {len(found)} 份（按最近修改排序）：")
    for mtime, path in sorted(found, reverse=True):
        try:
            rec = pf.load_predict(path, deep=True)
            state = f"{rec.get('name')} / {pf.method_of(rec)}"
        except SystemExit as exc:
            state = f"⚠️ 校验未通过：{str(exc).splitlines()[0]}"
        print(f"  {_rel(path)}\n      → {state}")
    return len(found)


def publish(exp_dir: str, *, name: str = "", dry_run: bool = False,
            force: bool = False, root: str = "") -> str:
    """校验并拷贝 `<实验>/predict.yaml` → `predict/<策略名>/predict.yaml`；返回目标路径。"""
    exp_dir = _abs(exp_dir)
    src = os.path.join(exp_dir, pf.PREDICT_FILE)
    if not os.path.exists(src):
        raise SystemExit(
            f"[publish] 实验目录里没有 {pf.PREDICT_FILE}：{src}\n"
            f"  先训练（它会顺带产出交付物）：python train.py --config "
            f"{_rel(os.path.join(exp_dir, pf.TRAIN_FILE))}")

    rec = pf.load_predict(src, deep=True)          # 校验不过直接 SystemExit
    strategy = str(name or rec.get("name") or "").strip()
    if not strategy:
        raise SystemExit(f"[publish] {_rel(src)} 缺 name，且没给 --name：无法确定线上目录名")

    root = _abs(root or "predict")
    dst_dir = os.path.join(root, strategy)
    dst = os.path.join(dst_dir, pf.PREDICT_FILE)
    exists = os.path.exists(dst)

    print(f"[publish] 源：{_rel(src)}（{pf.method_of(rec)}）")
    print(f"[publish] 目标：{_rel(dst)}" + ("（已存在）" if exists else "（新建）"))
    print(f"[publish] 配置快照：{_snapshot_state(exp_dir)}")

    if exists and not force:
        raise SystemExit(
            f"[publish] 目标已存在，默认不覆盖：{_rel(dst)}\n"
            f"  确认要覆盖线上这一版：加 --force\n"
            f"  只想看结论：加 --dry-run")
    if dry_run:
        print("[publish] --dry-run：校验通过，未写任何文件")
        return dst

    os.makedirs(dst_dir, exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)                            # 原子替换：中断不会留下半个交付物
    print(f"[publish] 已发布 → {_rel(dst)}")
    print("[publish] 下一步：python predict.py --strategy "
          f"{strategy}（或等定时器）；确认无误后可提交 predict/{strategy}/")
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=f"把 <实验>/{pf.PREDICT_FILE} 发布到 predict/<策略名>/{pf.PREDICT_FILE}")
    ap.add_argument("experiment", nargs="?", default="",
                    help="实验目录（如 experiment/keep/选股-美股-财报策略/美股_财报后趋势确认_赢家加仓）")
    ap.add_argument("--name", default="", help="线上目录名（缺省取交付物的 name 字段）")
    ap.add_argument("--root", default="", help="线上根目录（缺省 <ws>/predict）")
    ap.add_argument("--dry-run", action="store_true", help="只校验并打印，不写文件")
    ap.add_argument("--force", action="store_true", help="目标已存在时允许覆盖")
    ap.add_argument("--list", action="store_true", help="列出所有实验目录里的可发布交付物")
    args = ap.parse_args(argv)

    if args.list:
        return 0 if list_ready(args.root) else 1
    if not args.experiment:
        ap.error("需要实验目录（或用 --list 查看可发布项）")
    publish(args.experiment, name=args.name, dry_run=args.dry_run,
            force=args.force, root=args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
