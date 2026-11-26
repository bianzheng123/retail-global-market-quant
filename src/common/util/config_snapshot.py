# -*- coding: utf-8 -*-
"""util/config_snapshot：**四条运行线共用的配置快照工具**（整棵 `config/` 备份 + manifest 索引）。

口径见 `docs/03_策略研究/训练_配置与执行链路.md`「开跑前的训练参数快照」章（`TrainInputs` 小节与择时小节）。

## 为什么要这一层

阈值真身散在根 `config/` 的多份 YAML（清单见 `config/README.md` 的目录表；本文不复制那份清单，
以免目录一改这里就过期），**任何一条运行线的产物都由「当时那套门槛」决定**，所以每次开跑都要
把当时生效的整棵树留痕，否则半个月后无法回答「这组净值是用哪套门槛跑出来的」。

四条线（选股 `train.py` / 择时 `timings.py` / 合体 `train.yaml` 带 `strategy_timings.items` /
财报事件 `train.py --config <train.yaml>`）**共用本模块**，不各自实现：

| 运行线 | 调用方 | `entry` |
|---|---|---|
| 选股 / 合体 | `equity_selection/multifactor/stages.py::run_stages` | `train` |
| 择时 | `index/study.py::run_index_strategy` | `benchmark` |
| 财报事件 | `equity_selection/earnings_event/event_run.py::backtest` | `earnings` |

放 `util/` 而不是某个策略包：`common.util` 是唯一无依赖的中立层（红线 3「共享能力留 `src/`」），
且配置唯一装载器 `util/params.py` 就在同层，快照与装载天然同源。

## 落盘形态

```text
<实验目录>/                       # = result_dir 的父目录，四条线同一约定
└── config_snapshot/
    ├── config/                   # 开跑那一刻的整棵根 config/ 树（**唯一复现依据**）
    ├── manifest.json             # 索引：入口 / 实验 yaml 路径 / config_root / profile / 文件清单 / used_files / code
    ├── train.yaml                # 历史遗留（旧实现只备份 train.yaml 的产物），原样保留不再写
    └── history/
        ├── train_20261020-101500.yaml   # 历史遗留归档
        └── config_20261105-091233/      # 新口径：整树内容变化时归档旧树
```

## 三条硬口径

1. **必须在开跑第一步写**（第 ① 步之前）。跑一次几小时，收尾再拷会把「中途改过、本次没用过」
   的门槛记成本次生效的口径；放开头还能让中途崩溃/中断也留有备份。
2. **内容未变不重写**（按 sha256 逐文件比对）：目录 mtime 稳定，重跑不搅乱 git status，
   只更新 manifest 的 `updated_at` / `used_files`。
3. **内容有变则整棵旧树归档**到 `history/config_<旧 mtime>/`，`config_snapshot/config/` 恒等于
   **最近一次运行实际生效**的那套，历次跑过的每一版都留在 `history/`。

## manifest 与实际读到的是两件事

`config/` 是「复现所需的事实」（全量），`manifest.json::used_files` 是「本次真正 `params.load`
到了哪几份」的索引（由 `util/params.py` 的读登记埋点收集）。后者只用于排查，**收尾补写**
（`update_manifest_used`）是因为链路后段还会读配置，而快照在开头就已全量落地，故不影响复现。

子进程（s3 的 fork worker）里新读的配置不会回传父进程，`used_files` 因而不全——
同样不影响复现，因为整棵树在第一步已经落地。

## 失败模式

配置根缺失 / manifest 损坏 / 无法建目录：一律 `SystemExit` + 绝对路径 + 修复提示，
**不静默跳过**（静默跳过 = 留痕无声丢失，事后无从发现）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

from common.util import params as _params

#: 快照根目录名（实验目录下）
SNAPSHOT_DIRNAME = "config_snapshot"
#: 整棵配置树在快照目录里的落地名
TREE_DIRNAME = "config"
#: 索引文件名
MANIFEST_NAME = "manifest.json"
#: 历次归档目录名
HISTORY_DIRNAME = "history"

#: 允许的运行线标识（写进 manifest，供事后按入口筛选）
ENTRIES = ("train", "timings", "earnings", "index")

#: 拷树时忽略的模式（缓存不属配置事实）
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")


# --------------------------------------------------------------------------- #
# 路径：全部由实验目录派生（与 `stages` / `study` 的 exp_dir 同一约定）
# --------------------------------------------------------------------------- #
def config_snapshot_dir(exp_dir: str) -> str:
    """快照根目录 `<实验目录>/config_snapshot`（绝对路径）。"""
    return os.path.join(os.path.abspath(exp_dir), SNAPSHOT_DIRNAME)


def config_tree_dir(exp_dir: str) -> str:
    """整棵配置树的落地目录 `<实验目录>/config_snapshot/config`。"""
    return os.path.join(config_snapshot_dir(exp_dir), TREE_DIRNAME)


def manifest_path(exp_dir: str) -> str:
    """索引文件 `<实验目录>/config_snapshot/manifest.json`。"""
    return os.path.join(config_snapshot_dir(exp_dir), MANIFEST_NAME)


# --------------------------------------------------------------------------- #
# 内部工具：清单 / 哈希 / 归档 / manifest 读写
# --------------------------------------------------------------------------- #
def _sha256(path: str) -> str:
    """分块算 sha256（配置文件都很小，分块只为不把整份读进内存的坏习惯）。"""
    h = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_files(root: str) -> List[tuple]:
    """`root` 下全部普通文件 → [(相对路径（POSIX）, 绝对路径)]，按相对路径排序。

    跳过 `__pycache__` 与字节码：它们不是配置事实，进 manifest 只会让「内容是否变化」误判。
    """
    out: List[tuple] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(dir_name for dir_name in dirnames if dir_name != "__pycache__")
        for name in sorted(filenames):
            if name.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            out.append((rel, full))
    out.sort(key=lambda kv: kv[0])
    return out


def _inventory(root: str) -> List[Dict[str, Any]]:
    """配置树清单：`[{"path": 相对路径, "bytes": 字节数, "sha256": 摘要}]`（顺序稳定）。"""
    return [{"path": rel, "bytes": os.path.getsize(full), "sha256": _sha256(full)}
            for rel, full in _iter_files(root)]


def _load_manifest(path: str) -> Dict[str, Any]:
    """读已有 manifest；不存在返回 `{}`，内容损坏 → `SystemExit`（不许拿坏索引继续跑）。"""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as file_handle:
            payload = json.load(file_handle)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"[snapshot] manifest 无法解析：{path}（{exc}）\n"
            f"  修复：删掉该文件后重跑（配置树 `config_snapshot/config/` 不受影响），"
            f"或确认它没被手工改坏。") from exc
    if not isinstance(payload, dict):
        raise SystemExit(
            f"[snapshot] manifest 顶层必须是对象：{path}，得到 {type(payload).__name__}\n"
            f"  修复：删掉该文件后重跑。")
    return payload


def _write_manifest(exp_dir: str, payload: Dict[str, Any]) -> str:
    """写 manifest（UTF-8 / 两空格缩进 / 中文不转义，便于人读与 diff）。"""
    path = manifest_path(exp_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2, sort_keys=False)
        file_handle.write("\n")
    return path


def _legacy_files(snap_dir: str) -> List[str]:
    """快照根目录下的历史遗留文件（旧实现只平铺拷 `train.yaml`/`train.dev.yaml` 到这一层）。

    这些文件不参与新口径比对、也不删除——抹掉它就抹掉了旧实验「当时用的哪套门槛」。
    """
    known = {TREE_DIRNAME, MANIFEST_NAME, HISTORY_DIRNAME}
    if not os.path.isdir(snap_dir):
        return []
    return sorted(n for n in os.listdir(snap_dir)
                  if n not in known and os.path.isfile(os.path.join(snap_dir, n)))


def _archive_tree(tree: str, snap_dir: str) -> str:
    """把旧的整棵配置树移进 `history/config_<旧 mtime>/`，返回归档目录绝对路径。"""
    hist = os.path.join(snap_dir, HISTORY_DIRNAME)
    os.makedirs(hist, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(tree)))
    dst = os.path.join(hist, f"{TREE_DIRNAME}_{stamp}")
    # 同一秒内归档两次是可能的（自检/重跑）：加后缀而不是覆盖
    n = 1
    while os.path.exists(dst):
        n += 1
        dst = os.path.join(hist, f"{TREE_DIRNAME}_{stamp}-{n}")
    os.replace(tree, dst)
    return dst


def _used_rel(config_root: str) -> List[str]:
    """本次进程实际 `params.load` 到的配置 → 相对 `config_root` 的 POSIX 路径（外部路径保留绝对）。"""
    root = os.path.abspath(config_root)
    out: List[str] = []
    for raw in _params.loaded_files():
        part_name = os.path.abspath(raw)
        rel = os.path.relpath(part_name, root)
        item = part_name if rel.startswith("..") else rel.replace(os.sep, "/")
        if item not in out:
            out.append(item)
    return sorted(out)


def _rel_to_repo(path: str) -> str:
    """实验 yaml 的仓库相对路径（在仓库外则原样返回绝对路径）。"""
    full = os.path.abspath(path)
    repo = os.path.abspath(_params.REPO_ROOT)
    rel = os.path.relpath(full, repo)
    return full if rel.startswith("..") else rel.replace(os.sep, "/")


def _git(args: List[str], cwd: str, timeout: float = 5.0) -> str:
    """跑一条只读 git 命令，返回 stdout 去尾空白；任何异常 → 空串（**不抛错**）。"""
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                              text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.rstrip("\n")


def _git_state(repo_root: Optional[str] = None) -> Dict[str, Any]:
    """记录「这组数字是哪个代码状态跑出来的」：commit / branch / dirty / 改动摘要 / worktree。

    **为什么必须记**：`config/` 快照只回答「用的哪套阈值」，回答不了「用的哪版代码」。
    自由探索（改 `src/` 因子算子与回测逻辑）开跑一次后，同一份 `train.yaml` 在不同代码
    状态下会给出不同数值；没有 commit + 改动摘要在场，事后既无法复现，也无法回退到「当时那版」。

    **失败一律降级为空 dict，绝不抛错**：快照的职责是留痕，不该因为 git 缺失（沙箱镜像、
    导出目录）把整条链路打断。字段缺省时消费方按「未知代码状态」处理。
    """
    root = os.path.abspath(repo_root or _params.REPO_ROOT)
    if not os.path.isdir(root):
        return {}
    commit = _git(["rev-parse", "HEAD"], root)
    if not commit:                     # 不是 git 仓库 / git 不可用
        return {}
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    porcelain = _git(["status", "--porcelain"], root)
    diff = _git(["diff", "HEAD"], root, timeout=20.0)
    changed = [ln for ln in porcelain.splitlines() if ln.strip()]
    return {
        "commit": commit,
        "commit_short": commit[:12],
        "branch": branch,
        "dirty": bool(changed),
        "changed_files": len(changed),
        "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff else "",
        "worktree": root,
    }


# --------------------------------------------------------------------------- #
# 对外：开跑第一步写快照 / 收尾补 used_files
# --------------------------------------------------------------------------- #
def snapshot_config(exp_dir: str, *, entry: str,
                    source_yaml: Optional[str] = None) -> str:
    """把**开跑那一刻**的整棵根 `config/` 树 + `manifest.json` 落到实验目录，返回快照根目录。

    * `exp_dir`：实验目录（= `result_dir` 的父目录），四条线同一约定；
    * `entry`：运行线标识，只允许 `train` / `earnings` / `benchmark` / `timings`（写进 manifest，便于筛选；
  `timings` 为 2026-11-11 前已下线的 `timings.yaml` 预研线，仅留历史 manifest 兼容）；
    * `source_yaml`：本次跑的实验配置（`train.yaml` / `timings.yaml`）。
      **只记路径不复制**——它本来就在实验目录里即留痕；指向目录外时路径同样记进 manifest。

    内容与上次逐字节相同 → 不重写树，只刷新 `updated_at` / `used_files` / `entry`；
    有变化 → 旧树先归档到 `history/config_<旧 mtime>/`，再把新树原子落地。
    """
    if entry not in ENTRIES:
        raise SystemExit(
            f"[snapshot] entry={entry!r} 非法：可选 {list(ENTRIES)}（它是 manifest 里的运行线标识）")
    src_root = _params.config_root()
    if not os.path.isdir(src_root):
        raise SystemExit(
            f"[snapshot] 配置根目录不存在：{src_root}\n"
            f"  修复：确认根 `config/` 存在（整体换目录用环境变量 {_params.CONFIG_DIR_ENV}）；"
            f"配置快照是本实验「当时用的哪套门槛」的唯一留痕，不允许静默跳过。")

    snap_dir = config_snapshot_dir(exp_dir)
    tree = config_tree_dir(exp_dir)
    mp = manifest_path(exp_dir)
    os.makedirs(snap_dir, exist_ok=True)

    inventory = _inventory(src_root)
    old = _load_manifest(mp)
    archived = ""
    same = (bool(old.get("config_files")) and old.get("config_files") == inventory
            and os.path.isdir(tree))

    if not same:
        if os.path.isdir(tree):
            archived = _archive_tree(tree, snap_dir)
            print(f"[snapshot] 旧配置快照已归档 -> {archived}", flush=True)
        temp_path = tree + ".tmp"
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)
        shutil.copytree(src_root, temp_path, ignore=_IGNORE)
        os.replace(temp_path, tree)      # 原子替换：中断不会留下半棵树冒充「本次生效」

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    created = (old.get("created_at") if same and old.get("created_at") else now)
    payload: Dict[str, Any] = {
        "entry": entry,
        "experiment_yaml": os.path.abspath(source_yaml) if source_yaml else "",
        "experiment_yaml_rel": _rel_to_repo(source_yaml) if source_yaml else "",
        "config_root": src_root,
        "profile": _params.profile(),
        "created_at": created,
        "updated_at": now,
        "config_files": inventory,
        "used_files": _used_rel(src_root),
        "legacy_files": _legacy_files(snap_dir),
        "archived": archived,
        # 代码版本绑定（cmd 2026-11-07）：改 src/ 做自由探索时，光有 config 快照无法复现
        "code": _git_state(),
    }
    path = _write_manifest(exp_dir, payload)
    if same:
        print(f"[snapshot] 配置未变（{len(inventory)} 份），仅刷新 {path}", flush=True)
    else:
        print(f"[snapshot] 配置快照 {src_root} -> {tree}（{len(inventory)} 份）"
              f"｜索引 {path}", flush=True)
    return snap_dir


def update_manifest_used(exp_dir: str) -> str:
    """**收尾**补写 `used_files`（只更新 manifest，**不重拷配置树**）。

    为什么只补索引不重拷：快照在开跑第一步已全量落地，收尾重拷会把「跑到一半被改过的配置」
    混进「开跑时生效的配置」，破坏留痕。这里只把后段步骤新读到的文件名补进索引。
    返回 manifest 绝对路径；manifest 不存在（快照没跑）时打印警告并返回空串——跑到几小时的
    末尾不该因为索引缺失丢掉整轮结果。
    """
    mp = manifest_path(exp_dir)
    payload = _load_manifest(mp)
    if not payload:
        print(f"[snapshot] 警告：{mp} 不存在，used_files 未补写（配置快照未执行？）", flush=True)
        return ""
    payload["used_files"] = _used_rel(str(payload.get("config_root") or _params.config_root()))
    payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return _write_manifest(exp_dir, payload)


__all__ = [
    "SNAPSHOT_DIRNAME", "TREE_DIRNAME", "MANIFEST_NAME", "HISTORY_DIRNAME", "ENTRIES",
    "config_snapshot_dir", "config_tree_dir", "manifest_path",
    "snapshot_config", "update_manifest_used",
]
