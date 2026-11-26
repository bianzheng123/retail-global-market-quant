# -*- coding: utf-8 -*-
"""validation/experiment_folder：**实验目录**（路径派生 + 配置快照）。

📌 文档同步点: docs/02_开发infra/模块_回测配置与因子面板.md @ DOC-ANCHOR: validation/experiment_folder.py

```text
<实验目录>/
├── result/            ← 结果（metrics.json、逐阶段产物表）
├── doc/               ← 人读报告（报告_<标题>.html）
└── config_snapshot/   ← 整棵根 config/ 的备份 + manifest.json（阈值留痕）
```

一次运行只认一个目录，`result/` / `doc/` / `config_snapshot/` 都由它派生。

中间态说明：`resolve_run_paths(spec)`（把 `out` / 实验名 / 方法名解析成目录）仍在
`io/paths.py`，三条策略线暂时仍用它；本类先承接「三个目录 + 两次快照」这四件事，
待 `io/` 整包下线时把 `resolve_run_paths` 的解析结果直接喂给 `ExperimentFolder(root=...)`。
"""
from __future__ import annotations

from dataclasses import dataclass

import os
from typing import Any

#: 三个子目录名（改这里等于改所有产物的位置，必须同步 `docs/01_运维/数据_数据集清单_目录级.md` 与台账）
RESULT_DIRNAME = "result"
DOC_DIRNAME = "doc"
SNAPSHOT_DIRNAME = "config_snapshot"


class ExperimentFolder:
    """一次运行的实验目录（路径派生 + 配置快照）。

    职责
    ----
    ① 路径派生：`result/`、`doc/`、`config_snapshot/` 三个目录
    ② 建目录：开跑前把三处目录补齐（幂等）
    ③ 配置快照：开跑第一步备份整棵根 `config/` 树
    ④ 收尾：只补 `manifest.json::used_files`，不重拷配置树

    输入输出
        构造只收一个参数 `root`（实验目录）；三个子目录由它派生。
        `snapshot_config()` / `finish_snapshot()` 返回快照目录路径。

    谁调用它
        `structs.strategy.strategy.Strategy`（构造时注入，`store()` 落盘用）；
        三条策略线都不自己持有路径字段。

    明确不做什么
        不写业务文件（报告 / 摘要由 `store()` 落）、不建实验目录以外的目录、不判断实验结果好坏。

    必须同对象
        一次运行一个 `ExperimentFolder`：路径派生与快照必须指向同一个 `root`，
        拆成两个对象会出现「报告写 A、快照写 B」。
    """

    #: 实验目录（配置所在目录，绝对路径）
    root: str
    #: `<root>/result`
    result_dir: str
    #: `<root>/doc`
    doc_dir: str
    #: `<root>/config_snapshot`
    config_snapshot_dir: str

    def __init__(self, root: str) -> None:
        """只记 `root` 并派生三个子目录；不建目录、不拷配置（分别由下面两个方法做）。"""
        if not str(root or "").strip():
            raise ValueError("[ExperimentFolder] root 不能为空（一次运行必须有实验目录）")
        self.root = os.path.abspath(str(root))
        self.result_dir = os.path.join(self.root, RESULT_DIRNAME)
        self.doc_dir = os.path.join(self.root, DOC_DIRNAME)
        self.config_snapshot_dir = os.path.join(self.root, SNAPSHOT_DIRNAME)

    def ensure_dirs(self) -> "ExperimentFolder":
        """建齐 `result/` / `doc/` / `config_snapshot/`，返回自身（便于链式调用）。

        幂等：已存在的目录不动、不清理任何既有产物。
        """
        for path in (self.result_dir, self.doc_dir, self.config_snapshot_dir):
            os.makedirs(path, exist_ok=True)
        return self

    def snapshot_config(self) -> str:
        """**开跑第一步**：把整棵根 `config/` 树备份进 `config_snapshot/`，返回快照目录。

        为什么必须在开跑时做：一次跑几小时，收尾再拷会把中途改过的阈值误记成本次生效的口径。
        """
        

        self.ensure_dirs()
        return str(open_run(self._paths(), entry="",
                                     source_yaml=""))

    def finish_snapshot(self) -> str:
        """**收尾**：只补写 `config_snapshot/manifest.json::used_files`，不重拷配置树。"""
        

        return str(finish_run(self._paths()))

    # ------------------------------------------------------------------ #
    # 内部：与既有 RunPaths 的适配（`io/` 下线后这段一起删）
    # ------------------------------------------------------------------ #
    def _paths(self) -> Any:
        """构造本目录对应的 `RunPaths`（只为复用快照实现，不做路径派生）。"""
        
        return RunPaths(yaml_path="", name=self._name(), method="",
                        out_dir="", exp_dir=self.root, result_dir=self.result_dir,
                        doc_dir=self.doc_dir,
                        predict_path=os.path.join(self.root, "predict.yaml"),
                        config_snapshot_dir=self.config_snapshot_dir)

    def _name(self) -> str:
        return os.path.basename(self.root.rstrip(os.sep)) or "run"

    def __str__(self) -> str:
        """一行可读摘要：实验目录 · 三个子目录是否存在。"""
        flags = "".join("✓" if os.path.isdir(dir_path) else "·"
                        for dir_path in (self.result_dir, self.doc_dir, self.config_snapshot_dir))
        return f"ExperimentFolder · {self.root} · result/doc/config_snapshot=[{flags}]"


__all__ = ["ExperimentFolder"]


# --------------------------------------------------------------------------- #
# 配置快照的开跑 / 收尾（**2026-11-15 从 `equity_selection/io/snapshot.py` 迁入**）
#
# 口径：快照**永远**在开跑第一步（一次跑几小时，收尾再拷会把中途改过的阈值误记成本次口径）；
# 收尾只补 `manifest.json::used_files`，不重拷配置树；`entry` 统一取方法名，
# 便于事后回答「这份快照是哪条线跑的」。
# --------------------------------------------------------------------------- #

from common.util import config_snapshot as _snapshot  # noqa: E402
from common.util.predict_file import predict_path_of  # noqa: E402


#: 方法名 → 配置快照的 `entry` 标识（`common.util.config_snapshot` 的白名单是固定的，
#: 那边用「运行线」口径：多因子 = train、财报 = earnings、大盘 = index）。
ENTRY_OF_METHOD = {
    "multifactor": "train",
    "earnings_trend": "earnings",
    "index": "index",
}


def open_run(paths: RunPaths, *, entry: str = "", source_yaml: str = "") -> str:
    """开跑第一步：把整棵根 `config/` 树快照进 `<实验目录>/config_snapshot/`。

    返回快照根目录（细节见 `common.util.config_snapshot.snapshot_config`）。
    """
    ent = str(entry or ENTRY_OF_METHOD.get(paths.method, "train"))
    return _snapshot.snapshot_config(
        paths.exp_dir,
        entry=ent,
        source_yaml=str(source_yaml or paths.yaml_path or "") or None,
    )


def finish_run(paths: RunPaths) -> str:
    """收尾：只补写 `config_snapshot/manifest.json::used_files`（不重拷配置树）。"""
    return _snapshot.update_manifest_used(paths.exp_dir)


__all__ = ["open_run", "finish_run", "ENTRY_OF_METHOD"]


# --------------------------------------------------------------------------- #
# 路径派生（**2026-11-15 从 `validation/experiment_folder.py` 并入**）
#
# 口径不变：实验目录 = `<out>/<name>`；`result/` `doc/` `config_snapshot/` 三处只由本模块拼，
# 其它地方一律读 `ExperimentFolder` 的属性。`RunPaths` 保留为**值对象**（老调用点只读不拼）。
# --------------------------------------------------------------------------- #

RESULT_DIRNAME = "result"
#: 报告目录名（`doc`）与报告文件名模板（`报告_<标题>.html`）
DOC_DIRNAME = "doc"
REPORT_TEMPLATE = "报告_{title}.html"


@dataclass(frozen=True)
class RunPaths:
    """一次运行的目录与文件路径（由 `resolve_run_paths(spec)` 派生，别再自己拼）。"""

    #: 配置文件路径（绝对；报错与快照登记都用它）
    yaml_path: str
    #: 实验名（YAML 的 `name`；报告标题缺省、文件名都用它）
    name: str
    #: 方法名：`multifactor` / `earnings_trend` / `index`（= 配置快照的 entry）
    method: str
    #: YAML `out` 原值（相对路径按工作区根解析；空 = 用缺省）
    out_dir: str
    #: 实验目录（配置所在目录）
    exp_dir: str
    #: 结果目录（产物根）
    result_dir: str
    #: 报告目录（`<exp>/doc`）
    doc_dir: str
    #: 交付物路径（`<exp>/predict.yaml`）
    predict_path: str
    #: 配置快照目录（`<exp>/config_snapshot`）
    config_snapshot_dir: str

    # ---- 派生的单个文件 ----
    @property
    def metrics_path(self) -> str:
        """统一运行摘要 `result/metrics.json`（三条线同一份 schema）。"""
        return os.path.join(self.result_dir, "metrics.json")

    def report_path(self, display_title: str = "") -> str:
        """报告文件路径 `doc/报告_<display_title>.html`（标题空 = 用实验名）。"""
        title = str(display_title or self.name or "run").strip()
        return os.path.join(self.doc_dir, REPORT_TEMPLATE.format(title=title))

    def ensure_dirs(self) -> "RunPaths":
        """建出 `result/` 与 `doc/`（幂等）。返回自身便于链式调用。"""
        os.makedirs(self.result_dir, exist_ok=True)
        os.makedirs(self.doc_dir, exist_ok=True)
        return self

def _abs_under_ws(path: str) -> str:
    """相对路径按**工作区根**解析（`src/validation/experiment_folder.py` → 上溯 3 层）。

    与根 `train.py` / `scripts/*` 的相对口径一致（配置里的 `out` 一律相对工作区根写）。
    `__file__` = `<ws>/src/validation/experiment_folder.py`：`dirname` 三次依次得
    `<ws>/src/validation` → `<ws>/src` → `<ws>`。取 4 层会落到工作区的**父目录**，
    于是 `out: experiment/x/result` 被写到工作区之外（2026-11-16 实测踩过）。
    """
    if not path or os.path.isabs(path):
        return str(path or "")
    ws = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    return os.path.join(ws, str(path))


def resolve_run_paths(spec: Any, *, yaml_path: str = "", out: Optional[str] = None,
                      method: str = "") -> RunPaths:
    """`TrainSpec`（或任一具备 `name` / `out_dir` 的对象）→ `RunPaths`。

    参数：

    · `spec`：配置对象（`equity_selection.config.config_contract.TrainSpec`）；
    · `yaml_path`：配置文件路径（缺省用 `spec.yaml_path`，没有就按 `out` 反推实验目录）；
    · `out`：覆盖结果目录（命令行 `--out` / 调用方 `out=`）；
    · `method`：方法名（缺省取 `strategy_equity_selection.method`）。

    目录规则：**显式 `out`** = 整套重定向（`exp_dir = dirname(out)`，`dev_check` / `--out` 用）；
    否则 `exp_dir = 配置所在目录`、`result_dir = spec.out_dir or <exp>/result`；
    `doc_dir = <exp>/doc`；`predict_path = <exp>/predict.yaml`。
    """
    yp = str(yaml_path or getattr(spec, "yaml_path", "") or "")
    explicit_out = str(out or "").strip()          # 调用方**显式**重定向（`--out` / `load_inputs(out=)`）
    raw_out = str(getattr(spec, "out_dir", "") or getattr(spec, "out", "") or "")
    yaml_abs = _abs_under_ws(yp) if yp else ""

    if explicit_out:
        # 显式 out = **整套重定向**：结果、报告、交付物、快照全跟着走
        # （`scripts/dev_check.py` 用它把产物落 `experiment/_dev/<名>/`，不能反过来写回真实验目录）
        result_dir = _abs_under_ws(explicit_out)
        exp_dir = os.path.dirname(result_dir)
    elif yaml_abs:
        # YAML 的 `out` 只改结果目录；实验目录仍是**配置所在目录**（报告/快照/predict.yaml 都在这）
        exp_dir = os.path.dirname(yaml_abs)
        result_dir = _abs_under_ws(raw_out) if raw_out else ""
    elif raw_out:
        result_dir = _abs_under_ws(raw_out)
        exp_dir = os.path.dirname(result_dir)
    else:
        raise SystemExit(
            "[io] resolve_run_paths 需要 yaml_path 或 out 之一：\n"
            "  没有配置路径就无法确定实验目录（报告与配置快照都写在它下面）")
    if not result_dir:
        result_dir = os.path.join(exp_dir, RESULT_DIRNAME)

    method_name = str(method or "").strip()
    if not method_name:
        blk = getattr(spec, "strategy_equity_selection", None)
        if blk is not None:
            method_name = str(getattr(blk, "method", "") or "")
    return RunPaths(
        yaml_path=yaml_abs,
        name=str(getattr(spec, "name", "") or os.path.splitext(os.path.basename(yp))[0]),
        method=method_name,
        out_dir=raw_out,
        exp_dir=exp_dir,
        result_dir=result_dir,
        doc_dir=os.path.join(exp_dir, DOC_DIRNAME),
        predict_path=predict_path_of(exp_dir),
        config_snapshot_dir=os.path.join(exp_dir, "config_snapshot"),
    )


__all__ = ["RunPaths", "resolve_run_paths", "RESULT_DIRNAME", "DOC_DIRNAME",
           "REPORT_TEMPLATE", "PREDICT_FILE", "TRAIN_FILE"]
