# -*- coding: utf-8 -*-
"""自检：四条运行线共用的配置快照（`src/common/util/config_snapshot.py` + `params` 读登记）。

为什么单列：配置快照是「这组净值是用哪套门槛跑出来的」的**唯一留痕**，
它的失效方式全是静默的——重跑把旧版覆盖掉、中断留下半棵树冒充本次生效、
manifest 丢了看不出「读了哪几份」。这些都不会在语法/导入检查里暴露。

覆盖：
  1. 首跑：`config_snapshot/config/` 整棵落地 + `manifest.json` 字段齐全（entry /
     实验 yaml 路径 / config_root / profile / 时间 / 文件清单 / legacy_files）；
  2. 幂等：内容逐字节相同 → **不重写树**（`created_at` 不变、树目录 mtime 不变），
     只刷新 `updated_at`；
  3. 归档：内容变化 → 旧整棵树移到 `history/config_<旧 mtime>/`，新树是变化后的内容，
     `manifest.archived` 指向归档目录；
  4. 历史兼容：旧实现平铺在 `config_snapshot/train.yaml` 的文件**保留**并登记 `legacy_files`；
  5. 读登记：`params.load()` 命中的文件进 `used_files`（相对 config_root 的 POSIX 路径）；
  6. 失败模式：非法 entry / 配置根不存在 / manifest 损坏 → `SystemExit`（不静默跳过）。

全程在临时目录里用 `QUANT_CONFIG_DIR` 指一棵假配置树，**不碰仓库真身 `config/`**。

运行：`python test/config/test_config_snapshot.py`（也由 `test/run_all.py` 递归收集）。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(_HERE))
_SRC = os.path.join(_WS, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from common.util import config_snapshot as cs  # noqa: E402
from common.util import params  # noqa: E402


def _fail(msg):
    print(f"✗ {msg}")
    raise SystemExit(1)


def _write(path: str, text: str) -> None:
    """写文件（父目录自动建）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _make_tree(root: str, tag: str = "v1") -> None:
    """造一棵最小可用的假配置树（两级目录 + README，够验证递归拷贝与清单）。"""
    _write(os.path.join(root, "README.md"), "# fake config\n")
    _write(os.path.join(root, "alpha", "train.yaml"), f"tier: {tag}\n")
    _write(os.path.join(root, "beta", "params.yaml"), "n: 1\n")


def _manifest(exp_dir: str) -> dict:
    with open(cs.manifest_path(exp_dir), encoding="utf-8") as f:
        return json.load(f)


def _files_under(root: str) -> dict:
    """`root` 下全部文件 → {相对路径: 内容}（比对「树是否被重写」用）。"""
    out = {}
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            with open(full, encoding="utf-8") as f:
                out[rel] = f.read()
    return out


def check_first_run_and_idempotent(tmp: str) -> None:
    """首跑落地 + manifest 字段齐全；同内容再跑不重写树。"""
    cfg = os.path.join(tmp, "cfg1")
    exp = os.path.join(tmp, "exp1")
    os.makedirs(exp)
    _make_tree(cfg)
    os.environ[params.CONFIG_DIR_ENV] = cfg
    params.reset_loaded()

    snap = cs.snapshot_config(exp, entry="train",
                              source_yaml=os.path.join(exp, "train.yaml"))
    if snap != cs.config_snapshot_dir(exp):
        _fail(f"返回值应是快照根目录，得到 {snap}")
    tree = cs.config_tree_dir(exp)
    if not os.path.isdir(tree):
        _fail("首跑没落地 config_snapshot/config/")
    if _files_under(tree) != _files_under(cfg):
        _fail("快照内容与源配置树不一致")

    man = _manifest(exp)
    for k in ("entry", "experiment_yaml", "experiment_yaml_rel", "config_root", "profile",
              "created_at", "updated_at", "config_files", "used_files",
              "legacy_files", "archived"):
        if k not in man:
            _fail(f"manifest 缺字段 {k}")
    if man["entry"] != "train":
        _fail(f"entry 应为 train，得到 {man['entry']!r}")
    if man["config_root"] != os.path.abspath(cfg):
        _fail(f"config_root 应为 {cfg}，得到 {man['config_root']}")
    if man["profile"] != "standard":
        _fail(f"profile 应为 standard，得到 {man['profile']!r}")
    if man["archived"]:
        _fail(f"首跑不该有归档，得到 {man['archived']!r}")
    if len(man["config_files"]) != 3:
        _fail(f"config_files 应有 3 份，得到 {len(man['config_files'])}")
    if {item["path"] for item in man["config_files"]} != {
            "README.md", "alpha/train.yaml", "beta/params.yaml"}:
        _fail(f"config_files 路径不对：{man['config_files']}")

    # 幂等：内容不变 → 树不重写（mtime 与 created_at 都不动），只刷 updated_at
    before_mtime = os.stat(tree).st_mtime_ns
    before_created = man["created_at"]
    cs.snapshot_config(exp, entry="train")
    after = _manifest(exp)
    if after["created_at"] != before_created:
        _fail("内容未变却被当成新版本（created_at 变了）")
    if os.stat(tree).st_mtime_ns != before_mtime:
        _fail("内容未变却重写了配置树（目录 mtime 变了）")
    if os.path.isdir(os.path.join(snap, cs.HISTORY_DIRNAME)):
        _fail("内容未变不该产生 history/ 归档")


def check_archive_on_change(tmp: str) -> None:
    """内容变化 → 旧整树归档，新树是新内容，manifest.archived 指向归档目录。"""
    cfg = os.path.join(tmp, "cfg2")
    exp = os.path.join(tmp, "exp2")
    os.makedirs(exp)
    _make_tree(cfg, tag="v1")
    os.environ[params.CONFIG_DIR_ENV] = cfg
    cs.snapshot_config(exp, entry="timings", source_yaml="experiment/x/timing.yaml")

    _write(os.path.join(cfg, "alpha", "train.yaml"), "tier: v2\n")
    snap = cs.snapshot_config(exp, entry="timings", source_yaml="experiment/x/timing.yaml")
    man = _manifest(exp)
    archived = man["archived"]
    if not archived or not os.path.isdir(archived):
        _fail(f"内容变化后应有归档目录，得到 {archived!r}")
    if not os.path.dirname(archived) == os.path.join(snap, cs.HISTORY_DIRNAME):
        _fail(f"归档应落在 history/ 下，得到 {archived}")
    with open(os.path.join(archived, "alpha", "train.yaml"), encoding="utf-8") as f:
        if f.read().strip() != "tier: v1":
            _fail("归档里应是旧内容 v1")
    with open(os.path.join(cs.config_tree_dir(exp), "alpha", "train.yaml"),
              encoding="utf-8") as f:
        if f.read().strip() != "tier: v2":
            _fail("当前快照里应是新内容 v2")


def check_legacy_kept(tmp: str) -> None:
    """旧实现平铺的 `config_snapshot/train.yaml` 保留并登记 legacy_files。"""
    cfg = os.path.join(tmp, "cfg3")
    exp = os.path.join(tmp, "exp3")
    snap = cs.config_snapshot_dir(exp)
    os.makedirs(snap)
    _make_tree(cfg)
    _write(os.path.join(snap, "train.yaml"), "legacy: keep me\n")
    os.environ[params.CONFIG_DIR_ENV] = cfg

    cs.snapshot_config(exp, entry="earnings", source_yaml="experiment/x/config.yaml")
    legacy = os.path.join(snap, "train.yaml")
    if not os.path.exists(legacy):
        _fail("历史平铺 train.yaml 被删了（抹掉了旧实验的留痕）")
    if _manifest(exp)["legacy_files"] != ["train.yaml"]:
        _fail(f"legacy_files 应登记 train.yaml，得到 {_manifest(exp)['legacy_files']}")


def check_used_files(tmp: str) -> None:
    """`params.load()` 读到的文件进 used_files（收尾补写只更新索引、不动树）。"""
    cfg = os.path.join(tmp, "cfg4")
    exp = os.path.join(tmp, "exp4")
    os.makedirs(exp)
    _make_tree(cfg)
    os.environ[params.CONFIG_DIR_ENV] = cfg
    params.reset_loaded()

    cs.snapshot_config(exp, entry="train")
    if _manifest(exp)["used_files"]:
        _fail("快照时还没读任何配置，used_files 应为空")

    params.load("alpha/train.yaml")
    tree_before = _files_under(cs.config_tree_dir(exp))
    cs.update_manifest_used(exp)
    man = _manifest(exp)
    if man["used_files"] != ["alpha/train.yaml"]:
        _fail(f"used_files 应含 alpha/train.yaml，得到 {man['used_files']}")
    if _files_under(cs.config_tree_dir(exp)) != tree_before:
        _fail("update_manifest_used 重写了配置树（只该动 manifest）")


def check_failures(tmp: str) -> None:
    """非法 entry / 配置根不存在 / manifest 损坏 → SystemExit（不静默跳过）。"""
    cfg = os.path.join(tmp, "cfg5")
    exp = os.path.join(tmp, "exp5")
    os.makedirs(exp)
    _make_tree(cfg)
    os.environ[params.CONFIG_DIR_ENV] = cfg

    try:
        cs.snapshot_config(exp, entry="microcap")
    except SystemExit:
        pass
    else:
        _fail("非法 entry 未报错")

    os.environ[params.CONFIG_DIR_ENV] = os.path.join(tmp, "no_such_root")
    try:
        cs.snapshot_config(exp, entry="train")
    except SystemExit:
        pass
    else:
        _fail("配置根不存在未报错")

    os.environ[params.CONFIG_DIR_ENV] = cfg
    cs.snapshot_config(exp, entry="train")          # 先落地一份正常快照，再弄坏索引
    with open(cs.manifest_path(exp), "w", encoding="utf-8") as f:
        f.write("{ not json")
    try:
        cs.snapshot_config(exp, entry="train")
    except SystemExit:
        pass
    else:
        _fail("manifest 损坏未报错")


def main():
    tmp = tempfile.mkdtemp(prefix="cfg_snapshot_")
    old_env = os.environ.get(params.CONFIG_DIR_ENV)
    old_profile = os.environ.get(params.PROFILE_ENV)
    os.environ.pop(params.PROFILE_ENV, None)
    try:
        check_first_run_and_idempotent(tmp)
        check_archive_on_change(tmp)
        check_legacy_kept(tmp)
        check_used_files(tmp)
        check_failures(tmp)
    finally:
        params.reset_loaded()
        if old_env is None:
            os.environ.pop(params.CONFIG_DIR_ENV, None)
        else:
            os.environ[params.CONFIG_DIR_ENV] = old_env
        if old_profile is not None:
            os.environ[params.PROFILE_ENV] = old_profile
        shutil.rmtree(tmp, ignore_errors=True)
    print("✓ 配置快照（整树备份 + manifest + 归档 + 读登记）自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
