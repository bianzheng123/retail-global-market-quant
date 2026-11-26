# -*- coding: utf-8 -*-
"""数据台账双向校验：docs/01_运维/数据_数据集清单_目录级.md ⇄ data/ 实际状态 ⇄ src/data 取数脚本。

📌 文档同步点: docs/01_运维/数据_同步与已知坑.md @ 第 7 章「变更同步清单」（本脚本是该章的机械化兜底）

为什么需要它：`data/` 被 gitignore，台账文档是迁移时唯一的数据地图。文档一旦与磁盘脱节，
「换个环境重建数据」就会照着错的路径跑。故把核对做成脚本，push 前必跑。

用法：
  .venv/bin/python scripts/check_data_doc.py            # 只报错，通过则静默
  .venv/bin/python scripts/check_data_doc.py --verbose  # 打印逐项统计
  .venv/bin/python scripts/check_data_doc.py --list     # 打印已登记 / 未登记的完整清单

检查项（任一失败退出码 1）：
  a) 锚点合法：DATA-ANCHOR 路径不重复、格式正确、`status` 只允许 offline
  b) 正向存在：非 offline 的锚点必须在 data/ 下存在（`<路径>` 或 `<路径>.parquet`）
  c) 反向覆盖：data/ 下「含直接文件的目录」与「平铺目录内的每个 parquet」必须有锚点
  d) 脚本 ⇄ 文档：文档引用的 src/*.py 必须存在；src/data 下每个取数脚本必须在文档中被引用
  e) 脚本指针：每个取数脚本 docstring 必须含 `📌 数据登记: docs/01_运维/数据_数据集清单_目录级.md`
             （若带 `@ DATA-ANCHOR:x`，该锚点必须在文档中存在）

性能：只用 os.scandir/walk 做浅层目录与文件名枚举，**绝不打开 parquet**，整轮 < 1s。
"""
import argparse
import os
import re
import sys

_WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(_WS, "data")
SRC = os.path.join(_WS, "src")
SRC_DATA = os.path.join(SRC, "data")
#: 数据册（2026-11-24 拆分：数据集清单 + 采集手册 + 口径契约 + 审计），锚点分散在多篇，
#: 校验时把「数据_*.md」整体当成一本台账。
DOC_DIR = os.path.join(_WS, "docs", "01_运维")
DOCS = tuple(sorted(os.path.join(DOC_DIR, n) for n in os.listdir(DOC_DIR)
                    if n.startswith("数据_") and n.endswith(".md")))

# 锚点路径相对 data/，最大校验深度
MAX_DEPTH = 3

# 平铺目录：文件数少且各由不同脚本产出，逐个文件登记（不登记目录级锚点）。
# 注意 sentiment/breadth 与 cache/timing 不在此列：它们由单一脚本整体产出，
# 用目录级锚点登记即可，加进来会逼出无信息量的逐文件条目。
FLAT_DIRS = {
    "meta",
    "daily/misc",
    "macroeconomic",
    "meta",
    "meta",
    "minute",
}

# src/data 下的库件（不是取数脚本，不要求「数据登记」指针）
# 按 basename 匹配（路径变了 basename 不变）：
#   contract/{adapter,board}.py   契约层（源格式归一 / 板块口径），不产生数据文件
#   store/config.py               路径常量真身，不产生数据文件
#   store/_data_lock.py           并发锁，不产生数据文件
#   sources/*/client.py           取数封装（被 fetch_*.py import）
# 注：建池纯计算核心 `core.py` 与抓数名单 `codes.py` 已于 2026-11-11 迁出到
#     `src/equity_candidates/`，不再在 src/data 下扫描，故从本白名单移除。
LIB_FILES = {"__init__.py", "client.py", "format_adapter.py", "_data_lock.py", "paths.py", "board.py",
             # 2026-11-12 采集层接口统一：契约（FetchResult）/ 数据集注册表 / tushare 字段归一
             # 都是纯库件，不落任何数据集，因此没有 `📌 数据登记`（有它反而误导）。
             "fetch_contract.py", "dataset_registry.py", "fields.py",
             # 2026-11-13 改名后的库件（原名 adapter.py / config.py / api.py / registry.py /
             # status.py / security.py / universe.py；新名一律按相对路径登记在 smoke 里，这里按 basename）
             "integrity_check.py", "dataset_status.py", "securities.py", "universe_panel.py",
             # 2026-11-10：纯逻辑模块（**不落任何数据集**，只做推导/扫描/探测），
             # 因此没有 `📌 数据登记`（有它反而会让人以为这些模块写盘）。
             "requirements.py", "gaps.py", "probe.py", "scope.py",
             # 第二源校验件（只读、不落数据集：写盘路径只有 tushare 一条）
             "daily_kline.py",
             # 2026-11-10：失败冷却库件 —— 不新建数据集，只把既有 fail 报告
             # （`kline/<market>_daily/*_fail.parquet`）的值格式升级为
             # `{reason, fail_count, last_try_day}` 并做冷却判定，与 `_data_lock.py` 同类。
             "fail_state.py",
             # 2026-11-12 数据层接口抽象：横切检查层 / 三接口门面 / 统一自检结构
             # 都是纯库件（不落数据集，只包住或汇总既有落盘），因此没有 `📌 数据登记`。
             "guard.py", "modes.py", "check.py",
             # 2026-11-15 采集层对象层：源抽象 / 统一入口 / 注册表 / 守卫 / 六个源类 +
             # 存储 / 契约 / 新鲜度 / 锁的对象入口——都只包住既有落盘，不新建数据集
             "source_base.py", "sources.py", "source_registry.py", "fetch_guard.py", "source.py",
             "contract.py", "store.py", "freshness.py", "lazy_policy.py",
             # 2026-11-15：两份派生缓存的落盘实现从策略线迁入 `store/`（模块级库件，
             # 产出的 `cache/screen` / `cache/prep` 已各自登记在台账 2.1c / 2.1d）
             "screen_cache.py", "panel_cache.py",
            # 2026-11-25：监控看板的因子只读检视层（读 config 声明 / 因子面板 / IC 缓存，
            # **不落任何数据集**，产物页签在台账 2.1c 与 cache/factors 的「下游」行）
            "factor_inspect.py",
             # 2026-11-15 财报线的行情/事件装配从策略线迁入（只读已落盘数据集，不新建数据集）
             "market_feed.py"}

ANCHOR_RE = re.compile(r"<!--\s*DATA-ANCHOR:\s*([^>]*?)\s*-->")
SRC_PY_RE = re.compile(r"src/[A-Za-z0-9_./-]+\.py")
POINTER = "📌 数据登记"


def _strip_fences(text):
    """去掉 ``` 围栏代码块——里面的锚点是「示例」，不参与校验。"""
    out, in_fence = [], False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def _parse_anchors(doc_text):
    """返回 [(path, status, lineno)]；path 相对 data/。"""
    anchors = []
    for i, line in enumerate(doc_text.split("\n"), 1):
        m = ANCHOR_RE.search(line)
        if not m:
            continue
        body = m.group(1)
        parts = [p.strip() for p in body.split("|")]
        path = parts[0].strip().strip("/")
        status = "active"
        for extra in parts[1:]:
            if extra.startswith("status="):
                status = extra.split("=", 1)[1].strip()
        anchors.append((path, status, i))
    return anchors


def _exists(rel):
    """锚点路径解析：默认相对 `data/`；以 `log/` 开头的相对工作区根。

    2026-10-29 起运行产物（抓取失败清单、体检报告、分钟线进度）落在 `log/data/` 下，
    它们仍属「数据资产」，只是不进 `data/`，故用 `log/...` 前缀登记。
    """
    base = _WS if rel.startswith("log/") else DATA
    p = os.path.join(base, rel)
    return os.path.exists(p) or os.path.exists(p + ".parquet")


def _scan_data():
    """浅层扫描 data/，返回 (dirs_with_files, flat_files)。

    dirs_with_files: 深度 ≤ MAX_DEPTH 且「含直接文件」的非平铺目录（相对 data/）
    flat_files:      平铺目录内的 *.parquet（相对 data/，含扩展名）
    """
    dirs_with_files, flat_files = [], []
    for dp, dns, fns in os.walk(DATA):
        rel = os.path.relpath(dp, DATA).replace(os.sep, "/")
        rel = "" if rel == "." else rel
        depth = 0 if not rel else rel.count("/") + 1
        if depth >= MAX_DEPTH:
            dns[:] = []           # 不再深入
        dns[:] = [d for d in dns if not d.startswith(".") and d != "__pycache__"]
        visible = [f for f in fns if not f.startswith(".")]
        if not visible:
            continue
        if rel in FLAT_DIRS:
            flat_files.extend("%s/%s" % (rel, f) for f in visible if f.endswith(".parquet"))
            continue
        if rel:
            dirs_with_files.append(rel)
    return dirs_with_files, flat_files


def _iter_fetch_scripts():
    """src/data 下所有取数脚本 → [(绝对路径, 相对 src 的路径)]。"""
    out = []
    for dp, dns, fns in os.walk(SRC_DATA):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in sorted(fns):
            if not fn.endswith(".py") or fn in LIB_FILES:
                continue
            p = os.path.join(dp, fn)
            out.append((p, os.path.relpath(p, SRC).replace(os.sep, "/")))
    return out


def run_checks(verbose=False, list_all=False):
    """返回错误列表（空列表即通过）；不抛异常、不写任何文件。供 smoke.py 复用。"""
    errs = []

    if not DOCS:
        return ["数据册不存在: docs/01_运维/data_*.md"]
    doc_text = ""
    anchors = []          # [(path, status, lineno, 篇名)]
    for doc in DOCS:
        with open(doc, encoding="utf-8") as f:
            text = _strip_fences(f.read())
        doc_text += text + "\n"
        for path, status, lineno in _parse_anchors(text):
            anchors.append((path, status, lineno, os.path.basename(doc)))
    anchor_paths = {a[0] for a in anchors}
    offline = {a[0] for a in anchors if a[1] == "offline"}

    # a) 锚点合法
    seen = {}
    for path, status, lineno, doc in anchors:
        if not path:
            errs.append("%s 第 %d 行：DATA-ANCHOR 路径为空" % (doc, lineno))
            continue
        if path in seen:
            errs.append("DATA-ANCHOR 重复: %s（%s 第 %d 行 与 %s）" % (path, doc, lineno, seen[path]))
        seen.setdefault(path, "%s 第 %d 行" % (doc, lineno))
        if status not in ("active", "offline"):
            errs.append("DATA-ANCHOR 状态非法(%s): %s" % (status, path))

    # b) 正向存在
    for path in sorted(anchor_paths - offline):
        if not _exists(path):
            errs.append("台账登记的路径不存在: data/%s（若已下线，请改为 status=offline）" % path)

    # c) 反向覆盖
    dirs_with_files, flat_files = _scan_data()
    for rel in sorted(dirs_with_files):
        if rel in anchor_paths:
            continue
        # 父目录已登记 → 子目录视为已登记：缓存类目录按**签名**分桶
        # （`cache/prep/<base_sig>/`、`cache/screen/<table>/<sig>/`），签名是运行期算出来的
        # 16 位十六进制，不可能逐个写进台账。台账登记的是「这类目录整体」
        # （含体积、清理命令、可删性），粒度到父目录即已足够。
        if any(p and rel.startswith(p + "/") for p in anchor_paths):
            continue
        errs.append("data/%s 含数据文件但未登记：请在第 2 章补 `<!-- DATA-ANCHOR: %s -->`" % (rel, rel))
    for rel in sorted(flat_files):
        stem = rel[:-len(".parquet")]
        if stem not in anchor_paths and rel not in anchor_paths:
            errs.append("data/%s 未登记：请在第 3 章该文件行尾补 `<!-- DATA-ANCHOR: %s -->`" % (rel, stem))

    # d) 脚本 ⇄ 文档
    for ref in sorted(set(SRC_PY_RE.findall(doc_text))):
        if not os.path.exists(os.path.join(_WS, ref)):
            errs.append("台账引用的脚本不存在: %s" % ref)
    fetch_scripts = _iter_fetch_scripts()
    for _, rel in fetch_scripts:
        if rel not in doc_text:
            errs.append("取数脚本未登记: %s（第 2 章补它的产出条目 + 声明该脚本）" % rel)

    # e) 脚本指针
    pointer_anchors = set()
    for path, rel in fetch_scripts:
        with open(path, encoding="utf-8") as f:
            body = f.read()
        if POINTER not in body:
            errs.append("脚本缺「数据登记」指针: %s（docstring 内 %s ...）" % (rel, POINTER))
            continue
        for line in body.split("\n"):
            if POINTER in line:
                mdoc = re.search(r"docs/01_运维/(数据_[^\s@（(]+)", line)
                if mdoc and mdoc.group(1) not in {os.path.basename(d) for d in DOCS}:
                    errs.append("脚本 %s 的「数据登记」指向不存在的篇: %s" % (rel, mdoc.group(1)))
            if POINTER in line and "DATA-ANCHOR:" in line:
                m = re.search(r"DATA-ANCHOR:\s*([^\s）)]+)", line)
                if m:
                    target = m.group(1).strip().strip("/")
                    pointer_anchors.add(target)
                    if target not in anchor_paths:
                        errs.append("脚本 %s 的指针锚点在台账中不存在: %s" % (rel, target))

    if list_all:
        print("[已登记 %d 条]" % len(anchor_paths))
        for p in sorted(anchor_paths):
            mark = " (offline)" if p in offline else ""
            print("  %s%s" % (p, mark))
        print("\n[磁盘上有文件但未登记]")
        missing = [r for r in dirs_with_files if r not in anchor_paths]
        missing += [r for r in flat_files
                    if r[:-len(".parquet")] not in anchor_paths and r not in anchor_paths]
        for r in sorted(missing) or ["  （无）"]:
            print("  %s" % r)
        print("\n[取数脚本 %d 个]" % len(fetch_scripts))
        for _, rel in fetch_scripts:
            print("  %s" % rel)

    if verbose:
        print("[1] 锚点 %d 条（offline %d 条，脚本指针 %d 条）"
              % (len(anchor_paths), len(offline), len(pointer_anchors)))
        print("[2] 反向扫描：含文件目录 %d 个 / 平铺 parquet %d 个"
              % (len(dirs_with_files), len(flat_files)))
        print("[3] 取数脚本 %d 个" % len(fetch_scripts))
    return errs


def main():
    ap = argparse.ArgumentParser(description="校验 docs/01_运维/数据_*.md 与 data/ 实际状态、取数脚本的双向一致性")
    ap.add_argument("--verbose", action="store_true", help="打印逐项统计")
    ap.add_argument("--list", action="store_true", dest="list_all", help="打印已登记/未登记清单")
    args = ap.parse_args()

    errs = run_checks(verbose=args.verbose, list_all=args.list_all)
    if not errs:
        print("✓ 数据册一致性通过")
        return 0
    print("✗ 数据册一致性：%d 处问题" % len(errs))
    for e in errs[:40]:
        print("    - %s" % e)
    if len(errs) > 40:
        print("    ... 另有 %d 处" % (len(errs) - 40))
    return 1


if __name__ == "__main__":
    sys.exit(main())
